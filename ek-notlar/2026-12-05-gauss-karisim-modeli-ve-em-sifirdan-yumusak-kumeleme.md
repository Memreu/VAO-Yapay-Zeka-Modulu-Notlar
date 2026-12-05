# Gauss Karışım Modeli ve EM Algoritmasını Sıfırdan Yazmak: Yumuşak Kümeleme, Sorumluluklar ve Çöken Varyans

> **Bağlantılı olduğu dersler:** Ders 2 – Denetimsiz Öğrenme · Ders 3 – K-Means ve Parsing · Ek not 2026-11-18 (K-Means'te Küme Sayısı Seçimi), Ek not 2026-11-23 (Naive Bayes ve Log-Olasılık), Ek not 2026-12-03 (Fisher LDA)
> **Seviye:** Orta · **Gereksinim:** Ana örnek için sadece standart Python (Python 3.8+); Bölüm 7'deki karşılaştırma için `numpy` ve `scikit-learn`

## 1. Neden Ayrı Bir Not?

Ders 3'te K-Means'i gördük: her nokta **tek bir** kümeye atanır ve sınır, iki merkezin tam ortasından geçer. Bu iki varsayım, kümelerin **genişlikleri farklı** olduğunda ya da bir nokta iki kümenin arasında kaldığında sorun çıkarır:

- Geniş bir kümenin kuyruğundaki nokta, dar kümenin merkezine daha yakın olduğu için yanlış kümeye atanır.
- "Bu müşteri %55 A segmentinde, %45 B segmentinde" demek mümkün değildir; K-Means sadece "A" der.

**Gauss Karışım Modeli (GMM)** her kümeyi kendi ortalaması, **kendi varyansı** ve kendi ağırlığı olan bir Gauss dağılımı olarak modeller ve her noktaya bir **olasılık** (sorumluluk) verir. Modeli eğitmek için kullanılan **EM (Expectation–Maximization) algoritması** ise K-Means'in "ata → merkezi güncelle" döngüsünün yumuşak hâlidir. Bu notta ikisini kütüphanesiz yazıp dört soruya sayıyla cevap veriyoruz:

1. EM'in iki adımı tam olarak ne hesaplıyor ve log-olabilirlik neden hiç düşmüyor?
2. Genişlikleri farklı iki kümede K-Means ile GMM ne kadar farklı sonuç veriyor?
3. Bir bileşenin varyansı sıfıra çökerse ne olur? (Cevap: olabilirlik sonsuza gider.)
4. Bileşen sayısı $K$ nasıl seçilir? (Cevap: olabilirlik değil, BIC.)

## 2. Model

Tek boyutta, $K$ bileşenli bir Gauss karışımı şu yoğunluğu tanımlar:

$$
p(x) = \sum_{k=1}^{K} \pi_k \, \mathcal{N}(x \mid \mu_k, \sigma_k^2), \qquad \pi_k \ge 0,\quad \sum_k \pi_k = 1
$$

Bunu bir **üretim hikâyesi** olarak okumak en kolayıdır: önce $\pi$ olasılıklarıyla gizli bir küme etiketi $z$ seçilir, sonra $x$ o kümenin Gauss dağılımından çekilir. Biz $x$'i görürüz, $z$'yi görmeyiz.

Bir noktanın hangi kümeden geldiğine dair **sonsal olasılık**, Bayes kuralıyla (Naive Bayes notundaki gibi) hesaplanır. Buna $k$. bileşenin o noktadaki **sorumluluğu** denir:

$$
r_{ik} = P(z_i = k \mid x_i) = \frac{\pi_k \, \mathcal{N}(x_i \mid \mu_k, \sigma_k^2)}{\sum_{j} \pi_j \, \mathcal{N}(x_i \mid \mu_j, \sigma_j^2)}
$$

Her satır için $\sum_k r_{ik} = 1$'dir. K-Means'te bu satır $(1, 0)$ ya da $(0, 1)$ olmak zorundaydı; GMM'de $(0.7, 0.3)$ olabilir.

Eğitimin hedefi log-olabilirliği en büyüklemektir:

$$
\log L = \sum_{i=1}^{n} \log \sum_{k=1}^{K} \pi_k \, \mathcal{N}(x_i \mid \mu_k, \sigma_k^2)
$$

Logaritmanın **içinde bir toplam** olduğu için türevi sıfıra eşitleyip kapalı form bulamayız: $\mu_k$'nın denklemi $r_{ik}$'ye, $r_{ik}$ de $\mu_k$'ya bağlıdır. EM bu kısır döngüyü ikiye bölerek çözer.

## 3. EM'in İki Adımı

**E-adımı (Expectation):** Parametreleri sabit tutup her nokta için sorumlulukları $r_{ik}$ hesapla (yukarıdaki formül).

**M-adımı (Maximization):** Sorumlulukları sabit tutup parametreleri **ağırlıklı ortalamalarla** güncelle. Önce her bileşenin "etkin nokta sayısı" bulunur: $N_k = \sum_i r_{ik}$. Sonra:

$$
\pi_k = \frac{N_k}{n}, \qquad
\mu_k = \frac{1}{N_k}\sum_i r_{ik}\, x_i, \qquad
\sigma_k^2 = \frac{1}{N_k}\sum_i r_{ik}\,(x_i - \mu_k)^2
$$

Bunlar, her noktanın her kümeye $r_{ik}$ kadar "kısmen ait" olduğu varsayımıyla yazılmış sıradan ortalama ve varyans formülleridir. $r_{ik}$ sadece 0 ya da 1 olsaydı, $\mu_k$ formülü K-Means'in merkez güncellemesiyle **birebir aynı** olurdu.

**Neden log-olabilirlik hiç düşmez?** M-adımı, E-adımında sabitlenen sorumluluklarla kurulan bir **alt sınırı** en büyükler; E-adımı da bu alt sınırı mevcut parametrelerde gerçek $\log L$'ye **değecek** şekilde yeniden kurar. Alt sınır her adımda yükselir ve her E-adımında gerçek değere dokunduğu için $\log L$ de hiç düşmez. (Bu, K-Means'in toplam kare hatasının hiç artmamasının olasılıksal karşılığıdır.) Sonuç: EM bir **yerel** maksimuma yakınsar; global olanı garanti etmez, bu yüzden farklı başlangıçlarla birkaç kez çalıştırılır.

## 4. Elle Bir Adım

Veri: $x = (0,\ 1,\ 2,\ 6)$. Başlangıç: $\pi = (0.5,\ 0.5)$, $\mu = (1,\ 5)$, $\sigma^2 = (1,\ 1)$. Bileşenlere A ve B diyelim.

**E-adımı.** Varyanslar ve ağırlıklar eşit olduğu için $\sqrt{2\pi\sigma^2}$ ve $\pi_k$ sadeleşir, geriye üstel terimlerin oranı kalır:

$$
r_{iA} = \frac{e^{-(x_i - 1)^2/2}}{e^{-(x_i - 1)^2/2} + e^{-(x_i - 5)^2/2}} = \frac{1}{1 + e^{\,[(x_i-1)^2 - (x_i-5)^2]/2}}
$$

| $x_i$ | $[(x_i-1)^2 - (x_i-5)^2]/2$ | $r_{iA}$ | $r_{iB}$ |
|:---:|:---:|:---:|:---:|
| 0 | $(1 - 25)/2 = -12$ | $1/(1 + e^{-12}) \approx 1.0000$ | $\approx 0.0000$ |
| 1 | $(0 - 16)/2 = -8$ | $1/(1 + e^{-8}) \approx 0.9997$ | $0.0003$ |
| 2 | $(1 - 9)/2 = -4$ | $1/(1 + e^{-4}) \approx 0.9820$ | $0.0180$ |
| 6 | $(25 - 1)/2 = 12$ | $1/(1 + e^{12}) \approx 0.0000$ | $\approx 1.0000$ |

**M-adımı (A bileşeni).** $N_A \approx 1 + 0.9997 + 0.9820 + 0 = 2.9817$:

$$
\pi_A = \frac{2.9817}{4} \approx 0.745, \qquad
\mu_A = \frac{0 \cdot 1 + 1 \cdot 0.9997 + 2 \cdot 0.9820}{2.9817} \approx 0.994, \qquad
\sigma_A^2 \approx 0.665
$$

B bileşeni için aynı hesap $\pi_B \approx 0.255$, $\mu_B \approx 5.928$, $\sigma_B^2 \approx 0.286$ verir. B, x = 6'ya doğru kaydı ve daraldı. x = 2 noktasının %1.8'lik sorumluluğu, B'nin ortalamasını 6'dan biraz aşağı çekti.

**Kontrol.** Log-olabilirlik $-7.930 \to -6.200$'e yükseldi. Bu sayıları Bölüm 5'teki kod da üretiyor.

## 5. Çalışan Örnek (Kütüphanesiz)

Aşağıdaki kod dört şey yapar: (1) elle yaptığımız adımı doğrular, (2) **genişlikleri farklı** iki Gauss bulutunda (geniş: $\mu = 0, \sigma = 2$, 300 nokta; dar: $\mu = 5, \sigma = 0.5$, 100 nokta) EM'i çalıştırıp K-Means ile karşılaştırır, (3) varyansı sıfıra giden bir bileşende olabilirliğin ne yaptığını gösterir, (4) $K = 1..5$ için BIC hesaplar.

```python
import math, random

def normal_pdf(x, mu, var):
    return math.exp(-(x - mu) ** 2 / (2 * var)) / math.sqrt(2 * math.pi * var)

def log_olabilirlik(X, pis, mus, vars_):
    return sum(math.log(sum(p * normal_pdf(x, m, v)
                            for p, m, v in zip(pis, mus, vars_))) for x in X)

def e_adimi(X, pis, mus, vars_):
    R = []
    for x in X:
        w = [p * normal_pdf(x, m, v) for p, m, v in zip(pis, mus, vars_)]
        s = sum(w)
        R.append([wi / s for wi in w])          # r_ik: her satırın toplamı 1
    return R

def m_adimi(X, R, var_taban=1e-6):
    n, K = len(X), len(R[0])
    pis, mus, vars_ = [], [], []
    for k in range(K):
        Nk = sum(r[k] for r in R)               # etkin nokta sayısı
        mu = sum(r[k] * x for r, x in zip(R, X)) / Nk
        var = sum(r[k] * (x - mu) ** 2 for r, x in zip(R, X)) / Nk
        pis.append(Nk / n); mus.append(mu)
        vars_.append(max(var, var_taban))       # çöküşe karşı taban (Bölüm 6.3)
    return pis, mus, vars_

def em(X, mus, vars_, pis, iters=200, tol=1e-8, var_taban=1e-6):
    gecmis, onceki = [], -float("inf")
    for _ in range(iters):
        R = e_adimi(X, pis, mus, vars_)
        pis, mus, vars_ = m_adimi(X, R, var_taban)
        ll = log_olabilirlik(X, pis, mus, vars_)
        gecmis.append(ll)
        if ll - onceki < tol:
            break
        onceki = ll
    return pis, mus, vars_, gecmis

def kmeans_1d(X, c, iters=100):
    for _ in range(iters):
        gruplar = [[] for _ in c]
        for x in X:
            gruplar[min(range(len(c)), key=lambda k: (x - c[k]) ** 2)].append(x)
        c = [sum(g) / len(g) for g in gruplar]
    return c

# --- 1) Elle yapılan adımın doğrulanması ---
X0 = [0.0, 1.0, 2.0, 6.0]
R = e_adimi(X0, [0.5, 0.5], [1.0, 5.0], [1.0, 1.0])
print("E-adımı r_A:", [round(r[0], 4) for r in R])
p, m, v = m_adimi(X0, R)
print("M-adımı pi:", [round(a, 4) for a in p], "mu:", [round(a, 4) for a in m],
      "var:", [round(a, 4) for a in v])
print("logL önce:", round(log_olabilirlik(X0, [0.5, 0.5], [1.0, 5.0], [1.0, 1.0]), 4),
      "sonra:", round(log_olabilirlik(X0, p, m, v), 4))

# --- 2) Genişlikleri farklı iki küme: GMM vs K-Means ---
random.seed(42)
X = [random.gauss(0.0, 2.0) for _ in range(300)] + [random.gauss(5.0, 0.5) for _ in range(100)]
gercek = [0] * 300 + [1] * 100

pis, mus, vars_, gecmis = em(X, mus=[-1.0, 1.0], vars_=[1.0, 1.0], pis=[0.5, 0.5])
print("\nEM iterasyonu:", len(gecmis), "| ilk logL'ler:", [round(h, 2) for h in gecmis[:4]],
      "| son:", round(gecmis[-1], 2))
print("logL hiç düştü mü?", any(b < a - 1e-9 for a, b in zip(gecmis, gecmis[1:])))
for k in range(2):
    print(f"  bileşen {k}: pi={pis[k]:.3f}  mu={mus[k]:.3f}  sigma={math.sqrt(vars_[k]):.3f}")

genis = 0 if vars_[0] > vars_[1] else 1
R = e_adimi(X, pis, mus, vars_)
gmm_tahmin = [0 if r[genis] > 0.5 else 1 for r in R]
c = sorted(kmeans_1d(X, [-1.0, 1.0]))
km_tahmin = [0 if abs(x - c[0]) < abs(x - c[1]) else 1 for x in X]
dogruluk = lambda t: sum(a == b for a, b in zip(t, gercek)) / len(X)
print("K-Means merkezleri:", [round(a, 3) for a in c], "| sınır:", round(sum(c) / 2, 2))
print(f"K-Means doğruluğu: {dogruluk(km_tahmin):.4f} | GMM doğruluğu: {dogruluk(gmm_tahmin):.4f}")
print("GMM sorumlulukları x=2, 4, 8 için [geniş, dar]:",
      [[round(r[genis], 3), round(r[1 - genis], 3)] for r in e_adimi([2.0, 4.0, 8.0], pis, mus, vars_)])

# --- 3) Çöken varyans: bir bileşen tek bir noktaya oturursa ---
Xs = [1.0, 2.0, 3.0, 4.0, 10.0]
for var in [1.0, 0.01, 1e-4, 1e-6, 1e-10]:
    ll = log_olabilirlik(Xs, [0.5, 0.5], [10.0, 2.5], [var, 1.25])
    print(f"çöküş: sigma^2={var:g}  logL={ll:.3f}")

# --- 4) BIC ile K seçimi ---
def en_iyi_em(X, K, tekrar=5, tohum=0):
    random.seed(tohum)
    en_iyi = -float("inf")
    for _ in range(tekrar):                        # birkaç rastgele başlangıç
        *_, h = em(X, random.sample(X, K), [1.0] * K, [1 / K] * K, var_taban=1e-3)
        en_iyi = max(en_iyi, h[-1])
    return en_iyi

print()
for K in range(1, 6):
    ll = en_iyi_em(X, K)
    param = 3 * K - 1                              # K ortalama + K varyans + (K-1) ağırlık
    bic = -2 * ll + param * math.log(len(X))
    print(f"K={K}  logL={ll:8.2f}  parametre={param:2d}  BIC={bic:8.2f}")
```

Çıktı:

```
E-adımı r_A: [1.0, 0.9997, 0.982, 0.0]
M-adımı pi: [0.7454, 0.2546] mu: [0.994, 5.9277] var: [0.6647, 0.2858]
logL önce: -7.9298 sonra: -6.2002

EM iterasyonu: 46 | ilk logL'ler: [-964.54, -960.59, -959.13, -958.37] | son: -897.88
logL hiç düştü mü? False
  bileşen 0: pi=0.730  mu=0.053  sigma=1.875
  bileşen 1: pi=0.270  mu=5.000  sigma=0.563
K-Means merkezleri: [-0.368, 4.548] | sınır: 2.09
K-Means doğruluğu: 0.8925 | GMM doğruluğu: 0.9675
GMM sorumlulukları x=2, 4, 8 için [geniş, dar]: [[1.0, 0.0], [0.3, 0.7], [0.993, 0.007]]
çöküş: sigma^2=1  logL=-10.507
çöküş: sigma^2=0.01  logL=-8.204
çöküş: sigma^2=0.0001  logL=-5.902
çöküş: sigma^2=1e-06  logL=-3.599
çöküş: sigma^2=1e-10  logL=1.006

K=1  logL= -969.93  parametre= 2  BIC= 1951.84
K=2  logL= -897.88  parametre= 5  BIC= 1825.72
K=3  logL= -896.19  parametre= 8  BIC= 1840.31
K=4  logL= -895.40  parametre=11  BIC= 1856.70
K=5  logL= -892.97  parametre=14  BIC= 1869.82
```

## 6. Sonuçları Okumak

### 6.1 EM gerçek parametreleri buldu, log-olabilirlik hiç düşmedi

Gerçek değerler $\pi = (0.75,\ 0.25)$, $\mu = (0,\ 5)$, $\sigma = (2,\ 0.5)$; EM $(0.730,\ 0.270)$, $(0.053,\ 5.000)$, $(1.875,\ 0.563)$ buldu. 400 noktalık örneklemden beklenecek kadar yakın. 46 iterasyon boyunca $\log L$ bir kez bile düşmedi; bu, kodunuzun doğru olduğunu kontrol etmek için **en iyi testtir**. EM'de $\log L$ bir adımda düşüyorsa E- veya M-adımında hata vardır (gradyan kontrolünün EM'deki karşılığı).

### 6.2 K-Means sınırı yanlış yere koyuyor

K-Means'in sınırı iki merkezin ortası olan $x \approx 2.09$'da. Ama geniş kümenin ($\sigma = 2$) kuyruğu 2'nin çok ötesine uzanır; 2.09 ile 4 arasındaki noktaların çoğu aslında geniş kümeye aittir. K-Means onları dar kümeye verdi ve doğruluk **%89.25**'te kaldı. Üstelik K-Means'in geniş küme merkezi $-0.368$'e kaydı: sağ kuyruğu kaybedince ortalaması sola kaydı.

GMM ise varyansları da öğrendiği için sınırı $x \approx 3.81$'e koydu ve doğruluk **%96.75**'e çıktı. x = 4'teki nokta için GMM "%70 dar, %30 geniş" diyor; K-Means'in asla veremeyeceği bir belirsizlik bilgisi.

### 6.3 GMM'nin ikinci bir sınırı var

x = 8'de sorumluluk tekrar geniş kümeye dönüyor (%99.3). Nedeni: dar Gauss'un yoğunluğu merkezden uzaklaştıkça $e^{-(x-\mu)^2 / (2 \cdot 0.32)}$ ile, geniş olanınki $e^{-x^2 / (2 \cdot 3.5)}$ ile düşer; uzaklarda **varyansı büyük olan bileşen her zaman kazanır**. Taramayla bulunan ikinci sınır $x \approx 7.17$'dir. Bu bir hata değil, doğru olasılıksal sonuçtur: 8'de bir nokta görürseniz, onu 6 standart sapma ötedeki dar kümeye değil, 4 standart sapma ötedeki geniş kümeye vermek daha akla yatkındır. Farklı varyanslı Gauss'ların sınırı **ikinci derecedendir** (karesel); LDA notundaki doğrusal sınır, varyanslar eşit varsayıldığı için doğrusaldı.

### 6.4 Çöken varyans: olabilirlik sonsuza gider

Bir bileşen tek bir noktanın (x = 10) üstüne oturup varyansını küçültürse, o noktadaki yoğunluk $1/\sqrt{2\pi\sigma^2}$ sınırsız büyür. Diğer noktaları ikinci bileşen zaten açıkladığı için kaybedilecek bir şey yoktur: $\sigma^2 = 10^{-10}$'da $\log L$ pozitife geçti ve $\sigma^2 \to 0$'da $+\infty$'a gider. Yani GMM'nin olabilirliğinin **global maksimumu anlamsız bir çözümdür**. EM pratikte genellikle buna takılmaz (yerel bir maksimumda durur) ama küçük veri, aykırı değer veya çok fazla bileşen olduğunda olur.

Çözüm: varyansa bir **taban** koymak (kodumuzda `var_taban`, sklearn'de `reg_covar=1e-6`, kovaryansın köşegenine eklenir) ya da çöken bileşeni yeniden başlatmak.

### 6.5 K'yı log-olabilirlikle seçemezsiniz, BIC'le seçersiniz

Tablodaki $\log L$ sütunu $K$ arttıkça hep yükseliyor: daha çok bileşen veriye her zaman daha iyi uyar (çapraz doğrulama notundaki eğitim hatası tuzağının aynısı). **BIC** (Bayesian Information Criterion) uyuma bir karmaşıklık cezası ekler:

$$
\text{BIC} = -2 \log L + p \cdot \log n
$$

Burada $p$ serbest parametre sayısı (1B'de $3K - 1$) ve $n$ örnek sayısıdır. **Küçük BIC daha iyidir.** $K = 2$'den $K = 3$'e geçmek $\log L$'yi sadece 1.69 artırdı ama 3 parametre ekledi; ceza $3 \log 400 \approx 18$ olduğu için BIC yükseldi. BIC doğru cevabı, $K = 2$'yi seçti. K-Means notundaki dirsek yöntemine göre avantajı, "dirsek nerede?" yorumuna ihtiyaç duymamasıdır.

## 7. scikit-learn ile Karşılaştırma

```python
import random
import numpy as np
from sklearn.mixture import GaussianMixture

random.seed(42)
X = [random.gauss(0.0, 2.0) for _ in range(300)] + [random.gauss(5.0, 0.5) for _ in range(100)]
X = np.array(X).reshape(-1, 1)                    # sklearn 2B dizi ister: (n, d)

gm = GaussianMixture(n_components=2, random_state=0).fit(X)
s = np.argsort(gm.means_.ravel())
print("pi:", gm.weights_[s].round(3), "mu:", gm.means_.ravel()[s].round(3),
      "sigma:", np.sqrt(gm.covariances_.ravel()[s]).round(3))
print("logL:", round(gm.score(X) * len(X), 2))   # score() ORTALAMA log-olabilirlik döner
print("r(x=2,4,8):", gm.predict_proba([[2.0], [4.0], [8.0]])[:, s].round(3).tolist())
print("BIC:", [round(GaussianMixture(k, n_init=5, random_state=0).fit(X).bic(X), 2) for k in range(1, 6)])
```

```
pi: [0.726 0.274] mu: [0.03 4.99] sigma: [1.853 0.573]
logL: -897.93
r(x=2,4,8): [[1.0, 0.0], [0.268, 0.732], [0.987, 0.013]]
BIC: [1951.84, 1825.82, 1841.54, 1860.54, 1872.36]
```

Sonuçlar bizimkiyle üçüncü ondalık basamakta ayrışıyor. Bunun nedeni sklearn'ün varsayılan durma eşiğinin (`tol=1e-3`) bizimkinden ($10^{-8}$) çok daha gevşek olması; $\log L$ de bu yüzden biraz daha düşük ($-897.93$'e karşı $-897.88$). BIC yine $K = 2$'yi seçiyor. Faydalı parametreler:

| Parametre | Anlamı |
|---|---|
| `covariance_type` | `"full"` (her bileşene tam kovaryans), `"diag"`, `"spherical"` (K-Means'e en yakın), `"tied"` (hepsi ortak, LDA'ya benzer) |
| `n_init` | Kaç farklı başlangıçla çalıştırılacağı; en yüksek olabilirlikli sonuç tutulur |
| `init_params` | Başlangıç yöntemi; varsayılan `"kmeans"`: önce K-Means çalıştırıp merkezleri oradan alır |
| `reg_covar` | Varyans tabanı (Bölüm 6.4) |
| `predict_proba` / `predict` | Sorumluluklar $r_{ik}$ / en büyük sorumluluğun indeksi |

## 8. K-Means, GMM'nin Özel Hâlidir

Tüm bileşenlerin varyansını **eşit ve sabit** $\sigma^2$ alıp $\sigma^2 \to 0$ limitine giderseniz:

$$
r_{ik} = \frac{\pi_k\, e^{-(x_i - \mu_k)^2 / 2\sigma^2}}{\sum_j \pi_j\, e^{-(x_i - \mu_j)^2 / 2\sigma^2}} \;\longrightarrow\;
\begin{cases} 1 & k \text{ en yakın merkez ise} \\ 0 & \text{diğerleri} \end{cases}
$$

E-adımı "en yakın merkeze ata"ya, M-adımı "kümenin ortalamasını al"a dönüşür: tam olarak K-Means. Bu bağlantı iki pratik sonuç verir:

- K-Means'in varsayımları (eşit genişlikte, küresel kümeler) GMM'nin özel bir durumudur; veri bu varsayımlara uymuyorsa GMM'ye geçmek doğal adımdır.
- K-Means ucuzdur, GMM'yi başlatmak için kullanılır (sklearn'deki `init_params="kmeans"`).

## 9. Sık Yapılan Hatalar

| Hata | Belirtisi | Çözüm |
|---|---|---|
| Yoğunlukları doğrudan çarpmak / toplamak | Çok boyutta veya uzak noktalarda `0/0`, `nan` sorumluluk | Log uzayında çalışın: $\log r_{ik} = \log w_{ik} - \text{logsumexp}_j(\log w_{ij})$ (Naive Bayes notu) |
| Varyansa taban koymamak | Bir bileşenin $\sigma \to 0$, $\log L \to +\infty$ | `reg_covar` / `var_taban` (Bölüm 6.4) |
| Tek başlangıçla çalıştırmak | Her çalıştırmada farklı sonuç, kötü yerel maksimum | `n_init` ile birkaç başlangıç, en yüksek $\log L$'yi seçin |
| $K$'yı $\log L$ ile seçmek | Her zaman en büyük $K$ kazanır | BIC / AIC veya ayrı bir doğrulama kümesinde $\log L$ |
| Ölçeklemeden çok boyutlu GMM (`spherical`/`diag`) | Birimi büyük özellik kümelemeyi domine eder | Standartlaştırın veya `full` kovaryans kullanın |
| `predict` ile yetinmek | Belirsiz noktaları kesin sanmak | `predict_proba` ile sorumluluklara bakın; 0.4–0.6 arası noktalar "sınırda"dır |
| `gm.score(X)`'i toplam $\log L$ sanmak | BIC'i elle hesaplarken yanlış sonuç | `score` ortalama döner; toplam için $n$ ile çarpın |
| Bileşen numaralarını sabit sanmak | Farklı çalıştırmalarda "küme 0" farklı küme | Bileşenleri ortalamaya göre sıralayın (Bölüm 7'deki `argsort`) |

## 10. Alıştırma

İki bileşenli 1B GMM: $\pi = (0.5,\ 0.5)$, $\mu = (0,\ 4)$, $\sigma^2 = (4,\ 1)$. Bileşenlere A ve B diyelim.

**a)** $x = 3$ noktası için $r_A$ ve $r_B$'yi hesaplayın. K-Means (merkezler 0 ve 4) bu noktayı nereye atar?

**b)** Varyanslar $(1,\ 1)$ olsaydı $r_A$ ne olurdu? Neden değişti?

**c)** Üç nokta $x = (0,\ 2,\ 4)$ için E-adımı şu sorumlulukları vermiş olsun: $r_A = (1,\ 0.5,\ 0)$. M-adımıyla A ve B'nin yeni $\pi$, $\mu$ ve $\sigma^2$ değerlerini bulun.

**d)** Bir arkadaşınız "$K = 10$'da log-olabilirlik en yüksek, demek ki veride 10 küme var" diyor. Neden yanılıyor?

<details>
<summary><b>Çözüm</b></summary>

**a)** $\mathcal{N}(3 \mid 0, 4) = \frac{1}{\sqrt{8\pi}} e^{-9/8} \approx 0.1995 \times 0.3247 \approx 0.0648$
ve $\mathcal{N}(3 \mid 4, 1) = \frac{1}{\sqrt{2\pi}} e^{-1/2} \approx 0.3989 \times 0.6065 \approx 0.2420$.
Ağırlıklar eşit olduğu için sadeleşir: $r_A = 0.0648 / (0.0648 + 0.2420) \approx 0.211$, $r_B \approx 0.789$.
K-Means 3'ü merkeze yakınlığa göre B'ye (uzaklık 1'e karşı 3) kesin olarak atar.

**b)** $r_A = 1 / (1 + e^{[(3-0)^2 - (3-4)^2]/2}) = 1 / (1 + e^{4}) \approx 0.018$. Geniş A bileşeni, uzaktaki noktalara daha fazla yoğunluk ayırır; varyansı 1'e düşünce x = 3'ü (A'nın 3 standart sapma ötesi) açıklama gücünü kaybetti ve sorumluluğu 0.211'den 0.018'e indi.

**c)** $N_A = 1 + 0.5 + 0 = 1.5$, $N_B = 0 + 0.5 + 1 = 1.5$, dolayısıyla $\pi_A = \pi_B = 0.5$.
$\mu_A = (1 \cdot 0 + 0.5 \cdot 2) / 1.5 = 0.667$, $\mu_B = (0.5 \cdot 2 + 1 \cdot 4) / 1.5 = 3.333$.
$\sigma_A^2 = [1 \cdot (0 - 0.667)^2 + 0.5 \cdot (2 - 0.667)^2] / 1.5 = (0.444 + 0.889) / 1.5 \approx 0.889$; simetriden $\sigma_B^2 \approx 0.889$.
x = 2 noktası iki kümeye yarı yarıya "bölündüğü" için her iki ortalamayı da kendine doğru çekti.

**d)** Log-olabilirlik eğitim verisi üzerinde ölçülür ve bileşen eklendikçe (en iyi başlangıçla) azalmaz: fazladan bileşen en kötü ihtimalle kullanılmadan kalır, en iyi ihtimalle tek tek noktalara oturup varyansını küçültür (Bölüm 6.4). Bu bir aşırı öğrenmedir. $K$'yı BIC ile ya da ayrı bir doğrulama kümesindeki log-olabilirlikle seçmek gerekir (Bölüm 6.5).

</details>

## 11. Özet

- GMM veriyi $\sum_k \pi_k\, \mathcal{N}(\mu_k, \sigma_k^2)$ olarak modeller; her noktaya Bayes kuralıyla bir **sorumluluk** $r_{ik}$ verir (yumuşak kümeleme).
- EM iki adımı dönüşümlü uygular: **E** sorumlulukları hesaplar, **M** onlarla ağırlıklı ortalama ve varyans alır. $\log L$ hiç düşmez; düşüyorsa kodda hata vardır.
- Genişlikleri farklı kümelerde K-Means sınırı yanlış yere koyar (%89.25); varyansları da öğrenen GMM doğru yere koyar (%96.75) ve belirsizliği raporlar.
- Farklı varyanslı Gauss'ların sınırı karesel olur; uzaklarda geniş bileşen kazanır.
- Bir bileşenin varyansı sıfıra çökerse $\log L \to +\infty$; varyans tabanı (`reg_covar`) şarttır.
- $K$, $\log L$ ile değil **BIC** ile seçilir. K-Means, GMM'nin eşit ve sıfıra giden varyanslı özel hâlidir.
