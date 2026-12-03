# Fisher LDA'yı Sıfırdan Yazmak: Sınıf İçi Saçılım, PCA'nın Kaçırdığı Yön ve Ölçek Değişmezliği

> **Bağlantılı olduğu dersler:** Ders 6 – Bölüm 2: Doğrusal Ayırt Edici Analiz (LDA), Bölüm 2.3: PCA ve LDA Karşılaştırması · Ders 5 – Bölüm 1: Sınıflandırma ve Doğrusal Modeller · Ek not 2026-11-24 (PCA'yı Sıfırdan Yazmak), Ek not 2026-11-18 (Veri Sızıntısı)
> **Seviye:** Orta · **Gereksinim:** Ana örnek için sadece standart Python (Python 3.8+); Bölüm 7'deki karşılaştırma için `numpy` ve `scikit-learn`

## 1. Ders 6'daki Cümleyi Sayıya Dökmek

Ders 6 – 2.3'te şu cümle geçiyordu: *"Veri setindeki genel varyansın en yüksek olduğu yön, sınıfları birbirinden ayıran en iyi yön olmayabilir."* Derste bunu `load_wine` üzerinde iki grafikle gördük. Bu notta aynı fikri kütüphanesiz yazıp üç soruya sayıyla cevap veriyoruz:

1. PCA'nın seçtiği yön, sınıfları ayırmakta **ne kadar** kötü olabilir?
2. "İki sınıfın ortalamasını birleştiren doğru" neden yetmez, $S_W^{-1}$ çarpanı tam olarak ne yapar?
3. PCA notunda (2026-11-24) gördüğümüz **ölçekleme tuzağı** LDA'da da var mı? (Cevap: hayır, nedenini göreceğiz.)

## 2. Formüller

İki sınıf, $d$ boyutlu veri. Bir $w$ yönüne izdüşüm $z = w^T x$ ile her örnek tek bir sayıya iner.

- Sınıf ortalamaları: $m_0, m_1$
- Sınıf içi saçılım matrisi: $S_W = \sum_{x \in C_0} (x - m_0)(x - m_0)^T + \sum_{x \in C_1} (x - m_1)(x - m_1)^T$
- Sınıflar arası saçılım (iki sınıf için): $S_B = (m_1 - m_0)(m_1 - m_0)^T$

Fisher kriteri, izdüşüm sonrası **ortalamalar arası uzaklığın karesini**, **sınıf içi yayılıma** böler:

$$
J(w) = \frac{(\tilde m_1 - \tilde m_0)^2}{\tilde s_0^2 + \tilde s_1^2} = \frac{w^T S_B w}{w^T S_W w}
$$

Türev alıp sıfıra eşitleyince $S_B w = \lambda S_W w$ çıkar. İki sınıfta $S_B w$ her zaman $(m_1 - m_0)$ yönünde olduğundan (çünkü $S_B$'nin rankı 1), çözüm doğrudan:

$$
\boxed{\,w \propto S_W^{-1}(m_1 - m_0)\,}
$$

Sadece **yön** önemli; $w$'yi 2 ile çarpmak $J$'yi değiştirmez. Bu yüzden ölçeği istediğimiz gibi seçebiliriz.

**Sezgi:** $m_1 - m_0$ "nereye gidersem sınıflar uzaklaşır" der. $S_W^{-1}$ ise bu yönü, **sınıf içi gürültünün az olduğu** eksenlere doğru büker: yayılımın büyük olduğu yönde ortalamalar arasındaki fark gürültüde boğulur, yayılımın küçük olduğu yönde küçük bir fark bile belirgindir.

## 3. Elle Bir Örnek

| Sınıf A | (1, 2) | (2, 3) | (3, 3) |
|---|---|---|---|
| **Sınıf B** | **(4, 5)** | **(5, 5)** | **(6, 7)** |

**Ortalamalar:** $m_A = (2,\ 8/3)$, $m_B = (5,\ 17/3)$, fark $m_B - m_A = (3,\ 3)$.

**Saçılım matrisleri** (her noktadan kendi sınıf ortalamasını çıkarıp dış çarpımları topla):

$$
S_A = \begin{pmatrix} 2 & 1 \\ 1 & 2/3 \end{pmatrix}, \quad
S_B^{\text{sınıf}} = \begin{pmatrix} 2 & 2 \\ 2 & 8/3 \end{pmatrix}, \quad
S_W = \begin{pmatrix} 4 & 3 \\ 3 & 10/3 \end{pmatrix}
$$

**Ters matris** (2×2 için $\frac{1}{ad - bc}\begin{pmatrix} d & -b \\ -c & a \end{pmatrix}$): $\det S_W = 40/3 - 9 = 13/3$,

$$
S_W^{-1} = \frac{3}{13}\begin{pmatrix} 10/3 & -3 \\ -3 & 4 \end{pmatrix} = \frac{1}{13}\begin{pmatrix} 10 & -9 \\ -9 & 12 \end{pmatrix}
$$

**Yön:** $w = S_W^{-1}(3, 3)^T = \frac{1}{13}(3,\ 9) \propto (1,\ 3)$.

Yani LDA, ortalama farkının gösterdiği $(1, 1)$ yönünü **ikinci özelliğe doğru** büküyor. Neden? $S_W$'nin köşegen dışı terimi (3) iki özelliğin sınıf içinde **pozitif korelasyonlu** olduğunu söylüyor: sınıf içi gürültü de büyük ölçüde $(1, 1)$ yönünde. Ortalama farkı tam bu gürültülü yöne baktığı için LDA yönü oradan uzaklaştırıyor; üstelik $x_2$'nin sınıf içi yayılımı (3.33) $x_1$'inkinden (4) biraz daha az olduğundan büküm $x_2$ tarafına oluyor.

**Kontrol: üç yönde $J(w)$** ($\tilde s^2$ = izdüşüm sonrası sınıf içi varyans):

| Yön $w$ | A'nın izdüşümleri | B'nin izdüşümleri | $(\tilde m_B - \tilde m_A)^2$ | $\tilde s_A^2 + \tilde s_B^2$ | $J$ |
|---|---|---|---|---|---|
| $(1, 0)$ sadece $x_1$ | 1, 2, 3 | 4, 5, 6 | 9 | 0.667 + 0.667 | 6.75 |
| $(1, 1)$ ortalama farkı | 3, 5, 6 | 9, 10, 13 | 36 | 1.556 + 2.889 | 8.10 |
| $(1, 3)$ **Fisher** | 7, 11, 12 | 19, 20, 27 | 144 | 4.667 + 12.667 | **8.31** |

Fisher yönü en büyük $J$'yi veriyor (bu küçük örnekte fark mütevazı; bir sonraki bölümde çarpıcı hale geliyor). **Sınıflandırma:** izdüşüm ortalamaları 10 ve 22, orta nokta eşiği 16. Yeni nokta $(3, 4)$ için $z = 3 + 12 = 15 < 16$ → **Sınıf A**.

## 4. Çalışan Örnek: PCA vs. Ortalama Farkı vs. Fisher

Senaryo: İki sınıfın kovaryansı **aynı** ve **eğik**: $(1, 1)$ yönünde standart sapma 3, $(1, -1)$ yönünde sadece 0.5. Sınıf ortalamaları yatayda 1.5 birim ayrık. Verinin en çok yayıldığı yön (PCA'nın göreceği yön) $(1,1)$; ama o yönde sınıflar birbirinin içine geçiyor.

```python
import math
import random

random.seed(7)

# --- 1) Veri: iki sınıf, AYNI eğik (korelasyonlu) kovaryans, ortalamalar yatayda ayrık ---
def ornek(mx, my, n):
    P = []
    for _ in range(n):
        a = random.gauss(0, 3.0)    # (1, 1) yönünde geniş yayılım
        b = random.gauss(0, 0.5)    # (1,-1) yönünde dar yayılım
        P.append([mx + (a + b) / math.sqrt(2), my + (a - b) / math.sqrt(2)])
    return P

def veri(n):
    return [(p, 0) for p in ornek(0.0, 0.0, n)] + [(p, 1) for p in ornek(1.5, 0.0, n)]

egitim, test = veri(200), veri(2000)

# --- 2) Yardımcılar (2 boyut, kütüphanesiz) ---
def ortalama(P):
    return [sum(p[j] for p in P) / len(P) for j in range(2)]

def sacilim(P, m):
    S = [[0.0, 0.0], [0.0, 0.0]]
    for p in P:
        d = [p[0] - m[0], p[1] - m[1]]
        for i in range(2):
            for j in range(2):
                S[i][j] += d[i] * d[j]
    return S

def ters2(A):
    det = A[0][0] * A[1][1] - A[0][1] * A[1][0]
    return [[A[1][1] / det, -A[0][1] / det], [-A[1][0] / det, A[0][0] / det]]

def matvec(A, v):
    return [A[0][0] * v[0] + A[0][1] * v[1], A[1][0] * v[0] + A[1][1] * v[1]]

def birim(v):
    n = math.hypot(*v)
    v = [v[0] / n, v[1] / n]
    return v if v[0] >= 0 else [-v[0], -v[1]]   # işareti sabitle

def guc_yinelemesi(A, adim=500):
    v = [1.0, 0.3]
    for _ in range(adim):
        v = birim(matvec(A, v))
    return v

# --- 3) Üç farklı izdüşüm yönü ---
def yonler(D):
    X0 = [p for p, y in D if y == 0]
    X1 = [p for p, y in D if y == 1]
    m0, m1 = ortalama(X0), ortalama(X1)
    S0, S1 = sacilim(X0, m0), sacilim(X1, m1)
    SW = [[S0[i][j] + S1[i][j] for j in range(2)] for i in range(2)]
    fark = [m1[0] - m0[0], m1[1] - m0[1]]
    tum = [p for p, _ in D]
    ST = sacilim(tum, ortalama(tum))              # toplam saçılım (PCA bunu görür)
    return {
        "PCA (1. bileşen)": guc_yinelemesi(ST),
        "Ortalama farkı": birim(fark),
        "Fisher LDA": birim(matvec(ters2(SW), fark)),
    }, (m0, m1, SW)

def fisher_J(w, D):
    z0 = [w[0] * p[0] + w[1] * p[1] for p, y in D if y == 0]
    z1 = [w[0] * p[0] + w[1] * p[1] for p, y in D if y == 1]
    a, b = sum(z0) / len(z0), sum(z1) / len(z1)
    s0 = sum((z - a) ** 2 for z in z0) / len(z0)   # izdüşüm sonrası sınıf içi varyans
    s1 = sum((z - b) ** 2 for z in z1) / len(z1)
    return (b - a) ** 2 / (s0 + s1), (a + b) / 2   # J(w) ve orta nokta eşiği

def dogruluk(w, esik, D):
    return sum(((w[0] * p[0] + w[1] * p[1]) > esik) == (y == 1) for p, y in D) / len(D)

Y, (m0, m1, SW) = yonler(egitim)
print("m0 =", [round(v, 3) for v in m0], " m1 =", [round(v, 3) for v in m1])
print("S_W =", [[round(v, 1) for v in r] for r in SW])
print(f"{'Yön':<18}{'w':>20}{'J(w)':>10}{'Test doğr.':>12}")
for ad, w in Y.items():
    J, esik = fisher_J(w, egitim)
    print(f"{ad:<18}{str([round(v, 3) for v in w]):>20}{J:>10.3f}{dogruluk(w, esik, test):>12.3f}")

# --- 4) Ölçek deneyi: ikinci özelliği 1000 ile çarp ---
def olcekle(D, c):
    return [([p[0], p[1] * c], y) for p, y in D]

print("\nÖlçek deneyi: x2 -> 1000·x2")
eg2, te2 = olcekle(egitim, 1000), olcekle(test, 1000)
Y2, _ = yonler(eg2)
for ad, w in Y2.items():
    J, esik = fisher_J(w, eg2)
    print(f"{ad:<18}{str([round(v, 6) for v in w]):>26}{J:>8.3f}{dogruluk(w, esik, te2):>8.3f}")
```

**Çıktı:**

```
m0 = [0.043, 0.029]  m1 = [1.694, 0.179]
S_W = [[1836.6, 1743.5], [1743.5, 1849.7]]
Yön                                  w      J(w)  Test doğr.
PCA (1. bileşen)        [0.732, 0.681]     0.096       0.574
Ortalama farkı           [0.996, 0.09]     0.256       0.630
Fisher LDA             [0.731, -0.682]     2.364       0.860

Ölçek deneyi: x2 -> 1000·x2
PCA (1. bileşen)             [0.000955, 1.0]   0.002   0.500
Ortalama farkı          [0.011034, 0.999939]   0.002   0.500
Fisher LDA                  [1.0, -0.000932]   2.364   0.860
```

## 5. Sonuçları Okumak

**PCA en kötü yönü seçti.** Birinci bileşen $\approx (0.73, 0.68)$, yani tam $(1,1)$ yönü: verinin en çok yayıldığı yön. Ama o yönde sınıflar arası fark $1.5/\sqrt2 \approx 1.06$ iken sınıf içi standart sapma 3; test doğruluğu **%57**, yazı-turadan biraz iyi. Ders 6'daki uyarının sayısal hali bu.

**Ortalama farkı da yetmedi.** $m_1 - m_0$ neredeyse yatay, $(0.996,\ 0.09)$. Yatay eksen hem ayrımı hem de geniş $(1,1)$ gürültüsünün yarısını taşıyor: **%63**.

**Fisher, gürültüsüz yönü buldu.** $w \approx (0.73,\ -0.68)$, yani $(1, -1)$: sınıf içi yayılımın sadece 0.5 olduğu dar eksen. Ortalamalar arasındaki fark bu eksende de $1.06$, ama gürültü 6 kat küçük. $J$ bir öncekinin ~9 katı, doğruluk **%86**.

**Teorik kontrol.** İki sınıf ortak kovaryanslı normal dağıldığında, $w$ yönündeki doğruluk $\Phi\!\left(\frac{|\Delta \tilde m|/2}{\tilde s}\right)$ olur ($\Phi$: standart normal dağılım fonksiyonu):

| Yön | $\Delta \tilde m / 2$ | $\tilde s$ | Teorik doğruluk | Simülasyon |
|---|---|---|---|---|
| $(1,1)/\sqrt2$ | 0.530 | 3.0 | 0.570 | 0.574 |
| $(1,0)$ | 0.750 | $\sqrt{(9 + 0.25)/2} = 2.15$ | 0.636 | 0.630 |
| $(1,-1)/\sqrt2$ | 0.530 | 0.5 | **0.856** | **0.860** |

Üçüncü satır aynı zamanda bu problem için ulaşılabilecek **en yüksek** doğruluktur (Bayes hatası): ortak kovaryanslı iki Gauss sınıfında optimal sınır tam olarak Fisher yönüne diktir. Yani LDA burada sadece "iyi" değil, **optimal**.

**Ölçek deneyi: LDA kıpırdamadı.** İkinci özelliği 1000 ile çarpınca (örneğin metreyi milimetreye çevirmek gibi) PCA ve ortalama farkı tamamen $x_2$'ye kilitlendi ve doğruluk %50'ye düştü: yazı-tura. Fisher'ın yönü $(1,\ -0.000932)$ oldu; bu, eski $(0.731,\ -0.682)$ yönünün $x_2$ ekseni 1000 kat gerildikten sonraki karşılığı. **$J$ ve doğruluk birebir aynı** (2.364 ve 0.860).

Neden? Özellikleri köşegen bir $D$ matrisiyle ölçeklersek $m \to Dm$, $S_W \to D S_W D$ olur ve

$$
w' = (D S_W D)^{-1} D (m_1 - m_0) = D^{-1} S_W^{-1} (m_1 - m_0) = D^{-1} w
\quad\Rightarrow\quad
w'^T (Dx) = w^T x
$$

Her örneğin izdüşümü **aynen** korunur. (Aynı akıl yürütme herhangi bir tersinir doğrusal dönüşüm için geçerli.) Bu, PCA notundaki "gelir sütunu her şeyi yutar" tuzağının LDA'da olmadığını gösterir. Yine de pratikte `StandardScaler` kullanmak zararsızdır ve sayısal kararlılığa yardım eder; ama LDA'nın sonucu buna bağlı değildir.

## 6. LDA Bir Sınıflandırıcıdır da

Ders 6'da LDA'yı bir boyut indirgeme aracı olarak gördük. Aynı formül, olasılıksal bir sınıflandırıcıdan da çıkar: her sınıf $\mathcal{N}(\mu_k, \Sigma)$ dağılıyorsa (ortalamalar farklı, **kovaryans ortak**), log-olasılık oranı doğrusaldır:

$$
\log \frac{P(y=1 \mid x)}{P(y=0 \mid x)} = \underbrace{\Sigma^{-1}(\mu_1 - \mu_0)}_{w}{}^T x \;-\; \tfrac12 (\mu_1 + \mu_0)^T \Sigma^{-1} (\mu_1 - \mu_0) \;+\; \log \frac{\pi_1}{\pi_0}
$$

$\Sigma$'nın tahmini $S_W / (n - 2)$ olduğu için $w$ yönü Fisher'ınkiyle aynıdır. İki pratik sonuç:

- **Eşik, sınıf oranlarına göre kayar.** Sınıflar dengesizse orta nokta eşiği yanlıştır; $\log(\pi_1/\pi_0)$ terimi eklenmelidir (dengesiz veri notu 2026-11-17 ile bağlantı).
- **Kovaryanslar çok farklıysa** sınır artık doğrusal değildir; bu durumda QDA (Quadratic Discriminant Analysis) uygundur.

## 7. scikit-learn ile Karşılaştırma, Çok Sınıf ve $d > n$ Durumu

```python
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# (Bölüm 4'teki egitim/test listelerinin tanımlı olduğunu varsayıyoruz)
X = np.array([p for p, _ in egitim]); y = np.array([c for _, c in egitim])
Xt = np.array([p for p, _ in test]);  yt = np.array([c for _, c in test])

lda = LinearDiscriminantAnalysis().fit(X, y)
w_sk = lda.coef_[0] / np.linalg.norm(lda.coef_[0])
print("sklearn yönü :", np.round(w_sk, 3), " bizim:", [round(v, 3) for v in Y["Fisher LDA"]])
print("sklearn test doğruluğu:", lda.score(Xt, yt))

# Çok sınıf: 3 sınıf, 5 özellik -> en fazla 2 bileşen
rng = np.random.default_rng(0)
X3 = np.vstack([rng.normal(m, 1.0, size=(100, 5)) for m in (0.0, 1.0, 2.5)])
y3 = np.repeat([0, 1, 2], 100)
lda3 = LinearDiscriminantAnalysis().fit(X3, y3)
print("transform şekli:", lda3.transform(X3).shape)
print("explained_variance_ratio_:", np.round(lda3.explained_variance_ratio_, 3))
try:
    LinearDiscriminantAnalysis(n_components=3).fit(X3, y3)
except ValueError as e:
    print("Hata:", e)

# d > n: 40 örnek, 200 özellik (sadece ilk 5 özellik bilgi taşıyor)
Xb = rng.normal(size=(40, 200)); yb = np.repeat([0, 1], 20); Xb[yb == 1, :5] += 1.5
Xbt = rng.normal(size=(2000, 200)); ybt = np.repeat([0, 1], 1000); Xbt[ybt == 1, :5] += 1.5
for ad, m in [("svd (büzülmesiz)", LinearDiscriminantAnalysis()),
              ("lsqr + shrinkage='auto'", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))]:
    m.fit(Xb, yb)
    print(f"{ad:<26} eğitim={m.score(Xb, yb):.3f}  test={m.score(Xbt, ybt):.3f}")
```

**Çıktı** (numpy 2.x, scikit-learn 1.9.1):

```
sklearn yönü : [ 0.731 -0.682]  bizim: [0.731, -0.682]
sklearn test doğruluğu: 0.86
transform şekli: (300, 2)
explained_variance_ratio_: [0.999 0.001]
Hata: n_components cannot be larger than min(n_features, n_classes - 1).
svd (büzülmesiz)           eğitim=0.725  test=0.689
lsqr + shrinkage='auto'    eğitim=1.000  test=0.846
```

Üç gözlem:

1. **Kütüphanesiz sonuç ile sklearn birebir aynı:** yön $(0.731, -0.682)$, doğruluk 0.86.
2. **$C$ sınıf için en fazla $C - 1$ bileşen.** $S_B = \sum_k n_k (m_k - m)(m_k - m)^T$, $C$ tane vektörün toplamıdır ve bu vektörler ağırlıklı toplamda sıfıra eşit olduğundan rankı en fazla $C - 1$'dir. 5 özellik olsa bile 3 sınıftan 3. bir LDA bileşeni çıkmaz. Üstelik bu örnekte ikinci bileşen varyansın sadece %0.1'ini taşıyor: üç sınıfın ortalaması (0, 1, 2.5 kaydırmaları) **aynı doğru üzerinde** olduğundan ayrım fiilen tek boyutlu.
3. **$d > n$ iken $S_W$ tekildir (tersi yoktur).** 40 örnekle 200 boyutlu bir saçılım matrisinin rankı en fazla 38'dir. Büzülme (*shrinkage*), $S_W$'yi köşegene doğru çeker: $(1-\alpha) S_W + \alpha \cdot \tfrac{\operatorname{iz}(S_W)}{d} I$. Bu, Ridge notundaki (2026-11-25) $\lambda I$ eklemeyle aynı fikir ve test doğruluğunu 0.689'dan 0.846'ya çıkardı.

## 8. Sık Yapılan Hatalar

| Hata | Ne olur? | Doğrusu |
|---|---|---|
| LDA'yı etiketsiz veride kullanmaya çalışmak | `fit(X)` hata verir; LDA denetimlidir | Etiket yoksa PCA; varsa ve amaç ayrımsa LDA |
| `n_components` > $C - 1$ istemek | `ValueError` | İkili sınıflandırmada LDA **tek** bir eksen üretir |
| PCA'nın ilk bileşenini "en bilgilendirici özellik" sanmak | Sınıf ayrımında yazı-tura seviyesine düşebilir (Bölüm 4: %57) | Ayrım hedefse etiketleri kullanan yöntem seç |
| $S_W$'yi tüm veri üzerinden (test dahil) hesaplamak | Veri sızıntısı; iyimser skor | `Pipeline` içinde, sadece eğitim katında `fit` |
| $d \gg n$ iken büzülmesiz LDA | Tekil $S_W$, aşırı uyum (Bölüm 7: test 0.689) | `solver="lsqr", shrinkage="auto"` veya önce PCA |
| Dengesiz sınıflarda orta nokta eşiği | Azınlık sınıfı sistematik olarak kaçırılır | Öncelik terimi $\log(\pi_1/\pi_0)$, `priors=` parametresi, eşik ayarı |
| Kovaryansları çok farklı sınıflarda LDA | Doğrusal sınır yetersiz kalır | QDA veya doğrusal olmayan modeller |
| "Ölçeklemezsem LDA bozulur" sanmak | Gereksiz endişe; sonuç ölçekten bağımsız (Bölüm 5) | Ölçekleme sayısal kararlılık için iyi, ama şart değil |

## 9. Alıştırma

İki sınıf, ortak kovaryans $\Sigma = \begin{pmatrix} 2 & 0 \\ 0 & 8 \end{pmatrix}$, ortalamalar $\mu_0 = (0, 0)$, $\mu_1 = (2, 2)$.

**a)** $w = \Sigma^{-1}(\mu_1 - \mu_0)$ yönünü bulun. İki özellikte ortalama farkı aynı (2) iken hangi özellik daha ağır basıyor, neden?

**b)** Sınıflar eşit olasılıklıysa $x = (1.5,\ 1)$ noktası hangi sınıfa atanır?

**c)** Gerçekte örneklerin %90'ı Sınıf 0'dan geliyorsa ($\pi_0 = 0.9$) karar değişir mi?

<details>
<summary><b>Çözüm</b></summary>

**a)** $\Sigma^{-1} = \operatorname{diag}(1/2,\ 1/8)$, $w = (2/2,\ 2/8) = (1,\ 0.25)$, yani $(4, 1)$ ile orantılı. $x_1$ dört kat ağır basıyor: ortalama farkı aynı olsa da $x_1$'in sınıf içi varyansı (2), $x_2$'ninkinden (8) dört kat küçük; aynı fark $x_1$'de çok daha "net" görünüyor. Sezgi Bölüm 2'deki ile aynı: **gürültüsü az olan özelliğe güven.**

**b)** $z = w^T x = 1.5 + 0.25 = 1.75$. İzdüşüm ortalamaları $w^T\mu_0 = 0$, $w^T\mu_1 = 2 + 0.5 = 2.5$, orta nokta eşiği $1.25$. $1.75 > 1.25$ → **Sınıf 1.**

**c)** Bölüm 6'daki formülle log-olasılık oranı: $1.75 - 1.25 + \log(0.1/0.9) = 0.5 - 2.197 = -1.697 < 0$ → **Sınıf 0.** Yön aynı kaldı, sadece eşik $1.25$'ten $1.25 + \log 9 \approx 3.45$'e kaydı. Nokta, Sınıf 1'in ortalamasına daha yakın olsa da Sınıf 0'ın 9 kat daha sık görülmesi kararı tersine çeviriyor.

</details>

## 10. Özet

- Fisher LDA, **ortalamalar arası uzaklık / sınıf içi yayılım** oranını en büyükleyen yönü arar; iki sınıfta cevap kapalı formdadır: $w \propto S_W^{-1}(m_1 - m_0)$.
- $S_W^{-1}$ çarpanı, ortalama farkı yönünü sınıf içi gürültünün az olduğu eksenlere doğru büker. Bölüm 4'te bu büküm doğruluğu %63'ten %86'ya taşıdı; PCA ise %57'de kaldı.
- LDA, özelliklerin ölçeğinden (ve herhangi bir tersinir doğrusal dönüşümden) etkilenmez; PCA etkilenir.
- Ortak kovaryanslı Gauss varsayımı altında LDA Bayes-optimal bir sınıflandırıcıdır; sınıf oranları eşiği kaydırır.
- $C$ sınıftan en fazla $C - 1$ bileşen çıkar; $d > n$ olduğunda büzülme şarttır.
