# Lojistik Regresyonu Sıfırdan Yazmak: Log-Kayıp, $(p - y)\,x$ Gradyanı ve Ayrılabilir Veride Patlayan Ağırlıklar

> **Bağlantılı olduğu dersler:** Ders 5 – Bölüm 1.1.2: Aktivasyon ve Karar Süzgeci, Bölüm 1.2: Ayrılabilirlik Analizi, Bölüm 3: Düzenlileştirme · Ek not 2026-11-20 (Gradyan İnişi), Ek not 2026-11-27 (Geri Yayılım), Ek not 2026-11-17 (Dengesiz Veride Metrik Seçimi), Ek not 2026-12-03 (Fisher LDA)
> **Seviye:** Başlangıç–Orta · **Gereksinim:** Ana örnek için sadece standart Python (Python 3.8+); Bölüm 7'deki karşılaştırma için `numpy` ve `scikit-learn`

## 1. Neden Ayrı Bir Not?

Lojistik regresyon önceki notlarda hep "yan karakter" olarak geçti: gradyan inişi notunda "kapalı formu olmayan model", SVM notunda "hinge yerine log-kayıp kullanan kardeş", Ridge/Lasso notunda "`C` parametresi ters çalışan model". Bu notta onu kendi başına, kütüphanesiz yazıyoruz ve dört soruya sayıyla cevap veriyoruz:

1. Gradyan neden bu kadar sade, $(p - y)\,x$ çıkıyor?
2. Neden kare hata (MSE) değil de log-kayıp kullanıyoruz?
3. Veri **tam ayrılabilirse** ne olur? (Cevap: ağırlıklar sonsuza gider.)
4. Modelin verdiği "olasılık" ne işe yarar; eşik 0.5'te mi kalmalı?

## 2. Model ve Kayıp

Ders 5'teki doğrusal sinyal $z = w^T x + b$, sigmoid süzgecinden geçip olasılığa dönüşür:

$$
p = \sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \hat P(y = 1 \mid x) = p
$$

Etiketler $y \in \{0, 1\}$. Tek bir örneğin **log-kaybı** (ikili çapraz entropi), modelin gerçek etikete verdiği olasılığın eksi logaritmasıdır:

$$
\ell = -\big[\,y \log p + (1 - y)\log(1 - p)\,\big]
$$

Bütün veride ortalama alınır: $L = \frac{1}{n}\sum_i \ell_i$. Bu, Bernoulli olabilirlik fonksiyonunu en büyüklemekle **aynı şeydir**; log-kayıp keyfi seçilmiş bir ceza değil, olasılıksal modelin doğal hedefidir.

### Gradyanın Türetilmesi

İki küçük gerçek yeter: $\sigma'(z) = p(1 - p)$ ve zincir kuralı.

$$
\frac{\partial \ell}{\partial p} = -\frac{y}{p} + \frac{1 - y}{1 - p} = \frac{p - y}{p(1 - p)}
\quad\Longrightarrow\quad
\frac{\partial \ell}{\partial z} = \frac{p - y}{p(1 - p)} \cdot p(1 - p) = \boxed{\,p - y\,}
$$

$p(1-p)$ terimleri birbirini götürür. Sonra $\partial z / \partial w_j = x_j$ ve $\partial z / \partial b = 1$ olduğu için:

$$
\frac{\partial L}{\partial w_j} = \frac{1}{n}\sum_i (p_i - y_i)\,x_{ij}, \qquad \frac{\partial L}{\partial b} = \frac{1}{n}\sum_i (p_i - y_i)
$$

Bu, doğrusal regresyonun MSE gradyanıyla ($\hat y - y)\,x$ **birebir aynı biçimdedir**; tek fark $\hat y$'nin yerini $p$'nin almasıdır. Kapalı form çözümü yoktur (denklem $p$ içinde doğrusal değil), ama kayıp **dışbükeydir** (konveks): yerel minimum tuzağı yoktur, gradyan inişi uygun öğrenme oranıyla en iyi çözüme gider.

### Sayısal Olarak Kararlı Yazım

$\log p$'yi doğrudan hesaplamak, $p$ çok küçükken `log(0)` hatası verir. Bunun yerine kayıp $z$ cinsinden yazılır:

$$
\ell = \log(1 + e^{z}) - y\,z
$$

$\log(1 + e^z)$ ("softplus") da büyük $z$'de taşmasın diye $\max(z, 0) + \log(1 + e^{-|z|})$ olarak hesaplanır. Naive Bayes notundaki (2026-11-23) log-sum-exp hilesinin aynısı.

## 3. Elle Bir Adım

Tek özellikli dört nokta: $x = (-1,\ 0,\ 1,\ 2)$, $y = (0,\ 0,\ 1,\ 1)$. Başlangıç $w = 0$, $b = 0$, öğrenme oranı $\eta = 1$.

**İleri geçiş:** Bütün $z = 0$, bütün $p = 0.5$. Kayıp $L = \log 2 \approx 0.6931$ (yazı-tura tahmini).

**Hatalar** $p - y$: $(0.5,\ 0.5,\ -0.5,\ -0.5)$

**Gradyanlar:**

$$
\frac{\partial L}{\partial w} = \frac{(0.5)(-1) + (0.5)(0) + (-0.5)(1) + (-0.5)(2)}{4} = \frac{-2}{4} = -0.5, \qquad
\frac{\partial L}{\partial b} = \frac{0.5 + 0.5 - 0.5 - 0.5}{4} = 0
$$

**Güncelleme:** $w = 0 - 1 \cdot (-0.5) = 0.5$, $b = 0$.

**Yeni kayıp:** $z = (-0.5,\ 0,\ 0.5,\ 1)$ ile

$$
L = \tfrac14\big[\log(1 + e^{-0.5}) + \log 2 + \log(1 + e^{-0.5}) + \log(1 + e^{-1})\big] = \tfrac14[0.4741 + 0.6931 + 0.4741 + 0.3133] \approx 0.4886
$$

Tek adımda kayıp 0.693'ten 0.489'a indi. Dikkat: $x = 0$ noktası gradyana hiç katkı vermedi ($x_j = 0$ çarpanı), ama $b$'nin gradyanına katkı verdi; $b$'nin burada 0 kalması sadece sınıfların simetrik dağılmasından.

## 4. Çalışan Örnek (Kütüphanesiz)

Aşağıdaki kod beş şey yapar: (1) iki örtüşen Gauss bulutunda modeli eğitir, (2) analitik gradyanı sayısal türevle doğrular, (3) log-kayıp ile MSE gradyanlarını karşılaştırır, (4) tam ayrılabilir veride ağırlıkların ne yaptığını izler, (5) eşiği kaydırarak precision/recall değişimini gösterir.

```python
import math, random

def sigmoid(z):
    # Sayısal olarak kararlı sigmoid: büyük |z| için exp taşmasını önler
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)

def log_loss_tek(z, y):
    # -[y log p + (1-y) log(1-p)] ifadesinin z cinsinden kararlı hâli:
    # log(1 + e^z) - y*z
    softplus = max(z, 0.0) + math.log1p(math.exp(-abs(z)))
    return softplus - y * z

def skor(w, b, x):
    return sum(wi * xi for wi, xi in zip(w, x)) + b

def kayip_ve_gradyan(w, b, X, Y, lam=0.0):
    n, d = len(X), len(w)
    L, gw, gb = 0.0, [0.0] * d, 0.0
    for x, y in zip(X, Y):
        z = skor(w, b, x)
        L += log_loss_tek(z, y)
        hata = sigmoid(z) - y              # dL/dz = p - y
        for j in range(d):
            gw[j] += hata * x[j]
        gb += hata
    L = L / n + 0.5 * lam * sum(wi * wi for wi in w)
    gw = [g / n + lam * wi for g, wi in zip(gw, w)]
    return L, gw, gb / n

def egit(X, Y, lr=0.5, adim=2000, lam=0.0, kayit=()):
    w, b = [0.0] * len(X[0]), 0.0
    for t in range(1, adim + 1):
        L, gw, gb = kayip_ve_gradyan(w, b, X, Y, lam)
        w = [wi - lr * g for wi, g in zip(w, gw)]
        b -= lr * gb
        if t in kayit:
            print(f"  adım {t:>5}: kayıp={L:.4f}  w=({w[0]:+.3f}, {w[1]:+.3f})  b={b:+.3f}  |w|={math.hypot(*w):.2f}")
    return w, b

def dogruluk(w, b, X, Y, esik=0.5):
    return sum((sigmoid(skor(w, b, x)) >= esik) == (y == 1) for x, y in zip(X, Y)) / len(Y)

# ---------- 1) Veri: iki örtüşen Gauss bulutu ----------
random.seed(0)
def bulut(mx, my, n, y):
    return [((random.gauss(mx, 1.0), random.gauss(my, 1.0)), y) for _ in range(n)]
veri = bulut(0, 0, 150, 0) + bulut(2, 1.5, 150, 1)
random.shuffle(veri)
egitim, test = veri[:200], veri[200:]
Xtr, Ytr = [x for x, _ in egitim], [y for _, y in egitim]
Xte, Yte = [x for x, _ in test], [y for _, y in test]

print("1) Örtüşen veride eğitim")
w, b = egit(Xtr, Ytr, lr=0.5, adim=2000, kayit=(1, 10, 100, 500, 2000))
print(f"  eğitim doğruluğu={dogruluk(w, b, Xtr, Ytr):.3f}  test doğruluğu={dogruluk(w, b, Xte, Yte):.3f}")

# ---------- 2) Gradyan kontrolü ----------
print("\n2) Gradyan kontrolü (analitik vs. sayısal)")
wk, bk, h = [0.3, -0.7], 0.2, 1e-5
_, gw, gb = kayip_ve_gradyan(wk, bk, Xtr, Ytr)
for j in range(2):
    wp = wk[:]; wp[j] += h
    wm = wk[:]; wm[j] -= h
    sayisal = (kayip_ve_gradyan(wp, bk, Xtr, Ytr)[0] - kayip_ve_gradyan(wm, bk, Xtr, Ytr)[0]) / (2 * h)
    print(f"  dL/dw{j+1}: analitik={gw[j]:+.6f}  sayısal={sayisal:+.6f}")
sayisal_b = (kayip_ve_gradyan(wk, bk + h, Xtr, Ytr)[0] - kayip_ve_gradyan(wk, bk - h, Xtr, Ytr)[0]) / (2 * h)
print(f"  dL/db : analitik={gb:+.6f}  sayısal={sayisal_b:+.6f}")

# ---------- 3) Log-kayıp vs. MSE: emin ama yanlış tahminin gradyanı ----------
print("\n3) y=1 iken z'ye göre gradyan büyüklüğü")
for z in (-8, -4, -1, 0, 2):
    p = sigmoid(z)
    g_log = p - 1
    g_mse = (p - 1) * p * (1 - p)   # 0.5*(p-y)^2 ifadesinin z'ye göre türevi
    print(f"  z={z:>3}  p={p:.4f}  log-kayıp gradyanı={g_log:+.4f}  MSE gradyanı={g_mse:+.5f}")

# ---------- 4) Tam ayrılabilir veri: ağırlıklar patlar ----------
print("\n4) Tam ayrılabilir veride ağırlık normu (λ=0)")
Xs = [(-2.0, -1.0), (-1.0, -2.0), (-1.5, -0.5), (1.0, 2.0), (2.0, 1.0), (0.5, 1.5)]
Ys = [0, 0, 0, 1, 1, 1]
egit(Xs, Ys, lr=0.5, adim=100000, kayit=(10, 100, 1000, 10000, 100000))
print("   ... ve λ=0.01 ile L2 cezası")
egit(Xs, Ys, lr=0.5, adim=100000, lam=0.01, kayit=(10, 100, 1000, 10000, 100000))

# ---------- 5) Olasılık çıktısı: eşik kaydırma ----------
print("\n5) Test setinde eşiğe göre precision / recall")
w, b = egit(Xtr, Ytr, lr=0.5, adim=2000)
for esik in (0.3, 0.5, 0.7):
    tp = sum(1 for x, y in zip(Xte, Yte) if sigmoid(skor(w, b, x)) >= esik and y == 1)
    fp = sum(1 for x, y in zip(Xte, Yte) if sigmoid(skor(w, b, x)) >= esik and y == 0)
    fn = sum(1 for x, y in zip(Xte, Yte) if sigmoid(skor(w, b, x)) < esik and y == 1)
    print(f"  eşik={esik}: precision={tp/(tp+fp):.3f}  recall={tp/(tp+fn):.3f}")
```

**Çıktı:**

```
1) Örtüşen veride eğitim
  adım     1: kayıp=0.6931  w=(+0.264, +0.205)  b=+0.013  |w|=0.33
  adım    10: kayıp=0.3723  w=(+0.730, +0.649)  b=-0.501  |w|=0.98
  adım   100: kayıp=0.2325  w=(+1.613, +1.295)  b=-2.356  |w|=2.07
  adım   500: kayıp=0.2197  w=(+2.179, +1.696)  b=-3.406  |w|=2.76
  adım  2000: kayıp=0.2196  w=(+2.245, +1.743)  b=-3.526  |w|=2.84
  eğitim doğruluğu=0.915  test doğruluğu=0.920

2) Gradyan kontrolü (analitik vs. sayısal)
  dL/dw1: analitik=-0.495979  sayısal=-0.495979
  dL/dw2: analitik=-0.590800  sayısal=-0.590800
  dL/db : analitik=-0.009581  sayısal=-0.009581

3) y=1 iken z'ye göre gradyan büyüklüğü
  z= -8  p=0.0003  log-kayıp gradyanı=-0.9997  MSE gradyanı=-0.00034
  z= -4  p=0.0180  log-kayıp gradyanı=-0.9820  MSE gradyanı=-0.01735
  z= -1  p=0.2689  log-kayıp gradyanı=-0.7311  MSE gradyanı=-0.14373
  z=  0  p=0.5000  log-kayıp gradyanı=-0.5000  MSE gradyanı=-0.12500
  z=  2  p=0.8808  log-kayıp gradyanı=-0.1192  MSE gradyanı=-0.01252

4) Tam ayrılabilir veride ağırlık normu (λ=0)
  adım    10: kayıp=0.0677  w=(+1.082, +1.082)  b=-0.000  |w|=1.53
  adım   100: kayıp=0.0077  w=(+2.004, +2.004)  b=+0.000  |w|=2.83
  adım  1000: kayıp=0.0009  w=(+3.017, +3.017)  b=+0.000  |w|=4.27
  adım 10000: kayıp=0.0001  w=(+4.100, +4.100)  b=-0.000  |w|=5.80
  adım 100000: kayıp=0.0000  w=(+5.222, +5.222)  b=-0.000  |w|=7.39
   ... ve λ=0.01 ile L2 cezası
  adım    10: kayıp=0.0814  w=(+1.058, +1.058)  b=+0.000  |w|=1.50
  adım   100: kayıp=0.0440  w=(+1.657, +1.657)  b=-0.000  |w|=2.34
  adım  1000: kayıp=0.0439  w=(+1.696, +1.696)  b=-0.000  |w|=2.40
  adım 10000: kayıp=0.0439  w=(+1.696, +1.696)  b=-0.000  |w|=2.40
  adım 100000: kayıp=0.0439  w=(+1.696, +1.696)  b=-0.000  |w|=2.40

5) Test setinde eşiğe göre precision / recall
  eşik=0.3: precision=0.860  recall=0.956
  eşik=0.5: precision=0.911  recall=0.911
  eşik=0.7: precision=0.976  recall=0.889
```

## 5. Sonuçları Okumak

**1) Eğitim.** Kayıp ilk 10 adımda 0.693'ten 0.372'ye hızla iner, sonra yavaşlayarak 0.2196'ya oturur; 500 ile 2000. adım arasında neredeyse hiçbir şey değişmez. Test doğruluğu (%92) eğitimdekiyle (%91.5) aynı düzeyde: model basit, aşırı uyum yok.

Bulduğumuz parametreleri teoriyle karşılaştırabiliriz. Veriyi biz ürettik: ortak birim kovaryanslı iki Gauss, ortalamalar $\mu_0 = (0, 0)$, $\mu_1 = (2, 1.5)$, sınıflar eşit sayıda. Bu durumda gerçek log-odds tam olarak doğrusaldır (LDA notundaki Bölüm 6 ile aynı hesap):

$$
\log\frac{P(y=1 \mid x)}{P(y=0 \mid x)} = (\mu_1 - \mu_0)^T x - \tfrac12\big(\|\mu_1\|^2 - \|\mu_0\|^2\big) = 2x_1 + 1.5x_2 - 3.125
$$

Gradyan inişi $(2.245,\ 1.743,\ -3.526)$ buldu; 200 örnekle beklenen sapma içinde. Yani lojistik regresyon, varsayımı doğru olduğunda **gerçek olasılık modelini** geri kazanıyor. LDA ile farkı: LDA sınıfların Gauss olduğunu varsayıp ortalama/kovaryans tahmin eder (üretici model); lojistik regresyon sadece log-odds'un doğrusal olduğunu varsayar ve onu doğrudan uydurur (ayırt edici model). Gauss varsayımı bozulduğunda lojistik regresyon genelde daha dayanıklıdır.

**2) Gradyan kontrolü.** Analitik ve sayısal türevler altı basamağa kadar aynı. Bölüm 2'deki $(p - y)\,x$ türetmesi doğru; kendi modelinizi yazarken bu kontrolü her zaman yapın (bkz. geri yayılım notu, 2026-11-27).

**3) Log-kayıp mı, MSE mi?** Tabloda gerçek etiket $y = 1$. Model $z = -8$'de "bu kesinlikle 0" diyor, yani **emin ve yanlış**. Log-kayıbın gradyanı $-0.9997$: model güçlü bir düzeltme sinyali alır. MSE'nin gradyanı ise $-0.00034$, yaklaşık **3000 kat küçük**. Sebep: MSE'nin gradyanında $p(1 - p)$ çarpanı kalır ve sigmoid doyduğunda bu çarpan sıfıra yaklaşır. Log-kayıpta bu çarpan Bölüm 2'deki gibi sadeleşip gider. Sonuç: MSE ile eğitilen lojistik model, en çok düzeltilmesi gereken örneklerden en az şey öğrenir. (Üstelik sigmoid + MSE dışbükey de değildir.)

**4) Tam ayrılabilir veri.** Altı nokta bir doğruyla kusursuz ayrılıyor. Kayıp $0.0677 \to 0.0000$'a giderken $\|w\|$ durmadan büyüyor: $1.53,\ 2.83,\ 4.27,\ 5.80,\ 7.39$. Her 10 kat daha fazla adımda norm yaklaşık 1.5 artıyor, yani büyüme **logaritmik ama sınırsız**. Neden? Her nokta doğru tarafta olduğundan $w$'yi büyütmek bütün $|z|$'leri büyütür, bütün $p$'leri 0 veya 1'e yaklaştırır ve kaybı **her zaman** biraz daha düşürür. Minimum sonsuzda. Pratikte bunun iki belirtisi vardır:

- `statsmodels` gibi kütüphaneler "Perfect separation detected" uyarısı verir, katsayıların standart hataları anlamsız büyür.
- Model test verisinde gereksiz derecede emin olur: sınıra yakın yeni bir nokta için bile 0.999 gibi olasılıklar üretir.

Yön ise anlamlı kalır: $w$ hep $(1, 1)$ doğrultusunda büyüdü. Ayrılabilir veride gradyan inişinin bulduğu yön, uzun vadede SVM'in maksimum marj yönüne yakınsar (SVM notu, 2026-11-29). Çözüm Ders 5 – Bölüm 3'teki **L2 düzenlileştirmesidir**: $\lambda = 0.01$ ile norm $2.40$'ta durdu ve kayıp $0.0439$'da sabitlendi. Ceza terimi $\tfrac{\lambda}{2}\|w\|^2$ büyüdükçe log-kaybın kazancını dengeler, sonlu bir minimum oluşur.

**5) Eşik.** Model olasılık verdiği için karar eşiği bizim seçimimizdir. Eşik 0.3'e inince recall $0.911 \to 0.956$'ya çıkar, precision $0.911 \to 0.860$'a düşer; 0.7'de tersi olur. Hangi eşiğin doğru olduğunu iş problemi belirler (dengesiz veri notu, 2026-11-17). SVM'in skoruyla farkı: lojistik regresyonun çıktısı, varsayımlar makul olduğunda **kalibre** bir olasılıktır; 0.8 diyen tahminlerin yaklaşık %80'i gerçekten pozitiftir.

## 6. Katsayıları Yorumlamak: Odds Oranı

$z = \log\frac{p}{1 - p}$ olduğu için, diğer her şey sabitken $x_j$'yi 1 birim artırmak log-odds'u $w_j$ kadar artırır, yani **odds'u $e^{w_j}$ ile çarpar**. Bölüm 4'te $w_1 \approx 2.245$: $x_1$'deki 1 birimlik artış, "Sınıf 1 olma" odds'unu yaklaşık $e^{2.245} \approx 9.4$ katına çıkarır.

İki uyarı:

- Bu yorum **özellik ölçeğine bağlıdır**. $x_1$ santimetre yerine metre cinsinden olsaydı katsayı 100 kat büyürdü. Katsayıları karşılaştırmak istiyorsanız özellikleri önce standartlaştırın.
- Düzenlileştirme katsayıları sıfıra doğru büzer; cezalı modelin odds oranları sistematik olarak küçüktür. İstatistiksel çıkarım (güven aralığı, p-değeri) için cezasız model ve `statsmodels` daha uygundur.

## 7. scikit-learn ile Karşılaştırma

`LogisticRegression` varsayılan olarak **L2 cezalıdır** (`C=1.0`). Hedef fonksiyonu $C\sum_i \ell_i + \tfrac12\|w\|^2$ biçimindedir; $nC$'ye bölünce bizim $\frac1n\sum_i \ell_i + \frac{\lambda}{2}\|w\|^2$ hedefimiz çıkar. Yani $\boxed{C = 1/(n\lambda)}$. Kesme terimi $b$ iki tarafta da cezalandırılmaz.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

# Bölüm 4'teki Xtr, Ytr ve egit() ile:
w, b = egit(Xtr, Ytr, lr=0.5, adim=5000, lam=0.01)
print("bizim  (λ=0.01):", np.round(w, 4), round(b, 4))

m = LogisticRegression(C=1 / (len(Xtr) * 0.01), tol=1e-10, max_iter=10000)
m.fit(np.array(Xtr), np.array(Ytr))
print("sklearn (C=0.5):", np.round(m.coef_[0], 4), np.round(m.intercept_[0], 4))
```

```
bizim  (λ=0.01): [1.7679 1.3901] -2.7786
sklearn (C=0.5): [1.7679 1.3901] -2.7786
```

Dört basamağa kadar aynı. Bu eşleşmenin bir yan sonucu: sklearn'de **cezasız** lojistik regresyon istiyorsanız `C=1.0` bırakmak yetmez, `penalty=None` (eski sürümlerde `penalty='none'`) vermeniz gerekir. Ve tam ayrılabilir veride sklearn'in "sonsuz katsayı" sorunu yaşamamasının sebebi de bu varsayılan cezadır.

## 8. Sık Yapılan Hatalar

| Hata | Belirti | Düzeltme |
|---|---|---|
| `log(sigmoid(z))` doğrudan hesaplamak | Büyük $\lvert z \rvert$'de `log(0)`, `nan` kayıp | Kaybı $z$ cinsinden softplus ile yazın (Bölüm 2) |
| Sigmoid çıktısına MSE uygulamak | Emin-yanlış örneklerde öğrenme durur | Log-kayıp kullanın (Bölüm 5.3) |
| Ayrılabilir veride cezasız model | Katsayılar ve standart hatalar patlar, aşırı emin tahminler | L2 cezası ($C$ sonlu) veya erken durdurma |
| sklearn'de `C`'yi `alpha` gibi okumak | "C'yi büyüttüm, ceza arttı" sanmak | $C$ **ters** ceza gücüdür: $C = 1/(n\lambda)$ |
| Özellikleri ölçeklemeden gradyan inişi | Yavaş yakınsama, zikzak (gradyan inişi notu) | `StandardScaler`, eğitim verisine fit (veri sızıntısı notu) |
| Ölçeklenmemiş katsayıları "önem" diye sıralamak | Birimi küçük özellik önemli görünür | Standartlaştırıp karşılaştırın (Bölüm 6) |
| Eşiği her zaman 0.5 bırakmak | Dengesiz veride düşük recall | Eşiği PR eğrisi / iş maliyetiyle seçin |
| Lojistik regresyonu "regresyon" sanmak | Sürekli hedefe uygulamaya çalışmak | Adındaki "regresyon" log-odds'u regresyonla modellemesinden gelir; bir **sınıflandırıcıdır** |

## 9. Alıştırma

Model: $w = (2,\ -1)$, $b = 0.5$. Tek örnek: $x = (1,\ 2)$, $y = 1$.

**a)** $z$, $p$ ve log-kaybı hesaplayın.

**b)** $w$ ve $b$'nin gradyanlarını bulun ve $\eta = 0.1$ ile bir adım güncelleyin. Kayıp azaldı mı?

**c)** $w_1 = 2$ katsayısını odds oranı olarak yorumlayın. $x_2$'yi 1 birim artırmak odds'u nasıl değiştirir?

**d)** Bu tek örnekle sonsuz adım eğitim yaparsanız $w$'ye ne olur?

<details>
<summary><b>Çözüm</b></summary>

**a)** $z = 2 \cdot 1 + (-1) \cdot 2 + 0.5 = 0.5$, $p = \sigma(0.5) \approx 0.6225$, $\ell = -\log 0.6225 \approx 0.474$.

**b)** $p - y = -0.3775$. $\partial \ell / \partial w = (p - y)\,x = (-0.3775,\ -0.7551)$, $\partial \ell / \partial b = -0.3775$.
Güncelleme: $w = (2 + 0.03775,\ -1 + 0.07551) = (2.0378,\ -0.9245)$, $b = 0.5378$.
Yeni $z = 2.0378 - 1.8490 + 0.5378 \approx 0.7265$, $p \approx 0.6740$, $\ell \approx 0.394$. Kayıp $0.474 \to 0.394$'e indi. Her ağırlık, kendi özelliğinin değeriyle orantılı düzeltme aldı: $x_2 = 2$ olduğu için $w_2$, $w_1$'in iki katı kadar değişti.

**c)** $e^{2} \approx 7.39$: $x_1$'deki 1 birimlik artış odds'u yaklaşık 7.4 katına çıkarır. $x_2$ için $e^{-1} \approx 0.37$: odds yaklaşık %63 azalır.

**d)** Tek bir nokta her zaman "ayrılabilir"dir: $w$'yi $x$ yönünde büyüttükçe $p \to 1$ ve kayıp $\to 0$. Bölüm 5.4'teki gibi $\|w\|$ sınırsız (logaritmik hızla) büyür. Bir L2 cezası eklemek sonlu bir çözüm verir.

</details>

## 10. Özet

- Lojistik regresyon $p = \sigma(w^T x + b)$ modelini **log-kayıpla** (Bernoulli olabilirliği) eğitir; kayıp dışbükeydir ama kapalı formu yoktur.
- Sigmoid ile log-kayıp birleşince $p(1-p)$ çarpanı sadeleşir ve gradyan $(p - y)\,x$ olur: doğrusal regresyonla aynı biçim.
- MSE kullanılsaydı emin-yanlış örneklerin gradyanı sönerdi; Bölüm 4'te fark 3000 kattı.
- Tam ayrılabilir veride cezasız modelin ağırlıkları sınırsız büyür; L2 cezası (sklearn'de varsayılan, $C = 1/(n\lambda)$) bunu durdurur.
- Çıktı bir olasılıktır: eşik iş problemine göre seçilir, katsayılar ölçeklenmiş özelliklerde odds oranı olarak yorumlanır.
