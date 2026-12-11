# AdaBoost'u Sıfırdan Yazmak: Örnek Ağırlıkları, α Formülünün Kaynağı (Üstel Kayıp) ve Etiket Gürültüsüne Duyarlılık

> **Bağlantılı olduğu dersler:** Ders 4 – Sınıflandırma · Ders 8 – Topluluk (Ensemble) Yöntemleri · Ek not 2026-11-22 (Karar Ağaçları), Ek not 2026-12-01 (Bagging ve Rastgele Orman), Ek not 2026-12-02 (Gradyan Artırma), Ek not 2026-12-04 (Lojistik Regresyon), Ek not 2026-12-10 (Olasılık Kalibrasyonu)
> **Seviye:** Orta · **Gereksinim:** Sadece standart Python (ek kütüphane yok, Python 3.8+); son bölümdeki karşılaştırma için isteğe bağlı scikit-learn

## 1. Neden Ayrı Bir Not?

Topluluk yöntemlerinde iki notumuz var: **bagging / rastgele orman** (2026-12-01) birbirinden bağımsız derin ağaçların ortalamasını alarak **varyansı** düşürür; **gradyan artırma** (2026-12-02) sığ ağaçları sırayla, bir öncekinin **artıklarına** uydurarak **yanlılığı** düşürür. Artırma (boosting) fikrinin tarihsel olarak ilk başarılı ve hâlâ en çok anlatılan örneği ise **AdaBoost**'tur (Freund & Schapire, 1995). Gradyan artırma notunda adı geçti ama hiç yazılmadı.

AdaBoost'un artıkları yoktur; onun yerine **örnek ağırlıkları** vardır: her turda yanlış sınıflanan örneklerin ağırlığı artar, bir sonraki zayıf öğrenici bu "zor" örneklere odaklanmak zorunda kalır. Bu notta:

1. Algoritmayı ve her turun ağırlıklı karar kütüğünü (*decision stump*, tek bölmeli ağaç) sıfırdan yazacağız.
2. $\alpha_t = \frac12 \ln\frac{1 - \varepsilon_t}{\varepsilon_t}$ formülünün **ezberlenecek bir sihir değil**, üstel kaybı en küçük yapan çözüm olduğunu türeteceğiz.
3. 8 noktalık bir örneği elle (ve kodla) adım adım izleyeceğiz.
4. Eğitim hatası sıfıra indikten **sonra** test hatasının neden düşmeye devam ettiğini (marj) ve etiket gürültüsü olduğunda neden tersine döndüğünü göreceğiz.

## 2. Algoritma (İkili Sınıflandırma, Etiketler ±1)

Eğitim verisi $(x_i, y_i)$, $y_i \in \{-1, +1\}$, $i = 1, \dots, n$.

1. Ağırlıkları başlat: $w_i = 1/n$.
2. $t = 1, \dots, T$ için:
   1. Ağırlıklı hatayı en küçük yapan zayıf öğreniciyi bul: $h_t = \arg\min_h \varepsilon_t$, $\quad \varepsilon_t = \sum_i w_i\,[h(x_i) \ne y_i]$.
   2. $\varepsilon_t \ge 0.5$ ise dur (zayıf öğrenici yazı-turadan iyi değil).
   3. Ağırlığı hesapla: $\alpha_t = \frac12 \ln\frac{1 - \varepsilon_t}{\varepsilon_t}$.
   4. Örnek ağırlıklarını güncelle: $w_i \leftarrow w_i\, e^{-\alpha_t y_i h_t(x_i)}$, sonra toplamları 1 olacak şekilde $Z_t = \sum_i w_i$'ye böl.
3. Son sınıflandırıcı: $F(x) = \sum_t \alpha_t h_t(x)$, $\quad \hat y = \operatorname{sign} F(x)$.

Güncelleme kuralını okumak kolaydır: $y_i h_t(x_i) = +1$ (doğru) ise ağırlık $e^{-\alpha_t}$ ile **küçülür**, $-1$ (yanlış) ise $e^{\alpha_t}$ ile **büyür**. $\alpha_t$ ise hatası küçük öğreniciye büyük oy verir: $\varepsilon = 0.1 \Rightarrow \alpha = 1.10$, $\varepsilon = 0.4 \Rightarrow \alpha = 0.20$, $\varepsilon = 0.5 \Rightarrow \alpha = 0$.

Zayıf öğrenici olarak en çok **karar kütüğü** kullanılır: tek bir özellik $j$, tek bir eşik $\theta$ ve bir yön $s \in \{-1, +1\}$:

$$h(x) = s \cdot \begin{cases} +1 & x_j > \theta \\ -1 & x_j \le \theta \end{cases}$$

Karar ağacı notundaki (2026-11-22) gibi her özellik için değerleri sıralayıp ardışık değerlerin ortasındaki eşikleri denemek yeterlidir; tek fark, safsızlık yerine **ağırlıklı yanlış sınıflandırma** toplamını küçültmemizdir.

## 3. α Nereden Geliyor? Üstel Kayıp

AdaBoost, $F$'yi adım adım büyüten (**ileri aşamalı toplamsal modelleme**, *forward stagewise additive modeling*) ve her adımda **üstel kaybı**

$$L(F) = \sum_{i=1}^{n} e^{-y_i F(x_i)}$$

küçülten bir algoritmadır. $y_i F(x_i)$ çarpımına **marj** denir: pozitifse örnek doğru tarafta, büyükse "emin" bir şekilde doğru tarafta.

$t$. adımda $F_{t-1}$ sabitken $F_t = F_{t-1} + \alpha h$ ekliyoruz:

$$L = \sum_i e^{-y_i F_{t-1}(x_i)}\, e^{-\alpha y_i h(x_i)} = \sum_i w_i\, e^{-\alpha y_i h(x_i)}, \qquad w_i \propto e^{-y_i F_{t-1}(x_i)}.$$

Yani **örnek ağırlıkları, önceki modelin o örnekteki üstel kaybıdır**. Ağırlıkların toplamı 1 olacak şekilde ölçeklersek, doğrularda $y h = 1$, yanlışlarda $-1$ olduğundan

$$L(\alpha) = (1 - \varepsilon)\, e^{-\alpha} + \varepsilon\, e^{\alpha}.$$

- **Hangi $h$?** Her $\alpha > 0$ için $L = e^{-\alpha} + \varepsilon\,(e^{\alpha} - e^{-\alpha})$, yani $\varepsilon$ ile artar: en iyi $h$, ağırlıklı hatası en küçük olandır (Adım 2.1).
- **Hangi $\alpha$?** Türev: $-(1 - \varepsilon) e^{-\alpha} + \varepsilon e^{\alpha} = 0 \Rightarrow e^{2\alpha} = \frac{1 - \varepsilon}{\varepsilon} \Rightarrow \boxed{\alpha = \tfrac12 \ln\tfrac{1 - \varepsilon}{\varepsilon}}$ (Adım 2.3).
- **Güncelleme:** Yeni ağırlıklar $e^{-y_i F_t(x_i)} = w_i\, e^{-\alpha y_i h(x_i)}$ (Adım 2.4).

Bu türetmeden üç kullanışlı sonuç çıkar:

**(a) Normalizasyon sabiti.** En iyi $\alpha$'yı yerine koyunca $Z_t = (1-\varepsilon)\sqrt{\tfrac{\varepsilon}{1-\varepsilon}} + \varepsilon\sqrt{\tfrac{1-\varepsilon}{\varepsilon}} = 2\sqrt{\varepsilon_t (1 - \varepsilon_t)}$.

**(b) Yanlışların ağırlığı her turdan sonra tam 1/2 olur.** Yanlışların yeni toplam ağırlığı $\varepsilon e^{\alpha} / Z = \varepsilon \sqrt{\tfrac{1-\varepsilon}{\varepsilon}} \big/ 2\sqrt{\varepsilon(1-\varepsilon)} = \tfrac12$. Yani az önce seçilen kütük yeni ağırlıklarla **tam yazı-tura** seviyesindedir ve bir sonraki turda asla tekrar seçilmez. AdaBoost her turda "son öğrenicinin tam bilmediği" bir dağılım kurar.

**(c) Eğitim hatası üstel hızla düşer.** $[y F(x) \le 0] \le e^{-y F(x)}$ olduğundan

$$\text{eğitim hatası} \le \frac1n \sum_i e^{-y_i F_T(x_i)} = \prod_{t=1}^{T} Z_t.$$

$\varepsilon_t = \frac12 - \gamma_t$ yazarsak $Z_t = \sqrt{1 - 4\gamma_t^2} \le e^{-2\gamma_t^2}$, dolayısıyla eğitim hatası $\le \exp\!\big(-2 \sum_t \gamma_t^2\big)$. Zayıf öğrenici yazı-turadan **sabit bir $\gamma$ kadar** iyi olduğu sürece eğitim hatası sıfıra gider. "Zayıf öğrenicileri güçlü öğreniciye çevirmek" sözünün matematiksel karşılığı budur.

**Olasılık bağlantısı.** Üstel kaybın beklenen değerini her $x$ için en küçük yapan fonksiyon $F^*(x) = \frac12 \ln\frac{P(y=1 \mid x)}{P(y=-1 \mid x)}$, yani **log-odds'un yarısıdır**. Bu yüzden AdaBoost skorundan olasılık $\hat p = \sigma(2F) = 1 / (1 + e^{-2F})$ ile okunabilir. Ama pratikte bu olasılıklar genellikle kötü kalibre edilir (kalibrasyon notu, 2026-12-10).

## 4. Elle Bir Örnek

Tek özellik, 8 nokta. Etiketler $+\,+\,-\,-\,+\,+\,-\,-$: tek bir eşik bu deseni ayıramaz.

| $x$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| $y$ | + | + | − | − | + | + | − | − |

**Tur 1.** Ağırlıklar $1/8$. En iyi kütükler ikişer hata yapar; ilki "$x \le 2.5$ ise +" (5 ve 6'yı yanlış bilir). $\varepsilon_1 = 2/8 = 0.25$, $\alpha_1 = \frac12 \ln 3 = 0.5493$, $Z_1 = 2\sqrt{0.25 \cdot 0.75} = 0.8660$.
Yeni ağırlıklar: doğrular $\frac{1/8 \cdot e^{-0.5493}}{0.866} = \frac1{12} = 0.0833$, yanlışlar (5, 6) $\frac14 = 0.25$. İki yanlışın toplamı $0.5$ (Sonuç b).

**Tur 2.** Artık 5 ve 6'yı bilmek pahalı değil, ucuz: "$x \le 6.5$ ise +" kütüğü yalnızca 3 ve 4'ü yanlış bilir, ikisinin ağırlığı $1/12$. $\varepsilon_2 = 1/6$, $\alpha_2 = \frac12 \ln 5 = 0.8047$, $Z_2 = 0.7454$.
Ağırlıklar: 1, 2, 7, 8 → 0.05; 5, 6 → 0.15; 3, 4 → 0.25.

**Tur 3.** "$x > 4.5$ ise +" kütüğü 1, 2, 7, 8'i yanlış bilir (her biri 0.05): $\varepsilon_3 = 0.2$, $\alpha_3 = \frac12 \ln 4 = 0.6931$, $Z_3 = 0.8$.

Üç tur sonra $F(x) = 0.5493\,h_1 + 0.8047\,h_2 + 0.6931\,h_3$:

| $x$ | 1, 2 | 3, 4 | 5, 6 | 7, 8 |
|---|---|---|---|---|
| $h_1$ ($x \le 2.5$ → +) | + | − | − | − |
| $h_2$ ($x \le 6.5$ → +) | + | + | + | − |
| $h_3$ ($x > 4.5$ → +) | − | − | + | + |
| $F(x)$ | **+0.661** | **−0.438** | **+0.949** | **−0.661** |

Her nokta doğru tarafta: **üç kütükle eğitim hatası 0**. Hiçbir kütük tek başına %75'ten iyi değildi. Sınır kontrolü: $\prod Z_t = 0.866 \cdot 0.7454 \cdot 0.8 = 0.5164$; ortalama üstel kayıp $\frac{4 e^{-0.661} + 2 e^{-0.438} + 2 e^{-0.949}}{8} = 0.5164$; birebir aynı, çünkü Sonuç (c)'deki eşitlik kesindir, eşitsizlik yalnızca $[\,\cdot\,] \le e^{\cdot}$ adımındadır.

## 5. Çalışan Örnek (Kütüphanesiz)

### 5.1 Kod

```python
import math, random

# ---------- Ağırlıklı karar kütüğü (decision stump) ----------
def kutuk_fit(X, y, w):
    """Ağırlıklı hatayı en küçük yapan (hata, özellik j, eşik, yön) dörtlüsü.
    Tahmin: yon * (+1 if x[j] > esik else -1)."""
    n, d = len(X), len(X[0])
    W = sum(w)
    W_poz = sum(wi for wi, yi in zip(w, y) if yi == 1)
    en_iyi = (float("inf"), 0, 0.0, 1)
    for j in range(d):
        sira = sorted(range(n), key=lambda i: X[i][j])
        hata = W - W_poz          # eşik en solda, yon=+1: herkes +1 → hata = negatiflerin ağırlığı
        for k in range(-1, n):
            if k >= 0:
                i = sira[k]       # i noktası "<= esik" tarafına geçti (yon=+1 için artık -1)
                hata += w[i] if y[i] == 1 else -w[i]
                if k + 1 < n and X[sira[k + 1]][j] == X[i][j]:
                    continue      # eşit değerlerin arasına eşik konamaz
            sol = X[sira[k]][j] if k >= 0 else X[sira[0]][j] - 1.0
            sag = X[sira[k + 1]][j] if k + 1 < n else sol + 1.0
            esik = (sol + sag) / 2
            for yon, h in ((1, hata), (-1, W - hata)):    # ters yönün hatası = W - hata
                if h < en_iyi[0]:
                    en_iyi = (h, j, esik, yon)
    return en_iyi

def kutuk_tahmin(kutuk, x):
    _, j, esik, yon = kutuk
    return yon if x[j] > esik else -yon

# ---------- AdaBoost ----------
def adaboost(X, y, T, nu=1.0, kayit=None):
    """nu: büzülme (öğrenme oranı). nu=1 klasik AdaBoost."""
    n = len(X)
    w = [1.0 / n] * n
    model = []
    for t in range(T):
        kutuk = kutuk_fit(X, y, w)
        eps = min(max(kutuk[0] / sum(w), 1e-12), 1 - 1e-12)   # log(0)'dan korun
        if eps >= 0.5:
            break
        alfa = nu * 0.5 * math.log((1 - eps) / eps)
        h = [kutuk_tahmin(kutuk, x) for x in X]
        w = [wi * math.exp(-alfa * yi * hi) for wi, yi, hi in zip(w, y, h)]
        Z = sum(w)
        w = [wi / Z for wi in w]
        model.append((alfa, kutuk))
        if kayit is not None:
            kayit.append((eps, alfa, Z, list(w)))
    return model

def skor(model, x):
    return sum(a * kutuk_tahmin(k, x) for a, k in model)

def hata_orani(model, X, y):
    return sum((1 if skor(model, x) > 0 else -1) != yi for x, yi in zip(X, y)) / len(y)

# ---------- Veri: kare içinde daire (eksenlere paralel kütüklerle zor bir sınır) ----------
def veri(n, rng, gurultu=0.0):
    X, y, bozuk = [], [], []
    for _ in range(n):
        x1, x2 = rng.uniform(-1, 1), rng.uniform(-1, 1)
        etiket = 1 if x1 * x1 + x2 * x2 < 0.5 else -1
        b = rng.random() < gurultu                 # etiketi rastgele ters çevir
        X.append([x1, x2]); y.append(-etiket if b else etiket); bozuk.append(b)
    return X, y, bozuk
```

Kütük araması her özellik için bir sıralama ve tek geçişlik kümülatif toplamdır: $O(d\, n \log n)$. Bir yönün hatası $h$ ise ters yönünki $W - h$ olduğu için iki yönü ayrı ayrı saymaya gerek yoktur.

Elle örneği doğrulayalım:

```python
X8 = [[v] for v in range(1, 9)]
y8 = [1, 1, -1, -1, 1, 1, -1, -1]
kayit = []
m8 = adaboost(X8, y8, 3, kayit=kayit)
for t, ((a, k), (eps, _, Z, w)) in enumerate(zip(m8, kayit), 1):
    print(f"tur {t}: eşik={k[2]} yön={k[3]:+d} eps={eps:.4f} alfa={a:.4f} Z={Z:.4f}")
print("F:", [round(skor(m8, x), 3) for x in X8], " eğitim hatası:", hata_orani(m8, X8, y8))
```

```
tur 1: eşik=2.5 yön=-1 eps=0.2500 alfa=0.5493 Z=0.8660
tur 2: eşik=6.5 yön=-1 eps=0.1667 alfa=0.8047 Z=0.7454
tur 3: eşik=4.5 yön=+1 eps=0.2000 alfa=0.6931 Z=0.8000
F: [0.661, 0.661, -0.438, -0.438, 0.949, 0.949, -0.661, -0.661]  eğitim hatası: 0.0
```

(Yön $-1$, "$x \le$ eşik ise +" demektir.) Tablodaki değerlerle birebir aynı.

### 5.2 Deney 1: Eğitim hatası sıfır oldu, test hatası düşmeye devam ediyor

Gürültüsüz veri: $x_1^2 + x_2^2 < 0.5$ ise $+1$. 400 eğitim, 5000 test noktası. Kütükler eksenlere paralel olduğundan dairesel bir sınırı ancak çok sayıda "basamakla" yaklaşık çizebilirler.

```python
rng = random.Random(42)
Xtr, ytr, _ = veri(400, rng)
Xte, yte, _ = veri(5000, rng)
kayit = []
m = adaboost(Xtr, ytr, 400, kayit=kayit)
sinir = 1.0
for t in range(1, 401):
    sinir *= kayit[t - 1][2]
    if t in (1, 2, 5, 10, 20, 50, 100, 200, 400):
        mt = m[:t]
        A = sum(a for a, _ in mt)
        marj = min(yi * skor(mt, x) / A for x, yi in zip(Xtr, ytr))   # normalize en küçük marj
        print(f"T={t:3d}  eps_t={kayit[t-1][0]:.3f}  eğitim={hata_orani(mt, Xtr, ytr):.4f}  "
              f"∏Z={sinir:.4f}  test={hata_orani(mt, Xte, yte):.4f}  min marj={marj:+.3f}")
```

```
T=  1  eps_t=0.393  eğitim=0.3925  ∏Z=0.9766  test=0.4004  min marj=-1.000
T=  2  eps_t=0.334  eğitim=0.4025  ∏Z=0.9209  test=0.4174  min marj=-1.000
T=  5  eps_t=0.335  eğitim=0.1200  ∏Z=0.7818  test=0.1590  min marj=-0.224
T= 10  eps_t=0.339  eğitim=0.1275  ∏Z=0.6276  test=0.1518  min marj=-0.239
T= 20  eps_t=0.410  eğitim=0.0625  ∏Z=0.4763  test=0.1196  min marj=-0.098
T= 50  eps_t=0.397  eğitim=0.0375  ∏Z=0.2490  test=0.0752  min marj=-0.071
T=100  eps_t=0.417  eğitim=0.0025  ∏Z=0.1297  test=0.0396  min marj=-0.020
T=200  eps_t=0.435  eğitim=0.0000  ∏Z=0.0563  test=0.0318  min marj=+0.010
T=400  eps_t=0.460  eğitim=0.0000  ∏Z=0.0173  test=0.0308  min marj=+0.025
```

### 5.3 Deney 2: %10 etiket gürültüsü

Aynı problem, ama eğitim etiketlerinin yaklaşık %10'u rastgele ters çevrilmiş (400 noktadan 42'si). Test etiketleri temiz; yani kusursuz bir model test hatası 0 alır. Klasik AdaBoost ($\nu = 1$) ile büzülmeli ($\nu = 0.1$) sürümü karşılaştırıyoruz ve **bozuk etiketli noktaların toplam ağırlığını** izliyoruz.

```python
rng = random.Random(7)
Xtr, ytr, bozuk = veri(400, rng, gurultu=0.10)
Xte, yte, _ = veri(5000, rng)
print("bozuk etiket sayısı:", sum(bozuk))
for nu in (1.0, 0.1):
    kayit = []
    m = adaboost(Xtr, ytr, 2000, nu=nu, kayit=kayit)
    print(f"--- nu = {nu} ---")
    for t in (10, 50, 100, 200, 500, 1000, 2000):
        w = kayit[t - 1][3]
        pay = sum(wi for wi, b in zip(w, bozuk) if b)
        print(f"T={t:4d}  eğitim={hata_orani(m[:t], Xtr, ytr):.4f}  test={hata_orani(m[:t], Xte, yte):.4f}"
              f"  bozuk noktaların ağırlık payı={pay:.3f}")
    if nu == 1.0:
        sira = sorted(range(len(w)), key=lambda i: -w[i])
        for k in (10, 20, 42):
            print(f"  en ağır {k} noktanın bozuk olanı: {sum(bozuk[i] for i in sira[:k])}")
```

```
bozuk etiket sayısı: 42
--- nu = 1.0 ---
T=  10  eğitim=0.1775  test=0.1284  bozuk noktaların ağırlık payı=0.202
T=  50  eğitim=0.1400  test=0.1014  bozuk noktaların ağırlık payı=0.318
T= 100  eğitim=0.1375  test=0.1032  bozuk noktaların ağırlık payı=0.334
T= 200  eğitim=0.1200  test=0.1056  bozuk noktaların ağırlık payı=0.334
T= 500  eğitim=0.0925  test=0.1266  bozuk noktaların ağırlık payı=0.344
T=1000  eğitim=0.0700  test=0.1396  bozuk noktaların ağırlık payı=0.343
T=2000  eğitim=0.0275  test=0.1478  bozuk noktaların ağırlık payı=0.343
  en ağır 10 noktanın bozuk olanı: 9
  en ağır 20 noktanın bozuk olanı: 17
  en ağır 42 noktanın bozuk olanı: 25
--- nu = 0.1 ---
T=  10  eğitim=0.3675  test=0.3922  bozuk noktaların ağırlık payı=0.111
T=  50  eğitim=0.1800  test=0.1506  bozuk noktaların ağırlık payı=0.133
T= 100  eğitim=0.1400  test=0.0924  bozuk noktaların ağırlık payı=0.159
T= 200  eğitim=0.1350  test=0.0868  bozuk noktaların ağırlık payı=0.207
T= 500  eğitim=0.1150  test=0.0744  bozuk noktaların ağırlık payı=0.291
T=1000  eğitim=0.1325  test=0.0836  bozuk noktaların ağırlık payı=0.322
T=2000  eğitim=0.1325  test=0.0978  bozuk noktaların ağırlık payı=0.331
```

## 6. Sonuçları Okumak

### 6.1 Zayıf öğreniciler gerçekten zayıf, toplam güçlü

Deney 1'de ağırlıklı hatalar $\varepsilon_t$ hep 0.33–0.46 arasında: tek bir kütük %40 hata yapıyor (ilk kütük aslında "herkes negatif" diyor; pozitif oranı %39). Yine de 200 kütükten sonra eğitim hatası 0, test hatası %3. Turlar ilerledikçe $\varepsilon_t$ 0.5'e yaklaşıyor: kolay örnekler bitti, kalan ağırlık sınır çevresindeki zor noktalarda toplandı ve oradaki her kütük ancak yazı-turadan biraz iyi.

### 6.2 Sınır $\prod Z_t$ her zaman eğitim hatasının üstünde, ama 0/1 hata monoton değil

$\prod Z_t$ (ortalama üstel kayıp) her turda kesin olarak azalıyor (çünkü $\varepsilon_t < 0.5 \Rightarrow Z_t < 1$) ve eğitim hatasını hep yukarıdan sınırlıyor. Ama 0/1 eğitim hatası düzgün inmiyor: $T = 1 \to 2$'de 0.3925'ten 0.4025'e, $T = 5 \to 10$'da 0.120'den 0.1275'e **çıkıyor**. AdaBoost 0/1 hatayı değil, onun pürüzsüz bir üst sınırını küçültür; eğri bu yüzden dalgalı.

### 6.3 Eğitim hatası 0'dan sonra: marj büyümeye devam ediyor

$T = 200$'de eğitim hatası 0 olmuş; klasik "aşırı öğrenme" sezgisi burada durmamızı söylerdi. Oysa 400 tura kadar test hatası 0.0318'den 0.0308'e iniyor. Açıklama marjdadır: eğitim hatası 0 olunca üstel kayıp hâlâ sıfır değildir ve **en zayıf doğru örnekleri** sınırdan uzaklaştırmaya devam eder. Normalize en küçük marj $\min_i y_i F(x_i) / \sum_t \alpha_t$, $T = 200$'de +0.010'dan $T = 400$'de +0.025'e çıkıyor. Schapire ve arkadaşlarının (1998) marj teorisi, genelleme hatasının tur sayısına değil **marj dağılımına** bağlı olduğunu söyler; SVM notundaki (2026-11-29) "geniş marj = iyi genelleme" fikrinin artırmadaki karşılığıdır.

### 6.4 Gürültü olunca aynı mekanizma zarar veriyor

Deney 2'de bozuk etiketli 42 nokta (%10.5) ağırlığın **%34'ünü** taşıyor ve en ağır 10 noktanın 9'u bozuk. Sebep üstel kayıptır: yanlış taraftaki bir noktanın ağırlığı $e^{-yF} = e^{|F|}$ ile **sınırsız** büyür. Doğru etiketli komşularının ezici çoğunluğuna rağmen AdaBoost bu noktaları doğru bilmek için sınırı çarpıtır: eğitim hatası 0.12'den 0.0275'e inerken test hatası 0.101'den **0.148**'e çıkıyor. Gürültüsüz veride (6.3) faydalı olan "zor örneklere odaklan" ilkesi, gürültülü veride "yanlış etiketleri ezberle"ye dönüşüyor.

Lojistik kaybın ağırlığı ise $1/(1 + e^{yF}) \le 1$ ile sınırlıdır: yanlış taraftaki bir noktanın etkisi sonsuz büyümez. Gürültülü verilerde gradyan artırmanın log-kayıpla (veya Huber kaybıyla) kurulmasının nedeni budur (2026-12-02, Deney 3).

### 6.5 Büzülme (ν) ve erken durdurma

$\nu = 0.1$ ile her kütüğün oyu onda birine düşüyor; model daha yavaş ama daha düzgün öğreniyor. Ölçtüğümüz noktalar içinde en iyi test hatası $T = 500$'de **0.074** (klasik AdaBoost'ta 0.101). Ama o da sonsuza kadar güvenli değil: 2000 turda bozuk noktaların payı yine 0.33'e çıkmış, test hatası 0.098'e yükselmiş. Gürültülü veride $T$ bir **hiperparametredir** ve doğrulama seti ya da çapraz doğrulama ile seçilmelidir (sklearn'de `staged_predict` ile tek eğitimde tüm $T$'ler için tahmin alınabilir).

(Not: $\nu = 0.1$'de 1000. turdaki eğitim hatası 500. turdakinden yüksek; 6.2'deki gibi 0/1 hata monoton değildir.)

### 6.6 Bir yan ürün: gürültü dedektörü

En yüksek ağırlıklı noktalar büyük olasılıkla yanlış etiketlenmiş noktalardır (en ağır 20'nin 17'si). Pratikte AdaBoost ağırlıkları (veya genel olarak "modelin ısrarla yanlış bildiği" örnekler), veri temizlemede elle incelenecek örnekleri sıralamak için kullanılabilir. Etiketleri körü körüne silmek değil, **incelemek** için.

## 7. scikit-learn Karşılığı

```python
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

ada = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1),  # karar kütüğü (varsayılan da budur)
    n_estimators=400,
    learning_rate=1.0,                              # bizim nu
)
ada.fit(X_train, y_train)

# Her T için test hatası: tek eğitimle tüm aşamalar
import numpy as np
test_hata = [np.mean(p != y_test) for p in ada.staged_predict(X_test)]
best_T = int(np.argmin(test_hata)) + 1   # gerçek projede bunu test değil doğrulama setiyle seçin
```

Kendi kodumuzla karşılaştırdığımızda (Deney 1 verisi, 100 tur, scikit-learn 1.10):

```
sklearn test hatası: 0.0506  bizim: 0.0396
ilk 5 alfa (sklearn): [0.4368 0.6923 0.5034 0.8012 0.6736]
ilk 5 alfa (bizim)×2: [0.4368, 0.6923, 0.5242, 0.7685, 0.6864]
tahmin uyuşması: 0.975
```

İki fark var:

- **α'lar iki katı:** sklearn'ün SAMME algoritması $\alpha = \ln\frac{1-\varepsilon}{\varepsilon} + \ln(K - 1)$ kullanır; ikili sınıflandırmada ($K = 2$) bu tam $2\alpha$'dır. Tüm oyları aynı sabitle çarpmak $\operatorname{sign} F$'yi değiştirmez; yalnızca `decision_function` ölçeği değişir. (Eski `algorithm="SAMME.R"` seçeneği kaldırıldı; güncel sürümlerde yalnızca SAMME vardır.)
- **İlk iki tur aynı, üçüncüden sonra ayrışıyor:** sklearn'ün `DecisionTreeClassifier`'ı eşiği **ağırlıklı Gini safsızlığına** göre seçer, bizimki ağırlıklı yanlış sınıflandırma hatasına göre. Çoğu zaman aynı bölmeyi bulurlar ama her zaman değil. Sonuçta tahminlerin %97.5'i aynı; aradaki test hatası farkı bu küçük veri setinde gürültü düzeyinde.

Çok sınıflı durumda SAMME'deki $\ln(K-1)$ terimi önemlidir: $K$ sınıfta rastgele tahminin hatası $1 - 1/K$'dir; zayıf öğrenicinin yalnızca bundan iyi olması yeter, 0.5'ten iyi olması gerekmez.

## 8. Sık Yapılan Hatalar

1. **Etiketleri 0/1 bırakmak.** Formüllerdeki $y_i h(x_i)$ çarpımı yalnızca ±1 etiketlerle "doğru/yanlış" anlamına gelir. 0/1 etiketle tüm negatif örneklerin ağırlığı hiç değişmez.
2. **Ağırlıkları normalize etmeyi unutmak.** Yüzlerce turdan sonra ağırlıklar taşar (`inf`) veya sıfıra iner (`0.0`); $\varepsilon$ formülü de $\sum w = 1$ varsayar.
3. **Zayıf öğrenici olarak derin ağaç kullanmak.** Derin bir ağaç ilk turda eğitim hatasını 0 yapar: $\varepsilon = 0 \Rightarrow \alpha = \infty$ ve artırma tek bir ağaca dönüşür. Kütük veya derinliği 2–3 olan ağaç kullanın; $\varepsilon$'u $[10^{-12}, 1 - 10^{-12}]$ aralığına kırpın.
4. **Gürültülü veride $T$'yi "ne kadar çok o kadar iyi" sanmak.** Deney 1 (temiz veri) için bu neredeyse doğruydu; Deney 2'de test hatası 0.101'den 0.148'e çıktı. $T$ ve `learning_rate`'i doğrulama ile seçin.
5. **Aykırı değerleri ve yanlış etiketleri temizlemeden AdaBoost kullanmak.** Üstel kayıp onlara sınırsız ağırlık verir. Gürültü bekleniyorsa log-kayıplı gradyan artırma veya rastgele orman daha güvenlidir.
6. **`decision_function` çıktısını olasılık sanmak.** Skor log-odds'un yarısını hedefler ($\hat p = \sigma(2F)$), ama pratikte kalibre değildir. Olasılık gerekiyorsa kalibre edin (2026-12-10).
7. **Örnek ağırlığı desteklemeyen bir öğrenici seçmek.** AdaBoost, `fit(X, y, sample_weight=w)` ister. Desteklemeyen modellerde alternatif, $w$'ye göre **yeniden örnekleme** (bootstrap'a benzer şekilde) yapmaktır.

## 9. Alıştırma

**a)** Ağırlıklar normalize edilmiş ve son kütüğün hatası $\varepsilon$ iken, güncellemeden sonra **doğru** sınıflanan örneklerin toplam ağırlığı nedir? Bu, Sonuç (b) ile nasıl tutarlıdır?

**b)** 8 noktalık örnekte 4. turu elle hesaplayın: Tur 3'ten sonraki ağırlıklar 1, 2, 7, 8 → 0.125; 3, 4 → 0.15625; 5, 6 → 0.09375. Hangi kütük seçilir, $\varepsilon_4$ ve $\alpha_4$ kaçtır? (İpucu: 5 ve 6 en hafif noktalar.)

**c)** Bir turda zayıf öğrenicinin hatası $\varepsilon = 0.7$ çıktı. Algoritma "dur" diyor; ama bu öğrenici aslında işe yaramaz mı? $\alpha$ formülü bu durumda ne verir?

**d)** Deney 1'de $\varepsilon_t \approx 0.42$ civarında seyrediyor. Sonuç (c)'deki sınırla, eğitim hatası sınırını $10^{-2}$'nin altına indirmek için kabaca kaç tur gerekir? Deneydeki $\prod Z_t$ ile karşılaştırın.

<details>
<summary>Çözümler</summary>

**a)** Doğruların yeni ağırlığı $(1-\varepsilon) e^{-\alpha}/Z = (1-\varepsilon)\sqrt{\tfrac{\varepsilon}{1-\varepsilon}} \big/ 2\sqrt{\varepsilon(1-\varepsilon)} = \tfrac12$. Toplam 1 olduğundan yanlışlar da $\tfrac12$ alır: güncelleme, son kütüğün doğru ve yanlış bildiklerine **eşit pay** verir. Bu yüzden aynı kütüğün ağırlıklı hatası yeni dağılımda tam 0.5'tir.

**b)** "$x \le 2.5$ ise +" kütüğü (tur 1'dekiyle aynı) yalnızca 5 ve 6'yı yanlış bilir: $\varepsilon_4 = 2 \cdot 0.09375 = 0.1875$, $\alpha_4 = \tfrac12 \ln\tfrac{0.8125}{0.1875} = \tfrac12 \ln 4.333 = 0.7332$. Kodun 4 turluk çıktısı da bunu verir (`eps=0.1875 alfa=0.7332 Z=0.7806`). Sonuç (b) bir kütüğün **art arda** seçilmesini engeller, ama birkaç tur sonra tekrar seçilmesini engellemez: AdaBoost aynı kütüğün oyunu adım adım artırabilir.

**c)** $\varepsilon = 0.7$ olan bir öğrenicinin tahminlerini ters çevirirsek hatası 0.3 olur, yani aslında **bilgilidir**. Formül $\alpha = \tfrac12 \ln\tfrac{0.3}{0.7} = -0.424 < 0$ verir: negatif oy, tahmini ters çevirmek demektir ve matematiksel olarak tutarlıdır. Kütük aramamızda iki yönü de denediğimiz için en iyi kütüğün hatası zaten hiçbir zaman 0.5'i geçmez (bir yönün hatası $h$ ise diğerininki $1 - h$).

**d)** $\gamma = 0.5 - 0.42 = 0.08$, $2\gamma^2 = 0.0128$. $e^{-0.0128\,T} < 0.01 \Rightarrow T > \ln(100)/0.0128 \approx 360$. Deneyde $\prod Z_t$ $T = 400$'de 0.0173: sınır hâlâ $10^{-2}$'nin üstünde, çünkü $\varepsilon_t$ ilerleyen turlarda 0.42'den 0.46'ya yaklaşıyor (bu da $\gamma$'yı küçültür). Bu sınır yalnızca bir **üst** sınırdır: gerçek eğitim hatası $T = 200$'de zaten 0'dır.

</details>

## 10. Özet

- AdaBoost, her turda **örnek ağırlıklarını** güncelleyerek zayıf öğrenicileri (genellikle karar kütükleri) sırayla eğitir ve $\operatorname{sign}\sum_t \alpha_t h_t(x)$ ile oylar.
- $\alpha_t = \tfrac12 \ln\tfrac{1-\varepsilon_t}{\varepsilon_t}$ ve ağırlık güncellemesi, **üstel kayıp** $\sum e^{-yF}$'nin adım adım küçültülmesinden doğrudan çıkar; ağırlıklar, önceki modelin her örnekteki üstel kaybıdır.
- Her turdan sonra son kütüğün yanlışları ağırlığın tam yarısını taşır; eğitim hatası $\le \prod Z_t \le \exp(-2\sum \gamma_t^2)$ ile üstel hızla düşer. Elle örnekte üç kütük, hiçbir tek kütüğün çözemediği deseni ayırdı.
- Temiz veride eğitim hatası 0'dan sonra da marj büyür ve test hatası düşmeye devam eder (0.0318 → 0.0308).
- %10 etiket gürültüsünde bozuk noktalar ağırlığın %34'ünü topladı, test hatası 0.101'den 0.148'e çıktı. Büzülme ($\nu = 0.1$) ve erken durdurma en iyi hatayı 0.074'e indirdi; $T$ doğrulama ile seçilmelidir.
- sklearn: `AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), n_estimators, learning_rate)`, SAMME'nin α'sı bizimkinin 2 katıdır (karar değişmez), aşama aşama değerlendirme için `staged_predict`.
