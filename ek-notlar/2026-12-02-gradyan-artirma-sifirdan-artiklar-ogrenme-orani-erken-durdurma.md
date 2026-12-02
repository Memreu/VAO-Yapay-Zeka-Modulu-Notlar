# Gradyan Artırmayı (Gradient Boosting) Sıfırdan Yazmak: Artıklara Ağaç Uydurmak, Öğrenme Oranı ve Erken Durdurma

> **Bağlantılı olduğu dersler:** Ders 4 – Bölüm 4.4: Topluluk Öğrenmesi (Bagging ve Boosting), Bölüm 4.1: Yanlılık-Varyans İkilemi · Ders 8 – XGBoost karşılaştırması · Ek not 2026-11-20 (Gradyan İnişi), Ek not 2026-12-01 (Bagging ve Rastgele Orman)
> **Seviye:** Orta · **Gereksinim:** Sadece standart Python (ek kütüphane yok, Python 3.8+)

## 1. Bagging'den Boosting'e

Dünkü notta (2026-12-01) rastgele ormanı yazdık: **derin**, birbirinden bağımsız ağaçları **paralel** eğitip ortalamasını aldık. Ağaçların her biri düşük yanlılıklı ama yüksek varyanslıydı; ortalama varyansı düşürdü.

Ders 4 – 4.4'te boosting için şu cümle geçiyordu: *"Modeller sıralı eğitilir; her yeni model bir öncekinin hata yaptığı yerlere odaklanır. Yüksek yanlılığı düşürmekte etkilidir."* Bu notta bu cümleyi koda döküyoruz:

| | Bagging / Rastgele Orman | Gradyan Artırma |
|---|---|---|
| Ağaçlar | Derin, tek başına güçlü | Sığ (derinlik 1–6), tek başına zayıf |
| Eğitim | Paralel, birbirinden bağımsız | Sıralı: her ağaç öncekilerin hatasını düzeltir |
| Birleştirme | Ortalama / oylama | Toplam: $F_M(x) = F_0 + \eta \sum_m h_m(x)$ |
| Asıl düşürdüğü | Varyans | Yanlılık |
| Çok ağaç ekleyince | Hata doyar, bozulmaz | **Aşırı uyum başlar** → erken durdurma gerekir |

Son satır, boosting'i kullanırken yapılan en yaygın hatanın kaynağı. Notun sonunda sayılarla göreceğiz.

## 2. Fikir: Artıklar = Negatif Gradyan

Elimizde bir model $F(x)$ var ve kare kaybını $L = \tfrac12 (y - F)^2$ küçültmek istiyoruz. Kaybın, **tahmine göre** türevi:

$$
-\frac{\partial L}{\partial F(x_i)} = y_i - F(x_i) = r_i \quad (\text{artık})
$$

Gradyan inişi notunda (2026-11-20) parametreleri $w \leftarrow w - \eta \nabla L$ ile güncellemiştik. Gradyan artırmada güncellenen şey bir parametre değil, **tahminlerin kendisi**: her noktada tahmini negatif gradyan yönünde biraz kaydırmak istiyoruz. Ama yeni bir $x$ için de çalışacak bir kural lazım; bu yüzden negatif gradyanı ($r_i$ değerlerini) **bir regresyon ağacına öğretiyoruz** ve tahmini o ağaç yönünde $\eta$ kadar kaydırıyoruz.

**Algoritma (kare kayıp):**

1. $F_0(x) = \bar y$ (kaybı en küçük yapan sabit).
2. $m = 1, \dots, M$ için:
   - Sözde artıkları hesapla: $r_i = y_i - F_{m-1}(x_i)$.
   - $(x_i, r_i)$ çiftlerine sığ bir regresyon ağacı $h_m$ uydur.
   - Güncelle: $F_m(x) = F_{m-1}(x) + \eta\, h_m(x)$.

Başka bir kayıp kullanırsak tek değişen, $r_i$'nin formülü ve yaprak değerinin nasıl hesaplandığı (Bölüm 5, Deney 3).

## 3. Elle Bir Örnek

Dört nokta, tek özellik, derinliği 1 olan ağaç (*stump*), $\eta = 0.5$:

| $x$ | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| $y$ | 1 | 1 | 3 | 5 |

**Adım 0.** $F_0 = \bar y = 2.5$. Artıklar $r = [-1.5, -1.5, 0.5, 2.5]$, MSE $= (2.25 + 2.25 + 0.25 + 6.25)/4 = 2.75$.

**Adım 1: ağacı artıklara uydur.** Üç olası eşik için iki taraftaki kareler toplamı (SSE):

| Eşik | Sol yaprak | Sağ yaprak | Toplam SSE |
|---|---|---|---|
| $x \le 1.5$ | $\{-1.5\}$, ort. $-1.5$, SSE 0 | $\{-1.5, 0.5, 2.5\}$, ort. $0.5$, SSE 8 | 8 |
| $x \le 2.5$ | $\{-1.5, -1.5\}$, ort. $-1.5$, SSE 0 | $\{0.5, 2.5\}$, ort. $1.5$, SSE 2 | **2** |
| $x \le 3.5$ | $\{-1.5, -1.5, 0.5\}$, ort. $-0.83$, SSE 2.67 | $\{2.5\}$, SSE 0 | 2.67 |

En iyi eşik $x \le 2.5$; yapraklar $h_1 = -1.5$ ve $+1.5$.

**Güncelleme.** $F_1 = F_0 + 0.5\,h_1 = [1.75, 1.75, 3.25, 3.25]$. Yeni artıklar $[-0.75, -0.75, -0.25, 1.75]$, MSE $= (0.5625 \cdot 2 + 0.0625 + 3.0625)/4 = 1.0625$.

Dikkat: ağaç artıkları **tam** öğrenmesine rağmen yalnızca yarısını ($\eta = 0.5$) ekledik. Hata 2.75'ten 1.06'ya indi; ikinci ağaç şimdi farklı bir yere ($x = 4$'teki büyük artığa) odaklanacak. Bu, Ders 4'teki *"bir öncekinin hata yaptığı yere odaklanır"* cümlesinin tam karşılığı. (İkinci adım Alıştırma (a)'da.)

## 4. Kod

Kod üç parçadan oluşuyor: (1) sentetik veri, (2) MSE ile bölen sıfırdan regresyon ağacı (önek toplamlarıyla hızlı eşik araması), (3) kare ve mutlak kayıp destekleyen gradyan artırma. Tamamı standart kütüphaneyle çalışır (yaklaşık 7 saniye).

**Veri:** $x_0, x_1 \sim U(-3, 3)$, $\;y = \sin(x_0) + 0.5\,x_0 x_1 + \varepsilon$, $\;\varepsilon \sim N(0, 0.3^2)$. Yani ulaşılabilir en düşük MSE $\approx 0.09$. $x_0 x_1$ terimi bir **etkileşim**: $x_1$'in etkisi $x_0$'ın işaretine göre tersine dönüyor. 300 eğitim, 300 doğrulama, 1000 test noktası.

```python
import random, math

# ---------- 1) Veri: iki özellik, bir etkileşim terimi, gürültü ----------
def veri_uret(n, seed, aykiri_orani=0.0):
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n):
        x0, x1 = rng.uniform(-3, 3), rng.uniform(-3, 3)
        hedef = math.sin(x0) + 0.5 * x0 * x1          # x0*x1: etkileşim
        gurultu = rng.gauss(0, 0.3)
        if rng.random() < aykiri_orani:
            gurultu += rng.choice([-1, 1]) * rng.uniform(8, 15)   # kaba aykırı değer
        X.append([x0, x1]); y.append(hedef + gurultu)
    return X, y

def mse(y, p):  return sum((a - b) ** 2 for a, b in zip(y, p)) / len(y)
def mae(y, p):  return sum(abs(a - b) for a, b in zip(y, p)) / len(y)
def ortalama(v): return sum(v) / len(v)
def medyan(v):
    s = sorted(v); n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])

# ---------- 2) Sıfırdan regresyon ağacı (MSE ile bölme) ----------
def en_iyi_bolme(X, r, idx, min_yaprak):
    """Hedef r için SSE'yi en çok düşüren (özellik, eşik). Önek toplamları ile O(n log n)."""
    en_iyi = None
    n = len(idx)
    top_t = sum(r[i] for i in idx); top_k = sum(r[i] ** 2 for i in idx)
    sse_ebeveyn = top_k - top_t ** 2 / n
    for j in range(len(X[0])):
        sirali = sorted(idx, key=lambda i: X[i][j])
        sol_t = sol_k = 0.0
        for k in range(n - 1):
            i = sirali[k]; sol_t += r[i]; sol_k += r[i] ** 2
            nl = k + 1; nr = n - nl
            if nl < min_yaprak or nr < min_yaprak: continue
            if X[sirali[k]][j] == X[sirali[k + 1]][j]: continue
            sag_t = top_t - sol_t; sag_k = top_k - sol_k
            sse = (sol_k - sol_t ** 2 / nl) + (sag_k - sag_t ** 2 / nr)
            kazanc = sse_ebeveyn - sse
            if en_iyi is None or kazanc > en_iyi[0]:
                esik = 0.5 * (X[sirali[k]][j] + X[sirali[k + 1]][j])
                en_iyi = (kazanc, j, esik)
    return en_iyi

def agac_kur(X, r, idx, derinlik, min_yaprak, yaprak_degeri):
    """Bölmeler r'ye (sözde artıklar) göre; yaprak değeri ayrı bir fonksiyonla (kayba göre)."""
    if derinlik == 0 or len(idx) < 2 * min_yaprak:
        return ("yaprak", idx)
    b = en_iyi_bolme(X, r, idx, min_yaprak)
    if b is None or b[0] <= 1e-12:
        return ("yaprak", idx)
    _, j, esik = b
    sol = [i for i in idx if X[i][j] <= esik]; sag = [i for i in idx if X[i][j] > esik]
    return ("dugum", j, esik,
            agac_kur(X, r, sol, derinlik - 1, min_yaprak, yaprak_degeri),
            agac_kur(X, r, sag, derinlik - 1, min_yaprak, yaprak_degeri))

def yapraklari_doldur(dugum, yaprak_degeri):
    if dugum[0] == "yaprak":
        return ("yaprak", yaprak_degeri(dugum[1]))
    _, j, esik, sol, sag = dugum
    return ("dugum", j, esik, yapraklari_doldur(sol, yaprak_degeri), yapraklari_doldur(sag, yaprak_degeri))

def agac_tahmin(dugum, x):
    while dugum[0] == "dugum":
        _, j, esik, sol, sag = dugum
        dugum = sol if x[j] <= esik else sag
    return dugum[1]

# ---------- 3) Gradyan artırma ----------
def gb_egit(X, y, n_agac=200, lr=0.1, derinlik=3, min_yaprak=5, kayip="kare", X_izle=None, y_izle=None):
    n = len(y)
    F0 = ortalama(y) if kayip == "kare" else medyan(y)   # sabit başlangıç: kaybı minimize eden sabit
    F = [F0] * n
    agaclar, egri = [], []
    F_izle = [F0] * len(y_izle) if X_izle else None
    for m in range(n_agac):
        if kayip == "kare":
            r = [y[i] - F[i] for i in range(n)]                       # -dL/dF, L=(y-F)^2/2
            yaprak = lambda ids: ortalama([y[i] - F[i] for i in ids])
        else:
            r = [1.0 if y[i] > F[i] else -1.0 for i in range(n)]     # -dL/dF, L=|y-F|
            yaprak = lambda ids: medyan([y[i] - F[i] for i in ids])
        agac = yapraklari_doldur(agac_kur(X, r, list(range(n)), derinlik, min_yaprak, None), yaprak)
        agaclar.append(agac)
        for i in range(n): F[i] += lr * agac_tahmin(agac, X[i])
        if X_izle:
            for i in range(len(X_izle)): F_izle[i] += lr * agac_tahmin(agac, X_izle[i])
            egri.append((mse(y, F), mse(y_izle, F_izle), mae(y_izle, F_izle)))
    return F0, agaclar, egri

def gb_tahmin(model, x, lr):
    F0, agaclar, _ = model
    return F0 + lr * sum(agac_tahmin(a, x) for a in agaclar)

if __name__ == "__main__":
    X_tr, y_tr = veri_uret(300, seed=1)
    X_va, y_va = veri_uret(300, seed=2)
    X_te, y_te = veri_uret(1000, seed=3)

    # ---------- Deney 1: öğrenme oranı (küçültme) ve ağaç sayısı ----------
    print("== Deney 1: derinlik=3, farklı öğrenme oranları (doğrulama MSE)")
    print(f"{'lr':>5} | {'M=10':>6} {'M=50':>6} {'M=200':>6} {'M=600':>6} | {'en iyi M':>8} {'en iyi val':>10} | {'M=600 eğitim':>12}")
    sonuclar = {}
    for lr in [1.0, 0.3, 0.1, 0.03]:
        _, _, egri = gb_egit(X_tr, y_tr, n_agac=600, lr=lr, derinlik=3, X_izle=X_va, y_izle=y_va)
        val = [e[1] for e in egri]
        best = min(range(len(val)), key=lambda k: val[k])
        sonuclar[lr] = best + 1
        print(f"{lr:>5} | {val[9]:6.3f} {val[49]:6.3f} {val[199]:6.3f} {val[599]:6.3f} | {best+1:>8} {val[best]:>10.3f} | {egri[599][0]:12.4f}")
    print("gürültü varyansı (ulaşılabilir taban) = 0.3^2 = 0.090")

    # ---------- Deney 2: derinlik = etkileşim derecesi ----------
    print("\n== Deney 2: lr=0.1, erken durdurulmuş M ile TEST MSE")
    for d in [1, 2, 3, 5]:
        _, _, egri = gb_egit(X_tr, y_tr, n_agac=600, lr=0.1, derinlik=d, X_izle=X_va, y_izle=y_va)
        val = [e[1] for e in egri]; M = min(range(len(val)), key=lambda k: val[k]) + 1
        model = gb_egit(X_tr, y_tr, n_agac=M, lr=0.1, derinlik=d)
        p = [gb_tahmin(model, x, 0.1) for x in X_te]
        print(f"derinlik={d}  M*={M:4d}  test MSE={mse(y_te, p):.3f}")

    # ---------- Deney 3: aykırı değerler, kare kayıp vs mutlak kayıp ----------
    print("\n== Deney 3: eğitim verisinin %10'u aykırı; temiz test kümesinde değerlendirme")
    X_ak, y_ak = veri_uret(300, seed=1, aykiri_orani=0.10)
    for kayip in ["kare", "mutlak"]:
        model = gb_egit(X_ak, y_ak, n_agac=300, lr=0.1, derinlik=3, kayip=kayip)
        p = [gb_tahmin(model, x, 0.1) for x in X_te]
        print(f"kayıp={kayip:6s}  F0={model[0]:+.3f}  test MSE={mse(y_te, p):.3f}  test MAE={mae(y_te, p):.3f}")
```

İki ayrıntı:

- `agac_kur` bölmeleri **sözde artıklara** ($r$) göre seçer, `yapraklari_doldur` ise yaprak değerini **kayba göre** hesaplar. Kare kayıpta ikisi aynı şeydir (artıkların ortalaması); mutlak kayıpta bölme işaretlere ($\pm 1$) göre yapılır ama yaprağa artıkların **medyanı** yazılır. Friedman'ın orijinal algoritması da böyledir.
- Doğrulama eğrisini (`egri`) her ağaçtan sonra kaydediyoruz; böylece tek eğitimle bütün $M$ değerlerini görebiliyoruz.

## 5. Sonuçlar

```
== Deney 1: derinlik=3, farklı öğrenme oranları (doğrulama MSE)
   lr |   M=10   M=50  M=200  M=600 | en iyi M en iyi val | M=600 eğitim
  1.0 |  0.401  0.393  0.392  0.392 |        7      0.377 |       0.0000
  0.3 |  0.210  0.179  0.185  0.202 |      123      0.178 |       0.0013
  0.1 |  0.753  0.181  0.167  0.171 |      351      0.166 |       0.0134
 0.03 |  1.842  0.488  0.185  0.173 |      567      0.173 |       0.0413
gürültü varyansı (ulaşılabilir taban) = 0.3^2 = 0.090

== Deney 2: lr=0.1, erken durdurulmuş M ile TEST MSE
derinlik=1  M*=  70  test MSE=2.489
derinlik=2  M*= 588  test MSE=0.194
derinlik=3  M*= 351  test MSE=0.164
derinlik=5  M*=  75  test MSE=0.162

== Deney 3: eğitim verisinin %10'u aykırı; temiz test kümesinde değerlendirme
kayıp=kare    F0=+0.014  test MSE=4.723  test MAE=1.508
kayıp=mutlak  F0=+0.032  test MSE=0.240  test MAE=0.381
```

### Deney 1: Öğrenme oranı ve ağaç sayısı birlikte ayarlanır

- **$\eta = 1.0$ (küçültme yok):** 7 ağaçta en iyi doğrulama hatasına (0.377) ulaşıyor ve orada takılıyor; eğitim hatası ise **sıfıra** iniyor. Her ağaç artıkları tamamen kapatmaya çalıştığı için model birkaç adımda gürültüyü ezberliyor. Bu ayardaki en iyi sonuç bile $\eta = 0.1$'in iki katından kötü.
- **$\eta = 0.3$:** 123 ağaçta en iyi (0.178), sonra hata **yeniden yükseliyor** (600'de 0.202). Rastgele ormanda hiç görmediğimiz şey: ağaç eklemek boosting'de modeli bozabilir.
- **$\eta = 0.1$:** en iyi sonuç (0.166, 351 ağaç), 600'e kadar hafifçe bozuluyor (0.171).
- **$\eta = 0.03$:** 600 ağaç bile zar zor yetiyor (en iyi nokta 567, yani hâlâ iniyor). 10 ağaçta 1.842: henüz yanlılık aşamasında.

Kural: **$\eta$ küçüldükçe gereken ağaç sayısı aşağı yukarı ters orantılı artar**, karşılığında biraz daha iyi genelleme elde edilir. Pratikte $\eta$ 0.05–0.1 civarında sabitlenir ve $M$ **erken durdurma** ile (doğrulama hatasının en düşük olduğu yerde) seçilir. Gradyan inişi notundaki öğrenme oranı tartışmasıyla aynı mantık: büyük adım hızlıdır ama hedefi kaçırır.

### Deney 2: Ağaç derinliği = etkileşim derecesi

Derinlik 1 (stump) ile test MSE **2.489**, derinlik 2'de birden **0.194**. Neden bu kadar uçurum?

Her stump tek bir özelliğe bakar. Stumpların toplamı bu yüzden **toplamsal** bir modeldir: $F(x) = g_0(x_0) + g_1(x_1)$. Böyle bir model $x_0 x_1$ çarpımını hiçbir zaman temsil edemez, ağaç sayısı ne olursa olsun. Kaçırılan kısım tam da etkileşim teriminin varyansıdır:

$$
\operatorname{Var}(0.5\,x_0 x_1) = 0.25 \cdot E[x_0^2]\,E[x_1^2] = 0.25 \cdot 3 \cdot 3 = 2.25
$$

2.25 + gürültü (0.09) + sinüsü öğrenmedeki küçük hata ≈ 2.49. Yani stumplı model **yanlılık tabanına** çarpmış; erken durdurmanın 70 ağaçta kesmesi de bundan (daha fazla ağaç sadece gürültüye uyuyor).

Derinlik $d$ olan bir ağaç en fazla $d$ özellik arasında etkileşim kurabilir. Derinlik 2 bu veri için yeterli; 3 ve 5 küçük bir ek kazanç getiriyor. Derinleştikçe **daha az ağaç** gerekiyor (5'te 75 ağaç), çünkü her ağaç daha güçlü. XGBoost'ta `max_depth`'in varsayılanının 6, sklearn `GradientBoostingRegressor`'da 3 olması bu yüzden: boosting'de ağaçlar bilerek sığ tutulur.

### Deney 3: Kayıp fonksiyonunu değiştirmek = sözde artığı değiştirmek

Eğitim hedeflerinin %10'una ±8–15 büyüklüğünde aykırı değer ekledik ve **temiz** test kümesinde ölçtük.

- **Kare kayıp:** artık $y - F$ olduğu için aykırı bir noktanın artığı 10 civarında kalır ve her yeni ağaç onu kapatmak için ayrı yaprak açar. Test MSE **4.72**: aykırı değerleri ezberleyen yapraklar komşu noktaların tahminlerini de bozuyor.
- **Mutlak kayıp** ($L = |y - F|$): negatif gradyan $\operatorname{sign}(y - F)$, yani **her artık ±1**. Aykırı bir nokta, ağaca sıradan bir noktadan fazla "bağıramaz". Yaprak değeri medyan olduğu için o da aykırı değerden etkilenmez. Test MSE **0.240**, yaklaşık 20 kat daha iyi.

Koddaki tek fark iki satır: `r = ...` ve `yaprak = ...`. **Gradyan artırmanın "gradyan" kısmı budur:** türevlenebilir her kayıp için aynı algoritma çalışır; sınıflandırmada log-kayıp için $r_i = y_i - p_i$ (gerçek etiket eksi tahmin edilen olasılık) olur.

## 6. Sık Yapılan Hatalar

**1. `n_estimators`'ı rastgele ormandaki gibi "ne kadar çok o kadar iyi" sanmak.** Deney 1'de $\eta = 0.3$ ile 123 ağaçta 0.178 olan doğrulama hatası 600 ağaçta 0.202'ye çıkıyor. Boosting'de ağaç sayısı **aşırı uyumu kontrol eden** bir hiperparametredir; erken durdurma kullanın.

**2. Öğrenme oranını ağaç sayısından bağımsız ayarlamak.** $\eta$'yı yarıya indirip $M$'yi aynı bırakırsanız model yanlılık aşamasında kalır ($\eta = 0.03$, $M = 50$: 0.488). İkisi birlikte aranmalı; en pratik yol $\eta$'yı sabitleyip $M$'yi erken durdurmaya bırakmaktır.

**3. Derin ağaç kullanmak.** Boosting'in gücü, çok sayıda zayıf öğrenicinin toplamından gelir. Derinlik 8–10 olan ağaçlar ilk birkaç adımda veriyi ezberler. Öte yandan stump da (derinlik 1) etkileşim yakalayamaz (Deney 2). Başlangıç için 3–6 arası makul.

**4. Erken durdurmayı test kümesiyle yapmak.** En iyi $M$'yi test kümesine bakarak seçerseniz test skoru artık tarafsız değildir; veri sızıntısı notundaki (2026-11-18) hatanın bir türü. Bu yüzden kodda ayrı bir **doğrulama** kümesi var; test kümesine yalnızca Deney 2'nin sonunda bir kez dokunuluyor.

**5. Aykırı değerli bir regresyonda varsayılan kare kaybı kullanmak.** Deney 3: kayıp seçimi tek başına 20 kat fark yarattı. Aykırı değer şüphesi varsa `absolute_error` veya `huber` deneyin.

**6. Boosting'in de ölçekleme istediğini sanmak.** Ağaçlar yalnızca eşik karşılaştırması yapar; özellikleri standartlaştırmak sonucu değiştirmez (PCA ve SVM notlarındaki durumun tersi). Ölçekleme pipeline'da zarar vermez ama gerekmez.

## 7. scikit-learn ve XGBoost Karşılığı

```python
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor

gb = GradientBoostingRegressor(
    loss="squared_error",      # aykırı değer varsa "absolute_error" veya "huber"
    learning_rate=0.1,         # η
    n_estimators=1000,         # üst sınır; gerçek M erken durdurmayla belirlenir
    max_depth=3,
    subsample=0.8,             # her ağaç verinin %80'iyle: "stokastik gradyan artırma"
    validation_fraction=0.2, n_iter_no_change=20,   # erken durdurma
    random_state=0,
)
gb.fit(X_train, y_train)
print("kullanılan ağaç sayısı:", gb.n_estimators_)

# Büyük veri için histogram tabanlı ve çok daha hızlı sürüm (LightGBM benzeri):
hgb = HistGradientBoostingRegressor(learning_rate=0.1, max_iter=1000, early_stopping=True)

# XGBoost'ta karşılıkları: eta=learning_rate, max_depth, subsample,
# ve fit(..., eval_set=[(X_val, y_val)]) ile early_stopping_rounds
```

Bu nottaki `gb_egit(..., lr=η, derinlik=d)` ile `GradientBoostingRegressor(learning_rate=η, max_depth=d)` aynı algoritmadır. XGBoost buna kaybın **ikinci türevini** (Newton adımı) ve yaprak değerleri üzerinde L2 düzenlileştirmesi ekler (Ridge notundaki $\lambda$ fikri, burada yaprak ağırlıklarına uygulanıyor).

## 8. Alıştırma

**a)** Bölüm 3'teki örneğe ikinci bir stump ekleyin ($\eta = 0.5$). Artıklar $[-0.75, -0.75, -0.25, 1.75]$. En iyi eşik hangisidir, yaprak değerleri nelerdir, $F_2$ ve yeni MSE kaçtır?

**b)** Aynı dört noktada $\eta = 1$ ve derinliği sınırsız bir ağaç kullansaydık ilk adımdan sonra eğitim MSE'si kaç olurdu? Bu, Deney 1'deki hangi satırla ilişkili?

**c)** Mutlak kayıpla eğitilen bir modelde bir yaprağa düşen artıklar $[-0.4, -0.1, 0.2, 0.3, 12.0]$ olsun. Sözde artıklar (ağacın gördüğü hedefler) nelerdir? Yaprak değeri kaç olur? Kare kayıpla bu yaprağın değeri kaç olurdu?

<details>
<summary>Çözüm</summary>

**a)** Eşik adayları:
- $x \le 1.5$: sol $\{-0.75\}$ SSE 0; sağ $\{-0.75, -0.25, 1.75\}$, ort. $0.25$, SSE $1 + 0.25 + 2.25 = 3.5$.
- $x \le 2.5$: sol $\{-0.75, -0.75\}$ SSE 0; sağ $\{-0.25, 1.75\}$, ort. $0.75$, SSE $1 + 1 = 2$.
- $x \le 3.5$: sol $\{-0.75, -0.75, -0.25\}$, ort. $-7/12 \approx -0.583$, SSE $2 \cdot (1/6)^2 + (1/3)^2 = 1/6 \approx 0.167$; sağ $\{1.75\}$ SSE 0. → **En iyisi.**

Yapraklar $-0.583$ ve $1.75$. $F_2 = F_1 + 0.5\,h_2 = [1.458, 1.458, 2.958, 4.125]$. Artıklar $[-0.458, -0.458, 0.042, 0.875]$, MSE $\approx 0.297$. (2.75 → 1.06 → 0.30.) Bu sefer ağaç, ilk adımda en çok "kalan" $x = 4$ noktasını ayırdı.

**b)** Derinliği sınırsız bir ağaç her noktayı kendi yaprağına koyar, yaprak değeri tam artık olur; $\eta = 1$ ile $F_1 = y$ ve eğitim MSE'si **0**. Deney 1'deki $\eta = 1.0$ satırında (derinlik 3 olmasına rağmen) eğitim hatasının 0.0000'a inip doğrulama hatasının 0.39'da takılması bunun yumuşak hâli: model gürültüyü de tam olarak öğrenmiş.

**c)** Sözde artıklar işaretlerdir: $[-1, -1, +1, +1, +1]$. 12.0 değeri ağaca $+1$ olarak görünür, yani sıradan bir pozitif artıktan farkı yoktur. Yaprak değeri gerçek artıkların medyanı: sıralı $[-0.4, -0.1, 0.2, 0.3, 12.0]$ → **0.2**. Kare kayıpta yaprak değeri ortalama olurdu: $(−0.4 − 0.1 + 0.2 + 0.3 + 12.0)/5 = 12.0/5 = $ **2.4**. Tek bir aykırı değer, bu yapraktaki diğer dört noktanın tahminini 2.4'e itiyor: Deney 3'teki 20 katlık farkın küçük ölçekli açıklaması.

</details>
