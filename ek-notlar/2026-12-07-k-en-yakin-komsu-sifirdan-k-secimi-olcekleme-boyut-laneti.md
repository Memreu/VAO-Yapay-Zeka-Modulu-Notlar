# k-En Yakın Komşuyu (k-NN) Sıfırdan Yazmak: k Seçimi, Ölçekleme Tuzağı ve Boyut Laneti

> **Bağlantılı olduğu dersler:** Ders 2 – Denetimli Öğrenme · Ders 3 – K-Means ve EDA · Ders 5 – Müşteri Segmentasyonu · Ek not 2026-11-18 (Veri Sızıntısı), Ek not 2026-11-21 (K-Katlı Çapraz Doğrulama), Ek not 2026-11-24 (PCA ve Ölçekleme)
> **Seviye:** Başlangıç–Orta · **Gereksinim:** Sadece standart Python (ek kütüphane yok, Python 3.8+)

## 1. Neden Ayrı Bir Not?

k-NN, makine öğrenmesinin en sade sınıflandırıcısıdır: "Bana en çok benzeyen $k$ örnek hangi sınıftaysa ben de oyum." Eğitim aşaması yoktur; model **verinin kendisidir**. Bu sadelik onu iyi bir taban çizgisi (*baseline*) yapar ama aynı zamanda üç önemli dersi çıplak hâlde gösterir:

1. **$k$, yanlılık–varyans dengesinin düğmesidir.** $k = 1$ eğitim verisini ezberler (eğitim doğruluğu her zaman %100), büyük $k$ sınırı düzleştirir.
2. **Uzaklık, birimlere körü körüne güvenir.** Bir özelliği metre yerine milimetreyle yazmak modeli değiştirir; standartlaştırma bir "ince ayar" değil, algoritmanın parçasıdır.
3. **Boyut laneti** (*curse of dimensionality*): Boyut arttıkça "en yakın" ile "en uzak" komşu birbirine benzemeye başlar ve komşuluk kavramı anlamını yitirir.

Bu not üçünü de kütüphanesiz bir uygulama ve sayılarla gösteriyor. Veri, **Bayes hatası bilinen** iki Gauss sınıfından üretildiği için elde ettiğimiz doğrulukları "olabilecek en iyi" değerle de kıyaslayabileceğiz.

## 2. Algoritma

Eğitim kümesi $\{(x_i, y_i)\}_{i=1}^n$, sorgu noktası $x$:

1. Her eğitim noktasına uzaklığı hesapla: $d(x, x_i) = \sqrt{\sum_j (x_j - x_{ij})^2}$ (Öklid).
2. En küçük $k$ uzaklığa sahip noktaları seç: $N_k(x)$.
3. **Sınıflandırma:** $N_k(x)$ içinde çoğunluk oyu. **Regresyon:** $\hat y = \frac{1}{k}\sum_{i \in N_k(x)} y_i$.

Birkaç ayrıntı:

- **Karekök gereksizdir.** Sıralama için $d^2$ yeterlidir; $\sqrt{\cdot}$ monoton olduğu için en yakın $k$ nokta değişmez.
- **Beraberlik.** İkili sınıflandırmada $k$'yı **tek** seçmek oy beraberliğini ortadan kaldırır. Çok sınıflıda beraberlik yine olabilir; bu notta en yakın komşunun sınıfı seçiliyor.
- **Uzaklık ağırlıklı oy** (`weights="distance"`): her komşu $1/d$ ağırlıkla oy verir; yakın komşular daha etkili olur.
- **Olasılık tahmini:** $\hat p(y=c \mid x) = \frac{1}{k}\,\#\{i \in N_k(x): y_i = c\}$. $k = 5$ ise olasılıklar yalnızca $0, 0.2, \dots, 1$ olabilir; bu yüzden küçük $k$ ile ROC eğrileri basamaklı çıkar.

### 2.1 Bir referans noktası: Cover–Hart sınırı

Örnek sayısı sonsuza giderken 1-NN'nin hatası $R_{1NN}$, Bayes hatası $R^*$ (olası en küçük hata) ile şöyle sınırlanır (ikili sınıflandırma):

$$
R^* \;\le\; R_{1NN} \;\le\; 2R^*(1 - R^*) \;\le\; 2R^*
$$

Yani "hiçbir şey öğrenmeyen" 1-NN bile, yeterli veriyle, en iyi olası sınıflandırıcının hatasının en fazla iki katı hata yapar. $k \to \infty$ ve $k/n \to 0$ olursa k-NN'nin hatası $R^*$'a yakınsar (tutarlılık). Pratikte $n$ sonludur; bu yüzden $k$'yı veriden seçeriz.

## 3. Elle Bir Örnek

Sorgu noktası $q = (3, 3)$. Eğitim kümesi ve kare uzaklıklar:

| Nokta | Koordinat | Sınıf | $d^2(q, \cdot)$ | Sıra |
|---|---|---|---|---|
| $P_1$ | (3, 4) | 1 | $0 + 1 = 1$ | 1 |
| $P_2$ | (2, 2) | 0 | $1 + 1 = 2$ | 2 |
| $P_3$ | (4, 2) | 0 | $1 + 1 = 2$ | 2 |
| $P_4$ | (5, 5) | 1 | $4 + 4 = 8$ | 4 |
| $P_5$ | (1, 1) | 0 | $4 + 4 = 8$ | 4 |

- **$k = 1$:** tek komşu $P_1$ → tahmin **1**.
- **$k = 3$:** $\{P_1, P_2, P_3\}$ → oylar $1, 0, 0$ → tahmin **0**.
- **$k = 5$:** oylar $1, 0, 0, 1, 0$ → tahmin **0**.
- **Ağırlıklı $k = 3$** ($1/d$): sınıf 1: $1/1 = 1$; sınıf 0: $1/\sqrt2 + 1/\sqrt2 \approx 1.414$ → tahmin **0**.

$P_1$ tek başına "gürültülü" bir nokta olabilir; $k = 1$ ona tamamen güvenir, $k = 3$ etrafa da bakar. Küçük $k$'nın **varyansı yüksek** olmasının sezgisi budur: tek bir noktanın etiketini değiştirmek tahmini değiştirir.

## 4. Çalışan Örnek (Kütüphanesiz)

Veri: sınıf 0 $\sim \mathcal N((-0.75, -0.75), I)$, sınıf 1 $\sim \mathcal N((0.75, 0.75), I)$, eşit öncelikli. Optimal sınır $x_1 + x_2 = 0$ doğrusu; sınıf merkezleri arasındaki uzaklık $1.5\sqrt2$ olduğu için Bayes hatası $R^* = \Phi(-0.75\sqrt2) \approx 0.1444$, yani **hiçbir modelin beklenen doğruluğu 0.8556'yı geçemez.**

```python
import math
import random
from collections import Counter

# ---------- Veri: iki Gauss sınıfı, Bayes hatası biliniyor ----------
# Sınıf 0 ~ N((-0.75, -0.75), I), sınıf 1 ~ N((+0.75, +0.75), I)
# Optimal sınır x1 + x2 = 0  ->  Bayes hatası = Phi(-0.75 * sqrt(2))
def veri_uret(n, rng, gurultu_boyutu=0):
    X, y = [], []
    for i in range(n):
        sinif = i % 2
        mu = 0.75 if sinif == 1 else -0.75
        x = [rng.gauss(mu, 1.0), rng.gauss(mu, 1.0)]
        x += [rng.gauss(0.0, 1.0) for _ in range(gurultu_boyutu)]  # bilgisiz özellikler
        X.append(x)
        y.append(sinif)
    return X, y

def Phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

# ---------- k-NN ----------
def kare_uzaklik(a, b):
    return sum((ai - bi) ** 2 for ai, bi in zip(a, b))

def knn_tahmin(X_egitim, y_egitim, x, k):
    # 1) tüm eğitim noktalarına uzaklık  2) en yakın k tanesi  3) çoğunluk oyu
    uzakliklar = sorted((kare_uzaklik(xi, x), yi) for xi, yi in zip(X_egitim, y_egitim))
    komsular = [yi for _, yi in uzakliklar[:k]]
    sayim = Counter(komsular).most_common()
    # beraberlikte en yakın komşunun sınıfını seç (k tek ise ikili problemde beraberlik olmaz)
    if len(sayim) > 1 and sayim[0][1] == sayim[1][1]:
        return komsular[0]
    return sayim[0][0]

def dogruluk(X_egitim, y_egitim, X, y, k):
    dogru = sum(knn_tahmin(X_egitim, y_egitim, xi, k) == yi for xi, yi in zip(X, y))
    return dogru / len(y)

def standartlastir_fit(X):
    d = len(X[0])
    ort = [sum(x[j] for x in X) / len(X) for j in range(d)]
    std = [math.sqrt(sum((x[j] - ort[j]) ** 2 for x in X) / len(X)) for j in range(d)]
    return ort, std

def standartlastir_uygula(X, ort, std):
    return [[(x[j] - ort[j]) / std[j] for j in range(len(x))] for x in X]

rng = random.Random(42)
X_tr, y_tr = veri_uret(400, rng)
X_te, y_te = veri_uret(2000, rng)
bayes = Phi(-0.75 * math.sqrt(2))
print(f"Bayes hatası (teorik): {bayes:.4f}  -> en iyi olası doğruluk {1 - bayes:.4f}")

# ---------- 1) k taraması: eğitim ve test doğruluğu ----------
print("\n1) k taraması")
print("   k   eğitim   test")
for k in [1, 3, 5, 11, 21, 51, 101, 201]:
    tr = dogruluk(X_tr, y_tr, X_tr, y_tr, k)
    te = dogruluk(X_tr, y_tr, X_te, y_te, k)
    print(f"{k:4d}   {tr:.4f}   {te:.4f}")
print(f"   1-NN için Cover–Hart üst sınırı (n→∞): 2R*(1-R*) = {2 * bayes * (1 - bayes):.4f} hata")

# ---------- 1b) Eğri sınır: büyük k sınırı düzleştirir ----------
# [-2,2]^2 içinde düzgün noktalar; x1^2 + x2^2 < 1.5 ise sınıf 1, etiketlerin %10'u ters çevrili
# -> en iyi olası doğruluk 0.90
def daire_veri(n, rng):
    X, y = [], []
    for _ in range(n):
        x = [rng.uniform(-2, 2), rng.uniform(-2, 2)]
        sinif = 1 if x[0] ** 2 + x[1] ** 2 < 1.5 else 0
        if rng.random() < 0.10:
            sinif = 1 - sinif
        X.append(x)
        y.append(sinif)
    return X, y

print("\n1b) Eğri (dairesel) sınır, en iyi olası doğruluk 0.90")
r = random.Random(3)
Xd_tr, yd_tr = daire_veri(400, r)
Xd_te, yd_te = daire_veri(2000, r)
print("   k   eğitim   test")
for k in [1, 3, 11, 21, 51, 101, 201]:
    tr = dogruluk(Xd_tr, yd_tr, Xd_tr, yd_tr, k)
    te = dogruluk(Xd_tr, yd_tr, Xd_te, yd_te, k)
    print(f"{k:4d}   {tr:.4f}   {te:.4f}")

# ---------- 2) k'yı 5-katlı çapraz doğrulama ile seçmek ----------
print("\n2) 5-katlı CV ile k seçimi (yalnızca eğitim verisi)")
def cv_dogruluk(X, y, k, kat=5):
    n = len(X)
    toplam = 0.0
    for f in range(kat):
        val_idx = set(range(f, n, kat))
        Xa = [X[i] for i in range(n) if i not in val_idx]
        ya = [y[i] for i in range(n) if i not in val_idx]
        Xv = [X[i] for i in sorted(val_idx)]
        yv = [y[i] for i in sorted(val_idx)]
        toplam += dogruluk(Xa, ya, Xv, yv, k)
    return toplam / kat
sonuc = {k: cv_dogruluk(X_tr, y_tr, k) for k in [1, 3, 5, 11, 21, 31, 51, 101]}
for k, s in sonuc.items():
    print(f"   k={k:3d}  CV doğruluk={s:.4f}")
k_en_iyi = max(sonuc, key=sonuc.get)
print(f"   seçilen k={k_en_iyi}, test doğruluğu={dogruluk(X_tr, y_tr, X_te, y_te, k_en_iyi):.4f}")

# ---------- 3) Ölçekleme: ikinci özellik başka birimde (x1000) ----------
print("\n3) Ölçekleme tuzağı (k=21)")
olcekle = lambda X: [[x[0], 1000 * x[1]] for x in X]
Xtr_b, Xte_b = olcekle(X_tr), olcekle(X_te)
print(f"   ham özellikler         : {dogruluk(X_tr, y_tr, X_te, y_te, 21):.4f}")
print(f"   x2 * 1000              : {dogruluk(Xtr_b, y_tr, Xte_b, y_te, 21):.4f}")
print(f"   (yalnız x2'nin Bayes doğruluğu: {1 - Phi(-0.75):.4f})")
ort, std = standartlastir_fit(Xtr_b)          # yalnızca eğitimden öğren!
Xtr_s = standartlastir_uygula(Xtr_b, ort, std)
Xte_s = standartlastir_uygula(Xte_b, ort, std)
print(f"   x2 * 1000 + standartlaştırma: {dogruluk(Xtr_s, y_tr, Xte_s, y_te, 21):.4f}")

# ---------- 4) Boyut laneti (a): bilgisiz özellik eklemek ----------
print("\n4) Bilgisiz gürültü boyutları eklemek (k=21)")
for D in [0, 2, 8, 32, 128]:
    r = random.Random(7)
    Xa, ya = veri_uret(400, r, D)
    Xb, yb = veri_uret(1000, r, D)
    print(f"   toplam boyut {2 + D:4d}: test doğruluğu {dogruluk(Xa, ya, Xb, yb, 21):.4f}")

# ---------- 5) Boyut laneti (b): uzaklıkların yoğunlaşması ----------
print("\n5) [0,1]^d içinde 500 rastgele noktanın bir sorguya uzaklıkları")
print("     d   en yakın   en uzak   (uzak-yakın)/yakın")
for d in [1, 2, 10, 100, 1000]:
    r = random.Random(1)
    P = [[r.random() for _ in range(d)] for _ in range(500)]
    q = [r.random() for _ in range(d)]
    dist = [math.sqrt(kare_uzaklik(p, q)) for p in P]
    print(f"  {d:4d}   {min(dist):8.4f}  {max(dist):8.4f}   {(max(dist) - min(dist)) / min(dist):10.3f}")

# ---------- 6) Komşuluğun "yerel" olması için gereken kenar uzunluğu ----------
print("\n6) Verinin %1'ini içeren alt küpün kenar uzunluğu: 0.01**(1/d)")
for d in [1, 2, 3, 10, 100]:
    print(f"   d={d:3d}: {0.01 ** (1 / d):.3f}")
```

Çıktı (Python 3, `random` tohumları sabit; toplam süre ~15 sn):

```text
Bayes hatası (teorik): 0.1444  -> en iyi olası doğruluk 0.8556

1) k taraması
   k   eğitim   test
   1   1.0000   0.7940
   3   0.8825   0.8315
   5   0.8675   0.8275
  11   0.8475   0.8460
  21   0.8500   0.8530
  51   0.8450   0.8555
 101   0.8450   0.8560
 201   0.8475   0.8585
   1-NN için Cover–Hart üst sınırı (n→∞): 2R*(1-R*) = 0.2471 hata

1b) Eğri (dairesel) sınır, en iyi olası doğruluk 0.90
   k   eğitim   test
   1   1.0000   0.7905
   3   0.8750   0.8525
  11   0.8650   0.8615
  21   0.8675   0.8645
  51   0.8525   0.8545
 101   0.8400   0.8360
 201   0.7775   0.7855

2) 5-katlı CV ile k seçimi (yalnızca eğitim verisi)
   k=  1  CV doğruluk=0.7750
   k=  3  CV doğruluk=0.8100
   k=  5  CV doğruluk=0.8175
   k= 11  CV doğruluk=0.8225
   k= 21  CV doğruluk=0.8300
   k= 31  CV doğruluk=0.8525
   k= 51  CV doğruluk=0.8425
   k=101  CV doğruluk=0.8475
   seçilen k=31, test doğruluğu=0.8545

3) Ölçekleme tuzağı (k=21)
   ham özellikler         : 0.8530
   x2 * 1000              : 0.7725
   (yalnız x2'nin Bayes doğruluğu: 0.7734)
   x2 * 1000 + standartlaştırma: 0.8520

4) Bilgisiz gürültü boyutları eklemek (k=21)
   toplam boyut    2: test doğruluğu 0.8570
   toplam boyut    4: test doğruluğu 0.8520
   toplam boyut   10: test doğruluğu 0.8480
   toplam boyut   34: test doğruluğu 0.7900
   toplam boyut  130: test doğruluğu 0.7340

5) [0,1]^d içinde 500 rastgele noktanın bir sorguya uzaklıkları
     d   en yakın   en uzak   (uzak-yakın)/yakın
     1     0.0008    0.5009      629.946
     2     0.0318    0.9854       30.018
    10     0.6455    1.9656        2.045
   100     3.2768    4.4951        0.372
  1000    12.1948   13.6267        0.117

6) Verinin %1'ini içeren alt küpün kenar uzunluğu: 0.01**(1/d)
   d=  1: 0.010
   d=  2: 0.100
   d=  3: 0.215
   d= 10: 0.631
   d=100: 0.955
```

## 5. Sonuçları Okumak

### 5.1 $k$ taraması: ezber, gürültü ve düzleştirme

- **$k = 1$:** eğitim doğruluğu **1.0000**, test doğruluğu **0.7940**. Eğitim doğruluğu her zaman %100'dür, çünkü her eğitim noktasının en yakın komşusu kendisidir. Bu sayı modelin kalitesi hakkında **hiçbir şey söylemez.** Test hatası $0.206$, Cover–Hart sınırının ($0.2471$) altında: 400 örnekle bile sınır tutuyor.
- **$k$ büyüdükçe** test doğruluğu Bayes sınırına (0.8556) yaklaşıyor: $k = 51$'de 0.8555, $k = 101$'de 0.8560. Buradaki gerçek sınır **düz bir doğru** olduğu için büyük $k$'nın düzleştirmesi zarar vermiyor.
- $k = 201$'deki **0.8585** Bayes sınırını geçmiş gibi görünüyor ama bu bir ölçüm gürültüsü: 2000 test örneğinde doğruluğun standart hatası $\sqrt{0.144 \cdot 0.856 / 2000} \approx 0.008$. Sınır **beklenen** doğruluk içindir, sonlu bir test kümesindeki tek bir ölçüm için değil.

**Bölüm 1b** madalyonun öbür yüzü: sınır bir **daire** ve etiketlerin %10'u ters çevrili (en iyi olası doğruluk 0.90). Burada en iyi test doğruluğu $k = 21$'de (0.8645); $k = 201$'de 0.7855'e düşüyor. Eğitim kümesinin yarısı kadar komşuya bakan bir model, dairenin içi ile dışını birbirine karıştırır: **büyük $k$ = yüksek yanlılık.** En iyi $k$, verinin yapısına bağlıdır; bu yüzden onu çapraz doğrulamayla seçeriz.

### 5.2 Çapraz doğrulama ile $k$ seçimi

5-katlı CV, yalnızca eğitim verisini kullanarak $k = 31$'i seçti; test doğruluğu **0.8545**, Bayes sınırına 0.001 uzaklıkta. CV eğrisinin kendisi de gürültülü ($k = 21$: 0.830, $k = 31$: 0.8525, $k = 51$: 0.8425): 80'er noktalık doğrulama katlarında 0.01–0.02'lik farklar anlamlı değildir. Pratik kural: CV skoru en iyiye çok yakın olan $k$'lar arasından **daha büyük (daha basit)** olanı seçmek genelde daha sağlamdır. Test kümesine bakarak $k$ seçmek ise [veri sızıntısıdır](2026-11-18-veri-sizintisi-data-leakage.md).

### 5.3 Ölçekleme tuzağı: birimler modeli değiştirir

İkinci özelliği 1000 ile çarpmak (ör. aynı uzunluğu metre yerine milimetre ile yazmak) **hiçbir bilgiyi yok etmez**, ama doğruluk 0.8530'dan **0.7725**'e düşüyor. Neden?

$$
d^2 = (x_1 - x_1')^2 + 10^6\,(x_2 - x_2')^2
$$

İkinci terim birinciyi tamamen ezer; k-NN artık yalnızca $x_2$'ye bakan bir model olur. Gerçekten de çıktı, **yalnızca $x_2$ kullanan en iyi sınıflandırıcının** doğruluğuyla ($1 - \Phi(-0.75) = 0.7734$) neredeyse birebir aynı. Standartlaştırma (her özelliği eğitim ortalaması ve standart sapmasıyla $z$-skora çevirmek) doğruluğu **0.8520**'ye geri getiriyor.

İki kritik nokta:

- Ortalama ve standart sapma **yalnızca eğitim kümesinden** hesaplandı (`standartlastir_fit(Xtr_b)`), test kümesine aynı dönüşüm uygulandı. Tüm veriyle fit etmek sızıntıdır.
- Standartlaştırma her özelliği **eşit önemli** sayar. Gerçekten önemsiz bir özelliği standartlaştırmak onun gürültüsünü büyütür (bkz. 5.4). Ölçekleme bir varsayımdır; özellik seçimi ondan ayrı bir iştir.

### 5.4 Boyut laneti (1): bilgisiz özellikler

İki bilgili özelliğe saf gürültü (bilgisiz) özellikler ekledikçe:

| Toplam boyut | 2 | 4 | 10 | 34 | 130 |
|---|---|---|---|---|---|
| Test doğruluğu ($k=21$) | 0.857 | 0.852 | 0.848 | **0.790** | **0.734** |

Her gürültü boyutu, uzaklığa ortalama $2\sigma^2 = 2$ büyüklüğünde rastgele bir katkı ekler; 128 gürültü boyutunda bu toplam ~256 olur ve iki bilgili boyutun katkısını (sınıflar arasında ~$4.5$) boğar. **Ağaç tabanlı modeller** veya **lojistik regresyon** bilgisiz özelliğe düşük ağırlık vererek onu "görmezden gelebilir"; k-NN'de böyle bir mekanizma yoktur, her özellik uzaklığa eşit katılır. Bu yüzden k-NN'den önce özellik seçimi veya [PCA](2026-11-24-pca-sifirdan-guc-yinelemesi-ve-olcekleme.md) gibi boyut indirgeme çoğu zaman şarttır.

### 5.5 Boyut laneti (2): uzaklıkların yoğunlaşması

Birim küpte 500 düzgün dağılımlı nokta ve bir sorgu:

- $d = 2$'de en uzak nokta en yakından **30 kat** uzak.
- $d = 1000$'de en yakın 12.19, en uzak 13.63: fark yalnızca **%12**.

Boyut arttıkça tüm uzaklıklar ortalamaları $\sqrt{d/6}$ etrafında toplanır ve göreli farkları $\sim 1/\sqrt d$ hızında sıfıra gider. Herkes herkese "eşit uzaksa" en yakın komşunun özel bir anlamı kalmaz. (Bu, verinin **gerçekten** $d$ boyuta yayıldığı durum içindir. Görüntüler gibi verilerde piksel sayısı büyük olsa da veri çoğu zaman çok daha düşük boyutlu bir yüzeyin üzerindedir; k-NN'nin orada hâlâ işe yaraması bundandır.)

### 5.6 Boyut laneti (3): "yakın" artık yerel değil

Verinin %1'ini kapsayan bir alt küpün kenarı $0.01^{1/d}$'dir: $d = 10$'da **0.63**, $d = 100$'de **0.955**. Yani 10 boyutta "en yakın %1" komşuyu toplamak için her eksende aralığın %63'ünü taramanız gerekir; komşuluk artık yerel değildir. Aynı yerelliği korumak için gereken örnek sayısı boyutla **üstel** büyür.

## 6. Hesaplama Maliyeti

| Aşama | Maliyet | Not |
|---|---|---|
| Eğitim | $O(1)$ (veriyi saklamak) | "Tembel öğrenici" (*lazy learner*) |
| Bir tahmin (kaba kuvvet) | $O(n \cdot d)$ | Bu notta 400 × 2000 tahmin için ~0.8 milyon uzaklık |
| KD-ağacı / Ball-ağacı | Düşük $d$'de ~$O(\log n)$ | $d \gtrsim 20$'de kaba kuvvete yaklaşır (boyut laneti burada da!) |
| Yaklaşık en yakın komşu (HNSW, FAISS vb.) | Alt-doğrusal | Kesinlikten biraz feda eder; gömme (*embedding*) aramasında standart |

Son satır güncel bir bağlantı: Transformer tabanlı sistemlerde metinleri vektöre çevirip "en benzer belgeleri getirmek" (ör. RAG) özünde bir k-NN aramasıdır; burada genellikle Öklid yerine **kosinüs benzerliği** kullanılır.

## 7. Kütüphane Karşılığı

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV

model = make_pipeline(StandardScaler(), KNeighborsClassifier())
arama = GridSearchCV(model, {"kneighborsclassifier__n_neighbors": [1, 3, 5, 11, 21, 31, 51, 101],
                            "kneighborsclassifier__weights": ["uniform", "distance"]}, cv=5)
arama.fit(X_tr, y_tr)
print(arama.best_params_, arama.score(X_te, y_te))
```

| Bu not | scikit-learn | Dikkat |
|---|---|---|
| `knn_tahmin(..., k)` | `KNeighborsClassifier(n_neighbors=k)` | Varsayılan `n_neighbors=5` |
| Öklid uzaklığı | `metric="minkowski", p=2` (varsayılan) | `p=1` Manhattan; metin vektörlerinde `metric="cosine"` |
| Çoğunluk oyu | `weights="uniform"` | `weights="distance"` ile $1/d$ ağırlık |
| `standartlastir_fit` + `_uygula` | `StandardScaler` **Pipeline içinde** | Pipeline, CV'de her katta ölçekleyiciyi yalnızca o katın eğitim kısmına fit eder |
| Regresyon (komşu ortalaması) | `KNeighborsRegressor` | Eğitim aralığı dışında tahmin sabit kalır (dışdeğerleme yapamaz) |

## 8. Sık Yapılan Hatalar

| Hata | Belirtisi | Çözüm |
|---|---|---|
| Özellikleri ölçeklemeden k-NN kullanmak | Büyük sayılı tek bir özellik (gelir, mm) modeli domine eder | `StandardScaler` / `MinMaxScaler`; Bölüm 5.3 |
| Ölçekleyiciyi tüm veriye fit etmek | CV skoru gerçekte olduğundan iyi | Ölçekleyiciyi `Pipeline` içine koyun |
| $k = 1$'in eğitim doğruluğuna (%100) bakmak | "Mükemmel model" yanılgısı | Her zaman ayrı doğrulama/test veya CV kullanın |
| $k$'yı test kümesine bakarak seçmek | Raporlanan doğruluk iyimser | $k$'yı CV ile seçin, testi en sona saklayın |
| İkili problemde çift $k$ | Beraberliklerde keyfi tahmin | Tek $k$ seçin veya `weights="distance"` kullanın |
| Çok sayıda ilgisiz özelliği olduğu gibi vermek | Boyut arttıkça doğruluk düşer | Özellik seçimi, PCA, alan bilgisi; Bölüm 5.4 |
| Kategorik değişkeni 0, 1, 2, … diye kodlamak | "Kırmızı (0)" ile "mavi (2)" arası, "yeşil (1)"den uzak sayılır | One-hot kodlama veya kategoriye uygun uzaklık (Hamming, Gower) |
| Dengesiz sınıflarda büyük $k$ | Azınlık sınıfı neredeyse hiç tahmin edilmez | Ağırlıklı oy, olasılık eşiğini ayarlama; [dengesiz veri notu](2026-11-17-dengesiz-veride-dogru-metrik-secimi.md) |
| Büyük veride kaba kuvvet tahmin | Tahmin saniyeler/dakikalar sürer | KD/Ball-ağacı (düşük $d$), yaklaşık komşu kütüphaneleri (yüksek $d$) |

## 9. Alıştırma

**a)** Tek boyutlu eğitim verisi: $x = 1, 2, 4, 5, 6$; sınıflar sırasıyla $0, 0, 1, 1, 0$. Sorgu $x = 3.4$ için $k = 1, 3, 5$ tahminlerini bulun.

**b)** Müşteri verisinde iki özellik var: yaş (20–70 aralığında) ve aylık gelir (5 000–100 000 TL aralığında). Sorgu müşterisi A = (30 yaş, 20 000 TL). Aday komşular: B = (60, 21 000), C = (31, 40 000). Ölçeklemeden Öklid uzaklığına göre A'ya hangisi daha yakın? Her özelliği min–max ölçekleyince (yaşı 50'ye, geliri 95 000'e bölerek) sonuç ne olur? Hangisi sezgiye daha uygun?

**c)** $n$ örnekli, %70'i sınıf 0 olan bir eğitim kümesinde $k = n$ seçilirse model ne yapar? Bu modelin doğruluğu neye eşittir ve neden faydalı bir referans noktasıdır?

**d)** 10 boyutlu birim küpte düzgün dağılmış veride, verinin %10'unu kapsayan alt küpün kenar uzunluğu nedir? Bu, k-NN için ne anlama gelir?

<details>
<summary><b>Çözüm</b></summary>

**a)** Uzaklıklar: $|3.4 - 1| = 2.4$, $|3.4 - 2| = 1.4$, $|3.4 - 4| = 0.6$, $|3.4 - 5| = 1.6$, $|3.4 - 6| = 2.6$. Sıra: 4 (1), 2 (0), 5 (1), 1 (0), 6 (0).
$k = 1$ → **1**. $k = 3$ → oylar $1, 0, 1$ → **1**. $k = 5$ → oylar $1, 0, 1, 0, 0$ → **0** (tüm veride çoğunluk sınıf 0).

**b)** Ölçeksiz: $d(A,B) = \sqrt{30^2 + 1000^2} \approx 1000.4$, $d(A,C) = \sqrt{1^2 + 20000^2} \approx 20000$ → **B** daha yakın, oysa B'nin yaşı 30 yıl farklı; gelirdeki 1 000 TL'lik fark yaştaki her farkı bastırıyor.
Min–max ölçekli: $d(A,B) = \sqrt{(30/50)^2 + (1000/95000)^2} \approx 0.600$, $d(A,C) = \sqrt{(1/50)^2 + (20000/95000)^2} \approx 0.211$ → **C** daha yakın. Hangisinin "doğru" olduğu probleme bağlıdır, ama ölçekli sürümde iki özellik de söz sahibidir; ölçeksiz sürümde sonucu yalnızca birimlerin seçimi belirler.

**c)** Her sorgunun komşuları tüm eğitim kümesidir; model her zaman **çoğunluk sınıfını (0)** tahmin eder. Beklenen doğruluk sınıf oranıdır: ~**%70**. Bu, "hiçbir şey öğrenmeyen" sınıflandırıcıdır (sklearn'de `DummyClassifier(strategy="most_frequent")`); bir modelin doğruluğu bu değerin belirgin üstünde değilse işe yarar bir şey öğrenmemiştir. Dengesiz veride "%70 doğruluk" bu yüzden etkileyici değildir.

**d)** $0.1^{1/10} \approx 0.794$. Verinin %10'unu toplamak için her eksende aralığın ~%79'unu taramak gerekir; "komşular" sorgudan hiç de yakın değildir. k-NN'nin yerel ortalama varsayımı bozulur; ya çok daha fazla veri ya da daha düşük boyutlu bir temsil (özellik seçimi, PCA) gerekir.

</details>

## 10. Özet

- k-NN'nin eğitimi yoktur; tahmin = en yakın $k$ eğitim örneğinin oyu (sınıflandırma) veya ortalaması (regresyon).
- **$k$ küçük → düşük yanlılık, yüksek varyans** ($k = 1$: eğitimde %100, testte 0.794); **$k$ büyük → düzleştirme**, eğri sınırlarda yanlılık ($k = 201$: daire probleminde 0.786). $k$'yı çapraz doğrulamayla seçin; CV burada Bayes sınırına 0.001 yaklaşan $k = 31$'i buldu.
- Yeterli veriyle 1-NN bile Bayes hatasının en fazla iki katı hata yapar (Cover–Hart); bu notta $0.206 < 0.247$.
- **Ölçekleme zorunludur:** bir özelliği 1000 ile çarpmak doğruluğu 0.853'ten 0.773'e düşürdü ve modeli tek özellikli bir modele çevirdi. Ölçekleyiciyi yalnızca eğitim verisine fit edin.
- **Boyut laneti:** bilgisiz özellikler k-NN'yi hızla bozar (2 → 130 boyutta 0.857 → 0.734), yüksek boyutta uzaklıklar birbirine yaklaşır (1000 boyutta en uzak/en yakın farkı %12) ve "yakın" komşular yerel olmaktan çıkar.
