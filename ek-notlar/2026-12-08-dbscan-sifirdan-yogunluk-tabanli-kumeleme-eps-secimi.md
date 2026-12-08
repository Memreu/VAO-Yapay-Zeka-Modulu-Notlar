# DBSCAN'i Sıfırdan Yazmak: Yoğunluk Tabanlı Kümeleme, k-Mesafe Grafiğiyle eps Seçimi ve Tek eps'in Yetmediği Yer

> **Bağlantılı olduğu dersler:** Ders 2 – Denetimsiz Öğrenme · Ders 3 – K-Means ve Parsing · Ders 5 – Müşteri Segmentasyonu · Ek not 2026-11-18 (K-Means'te Küme Sayısı), Ek not 2026-12-05 (Gauss Karışım Modeli), Ek not 2026-12-07 (k-NN ve Ölçekleme)
> **Seviye:** Başlangıç–Orta · **Gereksinim:** Sadece standart Python (ek kütüphane yok, Python 3.8+)

## 1. Neden Ayrı Bir Not?

K-Means notunun "sık hatalar" bölümü şöyle bitiyordu: *"Hilal, halka gibi şekillerde veya çok farklı yoğunluktaki kümelerde K-Means yanıltıcı olur; DBSCAN gibi yöntemler denenmelidir."* Bu not o cümlenin açılımıdır.

K-Means ve GMM, her kümenin bir **merkez** etrafında toplandığını varsayar. DBSCAN (*Density-Based Spatial Clustering of Applications with Noise*, Ester ve ark. 1996) ise başka bir soru sorar: **"Bu nokta kalabalık bir mahallede mi?"** Kalabalık mahalleler birbirine değiyorsa aynı kümedir; hiçbir kalabalığa ait olmayan noktalar **gürültüdür**. Bunun üç sonucu vardır:

1. **Küme sayısını önceden vermezsiniz**; veri söyler.
2. **Kümeler her şekilde olabilir** (hilal, halka, yılan).
3. **Aykırı değerler bir kümeye zorla atanmaz**, `-1` etiketiyle ayrılır.

Bedeli ise iki parametredir (`eps`, `min_pts`) ve bunlardan biri, yani `eps`, **tüm veri için tek bir yoğunluk eşiği** demektir. Bu notta algoritmayı kütüphanesiz yazıp hem güçlü hem zayıf yanını sayılarla göreceğiz.

## 2. Tanımlar

İki parametre: yarıçap $\varepsilon$ (`eps`) ve en az nokta sayısı $\text{minPts}$ (`min_pts`).

- **$\varepsilon$-komşuluk:** $N_\varepsilon(p) = \{q : d(p, q) \le \varepsilon\}$. **Noktanın kendisi de dahildir** (sklearn'deki `min_samples` da böyle sayar).
- **Çekirdek nokta** (*core*): $|N_\varepsilon(p)| \ge \text{minPts}$. Kalabalığın içindedir.
- **Sınır noktası** (*border*): kendisi çekirdek değil ama bir çekirdek noktanın $\varepsilon$-komşuluğunda. Kalabalığın kenarındadır.
- **Gürültü** (*noise*): ne çekirdek ne sınır.
- **Yoğunluk-erişilebilirlik:** $q$, $p$'den erişilebilirdir eğer $p = p_0, p_1, \dots, p_m = q$ zinciri varsa ve $p_0, \dots, p_{m-1}$ hepsi çekirdekse ve her adım $\le \varepsilon$ ise. **Zincir yalnızca çekirdek noktalar üzerinden ilerler**; sınır noktası zinciri sonlandırır.
- **Küme:** birbirinden erişilebilen çekirdek noktaların oluşturduğu en büyük küme + onlara bitişik sınır noktaları.

Başka bir deyişle: çekirdek noktaları "aralarındaki uzaklık $\le \varepsilon$ ise kenar var" kuralıyla bir grafa bağlayın; bu grafın **bağlı bileşenleri** kümelerdir. Sınır noktaları en yakın bileşene yapışır, gerisi gürültüdür.

## 3. Algoritma

```
her ziyaret edilmemiş p için:
    N = komşular(p, eps)
    |N| < min_pts ise: p'yi (şimdilik) GÜRÜLTÜ işaretle, devam et
    yeni küme C aç, p'yi C'ye koy
    kuyruk = N
    kuyruk boşalana kadar q al:
        q GÜRÜLTÜ ise: q'yu C'ye al (aslında sınır noktasıymış)
        q zaten etiketliyse: atla
        q'yu C'ye koy
        komşular(q) ≥ min_pts ise: q çekirdektir, komşularını kuyruğa ekle
```

Kilit ayrıntı **"şimdilik gürültü"**dür: bir nokta ilk bakışta çekirdek olmadığı için gürültü sayılabilir, sonra bir çekirdeğin genişlemesi sırasında ona ulaşılırsa sınır noktası olarak kümeye alınır. Bu yüzden gürültü etiketi ancak algoritma bittiğinde kesinleşir.

**Karmaşıklık:** Her nokta için bir komşuluk sorgusu yapılır. Kaba kuvvetle $O(n^2)$ uzaklık; KD-ağacı veya Ball-ağacıyla düşük boyutta yaklaşık $O(n \log n)$. Bellek $O(n)$ (sklearn bazı ayarlarda tüm komşuluk listelerini tutar, bu yüzden büyük ve yoğun veride bellek sorun olabilir).

## 4. Elle Bir Örnek

$\varepsilon = 1.5$, $\text{minPts} = 3$. Noktalar ve $|N_\varepsilon|$ (kendisi dahil):

| Nokta | Koordinat | $\varepsilon$ içindeki komşular | $\lvert N\rvert$ | Tür | Küme |
|---|---|---|---|---|---|
| $P_0$ | (0, 0) | $P_1$ (1), $P_2$ (1), $P_3$ ($\sqrt2 \approx 1.41$) | 4 | çekirdek | 0 |
| $P_1$ | (1, 0) | $P_0, P_2, P_3, P_4$ ($\sqrt2$) | 5 | çekirdek | 0 |
| $P_2$ | (0, 1) | $P_0, P_1, P_3$ | 4 | çekirdek | 0 |
| $P_3$ | (1, 1) | $P_0, P_1, P_2, P_4$ | 5 | çekirdek | 0 |
| $P_4$ | (2, 1) | $P_1, P_3, P_8$ (1.2) | 4 | çekirdek | 0 |
| $P_5$ | (5, 5) | $P_6$ (1), $P_7$ (1) | 3 | çekirdek | 1 |
| $P_6$ | (5, 6) | $P_5, P_7$ ($\sqrt2$) | 3 | çekirdek | 1 |
| $P_7$ | (6, 5) | $P_5, P_6$ | 3 | çekirdek | 1 |
| $P_8$ | (3.2, 1) | $P_4$ | 2 | **sınır** | 0 |
| $P_9$ | (9, 0) | — | 1 | **gürültü** | −1 |

Dikkat edilecek iki şey:

- $P_8$'in yalnızca bir komşusu var, kendisi çekirdek olamaz. Ama o komşu ($P_4$) çekirdek olduğu için $P_8$ kümeye **sınır noktası** olarak girer. $P_8$'in ötesine zincir uzamaz.
- $\{P_5, P_6, P_7\}$ yalnızca 3 nokta; $\text{minPts} = 3$ olduğu için hepsi çekirdek ve ayrı bir küme oluşturuyorlar. $\text{minPts} = 4$ olsaydı ne olurdu? (Alıştırma a.)

## 5. Çalışan Örnek (Kütüphanesiz)

Deney verisi: klasik **iki hilal** (*two moons*), her biri 200 nokta, $\sigma = 0.08$ Gauss gürültüsüyle; üstüne $[-1.5, 2.5] \times [-1, 1.5]$ dikdörtgenine düzgün dağılmış **30 aykırı nokta** (gerçek etiketi −1). Karşılaştırma ölçütü **Düzeltilmiş Rand İndeksi (ARI)**: iki etiketlemenin ne kadar uyuştuğunu ölçer; 1 = birebir aynı bölümleme, ≈0 = rastgele düzeyde uyum. Etiketlerin adları önemli değildir (küme 0 ile küme 1'in yer değiştirmesi ARI'yi değiştirmez). Bu notta **gürültü (−1) de ayrı bir grup** olarak sayılıyor.

```python
import math
import random
from collections import Counter, deque

GURULTU, ZIYARET_EDILMEDI = -1, None

# ---------- DBSCAN ----------
def komsular(X, i, eps):
    # i noktasının eps-komşuluğu (kendisi dahil)
    xi = X[i]
    eps2 = eps * eps
    return [j for j, xj in enumerate(X)
            if (xi[0] - xj[0]) ** 2 + (xi[1] - xj[1]) ** 2 <= eps2]

def dbscan(X, eps, min_pts, sira=None):
    n = len(X)
    etiket = [ZIYARET_EDILMEDI] * n
    cekirdek = [False] * n
    kume = -1
    for i in (sira if sira is not None else range(n)):
        if etiket[i] is not ZIYARET_EDILMEDI:
            continue
        N = komsular(X, i, eps)
        if len(N) < min_pts:          # çekirdek değil: şimdilik gürültü
            etiket[i] = GURULTU
            continue
        kume += 1                     # yeni küme başlat
        etiket[i] = kume
        cekirdek[i] = True
        kuyruk = deque(N)
        while kuyruk:                 # genişlet (BFS)
            j = kuyruk.popleft()
            if etiket[j] == GURULTU:  # gürültü sanılan nokta aslında sınır noktası
                etiket[j] = kume
            if etiket[j] is not ZIYARET_EDILMEDI:
                continue
            etiket[j] = kume
            Nj = komsular(X, j, eps)
            if len(Nj) >= min_pts:    # j de çekirdekse komşularını da kuyruğa ekle
                cekirdek[j] = True
                kuyruk.extend(Nj)
    return etiket, cekirdek

# ---------- K-Means (karşılaştırma için) ----------
def kmeans(X, k, rng, iter_say=100):
    merkez = [list(p) for p in rng.sample(X, k)]
    for _ in range(iter_say):
        et = [min(range(k), key=lambda c: (x[0]-merkez[c][0])**2 + (x[1]-merkez[c][1])**2) for x in X]
        yeni = []
        for c in range(k):
            uye = [x for x, e in zip(X, et) if e == c]
            yeni.append([sum(p[0] for p in uye)/len(uye), sum(p[1] for p in uye)/len(uye)] if uye else merkez[c])
        if yeni == merkez:
            break
        merkez = yeni
    return et

# ---------- Düzeltilmiş Rand İndeksi (ARI) ----------
def c2(m):
    return m * (m - 1) / 2

def ari(a, b):
    n = len(a)
    tablo = Counter(zip(a, b))
    sa, sb = Counter(a), Counter(b)
    toplam = sum(c2(v) for v in tablo.values())
    A = sum(c2(v) for v in sa.values())
    B = sum(c2(v) for v in sb.values())
    beklenen = A * B / c2(n)
    en_buyuk = (A + B) / 2
    return (toplam - beklenen) / (en_buyuk - beklenen)

# ---------- Veri: iki hilal + gürültü ----------
def hilaller(n, rng, gurultu=0.08):
    X, y = [], []
    for i in range(n):
        t = rng.uniform(0, math.pi)
        if i % 2 == 0:
            x = [math.cos(t), math.sin(t)]
        else:
            x = [1 - math.cos(t), 0.5 - math.sin(t)]
        X.append([x[0] + rng.gauss(0, gurultu), x[1] + rng.gauss(0, gurultu)])
        y.append(i % 2)
    return X, y

def ozet(et):
    kumeler = len(set(e for e in et if e != GURULTU))
    gurultu = sum(e == GURULTU for e in et) / len(et)
    return kumeler, gurultu

# ---------- 0) Elle örnek ----------
print("0) Elle örnek (eps=1.5, min_pts=3)")
P = [[0,0],[1,0],[0,1],[1,1],[2,1],[5,5],[5,6],[6,5],[3.2,1],[9,0]]
et, ck = dbscan(P, 1.5, 3)
for i, (p, e, c) in enumerate(zip(P, et, ck)):
    tur = "çekirdek" if c else ("gürültü" if e == GURULTU else "sınır")
    print(f"   P{i}={p}  |N|={len(komsular(P, i, 1.5))}  etiket={e:2d}  {tur}")

rng = random.Random(0)
X, y = hilaller(400, rng)
# 30 düzgün dağılmış gürültü noktası ekle (gerçek etiketi -1)
for _ in range(30):
    X.append([rng.uniform(-1.5, 2.5), rng.uniform(-1.0, 1.5)])
    y.append(-1)

# ---------- 1) K-Means vs DBSCAN ----------
print("\n1) İki hilal + %7 gürültü (n=430)")
for tohum in range(3):
    et_km = kmeans(X, 2, random.Random(tohum))
    print(f"   K-Means (k=2, tohum={tohum}) ARI = {ari(y, et_km):.3f}")
et_db, ck_db = dbscan(X, 0.2, 5)
k_, g_ = ozet(et_db)
print(f"   DBSCAN (eps=0.2, min_pts=5): {k_} küme, gürültü oranı {g_:.3f}, ARI = {ari(y, et_db):.3f}")
gercek_gurultu = [i for i, t in enumerate(y) if t == -1]
yakalanan = sum(et_db[i] == GURULTU for i in gercek_gurultu)
print(f"   Eklenen 30 gürültü noktasından {yakalanan} tanesi gürültü olarak işaretlendi")

# ---------- 2) k-mesafe grafiği ile eps seçimi ----------
print("\n2) k-mesafe (k = min_pts - 1 = 4) dağılımı")
def k_mesafe(X, k):
    d = []
    for i, xi in enumerate(X):
        uz = sorted(math.dist(xi, xj) for j, xj in enumerate(X) if j != i)
        d.append(uz[k - 1])
    return sorted(d)
km = k_mesafe(X, 4)
for q in [0.50, 0.75, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99]:
    print(f"   yüzdelik %{int(q*100):2d}: {km[int(q * (len(km) - 1))]:.3f}")

# ---------- 3) eps taraması ----------
print("\n3) eps taraması (min_pts=5)")
print("    eps   küme  gürültü   ARI")
for eps in [0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.60]:
    et, _ = dbscan(X, eps, 5)
    k_, g_ = ozet(et)
    print(f"   {eps:.2f}  {k_:4d}   {g_:.3f}   {ari(y, et):.3f}")

# ---------- 4) min_pts taraması ----------
print("\n4) min_pts taraması (eps=0.2)")
print("   min_pts  küme  gürültü   ARI")
for mp in [2, 3, 5, 10, 20, 40]:
    et, _ = dbscan(X, 0.2, mp)
    k_, g_ = ozet(et)
    print(f"   {mp:6d}   {k_:4d}   {g_:.3f}   {ari(y, et):.3f}")

# ---------- 5) Farklı yoğunluklar: tek eps yetmez ----------
print("\n5) Farklı yoğunluk: birbirine yakın iki sıkı küme (std 0.08, merkezler 0.6 aralıklı)")
print("   + uzakta seyrek bir küme (std 0.6), her biri 150 nokta")
r = random.Random(1)
Xv, yv = [], []
for etiket_, (mx, my, s) in enumerate([(0, 0, 0.08), (0.6, 0, 0.08), (4, 0, 0.6)]):
    for _ in range(150):
        Xv.append([r.gauss(mx, s), r.gauss(my, s)]); yv.append(etiket_)
print("    eps   küme  sıkı_A/B_ayrı  seyrek_gürültü  seyrekteki_küme")
for eps in [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6]:
    et, _ = dbscan(Xv, eps, 5)
    k_, g_ = ozet(et)
    a = Counter(e for e in et[:150] if e != GURULTU).most_common(1)
    b = Counter(e for e in et[150:300] if e != GURULTU).most_common(1)
    ayri = bool(a and b and a[0][0] != b[0][0])
    yg = sum(et[i] == GURULTU for i in range(300, 450)) / 150
    sk = len(set(e for e in et[300:] if e != GURULTU))
    print(f"   {eps:.2f}  {k_:4d}   {'evet' if ayri else 'HAYIR':>8}        {yg:.3f}           {sk}")

# ---------- 6) Sınır noktalarının sıraya bağımlılığı ----------
print("\n6) Sıra bağımlılığı: iki çekirdek arasında kalan sınır noktası")
Q = [[0,0],[0.4,0],[0,0.4],[-0.4,0],[1,0],[2,0],[1.6,0],[2,0.4],[2.4,0]]
for ad, sira in [("soldan sağa", list(range(9))), ("sağdan sola", list(range(8, -1, -1)))]:
    et, ck = dbscan(Q, 0.65, 4, sira)
    grup = "SOL" if et[4] == et[0] else "SAĞ"
    print(f"   {ad}: etiketler {et}  -> Q4=(1,0) {grup} kümeye katıldı, çekirdek mi? {ck[4]}")
```

Çıktı:

```
0) Elle örnek (eps=1.5, min_pts=3)
   P0=[0, 0]  |N|=4  etiket= 0  çekirdek
   P1=[1, 0]  |N|=5  etiket= 0  çekirdek
   P2=[0, 1]  |N|=4  etiket= 0  çekirdek
   P3=[1, 1]  |N|=5  etiket= 0  çekirdek
   P4=[2, 1]  |N|=4  etiket= 0  çekirdek
   P5=[5, 5]  |N|=3  etiket= 1  çekirdek
   P6=[5, 6]  |N|=3  etiket= 1  çekirdek
   P7=[6, 5]  |N|=3  etiket= 1  çekirdek
   P8=[3.2, 1]  |N|=2  etiket= 0  sınır
   P9=[9, 0]  |N|=1  etiket=-1  gürültü

1) İki hilal + %7 gürültü (n=430)
   K-Means (k=2, tohum=0) ARI = 0.232
   K-Means (k=2, tohum=1) ARI = 0.236
   K-Means (k=2, tohum=2) ARI = 0.227
   DBSCAN (eps=0.2, min_pts=5): 2 küme, gürültü oranı 0.044, ARI = 0.947
   Eklenen 30 gürültü noktasından 19 tanesi gürültü olarak işaretlendi

2) k-mesafe (k = min_pts - 1 = 4) dağılımı
   yüzdelik %50: 0.077
   yüzdelik %75: 0.099
   yüzdelik %85: 0.114
   yüzdelik %90: 0.141
   yüzdelik %93: 0.153
   yüzdelik %95: 0.198
   yüzdelik %97: 0.401
   yüzdelik %99: 0.608

3) eps taraması (min_pts=5)
    eps   küme  gürültü   ARI
   0.05    17   0.737   -0.028
   0.08    17   0.247   0.078
   0.10     6   0.107   0.511
   0.15     2   0.047   0.951
   0.20     2   0.044   0.947
   0.25     2   0.040   0.937
   0.30     1   0.037   0.104
   0.40     1   0.026   0.070
   0.60     1   0.000   0.000

4) min_pts taraması (eps=0.2)
   min_pts  küme  gürültü   ARI
        2      4   0.035   0.945
        3      2   0.044   0.947
        5      2   0.044   0.947
       10      2   0.044   0.947
       20      3   0.070   0.714
       40      0   1.000   0.000

5) Farklı yoğunluk: birbirine yakın iki sıkı küme (std 0.08, merkezler 0.6 aralıklı)
   + uzakta seyrek bir küme (std 0.6), her biri 150 nokta
    eps   küme  sıkı_A/B_ayrı  seyrek_gürültü  seyrekteki_küme
   0.05     2       evet        1.000           0
   0.10     5       evet        0.873           3
   0.15     6       evet        0.627           4
   0.20     9       evet        0.300           7
   0.30     2      HAYIR        0.127           1
   0.40     2      HAYIR        0.053           1
   0.60     2      HAYIR        0.000           1

6) Sıra bağımlılığı: iki çekirdek arasında kalan sınır noktası
   soldan sağa: etiketler [0, 0, 0, 0, 0, 1, 1, 1, 1]  -> Q4=(1,0) SOL kümeye katıldı, çekirdek mi? False
   sağdan sola: etiketler [1, 1, 1, 1, 0, 0, 0, 0, 0]  -> Q4=(1,0) SAĞ kümeye katıldı, çekirdek mi? False
```

## 6. Sonuçları Okumak

### 6.1 K-Means hilalleri neden bölemez?

K-Means üç farklı başlangıçta da ARI ≈ 0.23'te kaldı; DBSCAN 0.947'ye ulaştı. K-Means her noktayı **en yakın merkeze** atadığı için kümeler arasındaki sınır her zaman iki merkezin **dik açıortayı**, yani düz bir doğrudur. Hilaller iç içe geçtiği için hiçbir düz doğru onları ayıramaz; K-Means onları aşağı yukarı "sol yarı / sağ yarı" diye ikiye böler. Bu, başlangıç noktası veya iterasyon sayısıyla düzelecek bir sorun değildir: **modelin varsayımı veriye uymuyor.** DBSCAN ise merkez kavramı kullanmaz; hilalin bir ucundan öbür ucuna, aralarındaki uzaklık $\varepsilon$'u geçmeyen çekirdek noktalar zinciriyle ulaşır.

### 6.2 Gürültünün hepsi yakalanmadı, ve bu doğru

Eklenen 30 aykırı noktanın 19'u gürültü işaretlendi. Geri kalan 11'i şans eseri hilallerin üzerine ya da hemen yanına düşmüştür; geometrik olarak gerçekten de kalabalığın içindedirler. DBSCAN'in "gürültü" kavramı **"seyrek bölgede"** demektir, "üretim sürecinde dışarıdan gelmiş" değil. Bu ikisi aynı şey olmayabilir.

### 6.3 eps'i k-mesafe grafiğiyle seçmek

Fikir: her noktanın $k$-ıncı en yakın komşusuna uzaklığını ($k = \text{minPts} - 1$, çünkü nokta kendini de sayıyor) hesaplayıp küçükten büyüğe sıralayın. Kümelerin içindeki noktalar için bu uzaklık küçük ve benzerdir; gürültü noktaları için birden büyür. Grafikteki **dirsek** (*knee*), "kalabalık" ile "seyrek" arasındaki doğal eşiktir.

Bizim verimizde dağılım %50'de 0.077, %90'da 0.141, %95'te 0.198 iken **%97'de 0.401'e sıçrıyor.** Dirsek 0.15–0.20 civarında. eps taraması bunu doğruluyor:

| eps | Durum |
|---|---|
| 0.05–0.08 | Çok küçük: hilaller 17 parçaya bölünüyor, noktaların %25–74'ü gürültü |
| 0.10 | Hâlâ 6 parça, ARI 0.511 |
| **0.15–0.25** | **Doğru bölge:** 2 küme, ARI 0.94–0.95 |
| ≥ 0.30 | Çok büyük: iki hilal birbirine "köprüleniyor", tek küme, ARI ≈ 0.1 |

Kesin eşik verinin kendisine bağlıdır ama örüntü geneldir: küçük eps **parçalar**, büyük eps **birleştirir**, aradaki pencere genellikle k-mesafe dirseğinin hemen etrafındadır. Grafiği kendi verinizde çizin; dirsek belirgin değilse muhtemelen Bölüm 6.5'teki sorun vardır.

### 6.4 min_pts'in etkisi daha yumuşaktır

eps = 0.2'de `min_pts` 3'ten 10'a kadar sonucu hiç değiştirmedi. Çok küçük (2) değer, aykırı noktalardan birbirine yakın düşen ikilileri kendi başına "küme" yaptı (4 küme). Çok büyük değer (20) hilalin seyrek uçlarındaki noktaları çekirdeklikten düşürüp bir hilali ikiye böldü; 40'ta hiç çekirdek nokta kalmadı, her şey gürültü oldu. Pratik kurallar:

- 2 boyutlu veride `min_pts = 4` veya 5 iyi bir başlangıçtır (orijinal makalenin önerisi).
- Daha yüksek boyutta `min_pts ≈ 2·d` yaygın bir kuraldır.
- Gürültülü/büyük veride artırmak, kümeleri daha "katı" yapar.
- `min_pts` değişince eps'i yeniden seçin: k-mesafe grafiğindeki $k$ da değişir.

### 6.5 Tek eps'in yetmediği yer: farklı yoğunluklar

5. deneydeki veri: birbirine çok yakın iki **sıkı** küme (A ve B, $\sigma = 0.08$, merkezler arası 0.6) ve uzakta bir **seyrek** küme ($\sigma = 0.6$). Sonuç:

- $\varepsilon \le 0.2$: A ile B ayrılıyor, **ama** seyrek küme ya tamamen gürültü (eps 0.05) ya da 3–7 parçaya bölünmüş.
- $\varepsilon \ge 0.3$: seyrek küme tek parça, **ama** A ile B birleşiyor.

**Hiçbir eps değeri üç kümeyi birden doğru bulmuyor.** Sebep, eps'in "kalabalık" tanımını tüm uzay için sabitlemesi: A–B arasındaki boşluk seyrek kümenin kendi iç boşluklarından daha dar. Bu durumda çözümler:

- **HDBSCAN** (`sklearn.cluster.HDBSCAN`, sklearn ≥ 1.3): tüm eps değerleri için kümeleri bir hiyerarşide toplar ve en **kararlı** olanları seçer; eps vermeniz gerekmez, yalnızca `min_cluster_size`.
- **OPTICS** (`sklearn.cluster.OPTICS`): noktaları bir "erişilebilirlik sırasına" dizer; farklı yoğunluktaki kümeler bu grafikte farklı derinlikte vadiler olarak görünür.
- Veri açıkça iki rejimden oluşuyorsa, bölgeleri ayırıp her birine ayrı DBSCAN uygulamak.

### 6.6 Sınır noktaları sıraya bağlıdır

6. deneyde $Q_4 = (1, 0)$ noktası iki ayrı kümenin çekirdek noktalarına da $\varepsilon$ uzaklıkta, kendisi ise çekirdek değil. Veriyi soldan sağa gezince sol kümeye, sağdan sola gezince sağ kümeye katıldı. Bu bir hata değil, tanımın sonucudur: **çekirdek noktaların kümeleri ve gürültü kümesi gezinme sırasından bağımsızdır** (çekirdek grafının bağlı bileşenleri sıraya bağlı değildir); **sadece birden fazla kümeye komşu sınır noktaları** sıraya bağlıdır. sklearn'de de durum aynıdır: veri satırlarının sırası karıştırılırsa birkaç sınır noktasının etiketi değişebilir. (Bu yüzden "DBSCAN deterministik değil" demek abartıdır; sadece sınırlarda belirsizdir. DBSCAN* adlı varyant bu belirsizliği sınır noktalarını gürültü sayarak tamamen ortadan kaldırır.)

## 7. sklearn Karşılığı

```python
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import numpy as np

X = np.array(X)                                   # yukarıdaki hilal verisi

# 1) k-mesafe grafiği ile eps seçimi (k = min_samples, çünkü kneighbors noktanın kendisini de döndürür)
nn = NearestNeighbors(n_neighbors=5).fit(X)
mesafe, _ = nn.kneighbors(X)
k_mesafe = np.sort(mesafe[:, -1])                 # plt.plot(k_mesafe) ile dirseğe bakın

# 2) Kümeleme (özellikler farklı birimlerdeyse önce ölçekleyin!)
model = DBSCAN(eps=0.2, min_samples=5)            # min_samples noktanın kendisini de sayar
etiket = model.fit_predict(X)                     # gürültü = -1
cekirdek_idx = model.core_sample_indices_         # çekirdek noktaların indisleri

# Ölçeklemeli pipeline (farklı birimli tablo verisi için)
pipe = make_pipeline(StandardScaler(), DBSCAN(eps=0.5, min_samples=5))
```

Notlar:

- `DBSCAN`'in **`predict` metodu yoktur**: yeni bir nokta geldiğinde kümeleri yeniden hesaplamanız ya da kendi atama kuralınızı yazmanız gerekir (Alıştırma c).
- `metric` parametresiyle Öklid dışı uzaklıklar (ör. `"cosine"`, `"haversine"`, önceden hesaplanmış `"precomputed"` matris) kullanılabilir. Coğrafi koordinatlarda `metric="haversine"` ile eps radyan cinsindendir (`eps = km / 6371`).
- Bu nottaki kütüphanesiz sürüm, sklearn ile aynı tanımları kullanır (komşuluk $d \le \varepsilon$, nokta kendini de sayar); bu yüzden aynı parametrelerde çekirdek/gürültü ayrımı aynı olmalıdır. Farklılık yalnızca küme numaralarında ve sıraya bağlı sınır noktalarında beklenir.

## 8. Sık Yapılan Hatalar

| Hata | Belirti | Çözüm |
|---|---|---|
| Ölçeklemeden DBSCAN | eps tek bir özelliğin birimine göre seçilir; diğer özellikler etkisiz kalır | `StandardScaler` vb.; [k-NN notu](2026-12-07-k-en-yakin-komsu-sifirdan-k-secimi-olcekleme-boyut-laneti.md), Bölüm 5.3'teki tuzağın aynısı |
| eps'i "göz kararı" seçmek | Ya her şey tek küme ya her şey gürültü | k-mesafe grafiği; ardından dirsek çevresinde küçük bir tarama |
| `min_pts`'i değiştirip eps'i aynı bırakmak | Kümeler beklenmedik şekilde dağılır | `min_pts` değişirse k-mesafe grafiğini yeniden çizin |
| Farklı yoğunlukta kümelerde tek eps'te ısrar | Seyrek küme gürültüye gider ya da yakın sıkı kümeler birleşir | HDBSCAN / OPTICS (Bölüm 6.5) |
| Yüksek boyutta doğrudan DBSCAN | Uzaklıklar birbirine yaklaşır, k-mesafe grafiğinde dirsek kaybolur | Önce PCA/UMAP ile boyut indirme; [PCA notu](2026-11-24-pca-sifirdan-guc-yinelemesi-ve-olcekleme.md) |
| Gürültü etiketini (−1) bir küme gibi değerlendirmek | "Küme −1'in ortalama geliri" gibi anlamsız raporlar; silhouette skorunun yanıltıcı çıkması | Gürültüyü ayrı ele alın; iç metrikleri yalnızca kümelenmiş noktalarda hesaplayın ve gürültü oranını ayrıca raporlayın |
| ARI/silhouette'i gürültüyü düşünmeden okumak | Bir kümenin tamamı gürültü olsa bile skor yüksek çıkabilir (gürültü "tek grup" sayılır) | Gürültü oranını ve küme sayısını skorla birlikte raporlayın |
| `fit_predict` sonrası yeni noktalar için `predict` aramak | `AttributeError` | Yeni noktayı en yakın çekirdeğe atayan kuralı kendiniz yazın (Alıştırma c) veya yeniden fit edin |
| Büyük veride kaba kuvvet komşuluk | Dakikalar süren ya da bellek taşıran çalışma | `algorithm="kd_tree"/"ball_tree"`, veriyi örneklemek veya HDBSCAN |

## 9. Alıştırma

**a)** Bölüm 4'teki veriyi $\varepsilon = 1.5$, $\text{minPts} = 4$ ile kümeleyin. Hangi noktalar çekirdek, hangileri sınır, hangileri gürültü olur? Kaç küme çıkar?

**b)** "Çekirdek noktaların hangi kümeye düştüğü gezinme sırasından bağımsızdır" iddiasını kısaca gerekçelendirin. Sınır noktaları için aynı şey neden söylenemez?

**c)** `DBSCAN`'in `predict` metodu yok. Eğitilmiş bir kümelemeye yeni noktayı atayan bir fonksiyon yazın: nokta, $\varepsilon$ içindeki **en yakın çekirdek noktanın** kümesine atansın; $\varepsilon$ içinde çekirdek yoksa gürültü (−1) olsun. Bölüm 4'teki kümeleme ($\text{minPts} = 3$) için $(1.5, 0.5)$, $(3, 1)$, $(4, 1)$, $(5.5, 5.5)$, $(7.5, 2)$ noktalarını sınıflandırın. $(4, 1)$ neden gürültüdür, oysa sınır noktası $P_8 = (3.2, 1)$'e yalnızca 0.8 uzaklıktadır?

**d)** Bir müşteri verisinde "yaş" (18–80) ve "yıllık harcama" (0–500 000 TL) özellikleri var. Ölçeklemeden DBSCAN'i `eps = 5` ile çalıştırırsanız ne olur? Bunu düzeltmek için ne yaparsınız ve eps'i nasıl yeniden seçersiniz?

<details>
<summary><b>Çözüm</b></summary>

**a)** $|N|$ değerleri: $P_0..P_4$ → 4, 5, 4, 5, 4 (hepsi $\ge 4$) → **çekirdek**. $P_5, P_6, P_7$ → 3 → çekirdek değil; komşuları da çekirdek değil → **gürültü**. $P_8$ → çekirdek $P_4$'ün komşusu → **sınır** (küme 0). $P_9$ → **gürültü**. Sonuç: **1 küme** $\{P_0, \dots, P_4, P_8\}$, gürültü $\{P_5, P_6, P_7, P_9\}$. Kodla doğrulama: `dbscan(P, 1.5, 4)` → `[0, 0, 0, 0, 0, -1, -1, -1, 0, -1]`. Üç noktalı küçük grup, `min_pts` bir artınca "kalabalık" olmaktan çıktı: `min_pts`, **bir kümenin olabileceği en küçük boyutu** da dolaylı olarak belirler.

**b)** Çekirdek noktalar arasındaki "uzaklık $\le \varepsilon$" ilişkisi simetriktir; kümeler bu ilişkinin oluşturduğu grafın bağlı bileşenleridir ve bir grafın bağlı bileşenleri, grafı hangi düğümden başlayarak gezdiğinize bağlı değildir. Algoritma bir çekirdekten başladığında, ona zincirle bağlı **tüm** çekirdekleri aynı kümeye toplar. Sınır noktası ise grafın düğümü değildir; birden fazla bileşene komşu olabilir ve **hangi bileşen önce genişlerse** ona yapışır (Bölüm 6.6).

**c)**

```python
def dbscan_tahmin(X, etiket, cekirdek, yeni, eps):
    # yeni noktayı, eps içindeki EN YAKIN çekirdek noktanın kümesine ata; yoksa gürültü
    en_iyi, en_iyi_d = GURULTU, float("inf")
    for xi, e, c in zip(X, etiket, cekirdek):
        d = math.dist(xi, yeni)
        if c and d <= eps and d < en_iyi_d:
            en_iyi, en_iyi_d = e, d
    return en_iyi

et, ck = dbscan(P, 1.5, 3)
for q in [[1.5, 0.5], [3.0, 1.0], [4.0, 1.0], [5.5, 5.5], [7.5, 2.0]]:
    print(q, "->", dbscan_tahmin(P, et, ck, q, 1.5))
```

```
[1.5, 0.5] -> 0
[3.0, 1.0] -> 0
[4.0, 1.0] -> -1
[5.5, 5.5] -> 1
[7.5, 2.0] -> -1
```

$(4, 1)$'e en yakın çekirdek $P_4 = (2, 1)$ ve uzaklık 2 > 1.5. $P_8$ ise sınır noktasıdır ve **sınır noktaları kümeyi genişletemez**; eğitimde de $P_8$'in ötesindeki bir nokta kümeye katılamazdı. Bu kural, yeni noktanın eğitimde olsaydı alacağı etiketle tutarlıdır (yeni nokta eğitimdeki çekirdekleri değiştirmediği sürece).

**d)** Harcama farkları (on binlerce TL) yaş farklarını (onlarca yıl) tamamen bastırır; `eps = 5` TL'lik bir yarıçapta neredeyse hiçbir noktanın komşusu olmaz → **neredeyse her şey gürültü**. eps'i büyütüp "çalışır" hâle getirseniz bile kümeler yalnızca harcamaya göre oluşur, yaş etkisiz kalır. Çözüm: önce `StandardScaler` (veya harcamada çarpık dağılım varsa önce `log1p`, sonra ölçekleme), ardından **ölçeklenmiş veri üzerinde** k-mesafe grafiğini yeniden çizip eps'i oradan seçmek. Ölçekleyiciyi kümelemenin parçası olarak düşünün: `make_pipeline(StandardScaler(), DBSCAN(...))`.

</details>

## 10. Özet

- DBSCAN kümeyi **yoğunlukla** tanımlar: çekirdek noktalar (≥ `min_pts` komşu, kendisi dahil) $\varepsilon$ zinciriyle birbirine bağlanır, sınır noktaları bunlara yapışır, gerisi **gürültü (−1)**.
- Küme sayısı verilmez; kümeler her şekilde olabilir. İki hilalde K-Means ARI ≈ 0.23'te kalırken (düz sınır varsayımı) DBSCAN 0.947'ye ulaştı.
- **eps en kritik parametredir:** küçük eps parçalar (eps 0.05'te 17 küme, %74 gürültü), büyük eps birleştirir (eps ≥ 0.3'te tek küme). Doğru pencere k-mesafe grafiğinin dirseği çevresindedir (burada %95'te 0.198 → %97'de 0.401 sıçraması, çalışan aralık 0.15–0.25).
- `min_pts`'in etkisi daha yumuşaktır (3–10 arası aynı sonuç); 2B için 4–5, yüksek boyut için ~2·d iyi başlangıçtır.
- **Zayıf nokta:** tek eps tüm uzaya tek bir yoğunluk eşiği dayatır; farklı yoğunluktaki kümelerde hiçbir eps üç kümeyi birden doğru bulamadı. Bu durumda HDBSCAN veya OPTICS kullanın.
- Çekirdek ve gürültü atamaları sıradan bağımsızdır; yalnızca birden fazla kümeye komşu **sınır noktaları** gezinme sırasına bağlıdır.
- Uzaklık tabanlı her yöntemde olduğu gibi **ölçekleme zorunludur**, yüksek boyutta önce boyut indirmek gerekir ve sklearn'deki `DBSCAN`'in `predict` metodu yoktur.
