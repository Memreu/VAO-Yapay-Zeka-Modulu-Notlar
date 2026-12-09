# Hiyerarşik Kümelemeyi Sıfırdan Yazmak: Single, Complete, Average ve Ward Bağlantısı, Dendrogramı Kesmek ve Zincirleme Etkisi

> **Bağlantılı olduğu dersler:** Ders 2 – Denetimsiz Öğrenme · Ders 3 – K-Means ve Parsing · Ders 5 – Müşteri Segmentasyonu · Ek not 2026-11-18 (K-Means'te Küme Sayısı), Ek not 2026-12-05 (Gauss Karışım Modeli), Ek not 2026-12-08 (DBSCAN)
> **Seviye:** Başlangıç–Orta · **Gereksinim:** Sadece standart Python (ek kütüphane yok, Python 3.8+)

## 1. Neden Ayrı Bir Not?

Kümeleme notlarında şimdiye kadar üç farklı fikir gördük: K-Means (her küme bir merkez), GMM (her küme bir Gauss dağılımı) ve DBSCAN (her küme yoğun bir bölge). Üçü de tek bir **düz bölümleme** üretir: "şu nokta 2. kümede" der ve orada durur.

Hiyerarşik kümeleme ise tek bir cevap yerine **bütün cevapların ağacını** verir. Her nokta kendi kümesiyle başlar; her adımda **en yakın iki küme birleştirilir**; $n - 1$ adım sonra tek bir küme kalır. Bu birleştirme geçmişi bir **dendrogram** (ağaç diyagramı) olarak çizilir ve ağacı istediğiniz yükseklikten keserek 2, 3, 10 kümelik bölümlemelerin hepsini **yeniden eğitmeden** elde edersiniz.

Bu yüzden müşteri segmentasyonu, gen ifadesi verisi, belge gruplama gibi "kaç küme olduğunu bilmiyorum, ama hangi grupların birbirine yakın olduğunu görmek istiyorum" sorularında çok kullanılır.

Bütün algoritma tek bir sorunun cevabına bağlıdır: **İki küme arasındaki uzaklık nedir?** Bu sorunun dört yaygın cevabı (bağlantı türü, *linkage*) dört çok farklı davranış üretir. Bu notta algoritmayı kütüphanesiz yazıp dördünü aynı veriler üzerinde yarıştıracağız.

## 2. Bağlantı Türleri

$A$ ve $B$ iki küme, $d(a, b)$ iki nokta arasındaki Öklid uzaklığı, $\bar a$ ve $\bar b$ küme merkezleri olsun.

| Bağlantı | Kümeler arası uzaklık | Sezgi |
|---|---|---|
| **Single** (en yakın komşu) | $\min_{a \in A,\, b \in B} d(a, b)$ | En yakın iki üye el sıkışıyorsa yeter |
| **Complete** (en uzak komşu) | $\max_{a \in A,\, b \in B} d(a, b)$ | En uzak iki üye bile yakın olmalı |
| **Average** (UPGMA) | $\dfrac{1}{\lvert A\rvert \lvert B\rvert} \sum_{a, b} d(a, b)$ | Tüm çiftlerin ortalaması |
| **Ward** | $\sqrt{\dfrac{2\,\lvert A\rvert \lvert B\rvert}{\lvert A\rvert + \lvert B\rvert}}\;\lVert \bar a - \bar b \rVert$ | Birleşince küme içi kareler toplamı (SSE) en az artan çift |
| **Centroid** | $\lVert \bar a - \bar b \rVert$ | Merkezler arası uzaklık (dikkat: bkz. 6.6) |

Ward satırındaki ifade şuradan gelir: $A$ ile $B$ birleşirse toplam küme içi kareler toplamı tam olarak

$$\Delta \text{SSE} = \frac{\lvert A\rvert \lvert B\rvert}{\lvert A\rvert + \lvert B\rvert} \lVert \bar a - \bar b \rVert^2$$

kadar artar. Ward her adımda bu artışı en küçük tutan çifti seçer; yani **K-Means'in amaç fonksiyonunu açgözlü şekilde aşağıdan yukarı** küçültür. Tablodaki $\sqrt{2\,\Delta\text{SSE}}$ biçimi, iki tekil nokta için yüksekliğin düz Öklid uzaklığına eşit olması için seçilmiş bir ölçeklemedir (scipy'nin raporladığı yükseklik budur).

### Lance–Williams güncellemesi

Her birleştirmeden sonra yeni kümenin diğer herkese uzaklığını noktalardan yeniden hesaplamak gerekmez. $i$ ve $j$ kümeleri birleşince, başka bir $k$ kümesine yeni uzaklık eski uzaklıklardan bulunur:

| Bağlantı | $d(k,\; i \cup j)$ |
|---|---|
| Single | $\min(d_{ki}, d_{kj})$ |
| Complete | $\max(d_{ki}, d_{kj})$ |
| Average | $\dfrac{n_i d_{ki} + n_j d_{kj}}{n_i + n_j}$ |
| Ward (kare uzaklıklarla) | $\dfrac{(n_i + n_k) d_{ki} + (n_j + n_k) d_{kj} - n_k d_{ij}}{n_i + n_j + n_k}$ |
| Centroid (kare uzaklıklarla) | $\dfrac{n_i d_{ki} + n_j d_{kj}}{n_i + n_j} - \dfrac{n_i n_j d_{ij}}{(n_i + n_j)^2}$ |

Bu tek formül ailesi sayesinde algoritmanın tamamı bir uzaklık matrisini güncellemekten ibarettir. Ward ve centroid **kare** Öklid uzaklıklarıyla başlatılır; raporlanan yükseklik bunun kareköküdür.

## 3. Algoritma

```
her nokta kendi kümesi; D = tüm çiftlerin uzaklık matrisi
n − 1 kez:
    D'de en küçük değerli (i, j) çiftini bul
    (i, j, yükseklik = D[i, j], yeni boyut) kaydını birleştirme listesine ekle
    i ve j'yi sil, yerine yeni küme ekle
    yeni kümenin diğer her k'ya uzaklığını Lance–Williams ile hesapla
```

Çıktı, scipy'deki `linkage` matrisiyle aynı biçimde bir **birleştirme listesidir**: kümeler $0..n-1$ (tekil noktalar), sonra $n, n+1, \dots$ (yeni kümeler) diye numaralanır.

**Ağacı kesmek:** $k$ küme istiyorsanız ilk $n - k$ birleştirmeyi uygulayın ve durun. Ya da bir **yükseklik eşiği** seçip o eşiğin altındaki tüm birleştirmeleri uygulayın. Kesim yeniden eğitim gerektirmez; ağaç bir kez kurulur.

**Karmaşıklık:** Bu notun saf hâli her adımda tüm çiftleri taradığı için $O(n^3)$ zaman ve $O(n^2)$ bellek kullanır. Kütüphaneler öncelik kuyruğu ve "en yakın komşu zinciri" hilesiyle bunu $O(n^2)$ zamana indirir; single linkage için minimum yayılan ağaç (MST) üzerinden $O(n^2)$ algoritma vardır. Ama **$O(n^2)$ bellek** kaçınılmazdır: 100 000 nokta için uzaklık matrisi yaklaşık 40 GB (float64, üst üçgen) tutar. Hiyerarşik kümeleme bu yüzden **orta boy veride** (birkaç on bin noktaya kadar) kullanılır.

## 4. Elle Bir Örnek

Tek boyutta beş nokta: $P_0 = 0,\; P_1 = 1,\; P_2 = 3,\; P_3 = 7,\; P_4 = 8.5$.

**Adım 1.** En yakın çift $P_0, P_1$ (uzaklık 1). Birleşir → küme 5 = $\{0, 1\}$, yükseklik **1**.

**Adım 2.** Kalanlar arasında en yakın çift $P_3, P_4$ (1.5). Birleşir → küme 6 = $\{7, 8.5\}$, yükseklik **1.5**. Buraya kadar üç bağlantı türü de aynıdır, çünkü tekil noktalar arasında min = max = ortalama.

**Adım 3.** $P_2 = 3$'ün küme 5'e uzaklığı bağlantıya göre değişir:

| Bağlantı | $d(P_2, \{0, 1\})$ | $d(P_2, \{7, 8.5\})$ | Seçilen | Yükseklik |
|---|---|---|---|---|
| Single | $\min(3, 2) = 2$ | $\min(4, 5.5) = 4$ | $P_2 \to$ küme 5 | **2** |
| Complete | $\max(3, 2) = 3$ | $\max(4, 5.5) = 5.5$ | $P_2 \to$ küme 5 | **3** |
| Average | $(3 + 2)/2 = 2.5$ | $(4 + 5.5)/2 = 4.75$ | $P_2 \to$ küme 5 | **2.5** |

**Adım 4.** Son birleştirme: $\{0, 1, 3\}$ ile $\{7, 8.5\}$. Altı çiftin uzaklıkları: $7, 8.5, 6, 7.5, 4, 5.5$.

- Single: en küçüğü **4** ($3 \leftrightarrow 7$)
- Complete: en büyüğü **8.5** ($0 \leftrightarrow 8.5$)
- Average: $38.5 / 6 \approx$ **6.417**

Üç bağlantı da **aynı ağaç şeklini** verdi, ama **yükseklikler farklı**. Single'da son birleştirme 4'te, complete'te 8.5'te. Bu, iki kural arasındaki temel farkın küçük bir resmidir: single kümeleri "en yakın uçlarından" birleştirir ve yükseklikleri düşük tutar; complete "en uzak uçlarına" bakar ve büyük kümeleri cezalandırır. Kod bölümündeki `0)` satırları bu tabloyu birebir üretir.

## 5. Çalışan Örnek (Kütüphanesiz)

Altı deney:

1. **Üç Gauss kümesi:** "kolay" durum.
2. **İki hilal:** K-Means ve DBSCAN notlarındaki klasik şekil, gürültüsüz.
3. **Köprülü iki küme:** iki Gauss kümesi arasında 11 noktalık ince bir çizgi.
4. **Tek bir aykırı nokta:** iki kümenin uzağına konmuş bir nokta.
5. **Dört küme ve küme sayısı seçimi:** dendrogramdaki en büyük yükseklik sıçramasıyla $k$ bulmak.
6. **Kofenetik korelasyon:** ağaç, orijinal uzaklıkları ne kadar iyi koruyor?

Son olarak `7)` satırı, centroid bağlantısının **ters dönme** (*inversion*) sorununu üç noktayla gösterir.

Başarı ölçütü DBSCAN notundaki gibi **Düzeltilmiş Rand İndeksi (ARI)**: 1 = gerçek etiketlerle birebir aynı bölümleme, ≈ 0 = rastgele düzeyinde uyum.

```python
import math
import random
from collections import Counter

# ---------- Aglomeratif kümeleme (Lance–Williams güncellemesiyle) ----------
def aglomeratif(X, baglanti="single"):
    """Birleştirme listesi döndürür: (küme_a, küme_b, yükseklik, yeni_boyut).
    Kümeler scipy gibi numaralanır: 0..n-1 tekil noktalar, n, n+1, ... yeni kümeler."""
    n = len(X)
    kare = baglanti in ("ward", "centroid")  # bu ikisi kare uzaklıkla çalışır
    D = {}
    for i in range(n):
        for j in range(i + 1, n):
            d = math.dist(X[i], X[j])
            D[(i, j)] = d * d if kare else d
    boyut = {i: 1 for i in range(n)}
    aktif = list(range(n))
    birlesmeler = []
    yeni = n
    def dd(a, b):
        return D[(a, b)] if a < b else D[(b, a)]
    while len(aktif) > 1:
        # en yakın çifti bul (eşitlikte ilk bulunan)
        en, ei, ej = float("inf"), None, None
        for x in range(len(aktif)):
            a = aktif[x]
            for y in range(x + 1, len(aktif)):
                b = aktif[y]
                d = dd(a, b)
                if d < en:
                    en, ei, ej = d, a, b
        ni, nj = boyut[ei], boyut[ej]
        for k in aktif:
            if k in (ei, ej):
                continue
            nk, dki, dkj = boyut[k], dd(k, ei), dd(k, ej)
            if baglanti == "single":
                d = min(dki, dkj)
            elif baglanti == "complete":
                d = max(dki, dkj)
            elif baglanti == "average":
                d = (ni * dki + nj * dkj) / (ni + nj)
            elif baglanti == "ward":
                d = ((ni + nk) * dki + (nj + nk) * dkj - nk * en) / (ni + nj + nk)
            elif baglanti == "centroid":
                m = ni + nj
                d = (ni * dki + nj * dkj) / m - ni * nj * en / (m * m)
            D[(k, yeni)] = d
        aktif = [k for k in aktif if k not in (ei, ej)] + [yeni]
        boyut[yeni] = ni + nj
        yukseklik = math.sqrt(max(en, 0.0)) if kare else en
        birlesmeler.append((ei, ej, yukseklik, ni + nj))
        yeni += 1
    return birlesmeler

def kes(birlesmeler, n, k):
    """İlk n-k birleştirmeyi uygulayıp k kümelik etiket döndürür."""
    ebeveyn = list(range(2 * n))
    def bul(a):
        while ebeveyn[a] != a:
            ebeveyn[a] = ebeveyn[ebeveyn[a]]
            a = ebeveyn[a]
        return a
    for t, (a, b, h, s) in enumerate(birlesmeler[: n - k]):
        ebeveyn[bul(a)] = n + t
        ebeveyn[bul(b)] = n + t
    kokler = {}
    return [kokler.setdefault(bul(i), len(kokler)) for i in range(n)]

def kofenetik(birlesmeler, n):
    """Her nokta çifti için ilk aynı kümeye düştükleri yükseklik."""
    uyeler = {i: [i] for i in range(n)}
    C = {}
    for t, (a, b, h, s) in enumerate(birlesmeler):
        for p in uyeler[a]:
            for q in uyeler[b]:
                C[(min(p, q), max(p, q))] = h
        uyeler[n + t] = uyeler.pop(a) + uyeler.pop(b)
    return C

def pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sxy / (sx * sy)

def kofenetik_korelasyon(X, birlesmeler):
    n = len(X)
    C = kofenetik(birlesmeler, n)
    ciftler = sorted(C)
    return pearson([math.dist(X[i], X[j]) for i, j in ciftler], [C[c] for c in ciftler])

# ---------- Düzeltilmiş Rand İndeksi (ARI) ----------
def ari(a, b):
    def c2(m):
        return m * (m - 1) / 2
    n = len(a)
    tablo = Counter(zip(a, b))
    sa = sum(c2(v) for v in Counter(a).values())
    sb = sum(c2(v) for v in Counter(b).values())
    sij = sum(c2(v) for v in tablo.values())
    beklenen = sa * sb / c2(n)
    en_fazla = (sa + sb) / 2
    return (sij - beklenen) / (en_fazla - beklenen)

# ---------- Veri üreticileri ----------
def bloblar(merkezler, m, s, rng):
    X, y = [], []
    for e, (cx, cy) in enumerate(merkezler):
        for _ in range(m):
            X.append([rng.gauss(cx, s), rng.gauss(cy, s)])
            y.append(e)
    return X, y

def hilaller(m, s, rng):
    X, y = [], []
    for i in range(m):
        t = math.pi * i / (m - 1)
        X.append([math.cos(t) + rng.gauss(0, s), math.sin(t) + rng.gauss(0, s)]); y.append(0)
        X.append([1 - math.cos(t) + rng.gauss(0, s), 0.5 - math.sin(t) + rng.gauss(0, s)]); y.append(1)
    return X, y

BAGLANTILAR = ["single", "complete", "average", "ward"]

# ---------- 0) Elle örnek (1B) ----------
P = [[0.0], [1.0], [3.0], [7.0], [8.5]]
for bag in ["single", "complete", "average"]:
    print(bag, [(a, b, round(h, 3), s) for a, b, h, s in aglomeratif(P, bag)])

# ---------- 1) Üç düzgün küme: herkes başarılı ----------
rng = random.Random(0)
X, y = bloblar([(0, 0), (4, 0), (2, 3.5)], 60, 0.7, rng)
print("\n1) Üç Gauss kümesi (n=180), k=3 kesim:")
for bag in BAGLANTILAR:
    L = aglomeratif(X, bag)
    print(f"  {bag:9s} ARI={ari(y, kes(L, len(X), 3)):.3f}  küme boyutları={sorted(Counter(kes(L, len(X), 3)).values(), reverse=True)}")

# ---------- 2) İki hilal: yalnızca single doğru ----------
rng = random.Random(1)
X, y = hilaller(100, 0.06, rng)
print("\n2) İki hilal (n=200), k=2 kesim:")
for bag in BAGLANTILAR:
    L = aglomeratif(X, bag)
    print(f"  {bag:9s} ARI={ari(y, kes(L, len(X), 2)):.3f}")

# ---------- 3) Zincirleme etkisi: iki küme arasında ince köprü ----------
rng = random.Random(2)
X, y = bloblar([(0, 0), (6, 0)], 80, 0.8, rng)
for i in range(1, 12):           # 11 noktalık köprü (etiketi en yakın kümeye göre)
    x = 0.5 * i
    X.append([x, rng.gauss(0, 0.05)]); y.append(0 if x < 3 else 1)
print("\n3) Köprülü iki küme (n=171), k=2 kesim:")
for bag in BAGLANTILAR:
    L = aglomeratif(X, bag)
    et = kes(L, len(X), 2)
    print(f"  {bag:9s} ARI={ari(y, et):.3f}  küme boyutları={sorted(Counter(et).values(), reverse=True)}")

# ---------- 4) Aykırı değer: single tek noktayı küme yapar ----------
rng = random.Random(3)
X, y = bloblar([(0, 0), (5, 0)], 60, 0.8, rng)
X.append([2.5, 6.0]); y.append(1)   # tek bir aykırı nokta
print("\n4) İki küme + 1 aykırı nokta, k=2 kesim:")
for bag in BAGLANTILAR:
    L = aglomeratif(X, bag)
    et = kes(L, len(X), 2)
    print(f"  {bag:9s} küme boyutları={sorted(Counter(et).values(), reverse=True)}")

# ---------- 5) k'yı en büyük yükseklik sıçramasından seçmek ----------
rng = random.Random(4)
X, y = bloblar([(0, 0), (5, 0), (0, 5), (5, 5)], 40, 0.8, rng)
L = aglomeratif(X, "ward")
h = [b[2] for b in L]
print("\n5) Dört küme, ward: son 6 birleştirme yüksekliği:", [round(v, 2) for v in h[-6:]])
bosluklar = [(h[t + 1] - h[t], len(X) - 1 - t) for t in range(len(h) - 1)]
fark, k_sec = max(bosluklar)
print(f"   en büyük sıçrama {fark:.2f} -> k = {k_sec}, ARI={ari(y, kes(L, len(X), k_sec)):.3f}")

# ---------- 6) Kofenetik korelasyon ----------
print("\n6) Kofenetik korelasyon (5. veri):")
for bag in BAGLANTILAR:
    print(f"  {bag:9s} {kofenetik_korelasyon(X, aglomeratif(X, bag)):.3f}")

# ---------- 7) Centroid bağlantısında ters dönme (inversion) ----------
T = [[0.0, 0.0], [2.0, 0.0], [1.0, 1.5]]
print("\n7) centroid:", [(a, b, round(h, 3)) for a, b, h, s in aglomeratif(T, "centroid")])
print("   single:  ", [(a, b, round(h, 3)) for a, b, h, s in aglomeratif(T, "single")])
```

Çıktı (≈ 2 saniye):

```
single [(0, 1, 1.0, 2), (3, 4, 1.5, 2), (2, 5, 2.0, 3), (6, 7, 4.0, 5)]
complete [(0, 1, 1.0, 2), (3, 4, 1.5, 2), (2, 5, 3.0, 3), (6, 7, 8.5, 5)]
average [(0, 1, 1.0, 2), (3, 4, 1.5, 2), (2, 5, 2.5, 3), (6, 7, 6.417, 5)]

1) Üç Gauss kümesi (n=180), k=3 kesim:
  single    ARI=0.567  küme boyutları=[119, 60, 1]
  complete  ARI=0.983  küme boyutları=[61, 60, 59]
  average   ARI=0.935  küme boyutları=[64, 60, 56]
  ward      ARI=0.983  küme boyutları=[61, 60, 59]

2) İki hilal (n=200), k=2 kesim:
  single    ARI=1.000
  complete  ARI=0.333
  average   ARI=0.488
  ward      ARI=0.322

3) Köprülü iki küme (n=171), k=2 kesim:
  single    ARI=-0.000  küme boyutları=[170, 1]
  complete  ARI=1.000  küme boyutları=[86, 85]
  average   ARI=0.908  küme boyutları=[90, 81]
  ward      ARI=0.908  küme boyutları=[90, 81]

4) İki küme + 1 aykırı nokta, k=2 kesim:
  single    küme boyutları=[120, 1]
  complete  küme boyutları=[61, 60]
  average   küme boyutları=[120, 1]
  ward      küme boyutları=[61, 60]

5) Dört küme, ward: son 6 birleştirme yüksekliği: [6.18, 6.75, 7.74, 29.31, 32.54, 43.69]
   en büyük sıçrama 21.56 -> k = 4, ARI=0.966

6) Kofenetik korelasyon (5. veri):
  single    0.808
  complete  0.832
  average   0.847
  ward      0.833

7) centroid: [(0, 2, 1.803), (1, 3, 1.677)]
   single:   [(0, 2, 1.803), (1, 3, 1.803)]
```

> **Doğrulama:** Aynı veriler `scipy.cluster.hierarchy.linkage` ile çalıştırıldığında dört bağlantı türünün de birleştirme yükseklikleri bu kodla birebir aynı çıktı ve `cophenet` aynı korelasyonları (0.808 / 0.832 / 0.847 / 0.833) verdi.

## 6. Sonuçları Okumak

### 6.1 Single linkage "kolay" veride bile neden çuvalladı?

Üç düzgün Gauss kümesinde complete ve Ward ARI = 0.983 verirken single **0.567**'de kaldı ve kümeler `[119, 60, 1]` çıktı: iki gerçek küme birleşmiş, üçüncü "küme" ise **tek bir nokta**.

Sebep single'ın tanımında: iki küme, **en yakın iki üyesi** yakınsa birleşir. Gauss kümelerinin kuyrukları birbirine uzanır ve iki kümenin kenar noktaları birbirine, en uç aykırı noktanın kendi kümesine olduğundan daha yakın olabilir. Single, ağacın tepesindeki son birleştirmeleri hep "en yalnız" noktalar için saklar; $k$ küçükken kesim yaptığınızda bu yalnız noktalar ayrı küme olarak kalır, gerçek kümeler ise çoktan birleşmiştir.

### 6.2 Ama hilallerde yalnızca single başardı

Rollerin tamamen tersine döndüğü yer burası: iki hilalde single **ARI = 1.000**, complete 0.333, average 0.488, Ward 0.322.

- **Single**, birleşmeyi "komşu komşuya" zincirleyerek yapar. Hilalin bir ucundan diğerine küçük adımlarla yürünebildiği sürece bütün hilal tek küme olur; şeklin ne kadar kıvrık olduğu önemli değildir. Bu, DBSCAN'deki "çekirdek noktalar zinciri" fikrinin aynısıdır (aslında single linkage, $\text{minPts} = 1$'li DBSCAN'in bütün $\varepsilon$ değerleri için aynı anda çalıştırılmış hâlidir).
- **Complete, average ve Ward** ise kümelerin yaklaşık **yuvarlak ve kompakt** olmasını ödüllendirir. Uzun, kıvrık bir hilal "çapı büyük" bir kümedir; bu yöntemler onu ortadan böler ve karşı hilalin yakın ucuyla birleştirmeyi tercih eder, K-Means'in yaptığı hatanın aynısı.

### 6.3 Zincirleme etkisi: single'ın en büyük zaafı

Aynı "komşu komşuya" kuralı, iki küme arasında **ince bir köprü** varsa felakete dönüşür. Köprülü veride single **ARI ≈ 0**, kümeler `[170, 1]`: köprü iki kümeyi tek parça yaptı ve ağacın tepesinde ayrı kalan tek şey sağ kümenin en kenarındaki bir nokta, $(7.90, -1.46)$, oldu. Buna **zincirleme etkisi** (*chaining*) denir.

Complete ise ARI = **1.000** verdi: köprünün bir ucundaki nokta diğer kümenin en uzak üyesine çok uzak olduğu için "en uzak komşu" kuralı köprüyü umursamaz. Average ve Ward (0.908) köprü noktalarının birkaçını yanlış tarafa koydu ama iki kümeyi doğru ayırdı.

6.2 ve 6.3 birlikte okunmalı: **Single'ın hilallerdeki başarısı ile köprüdeki başarısızlığı aynı özellikten gelir.** Single, birbirine ince bir zincirle bağlanmış her şeyi aynı küme sayar; veri bunun doğru olduğu bir yapıdaysa harika, değilse felakettir. (DBSCAN'de `min_pts`'in olmasının nedeni tam da budur: tek bir nokta zinciri, iki kalabalığı birleştirmeye yetmez.)

### 6.4 Aykırı değerler ve average linkage

Tek bir aykırı noktayla `k = 2` kesiminde single **ve average** `[120, 1]` döndürdü: aykırı nokta kendi başına bir küme oldu, iki gerçek küme birleşti. Complete ve Ward `[61, 60]` ile doğru ayırdı (aykırı nokta en yakın kümeye eklendi).

Average'ın burada düşmesi şaşırtıcı gelebilir. İki gerçek kümenin ortalama karşılıklı uzaklığı ≈ 5.15'tir, ama aykırı noktanın iki kümeye ortalama uzaklığı ≈ 6.7'dir; ortalama bakımından aykırı nokta "daha uzak" olduğu için en son o birleştirilir. Ward ise birleştirmenin **küme içi kareler toplamını ne kadar artıracağına** bakar: iki 60'lık kümeyi birleştirmek, tek bir noktayı eklemekten **çok daha pahalıdır** ($\Delta \text{SSE}$ formülündeki $\lvert A\rvert\lvert B\rvert / (\lvert A\rvert + \lvert B\rvert)$ çarpanı 30'a karşı ≈ 1). Bu çarpan Ward'ı **küme boyutlarını dengelemeye** iter.

**Pratik ders:** Ward veya average kullanmadan önce aykırı değerlere bakın; `k` kesiminde **tek noktalık küme** görürseniz bu genellikle bir aykırı değerdir, gerçek bir segment değil.

### 6.5 Küme sayısını dendrogramdan seçmek

Dört kümelik veride Ward'ın son altı birleştirme yüksekliği:

$$6.18,\; 6.75,\; 7.74,\; \mathbf{29.31},\; 32.54,\; 43.69$$

$7.74 \to 29.31$ arasında **21.56'lık** bir sıçrama var; bundan önceki birleştirmeler "küme içi", sonrakiler "kümeler arası". Ağacı bu boşluğun içinden kesmek $k = 4$ verir ve ARI = **0.966**.

Bu kural, K-Means notundaki **dirsek yönteminin dendrogram karşılığıdır** ve aynı uyarılarla gelir: kümeler iyi ayrılmamışsa belirgin bir sıçrama olmaz. Ek bir nüans: Ward yükseklikleri $\sqrt{2\,\Delta \text{SSE}}$ olduğu için büyük kümelerin birleşmesi doğal olarak yüksek çıkar; "en büyük mutlak sıçrama" kuralı küçük $k$'ya doğru yanlı olabilir. Silhouette skoru (K-Means notu) gibi bir ikinci ölçütle kontrol edin.

### 6.6 Kofenetik korelasyon: ağaç uzaklıkları ne kadar koruyor?

İki noktanın **kofenetik uzaklığı**, dendrogramda ilk kez aynı kümeye düştükleri yüksekliktir. Bütün çiftler için bu uzaklıkla gerçek uzaklık arasındaki Pearson korelasyonu, ağacın veriyi ne kadar sadık özetlediğini ölçer. Dört kümelik veride: single 0.808, complete 0.832, **average 0.847**, Ward 0.833.

Average'ın genellikle en yüksek kofenetik korelasyonu vermesi tesadüf değildir: kümeler arası uzaklığı "tüm çiftlerin ortalaması" olarak tanımlamak, ağaç uzaklıklarını gerçek uzaklıkların ortalamasına doğru çeker. Ama **kofenetik korelasyon, kümelemenin doğruluğunu değil ağacın uzaklık sadakatini ölçer**; bu deneyde ARI bakımından en iyisi Ward'dı. Filogenetik ağaçlarda (UPGMA) ölçüt anlamlıdır; segmentasyon için tek başına bağlantı seçme ölçütü olmamalıdır.

### 6.7 Centroid bağlantısı ve ters dönme

Üç nokta: $(0, 0)$, $(2, 0)$, $(1, 1.5)$. İlk birleştirme $(0,0)$ ile $(1,1.5)$ arasında **1.803** yüksekliğinde. Yeni kümenin merkezi $(0.5, 0.75)$; bunun $(2, 0)$'a uzaklığı **1.677**, yani ilk birleştirmeden **daha düşük**. Dendrogramda ikinci birleştirme birinciden aşağıda çizilir; ağacın "yükseklikte kes" yorumu bozulur (eşiği 1.7 seçerseniz ikinci birleştirme uygulanır ama birinci uygulanmaz, bu da anlamsızdır).

Single, complete, average ve Ward **monotondur** (yükseklikler hiç azalmaz); centroid ve median bağlantıları değildir. Centroid'i ancak ne yaptığınızı biliyorsanız kullanın.

## 7. sklearn / scipy Karşılığı

```python
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram, cophenet
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler

X = StandardScaler().fit_transform(X_ham)        # uzaklık tabanlı: ölçekleme zorunlu

# scipy: bütün ağacı bir kez kur, sonra istediğin gibi kes
Z = linkage(X, method="ward")                    # (n-1) x 4: [küme_a, küme_b, yükseklik, boyut]
etiket_k4 = fcluster(Z, t=4, criterion="maxclust")       # tam 4 küme (etiketler 1'den başlar!)
etiket_h = fcluster(Z, t=15.0, criterion="distance")     # yükseklik eşiğiyle kes
c, _ = cophenet(Z, pdist(X))                     # kofenetik korelasyon
dendrogram(Z, truncate_mode="lastp", p=20)       # büyük veride yalnızca son 20 birleştirmeyi çiz

# sklearn: doğrudan düz etiket (ağacı yalnızca istenirse saklar)
model = AgglomerativeClustering(n_clusters=4, linkage="ward")
etiket = model.fit_predict(X)

# Küme sayısı yerine eşik vermek
model = AgglomerativeClustering(n_clusters=None, distance_threshold=15.0, linkage="ward")
```

Notlar:

- `linkage="ward"` yalnızca **Öklid** uzaklıkla çalışır. Kosinüs, Manhattan veya hazır bir uzaklık matrisi kullanacaksanız `average` veya `complete` seçin (sklearn'de `metric="cosine"`; scipy'de `linkage(pdist(X, "cosine"), "average")`).
- scipy'ye **kare formda** uzaklık matrisi değil, `pdist`'in döndürdüğü **sıkıştırılmış** (*condensed*) vektörü verin. Kare matris verirseniz scipy onu gözlem matrisi sanar.
- sklearn'deki `AgglomerativeClustering`'in de `predict` metodu yoktur (DBSCAN gibi). Yeni noktaları atamak için ya en yakın küme merkezine atayın ya da etiketlerle bir sınıflandırıcı (ör. k-NN) eğitin.
- `connectivity=` parametresiyle (ör. `kneighbors_graph(X, 10)`) yalnızca komşu noktaların birleşmesine izin verebilirsiniz; bu hem hızlandırır hem de Ward'a hilal gibi şekilleri takip etme yeteneği kazandırır.

## 8. Sık Yapılan Hatalar

1. **Bağlantı türünü düşünmeden varsayılanı kullanmak.** sklearn'de varsayılan `ward`, scipy'de `single`. Aynı veri iki kütüphanede bambaşka sonuç verebilir. Bu notta aynı veride ARI 0 ile 1 arasında gidip geldi.
2. **Ölçeklemeyi unutmak.** Diğer uzaklık tabanlı yöntemlerde (k-NN, K-Means, DBSCAN) olduğu gibi, birimi büyük olan özellik uzaklığı tek başına belirler.
3. **Ward'ı Öklid dışı bir uzaklıkla çalıştırmak.** Ward'ın "SSE artışı" yorumu yalnızca Öklid uzayında geçerlidir; scipy'ye kosinüs matrisi verip `method="ward"` demek hata vermez ama anlamsız sonuç üretir.
4. **Single linkage'ın tek noktalık kümelerini segment sanmak.** `k` küçükken single'ın döndürdüğü `[119, 60, 1]` gibi boyutlar, gerçek bir yapıyı değil zincirlemeyi ve aykırı değerleri gösterir. Önce küme boyutlarına bakın.
5. **Büyük veride doğrudan çalıştırmak.** $O(n^2)$ bellek: 100 bin nokta ≈ 40 GB. Önce örnekleyin, ya da K-Means ile birkaç yüz "mikro küme" çıkarıp onların merkezlerine hiyerarşik kümeleme uygulayın.
6. **`fcluster` etiketlerinin 1'den başladığını unutmak.** sklearn 0'dan başlar; ikisini karıştırıp indekslemek "kayık" etiketlere yol açar.
7. **Dendrogramdaki yatay sırayı anlamlı sanmak.** Yaprakların soldan sağa sırası yalnızca çizim içindir; yan yana duran iki yaprak birbirine yakın olmayabilir. Yakınlığı **birleştikleri yükseklik** söyler, yatay konum değil.
8. **Kofenetik korelasyonu doğruluk ölçütü sanmak.** Ağacın uzaklıkları ne kadar koruduğunu ölçer; kümelerin anlamlı olup olmadığını değil (6.6).

## 9. Alıştırma

**a)** Elle örneğe $P = 5$ noktasını ekleyin: $\{0, 1, 3, 5, 7, 8.5\}$. Single ve complete bağlantı için birleştirme yüksekliklerini elle bulun. Single'da $k = 2$ kesimine neden güvenmemelisiniz?

**b)** `kes` fonksiyonu küme sayısına göre kesiyor. Bir **yükseklik eşiğine** göre kesen `kes_yukseklik(birlesmeler, n, esik)` fonksiyonunu yazın ve 5. deneydeki dört kümelik veride Ward ağacını `esik = 5, 15, 30, 40` ile kesin. Kaç küme ve hangi ARI çıkıyor?

**c)** Bir meslektaşınız müşteri metinlerini TF-IDF vektörlerine çevirip **kosinüs uzaklığıyla** hiyerarşik kümeleme yapmak istiyor ve "en iyi sonuçlar Ward'la gelir, onu kullanalım" diyor. Ne önerirsiniz?

<details>
<summary><b>Çözümler</b></summary>

**a)** Ardışık uzaklıklar $1, 2, 2, 2, 1.5$.

- **Single:** $\{0,1\}$ @ 1 → $\{7, 8.5\}$ @ 1.5 → sonra **üç tane 2.0**: $\{3, 5\}$, $\{0,1\} \cup \{3,5\}$ ($1 \leftrightarrow 3$) ve son olarak $\{0,1,3,5\} \cup \{7,8.5\}$ ($5 \leftrightarrow 7$). Yükseklikler: $1, 1.5, 2, 2, 2$.
- **Complete:** $1, 1.5, 2$ (ilk üç birleştirme aynı), sonra $\{0,1\} \cup \{3,5\}$ @ $\max = 5$, son birleştirme @ $8.5$. Yükseklikler: $1, 1.5, 2, 5, 8.5$.

Single'da son üç birleştirmenin hepsi **aynı yükseklikte** (2.0). Yani $k = 2$ kesimi `[0,1,3,5] | [7,8.5]` çıksa da, bu tamamen **eşitlik bozma sırasına** bağlı: $5 \leftrightarrow 7$ uzaklığı da 2 olduğu için ağaç "5, solda mı sağda mı?" sorusuna cevap vermiyor. Dendrogramda birbirine eşit yükseklikte birleştirmeler görürseniz, o seviyeden kesmek anlamsızdır. Complete'te ise $2 \to 5 \to 8.5$ boşlukları net; $k = 2$ (veya $k = 3$: $\{0,1\}, \{3,5\}, \{7,8.5\}$) güvenle okunabilir.

```python
P6 = [[0.0], [1.0], [3.0], [5.0], [7.0], [8.5]]
for bag in ["single", "complete"]:
    L = aglomeratif(P6, bag)
    print(bag, [(a, b, round(h, 3)) for a, b, h, s in L], "k=2:", kes(L, 6, 2))
```

```
single [(0, 1, 1.0), (4, 5, 1.5), (2, 3, 2.0), (6, 8, 2.0), (7, 9, 2.0)] k=2: [0, 0, 0, 0, 1, 1]
complete [(0, 1, 1.0), (4, 5, 1.5), (2, 3, 2.0), (6, 8, 5.0), (7, 9, 8.5)] k=2: [0, 0, 0, 0, 1, 1]
```

**b)**

```python
def kes_yukseklik(birlesmeler, n, esik):
    """Yüksekliği esik'ten küçük birleştirmeleri uygula (monoton bağlantılar için)."""
    k = n - sum(1 for b in birlesmeler if b[2] < esik)
    return kes(birlesmeler, n, k)

rng = random.Random(4)
X, y = bloblar([(0, 0), (5, 0), (0, 5), (5, 5)], 40, 0.8, rng)
L = aglomeratif(X, "ward")
for esik in [5, 15, 30, 40]:
    et = kes_yukseklik(L, len(X), esik)
    print(esik, len(set(et)), round(ari(y, et), 3))
```

```
5 8 0.679
15 4 0.966
30 3 0.694
40 2 0.47
```

Eşik, 6.5'teki boşluğun içine (7.74 ile 29.31 arası) düştüğünde 4 küme ve ARI = 0.966 çıkıyor. Bu kısayol **yalnızca monoton bağlantılarda** doğrudur: birleştirme listesi yüksekliğe göre sıralı olduğu için "eşikten küçük olanları say" ile "ilk $m$ birleştirmeyi uygula" aynı şeydir. Centroid bağlantısında (6.7) bu varsayım bozulur.

**c)** Ward'ın tanımı küme merkezlerine ve **Öklid kareler toplamına** dayanır; kosinüs uzaklığıyla "SSE artışı" yorumu geçersizdir (scipy hata vermeden anlamsız sonuç döndürür, sklearn ise `ward` için Öklid dışı metriği reddeder). İki doğru yol var:

1. Kosinüs uzaklığıyla **average** (veya complete) bağlantı kullanmak.
2. TF-IDF vektörlerini **L2 normuna bölmek** (birim uzunluk). Birim vektörler için $\lVert a - b \rVert^2 = 2(1 - \cos(a, b))$, yani Öklid uzaklığı kosinüs uzaklığının monoton bir fonksiyonu olur ve Ward artık anlamlı biçimde kullanılabilir. (sklearn'in `TfidfVectorizer`'ı varsayılan olarak zaten `norm="l2"` uygular.) Yüksek boyutlu seyrek veride önce `TruncatedSVD` ile boyut indirmek de hem hız hem kararlılık sağlar.

</details>

## 10. Özet

- Aglomeratif hiyerarşik kümeleme her noktayı ayrı küme olarak başlatıp **en yakın iki kümeyi** $n - 1$ kez birleştirir. Sonuç tek bir bölümleme değil, her $k$ için bölümleme içeren bir **ağaçtır** (dendrogram).
- Bütün davranışı **bağlantı türü** belirler ve hepsi **Lance–Williams** formülüyle tek bir uzaklık matrisi güncellemesine indirgenir.
- **Single** komşudan komşuya zincirler: hilalleri mükemmel ayırdı (ARI 1.000) ama tek bir köprüde iki kümeyi birleştirdi (ARI ≈ 0) ve kolay veride bile tek noktalık kümeler üretti.
- **Complete ve Ward** kompakt, yuvarlak kümeleri tercih eder: Gauss kümelerinde 0.983, köprüye ve aykırı noktaya dayanıklı, ama hilallerde K-Means gibi başarısız (≈ 0.33). Ward, K-Means'in amaç fonksiyonunu aşağıdan yukarı açgözlü küçültür ve küme boyutlarını dengeler.
- **Average** arada bir uzlaşmadır; uzaklıkları en sadık koruyan ağacı verdi (kofenetik 0.847) ama aykırı noktayı ayrı küme yaptı.
- Küme sayısını dendrogramdaki **en büyük yükseklik sıçraması** önerir (burada 7.74 → 29.31, $k = 4$, ARI 0.966); bunu silhouette gibi ikinci bir ölçütle kontrol edin.
- **Centroid** bağlantısı monoton değildir (ters dönme); single/complete/average/Ward monotondur.
- Pratikte: önce ölçekleyin, Ward'ı yalnızca Öklid uzaklıkla kullanın, $O(n^2)$ bellek sınırını unutmayın ve küme boyutlarında tek noktalık kümeler görürseniz aykırı değerlerden şüphelenin.
