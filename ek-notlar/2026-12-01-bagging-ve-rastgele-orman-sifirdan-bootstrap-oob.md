# Bagging ve Rastgele Ormanı Sıfırdan Yazmak: Bootstrap, OOB Hatası ve Ağaçlar Arası Korelasyon

> **Bağlantılı olduğu dersler:** Ders 8 – Bölüm 2.3: Overfitting'i Önlemek (Ensemble Yöntemleri), Bölüm 5.2: Random Forest Hiperparametreleri · Ders 4 – Bölüm 4.1: Yanlılık-Varyans İkilemi, Bölüm 4.4: Topluluk Öğrenmesi
> **Seviye:** Orta · **Gereksinim:** Sadece standart Python (ek kütüphane yok, Python 3.8+)

## 1. Neden Bir Ağaç Yetmiyor?

Ders 8'de karar ağaçlarının aşırı uyuma çok yatkın olduğunu, buna karşı iki strateji olduğunu gördük: **budama** ve **topluluk** (*ensemble*). Entropi notunda (2026-11-22) ağacın bir bölmeyi nasıl seçtiğini sıfırdan yazmıştık. Budamasız bir ağaç eğitim verisini ezberler: eğitim doğruluğu %100 olur ama eğitim kümesindeki küçük bir değişiklik bambaşka bir ağaç doğurur. Yani ağacın sorunu **yanlılık değil, varyanstır** (Ders 4 – 4.1).

Varyansı düşürmenin en eski yolu **ortalama almaktır**. Rastgele orman (*Random Forest*) iki fikri üst üste koyar:

1. **Bagging** (*bootstrap aggregating*): Her ağacı, eğitim kümesinden **yerine koymalı** çekilmiş farklı bir örneklemle eğit; tahminleri oylamayla birleştir.
2. **Özellik alt-örneklemesi** (`max_features`): Her bölmede, bütün özellikler yerine rastgele seçilmiş $m$ tanesine bak. Amaç ağaçları birbirine **daha az benzer** yapmak.

Bu notta:

1. Bootstrap örnekleminin neden verinin yaklaşık %63.2'sini içerdiğini türetiyoruz,
2. Korelasyonlu tahminlerin ortalamasının varyans formülünü simülasyonla doğruluyoruz (ormanın neden bir "taban" varyansı var?),
3. Kütüphanesiz bir CART + orman yazıp dört iddiayı test ediyoruz: orman tek ağaçtan iyidir; ağaç ekledikçe doğruluk artar ama doyar; **OOB hatası** ayrı bir test kümesi olmadan test hatasını tahmin eder; en iyi `max_features` veriye bağlıdır.

## 2. Bootstrap ve %63.2 Kuralı

$n$ örnekli bir kümeden yerine koyarak $n$ kez çekiyoruz. Belirli bir örneğin **tek bir** çekişte seçilmeme olasılığı $1 - \frac{1}{n}$; $n$ çekişin hiçbirinde seçilmeme olasılığı:

$$
P(\text{hiç seçilmez}) = \left(1 - \frac{1}{n}\right)^{n} \xrightarrow{\;n \to \infty\;} e^{-1} \approx 0.368
$$

Dolayısıyla her ağacın torbasına verinin yaklaşık $1 - e^{-1} \approx \%63.2$'si girer (bir kısmı birden çok kez); kalan **%36.8 torba dışıdır** (*out-of-bag*, OOB).

**Elle küçük örnek ($n = 3$):** Örnekler $\{a, b, c\}$. $a$'nın üç çekişin hiçbirinde gelmeme olasılığı $(2/3)^3 = 8/27 \approx 0.296$. Yani tek bir torba ortalama $3 \times (1 - 0.296) = 2.11$ farklı örnek içerir. Örneğin $[a, a, c]$ torbasında $b$ torba dışıdır: bu ağaç $b$'yi hiç görmemiştir ve $b$ onun için **bir test noktası** gibidir. OOB fikrinin özü budur.

## 3. Ortalamanın Varyansı: Neden Bir Taban Var?

Her biri $\sigma^2$ varyanslı, ikişer ikişer korelasyonu $\rho$ olan $B$ tahminin ortalaması için:

$$
\operatorname{Var}\!\left(\frac{1}{B}\sum_{b=1}^{B} \hat f_b\right) = \rho\,\sigma^2 + \frac{1 - \rho}{B}\,\sigma^2
$$

- İkinci terim $B$ büyüdükçe sıfıra gider: **ağaç eklemek bu kısmı yok eder**, aşırı uyuma da yol açmaz.
- Birinci terim $B$'den bağımsızdır: ağaçlar birbirine benziyorsa ($\rho$ büyükse) sonsuz ağaç bile varyansı $\rho\sigma^2$'nin altına indiremez.

Bagging, ağaçları farklı örneklemlerle eğiterek $\rho$'yu biraz düşürür; ama güçlü bir özellik varsa bütün ağaçlar köke yine onu koyar ve birbirine benzer. Rastgele orman `max_features` ile bu ortak kökü kırar ve $\rho$'yu daha da düşürür. Bedeli: her ağaç daha zayıf (daha yanlı, kendi başına daha az doğru) olur. Bölüm 4'teki deneyler tam bu dengeyi gösteriyor.

## 4. Kod

Kod beş parçadan oluşuyor: (1) bootstrap simülasyonu, (2) korelasyonlu ortalama simülasyonu, (3) iki sentetik veri seti, (4) Gini ile sıfırdan CART, (5) orman + OOB. Tamamı standart kütüphaneyle çalışır (yaklaşık 45 saniye).

- **Veri A:** 10 özellik, yalnızca ilk ikisi bilgili (etiket = noktanın $x_0^2 + x_1^2 < 0.5$ dairesinin içinde olması), 8'i saf gürültü, %10 etiket gürültüsü.
- **Veri B:** 10 özelliğin hepsi bilgili: bir **baskın** özellik ($1.5\,x_0$) ve dokuz **zayıf ama yararlı** özellik; etiket $= [\,1.5x_0 + \sum_{j=1}^{9} x_j + \text{gürültü} > 0\,]$.

```python
import random, math
from collections import Counter

# ---------- 1) Bootstrap: örneklerin ne kadarı torbaya girer? ----------
def bootstrap_orani(n, tekrar=2000, seed=0):
    rng = random.Random(seed)
    toplam = 0
    for _ in range(tekrar):
        secilen = {rng.randrange(n) for _ in range(n)}
        toplam += len(secilen) / n
    return toplam / tekrar

print("== Bootstrap'ta tekil örnek oranı")
for n in [5, 10, 100, 1000]:
    teori = 1 - (1 - 1/n) ** n
    print(f"n={n:5d}  simülasyon={bootstrap_orani(n, 400 if n==1000 else 2000):.4f}  teori={teori:.4f}")
print(f"limit 1-1/e = {1-1/math.e:.4f}")

# ---------- 2) Korelasyonlu tahminlerin ortalamasının varyansı ----------
def ortalama_varyansi(B, rho, sigma=1.0, tekrar=20000, seed=1):
    rng = random.Random(seed)
    ort = []
    for _ in range(tekrar):
        ortak = rng.gauss(0, 1)
        xs = [sigma * (math.sqrt(rho) * ortak + math.sqrt(1 - rho) * rng.gauss(0, 1)) for _ in range(B)]
        ort.append(sum(xs) / B)
    m = sum(ort) / len(ort)
    return sum((o - m) ** 2 for o in ort) / len(ort)

print("\n== B tahminin ortalamasının varyansı (sigma^2=1)")
print("  rho     B=1     B=10    B=100   teori(B=100)  taban(rho)")
for rho in [0.0, 0.3, 0.7]:
    v = [ortalama_varyansi(B, rho) for B in (1, 10, 100)]
    teori = rho + (1 - rho) / 100
    print(f"  {rho:.1f}   {v[0]:.3f}   {v[1]:.3f}   {v[2]:.3f}   {teori:.3f}         {rho:.3f}")

# ---------- 3) Veri: 10 özellik, 2'si bilgili, %10 etiket gürültüsü ----------
def veri_uret(n, seed):
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n):
        x = [rng.uniform(-1, 1) for _ in range(10)]
        etiket = 1 if x[0] * x[0] + x[1] * x[1] < 0.5 else 0   # daire içi/dışı
        if rng.random() < 0.10:
            etiket = 1 - etiket
        X.append(x); y.append(etiket)
    return X, y

# ---------- 4) Sıfırdan CART (Gini) ----------
def gini(sayac, n):
    return 1.0 - sum((c / n) ** 2 for c in sayac.values())

def en_iyi_bolme(X, y, idx, ozellikler):
    n = len(idx)
    ebeveyn = Counter(y[i] for i in idx)
    en_iyi = (gini(ebeveyn, n), None, None)   # (ağırlıklı gini, özellik, eşik)
    for j in ozellikler:
        sirali = sorted(idx, key=lambda i: X[i][j])
        sol = Counter(); sag = Counter(ebeveyn)
        for k in range(n - 1):
            i = sirali[k]
            sol[y[i]] += 1; sag[y[i]] -= 1
            a, b = X[i][j], X[sirali[k + 1]][j]
            if a == b:
                continue
            nl = k + 1; nr = n - nl
            g = (nl * gini(sol, nl) + nr * gini(sag, nr)) / n
            if g < en_iyi[0] - 1e-12:
                en_iyi = (g, j, (a + b) / 2)
    return en_iyi

def agac_kur(X, y, idx, max_features, rng, min_yaprak=1):
    sayac = Counter(y[i] for i in idx)
    cogunluk = sayac.most_common(1)[0][0]
    if len(sayac) == 1 or len(idx) <= min_yaprak:
        return cogunluk
    p = len(X[0])
    ozellikler = rng.sample(range(p), max_features) if max_features < p else range(p)
    _, j, esik = en_iyi_bolme(X, y, idx, ozellikler)
    if j is None:
        return cogunluk
    sol = [i for i in idx if X[i][j] <= esik]
    sag = [i for i in idx if X[i][j] > esik]
    return (j, esik, agac_kur(X, y, sol, max_features, rng, min_yaprak),
                     agac_kur(X, y, sag, max_features, rng, min_yaprak))

def agac_tahmin(dugum, x):
    while isinstance(dugum, tuple):
        j, esik, sol, sag = dugum
        dugum = sol if x[j] <= esik else sag
    return dugum

# ---------- 5) Orman: bagging + OOB ----------
def orman_egit(X, y, B, max_features, seed=0):
    rng = random.Random(seed)
    n = len(X)
    agaclar, torba_disi = [], []
    for _ in range(B):
        torba = [rng.randrange(n) for _ in range(n)]
        agaclar.append(agac_kur(X, y, torba, max_features, rng))
        torba_disi.append(set(range(n)) - set(torba))
    return agaclar, torba_disi

def orman_tahmin(agaclar, x):
    oylar = sum(agac_tahmin(a, x) for a in agaclar)
    return 1 if 2 * oylar > len(agaclar) else 0   # eşitlikte 0

def dogruluk(agaclar, X, y):
    return sum(orman_tahmin(agaclar, x) == t for x, t in zip(X, y)) / len(y)

def oob_dogruluk(agaclar, torba_disi, X, y):
    dogru = sayilan = 0
    for i in range(len(X)):
        oylar = [agac_tahmin(a, X[i]) for a, td in zip(agaclar, torba_disi) if i in td]
        if not oylar:
            continue
        tahmin = 1 if 2 * sum(oylar) > len(oylar) else 0
        dogru += (tahmin == y[i]); sayilan += 1
    return dogru / sayilan, sayilan

Xtr, ytr = veri_uret(300, seed=10)
Xte, yte = veri_uret(2000, seed=20)

print("\n== Tek ağaç (budamasız, tüm veri)")
tek = agac_kur(Xtr, ytr, list(range(len(Xtr))), 10, random.Random(0))
print(f"eğitim doğruluğu={dogruluk([tek], Xtr, ytr):.3f}  test doğruluğu={dogruluk([tek], Xte, yte):.3f}")

print("\n== Ağaç sayısı B'ye göre test doğruluğu (ortalama, 3 tohum)")
print("   B   bagging(m=10)   RF(m=3)")
sonuc = {}
for m in (10, 3):
    modeller = [orman_egit(Xtr, ytr, 100, m, seed=s) for s in range(3)]
    sonuc[m] = modeller
for B in (1, 5, 25, 100):
    satir = []
    for m in (10, 3):
        accs = [dogruluk(ag[:B], Xte, yte) for ag, _ in sonuc[m]]
        satir.append(sum(accs) / len(accs))
    print(f" {B:3d}      {satir[0]:.3f}          {satir[1]:.3f}")

print("\n== OOB tahmini vs gerçek test doğruluğu (B=100, tohum 0)")
for m in (10, 3):
    ag, td = sonuc[m][0]
    oob, sayilan = oob_dogruluk(ag, td, Xtr, ytr)
    print(f"m={m:2d}: OOB={oob:.3f} ({sayilan}/300 örnek)  test={dogruluk(ag, Xte, yte):.3f}  eğitim={dogruluk(ag, Xtr, ytr):.3f}")


# ---------- 6) Veri B: bir baskın + dokuz zayıf ama yararlı özellik ----------
def veri_uret_b(n, seed):
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n):
        x = [rng.uniform(-1, 1) for _ in range(10)]
        skor = 1.5 * x[0] + sum(x[1:])
        X.append(x); y.append(1 if skor + rng.gauss(0, 0.3) > 0 else 0)
    return X, y

def korelasyon_tablosu(Xtr, ytr, Xte, yte, ms):
    for m in ms:
        ag, _ = orman_egit(Xtr, ytr, 30, m, seed=5)
        tahminler = [[agac_tahmin(a, x) for x in Xte] for a in ag]
        uyum = [sum(p == q for p, q in zip(tahminler[i], tahminler[k])) / len(Xte)
                for i in range(len(ag)) for k in range(i + 1, len(ag))]
        tekil = sum(sum(p == t for p, t in zip(tp, yte)) / len(yte) for tp in tahminler) / len(ag)
        orman100 = sum(dogruluk(orman_egit(Xtr, ytr, 100, m, seed=s)[0], Xte, yte) for s in range(3)) / 3
        print(f"m={m:2d}: ikili uyum={sum(uyum)/len(uyum):.3f}  tek ağaç={tekil:.3f}  orman(100, 3 tohum ort.)={orman100:.3f}")

print("\n== Veri A: m taraması")
korelasyon_tablosu(Xtr, ytr, Xte, yte, (10, 5, 3, 1))
XtrB, ytrB = veri_uret_b(300, 11); XteB, yteB = veri_uret_b(2000, 21)
print("\n== Veri B: m taraması")
korelasyon_tablosu(XtrB, ytrB, XteB, yteB, (10, 5, 3, 1))
```

## 5. Sonuçlar ve Yorumlar

### Deney 1: Bootstrap oranı

```
n=    5  simülasyon=0.6741  teori=0.6723
n=   10  simülasyon=0.6516  teori=0.6513
n=  100  simülasyon=0.6330  teori=0.6340
n= 1000  simülasyon=0.6326  teori=0.6323
limit 1-1/e = 0.6321
```

Formül simülasyonla örtüşüyor ve $n \approx 100$'den itibaren pratikte $0.632$'ye oturuyor. Her ağaç verinin yaklaşık üçte birini **hiç görmüyor**.

### Deney 2: Korelasyonlu ortalama

```
  rho     B=1     B=10    B=100   teori(B=100)  taban(rho)
  0.0   0.989   0.100   0.010   0.010         0.000
  0.3   0.993   0.370   0.307   0.307         0.300
  0.7   1.002   0.730   0.703   0.703         0.700
```

$\rho = 0$ iken 100 tahmin varyansı 100 kat düşürüyor. $\rho = 0.7$ iken 1'den 100 tahmine geçmek varyansı yalnızca $1.00 \to 0.70$'e indiriyor: **ağaç sayısı korelasyonu telafi edemez.** Rastgele ormandaki bütün "rastgelelik" bu $\rho$'yu düşürmek içindir.

### Deney 3: Tek ağaç ve ağaç sayısı (Veri A)

```
== Tek ağaç (budamasız, tüm veri)
eğitim doğruluğu=1.000  test doğruluğu=0.731

   B   bagging(m=10)   RF(m=3)
   1      0.745          0.670
   5      0.787          0.733
  25      0.818          0.791
 100      0.826          0.802
```

- Tek ağaç eğitim verisini ezberliyor (%100) ama testte %73.1'de kalıyor: tipik yüksek varyans.
- Ağaç ekledikçe test doğruluğu **artıyor ve doyuyor** (25 → 100 arasında yalnızca +0.8 puan). Ağaç eklemek aşırı uyum yaratmaz, sadece hesaplama maliyeti getirir; Bölüm 3'teki formülün ikinci teriminin sönmesi budur.
- $B = 1$'de RF ağacı bagging ağacından belirgin şekilde **kötü** (0.670 vs 0.745): her bölmede 10 yerine 3 özelliğe bakan ağaç daha zayıftır. Rastgele orman tek tek ağaçları değil, **topluluğu** iyileştirmeye çalışır.

### Deney 4: OOB tahmini

```
m=10: OOB=0.830 (300/300 örnek)  test=0.828  eğitim=1.000
m= 3: OOB=0.803 (300/300 örnek)  test=0.798  eğitim=1.000
```

Her eğitim örneği için yalnızca onu torbasında **görmemiş** ağaçların (100 ağacın ortalama ~37'si) oyuyla tahmin yapıp doğruluğu ölçüyoruz. OOB doğruluğu, 2 000 noktalık ayrı test kümesindeki doğruluğu yarım puan farkla yakalıyor. Buna karşılık ormanın **eğitim doğruluğu %100** ve hiçbir şey söylemiyor: her eğitim noktası, ağaçların ~%63'ünde ezberlenmiş durumda.

Pratik sonuç: rastgele ormanda OOB hatası, çapraz doğrulamaya (2026-11-21 notu) neredeyse bedava bir alternatiftir; scikit-learn'de `RandomForestClassifier(oob_score=True)` ile açılır ve `oob_score_` niteliğinde okunur.

### Deney 5: `max_features` (m) taraması, iki farklı veri

```
== Veri A: m taraması
m=10: ikili uyum=0.745  tek ağaç=0.738  orman(100, 3 tohum ort.)=0.826
m= 5: ikili uyum=0.686  tek ağaç=0.707  orman(100, 3 tohum ort.)=0.833
m= 3: ikili uyum=0.631  tek ağaç=0.671  orman(100, 3 tohum ort.)=0.802
m= 1: ikili uyum=0.552  tek ağaç=0.583  orman(100, 3 tohum ort.)=0.711

== Veri B: m taraması
m=10: ikili uyum=0.673  tek ağaç=0.702  orman(100, 3 tohum ort.)=0.793
m= 5: ikili uyum=0.637  tek ağaç=0.689  orman(100, 3 tohum ort.)=0.813
m= 3: ikili uyum=0.625  tek ağaç=0.688  orman(100, 3 tohum ort.)=0.832
m= 1: ikili uyum=0.579  tek ağaç=0.652  orman(100, 3 tohum ort.)=0.858
```

"İkili uyum", iki ağacın test noktalarında aynı oyu verme oranı: $\rho$'nun sezgisel bir ölçüsü. Her iki veride de $m$ azaldıkça **uyum düşüyor** (ağaçlar çeşitleniyor) ve **tek ağaç doğruluğu düşüyor** (ağaçlar zayıflıyor). Ormanın doğruluğu bu iki etkinin dengesidir ve iki veri ters sonuç veriyor:

- **Veri A** (2 bilgili + 8 gürültü): $m = 1$'de bir bölmede bakılan tek özellik %80 olasılıkla gürültüdür; ağaçlar o kadar zayıflar ki çeşitlilik bunu telafi edemez (0.711). En iyisi $m = 5$; sklearn'ün varsayılanı $\lfloor\sqrt{10}\rfloor = 3$ burada bagging'in ($m = 10$) bile gerisinde kalıyor.
- **Veri B** (1 baskın + 9 yararlı): $m = 10$'da her ağaç köke $x_0$'ı koyuyor ve ağaçlar birbirine benziyor. $m$ küçüldükçe zayıf özellikler de kullanılıyor, ağaçlar çeşitleniyor ve orman **6.5 puan** iyileşiyor (0.793 → 0.858). Burada en iyisi $m = 1$.

Ders: `max_features` bir **hiperparametredir**, sabit bir kural değil. $\sqrt{p}$ iyi bir başlangıç noktasıdır; doğrusu OOB skoru ya da çapraz doğrulamayla seçmektir (Ders 8 – 5.1 GridSearchCV).

## 6. Sık Yapılan Hatalar

**1. Ormanın eğitim doğruluğuna bakmak.** Deney 4'te eğitim doğruluğu %100, test %80. Rastgele ormanda eğitim skoru neredeyse her zaman anlamsızdır; OOB ya da ayrı bir doğrulama kümesi kullanın.

**2. "Çok ağaç aşırı uyuma yol açar" sanmak.** `n_estimators` artınca test hatası düşer ve doyar (Deney 3). Aşırı uyumu kontrol eden ağaç **sayısı** değil, ağaçların **derinliği** (`max_depth`, `min_samples_leaf`) ve aralarındaki korelasyondur. `n_estimators`'ı GridSearch ile "ayarlamak" yerine doyduğu yere kadar artırmak yeterlidir.

**3. `max_features`'ı ayarlamamak.** Deney 5'te aynı kodla, yalnızca $m$ değiştirilerek 0.711 ile 0.833 (Veri A) ve 0.793 ile 0.858 (Veri B) arasında sonuçlar alındı. Bu, `n_estimators`'tan çok daha etkili bir ayardır.

**4. Bootstrap'ı yerine koymadan yapmak.** Yerine koymadan $n$ örnek çekmek, aynı kümeyi karıştırmaktan ibarettir: bütün ağaçlar aynı veriyle eğitilir (rastgelelik yalnızca `max_features`'tan gelir) ve torba dışı örnek kalmaz, OOB hesaplanamaz.

**5. OOB'u bütün ağaçlarla hesaplamak.** Bir örneğin OOB tahmini **yalnızca onu görmemiş** ağaçların oyuyla yapılmalıdır. Bütün ağaçların oyunu kullanırsanız eğitim doğruluğunu (%100) hesaplamış olursunuz. Koddaki `if i in td` satırı bu yüzden var.

**6. Orman önem skorlarına (`feature_importances_`) körü körüne güvenmek.** Gini tabanlı önem, çok sayıda farklı değeri olan (sürekli veya kimlik benzeri) özellikleri kayırır: entropi notundaki "kimlik sütunu tuzağı"nın orman versiyonu. Önem sıralaması için permütasyon önemi (`sklearn.inspection.permutation_importance`) daha güvenilirdir.

## 7. scikit-learn Karşılığı

```python
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier
from sklearn.tree import DecisionTreeClassifier

rf = RandomForestClassifier(n_estimators=300, max_features="sqrt",
                            oob_score=True, random_state=0, n_jobs=-1)
rf.fit(X_train, y_train)
print("OOB doğruluğu:", rf.oob_score_)

# Saf bagging = her bölmede bütün özellikler (max_features=None veya 1.0)
bag = RandomForestClassifier(n_estimators=300, max_features=None, oob_score=True)
# ya da genel amaçlı: BaggingClassifier(DecisionTreeClassifier(), n_estimators=300, oob_score=True)
```

Bu nottaki `orman_egit(..., max_features=m)` ile `RandomForestClassifier(max_features=m)` aynı fikri uygular; sklearn ayrıca ağaçları paralel eğitir ve yaprakta oy yerine sınıf olasılıklarının ortalamasını alır (*soft voting*).

## 8. Alıştırma

**a)** $n = 4$ örnekli bir veri setinden bootstrap örneklemi çekiliyor. Belirli bir örneğin torba dışında kalma olasılığını hesaplayın. Bir torbada beklenen farklı örnek sayısı kaçtır?

**b)** Her ağacın tahmin varyansı $\sigma^2 = 4$, ağaçlar arası korelasyon $\rho = 0.5$ olsun. $B = 10$ ve $B \to \infty$ için ormanın varyansını hesaplayın. `max_features` düşürülerek $\rho = 0.2$'ye inildiğinde, ama bu sırada her ağacın varyansı $\sigma^2 = 5$'e çıktığında, $B \to \infty$ varyansı ne olur? Değişiklik iyi mi?

**c)** 5 ağaçlı bir ormanda 7. eğitim örneği 2. ve 4. ağaçların torbasında yer alıyor. Ağaçların bu örnek için oyları sırasıyla $[1, 1, 0, 1, 0]$, gerçek etiket $0$. Ormanın bu örnekteki eğitim tahmini ve OOB tahmini nedir? Hangisi doğru?

<details>
<summary>Çözüm</summary>

**a)** $P(\text{torba dışı}) = (3/4)^4 = 81/256 \approx 0.316$. Beklenen farklı örnek sayısı $4 \times (1 - 0.316) = 2.73$. (Limit değer $0.368$'e göre biraz düşük; küçük $n$'de torba dışı oranı daha azdır, Deney 1'deki $n = 5$ satırıyla da uyumlu.)

**b)** $B = 10$: $0.5 \cdot 4 + \frac{0.5}{10} \cdot 4 = 2 + 0.2 = 2.2$. $B \to \infty$: $\rho\sigma^2 = 0.5 \cdot 4 = 2.0$.
Yeni ayarda $B \to \infty$: $0.2 \cdot 5 = 1.0$. Varyans tabanı yarıya iniyor, yani tek ağaçlar daha oynak olsa da topluluk daha kararlı. Ancak bu yalnızca **varyans** kısmıdır: $m$ küçülünce ağaçların **yanlılığı** da artabilir (Deney 5, Veri A'da $m = 1$'deki çöküş tam olarak budur). Karar her zaman doğrulama hatasıyla verilmelidir.

**c)** Eğitim tahmini (5 ağacın tamamı): oylar $1+1+0+1+0 = 3$ / 5 → **1** (yanlış). OOB tahmini yalnızca örneği görmemiş ağaçlarla (1., 3. ve 5.): oylar $[1, 0, 0]$ → **0** (doğru). Bu örnekte farkın sebebi, örneği torbasında görüp ezberlemiş 2. ve 4. ağaçların "1" demesidir: eğitim tahmini ezberden etkilenir, OOB tahmini etkilenmez.

</details>
