# Olasılık Kalibrasyonunu Sıfırdan Yazmak: Güvenilirlik Diyagramı, Brier/ECE, Platt Ölçeklemesi ve İzotonik Regresyon

> **Bağlantılı olduğu dersler:** Ders 4 – Sınıflandırma · Ders 5 – Churn Tahmini · Ders 8 – Naive Bayes · Ders 3 – Bölüm 6.4: Softmax ve Sıcaklık · Ek not 2026-11-17 (Dengesiz Veride Metrik Seçimi), Ek not 2026-11-23 (Naive Bayes), Ek not 2026-11-29 (Doğrusal SVM), Ek not 2026-12-04 (Lojistik Regresyon)
> **Seviye:** Orta · **Gereksinim:** Sadece standart Python (ek kütüphane yok, Python 3.8+)

## 1. Neden Ayrı Bir Not?

Önceki notlarda iki kez aynı uyarıyla karşılaştık: Naive Bayes notunda "`predict_proba` çıktısını kalibre edilmiş olasılık sanmayın", SVM notunda "$w^\top x + b$ olasılık değildir, gerekirse Platt ölçeklemesi kullanın". Bu notta o uyarıların ne anlama geldiğini, nasıl ölçüldüğünü ve nasıl düzeltildiğini sıfırdan yazacağız.

Bir sınıflandırıcıdan iki farklı şey isteyebiliriz:

1. **Sıralama (ayırt etme):** Riskli müşteriyi risksizden **daha yükseğe** koymak. Bunu AUC ölçer.
2. **Kalibrasyon:** "%80" dediği müşterilerin **gerçekten yaklaşık %80'inin** ayrılması.

Bu ikisi birbirinden bağımsızdır. Aşağıda göreceğimiz gibi, AUC'si birebir aynı üç model, olasılıkları açısından tamamen farklı olabilir. Sadece sıralama yapıyorsanız (ilk 1000 müşteriye kampanya gönder) kalibrasyon önemsizdir. Ama olasılığı **bir sayı olarak** kullanıyorsanız önemlidir:

- **Beklenen maliyet / kâr:** "Ayrılma olasılığı × müşteri değeri > kampanya maliyeti ise ara" kuralı, olasılık %30 yerine %60 diyorsa iki kat yanlış karar verir.
- **Eşik seçimi:** Maliyete dayalı optimal eşik $t^* = \frac{C_{FP}}{C_{FP} + C_{FN}}$ formülü yalnızca kalibre olasılıklar için geçerlidir.
- **Model birleştirme:** Farklı modellerin olasılıklarını ortalamak, ancak hepsi aynı "dili" konuşuyorsa anlamlıdır.
- **Risk raporlama:** Tıpta, kredi riskinde ve sigortada sayının kendisi rapora girer.

## 2. Kalibrasyonu Tanımlamak ve Ölçmek

Bir model $\hat p(x)$ üretiyor olsun. Model **kalibre** ise, tahmini $p$ olan tüm örnekler arasında pozitiflerin oranı $p$'dir:

$$P\big(Y = 1 \mid \hat p(X) = p\big) = p \qquad \text{her } p \text{ için}.$$

### 2.1 Güvenilirlik diyagramı (reliability diagram)

Tahminleri $[0, 0.1), [0.1, 0.2), \dots$ gibi kutulara ayırın; her kutuda **ortalama tahmini** (x ekseni) ve **gözlenen pozitif oranını** (y ekseni) çizin. Kalibre bir model köşegen üzerinde durur.

- Yüksek tahminlerde noktalar köşegenin **altında**, düşük tahminlerde **üstünde** kalıyorsa (model "%98" diyor ama gerçek oran %85, "%2" diyor ama gerçek oran %17) model **aşırı emindir**. Naive Bayes, derin ağaçlar ve ezberleyen sinir ağları sıklıkla böyledir.
- Tersi (tahminler 0.5'e doğru sıkışmış; yüksek tahminlerde köşegenin üstü, düşüklerde altı) **çekingen** modeldir. Rastgele orman ve güçlü düzenlileştirilmiş modeller sıklıkla böyledir.

### 2.2 Üç ölçüt

| Ölçüt | Formül | Not |
|---|---|---|
| **Brier skoru** | $\frac{1}{n}\sum_i (\hat p_i - y_i)^2$ | Olasılıklar için MSE; hem sıralamayı hem kalibrasyonu ölçer. Düşük iyidir. |
| **Log-kayıp** | $-\frac{1}{n}\sum_i \big[y_i \log \hat p_i + (1 - y_i)\log(1 - \hat p_i)\big]$ | Emin ama yanlış tahmini sert cezalandırır; $\hat p = 0$ ve $y = 1$ ise **sonsuzdur**. |
| **ECE** (beklenen kalibrasyon hatası) | $\sum_k \frac{n_k}{n}\,\big\lvert \bar p_k - \bar y_k \big\rvert$ | Güvenilirlik diyagramındaki sapmaların ağırlıklı ortalaması; yalnızca kalibrasyonu ölçer. |

Brier ve log-kayıp **uygun skorlama kurallarıdır** (*proper scoring rules*): beklenen değerleri, model gerçek olasılığı söylediğinde en küçüktür. Bu yüzden ikisi de kalibrasyon bozukluğunu cezalandırır. Brier skoru Murphy ayrışımıyla

$$\text{Brier} \approx \underbrace{\text{güvenilirlik}}_{\text{kalibrasyon hatası}} - \underbrace{\text{çözünürlük}}_{\text{ayırt etme}} + \underbrace{\bar y (1 - \bar y)}_{\text{belirsizlik}}$$

parçalarına ayrılır: kalibrasyon yalnızca ilk terimi düzeltebilir; ikinci terim modelin sıralama gücüdür.

ECE ise kutulamaya bağlı, **yanlı** bir tahmincidir: kusursuz kalibre bir model bile sonlu örneklemde ECE > 0 verir (Alıştırma b).

## 3. İki Düzeltme Yöntemi

İkisinin de fikri aynıdır: Modeli olduğu gibi bırak, çıktısına **monoton artan** bir $g$ fonksiyonu uygula: $\hat p_{\text{yeni}} = g(s)$. $g$, modelin **görmediği** ayrı bir kalibrasyon setinde öğrenilir. $g$ monoton olduğu için sıralama, dolayısıyla AUC değişmez (izotonikte eşitlikler oluşabildiği için çok az düşebilir).

### 3.1 Platt ölçeklemesi (sigmoid)

$$g(s) = \sigma(a s + b) = \frac{1}{1 + e^{-(a s + b)}}$$

Bu, skoru tek değişkenli girdi olarak kullanan bir **lojistik regresyondur**; $a, b$ log-kaybı küçültecek şekilde bulunur (bkz. 2026-12-04 lojistik regresyon notu). İki parametre olduğu için Newton yöntemi birkaç adımda yakınsar. Platt'ın orijinal makalesindeki küçük bir incelik: hedefler 1 ve 0 yerine

$$t_+ = \frac{N_+ + 1}{N_+ + 2}, \qquad t_- = \frac{1}{N_- + 2}$$

alınır. Bu, ayrılabilir kalibrasyon setinde $a$'nın sonsuza kaçmasını engeller (Laplace düzleştirmesinin aynı fikri).

- **Güçlü yanı:** 2 parametre, az veriyle bile kararlı.
- **Zayıf yanı:** Bozulma gerçekten sigmoid biçimli değilse düzeltemez.
- **Önemli özel durum:** Skor zaten bir log-odds ise ($s = \text{logit}(\hat p)$) ve $b = 0$ sabitlenirse bu, sinir ağlarında kullanılan **sıcaklık ölçeklemesidir** (*temperature scaling*), $a = 1/T$ (Alıştırma a).

### 3.2 İzotonik regresyon (PAV algoritması)

$g$ için hiçbir biçim varsaymaz; yalnızca **monoton artan basamak fonksiyonu** olmasını ister ve kalibrasyon setinde $\sum (g(s_i) - y_i)^2$'yi küçültür. Çözümü **Pool Adjacent Violators (PAV)** algoritması tek geçişte bulur:

```
örnekleri skora göre sırala; eşit skorlu örnekleri tek blokta topla
her yeni blok için:
    sona ekle
    sondan bir önceki bloğun ortalaması ≥ son bloğun ortalaması olduğu sürece:
        bu iki bloğu birleştir (ortalama = toplam y / toplam adet)
```

Sonuçta her blok bir basamaktır; basamak yüksekliği o bloktaki pozitif oranıdır.

- **Güçlü yanı:** Her monoton bozulmayı düzeltebilir.
- **Zayıf yanı:** Basamak sayısı veriyle büyür; az veride ezberler. Uçlardaki bloklar kolayca **tam 0 veya tam 1** olur ve log-kayıp sonsuza gider.

## 4. Elle Bir Örnek

Sıralı 8 örnek:

| skor $s$ | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
|---|---|---|---|---|---|---|---|---|
| $y$ | 0 | 1 | 0 | 0 | 1 | 1 | 0 | 1 |

**PAV adım adım** (blokları `{y değerleri}=ortalama` diye yazalım):

1. `{0}=0`, `{1}=1`: sıra doğru.
2. `{0}` gelir: $1 \ge 0$ ihlal → `{1,0}=0.5`. Öncesi `{0}=0` < 0.5, tamam.
3. `{0}` gelir: $0.5 \ge 0$ ihlal → `{1,0,0}=1/3`. Öncesi 0 < 1/3, tamam.
4. `{1}`, sonra yine `{1}` gelir: $1 \ge 1$ → `{1,1}=1` (eşitlik de birleştirilir).
5. `{0}` gelir: $1 \ge 0$ ihlal → `{1,1,0}=2/3`. Öncesi 1/3 < 2/3, tamam.
6. `{1}=1`: sıra doğru.

Sonuç: $g = 0$ ($s = 0.1$), $1/3$ ($s \in [0.2, 0.4]$), $2/3$ ($s \in [0.5, 0.7]$), $1$ ($s = 0.8$). Dört basamak; ilk ve son basamak **tam 0 ve tam 1**, yani bu kalibratörle $s = 0.1$ alan bir pozitif örneğin log-kaybı sonsuzdur.

**Brier ve ECE (2 kutu):** Skorları olasılık kabul edersek
$\text{Brier} = \frac{1}{8}(0.01 + 0.64 + 0.09 + 0.16 + 0.25 + 0.16 + 0.49 + 0.04) = \frac{1.84}{8} = 0.23$.
Kutu $[0, 0.5)$: ortalama tahmin 0.25, gözlenen oran $1/4 = 0.25$, fark 0.
Kutu $[0.5, 1]$: ortalama tahmin 0.65, gözlenen oran $3/4 = 0.75$, fark 0.10.
$\text{ECE} = \frac{4}{8} \cdot 0 + \frac{4}{8} \cdot 0.10 = 0.05$.

Aşağıdaki kod bu sayıları birebir verir (`izotonik_fit` → `([0.1, 0.2, 0.5, 0.8], [0.0, 0.333, 0.667, 1.0])`, `brier` → 0.23, `ece(..., m=2)` → 0.05).

## 5. Çalışan Örnek (Kütüphanesiz)

### 5.1 Araçlar

Ölçütler, AUC (Mann–Whitney sıra formülüyle), Platt (Newton), izotonik (PAV) ve sentetik veri. Verinin gerçek olasılığı bilinir: $z = 1.5 x_1 - x_2 + 0.3$, $P(y = 1 \mid x) = \sigma(z)$. Böylece her modeli "gerçek olasılık" ile kıyaslayabiliriz.

```python
import math, random, bisect

def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)

def logit(p, eps=1e-12):
    p = min(max(p, eps), 1 - eps)
    return math.log(p / (1 - p))

# ---------- Ölçütler ----------
def brier(y, p):
    return sum((pi - yi) ** 2 for yi, pi in zip(y, p)) / len(y)

def log_kayip(y, p, eps=1e-12):
    s = 0.0
    for yi, pi in zip(y, p):
        pi = min(max(pi, eps), 1 - eps)
        s -= yi * math.log(pi) + (1 - yi) * math.log(1 - pi)
    return s / len(y)

def kutula(y, p, m=10):
    """Eşit genişlikli m kutu: (ortalama tahmin, gözlenen oran, adet) listesi."""
    kutular = [[0.0, 0, 0] for _ in range(m)]
    for yi, pi in zip(y, p):
        k = min(int(pi * m), m - 1)
        kutular[k][0] += pi; kutular[k][1] += yi; kutular[k][2] += 1
    return [(s / n, o / n, n) for s, o, n in kutular if n > 0]

def ece(y, p, m=10):
    n = len(y)
    return sum(c / n * abs(ort - oran) for ort, oran, c in kutula(y, p, m))

def auc(y, s):
    """Mann–Whitney: rastgele bir pozitifin skoru rastgele bir negatifinkinden büyük olma olasılığı."""
    sirali = sorted(range(len(s)), key=lambda i: s[i])
    rank = [0.0] * len(s); i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[sirali[j + 1]] == s[sirali[i]]:
            j += 1
        for k in range(i, j + 1):
            rank[sirali[k]] = (i + j) / 2 + 1   # eşitlere ortalama sıra
        i = j + 1
    n1 = sum(y); n0 = len(y) - n1
    r1 = sum(r for r, yi in zip(rank, y) if yi == 1)
    return (r1 - n1 * (n1 + 1) / 2) / (n1 * n0)

# ---------- Platt ölçeklemesi ----------
def platt_fit(s, y, iter=50):
    """p = sigmoid(a*s + b); log-kayıp Newton yöntemiyle küçültülür."""
    n1 = sum(y); n0 = len(y) - n1
    t1, t0 = (n1 + 1) / (n1 + 2), 1 / (n0 + 2)       # Platt'ın yumuşatılmış hedefleri
    t = [t1 if yi == 1 else t0 for yi in y]
    a, b = 0.0, logit((n1 + 1) / (len(y) + 2))
    for _ in range(iter):
        ga = gb = haa = hab = hbb = 0.0
        for si, ti in zip(s, t):
            p = sigmoid(a * si + b)
            r = p - ti; w = p * (1 - p)
            ga += r * si; gb += r
            haa += w * si * si; hab += w * si; hbb += w
        haa += 1e-12; hbb += 1e-12
        det = haa * hbb - hab * hab
        da = (hbb * ga - hab * gb) / det
        db = (haa * gb - hab * ga) / det
        a -= da; b -= db
        if abs(da) + abs(db) < 1e-10:
            break
    return a, b

def platt_tahmin(model, s):
    a, b = model
    return [sigmoid(a * si + b) for si in s]

# ---------- İzotonik regresyon (PAV) ----------
def izotonik_fit(s, y):
    """Pool Adjacent Violators: skora göre sırala, sırayı bozan komşu blokları birleştir."""
    sira = sorted(range(len(s)), key=lambda i: s[i])
    bloklar = []                      # [toplam_y, adet, min_skor]
    for i in sira:
        if bloklar and bloklar[-1][2] == s[i]:      # eşit skorlar baştan tek blok
            bloklar[-1][0] += y[i]; bloklar[-1][1] += 1
        else:
            bloklar.append([y[i], 1, s[i]])
        while len(bloklar) > 1 and bloklar[-2][0] / bloklar[-2][1] >= bloklar[-1][0] / bloklar[-1][1]:
            t, c, _ = bloklar.pop()
            bloklar[-1][0] += t; bloklar[-1][1] += c
    esikler = [b[2] for b in bloklar]
    degerler = [b[0] / b[1] for b in bloklar]
    return esikler, degerler

def izotonik_tahmin(model, s):
    esikler, degerler = model
    return [degerler[max(bisect.bisect_right(esikler, si) - 1, 0)] for si in s]

# ---------- Veri ----------
def gercek_logit(x1, x2):
    return 1.5 * x1 - 1.0 * x2 + 0.3

def veri(n, rng):
    X, y, z = [], [], []
    for _ in range(n):
        x1, x2 = rng.gauss(0, 1), rng.gauss(0, 1)
        zi = gercek_logit(x1, x2)
        X.append((x1, x2)); z.append(zi)
        y.append(1 if rng.random() < sigmoid(zi) else 0)
    return X, y, z

def rapor(ad, y, p):
    print(f"{ad:<26} Brier={brier(y, p):.4f}  LogKayıp={log_kayip(y, p):.4f}  "
          f"ECE={ece(y, p):.4f}  AUC={auc(y, p):.4f}")
```

### 5.2 Deney 1: Aynı AUC, çok farklı olasılıklar

Gerçek log-odds $z$'yi 3 ile çarpan bir model (aşırı emin) ve 0.4 ile çarpan bir model (çekingen) düşünelim. Sıralama değişmediği için AUC üçünde de aynıdır.

```python
rng = random.Random(42)
_, y, z = veri(20000, rng)
modeller = {
    "gerçek olasılık":   [sigmoid(zi) for zi in z],
    "aşırı emin  σ(3z)":  [sigmoid(3 * zi) for zi in z],
    "çekingen  σ(0.4z)":  [sigmoid(0.4 * zi) for zi in z],
}
for ad, p in modeller.items():
    rapor(ad, y, p)
print()
print("Güvenilirlik tablosu (aşırı emin model):")
print(" ort.tahmin  gözlenen   adet")
for ort, oran, c in kutula(y, modeller["aşırı emin  σ(3z)"]):
    print(f"   {ort:.3f}     {oran:.3f}   {c:5d}")
```

```
gerçek olasılık            Brier=0.1591  LogKayıp=0.4809  ECE=0.0074  AUC=0.8458
aşırı emin  σ(3z)          Brier=0.1837  LogKayıp=0.6951  ECE=0.1397  AUC=0.8458
çekingen  σ(0.4z)          Brier=0.1795  LogKayıp=0.5422  ECE=0.1282  AUC=0.8458

Güvenilirlik tablosu (aşırı emin model):
 ort.tahmin  gözlenen   adet
   0.021     0.170    5691
   0.147     0.353    1012
   0.248     0.417     719
   0.348     0.435     619
   0.449     0.511     617
   0.551     0.472     576
   0.652     0.595     697
   0.753     0.583     821
   0.854     0.639    1151
   0.983     0.853    8097
```

### 5.3 Deney 2: Gerçek bir model — aynı bilgiyi dört kez sayan Naive Bayes

Veri, Gauss Naive Bayes'in varsayımlarına **tam uyan** biçimde üretiliyor: $y \sim \text{Bernoulli}(0.5)$, $x_1 \mid y \sim \mathcal N(\pm 1, 1)$, $x_2 \mid y \sim \mathcal N(\pm 0.5, 1)$. Bayes-optimal log-odds $2x_1 + x_2$'dir. Sonra $x_1$'in 3 tane neredeyse aynı kopyasını ekliyoruz; bu, gerçek hayatta birbiriyle yüksek korelasyonlu özelliklerin (ör. "toplam harcama", "aylık ortalama harcama", "son 3 ay harcaması") yaptığı şeydir. Eğitim (5000) / kalibrasyon (2000) / test (20000) ayrı setlerdir.

```python

def nb_veri(n, rng, kopya=0):
    """y ~ Bernoulli(0.5); x1 | y ~ N(±1, 1), x2 | y ~ N(±0.5, 1); x1'in 'kopya' tane gürültülü kopyası eklenir."""
    X, y = [], []
    for _ in range(n):
        yi = 1 if rng.random() < 0.5 else 0
        isaret = 1 if yi == 1 else -1
        x1 = rng.gauss(isaret * 1.0, 1); x2 = rng.gauss(isaret * 0.5, 1)
        X.append([x1, x2] + [x1 + rng.gauss(0, 0.1) for _ in range(kopya)])
        y.append(yi)
    return X, y

def gnb_fit(X, y):
    d = len(X[0]); par = {}
    for c in (0, 1):
        Xc = [x for x, yi in zip(X, y) if yi == c]
        mu = [sum(x[j] for x in Xc) / len(Xc) for j in range(d)]
        var = [sum((x[j] - mu[j]) ** 2 for x in Xc) / len(Xc) for j in range(d)]
        par[c] = (len(Xc) / len(X), mu, var)
    return par

def gnb_skor(par, x):
    """log P(y=1|x) - log P(y=0|x)  (log-odds)."""
    def lp(c):
        oncul, mu, var = par[c]
        return math.log(oncul) + sum(-0.5 * math.log(2 * math.pi * v) - (xi - m) ** 2 / (2 * v)
                                     for xi, m, v in zip(x, mu, var))
    return lp(1) - lp(0)

for kopya in (0, 3):
    rng = random.Random(7)
    Xtr, ytr = nb_veri(5000, rng, kopya)
    Xcal, ycal = nb_veri(2000, rng, kopya)
    Xte, yte = nb_veri(20000, rng, kopya)
    par = gnb_fit(Xtr, ytr)
    s_cal = [gnb_skor(par, x) for x in Xcal]
    s_te = [gnb_skor(par, x) for x in Xte]
    p_te = [sigmoid(s) for s in s_te]
    # Bayes-optimal (gerçek) olasılık: log-odds = 2*1*x1/1 + 2*0.5*x2  -> 2*x1 + x2
    p_bayes = [sigmoid(2 * x[0] + x[1]) for x in Xte]
    print(f"--- x1'in {kopya} kopyası ---")
    rapor("Bayes-optimal", yte, p_bayes)
    rapor("Gauss NB (ham)", yte, p_te)
    pl = platt_fit(s_cal, ycal)
    print(f"  Platt: a={pl[0]:.3f}, b={pl[1]:.3f}")
    rapor("NB + Platt", yte, platt_tahmin(pl, s_te))
    iz = izotonik_fit(s_cal, ycal)
    print(f"  İzotonik: {len(iz[0])} basamak")
    rapor("NB + izotonik", yte, izotonik_tahmin(iz, s_te))
    if kopya == 3:
        print(" güvenilirlik (ham NB):")
        for ort, oran, c in kutula(yte, p_te):
            print(f"   {ort:.3f}  {oran:.3f}  {c:5d}")
```

```
--- x1'in 0 kopyası ---
Bayes-optimal              Brier=0.0951  LogKayıp=0.3060  ECE=0.0043  AUC=0.9426
Gauss NB (ham)             Brier=0.0952  LogKayıp=0.3061  ECE=0.0056  AUC=0.9426
  Platt: a=0.923, b=0.091
NB + Platt                 Brier=0.0952  LogKayıp=0.3067  ECE=0.0087  AUC=0.9426
  İzotonik: 22 basamak
NB + izotonik              Brier=0.0966  LogKayıp=0.3400  ECE=0.0151  AUC=0.9412
--- x1'in 3 kopyası ---
Bayes-optimal              Brier=0.0947  LogKayıp=0.3061  ECE=0.0059  AUC=0.9426
Gauss NB (ham)             Brier=0.1224  LogKayıp=0.6627  ECE=0.1038  AUC=0.9308
  Platt: a=0.259, b=0.002
NB + Platt                 Brier=0.1046  LogKayıp=0.3355  ECE=0.0072  AUC=0.9308
  İzotonik: 31 basamak
NB + izotonik              Brier=0.1056  LogKayıp=0.3908  ECE=0.0171  AUC=0.9294
 güvenilirlik (ham NB):
   0.007  0.101   8630
   0.144  0.388    454
   0.249  0.420    295
   0.350  0.435    271
   0.451  0.441    245
   0.553  0.527    239
   0.651  0.529    240
   0.752  0.632    326
   0.855  0.632    484
   0.993  0.892   8816
```

İzotonik regresyonun log-kaybı neden Platt'tan bu kadar kötü? Uçlardaki basamaklara bakalım:

```python
# (Deney 2'nin "3 kopya" durumundaki s_cal, ycal, s_te, yte değişkenleriyle)
iz = izotonik_fit(s_cal, ycal)
p = izotonik_tahmin(iz, s_te)
print("ilk/son basamak:", [round(v, 3) for v in iz[1][:2]], [round(v, 3) for v in iz[1][-2:]])
print("tam 0 veya 1 olan tahmin sayısı:", sum(1 for q in p if q in (0.0, 1.0)), "/", len(p))
rapor("izotonik, [0.001, 0.999]'a kırpılmış", yte, [min(max(q, 1e-3), 1 - 1e-3) for q in p])
```

```
ilk/son basamak: [0.0, 0.024] [0.98, 1.0]
tam 0 veya 1 olan tahmin sayısı: 4054 / 20000
izotonik, [0.001, 0.999]'a kırpılmış Brier=0.1056  LogKayıp=0.3433  ECE=0.0169  AUC=0.9294
```

### 5.4 Deney 3: Platt'ın düzeltemediği bozulma ve kalibrasyon seti boyutu

Model yalnızca **pozitif tarafta** aşırı emin olsun: $z < 0$ iken doğru, $z \ge 0$ iken 4 kat abartılı. Bu tek yönlü bozulma tek bir sigmoid ile düzeltilemez. Her kalibrasyon seti boyutu için 20 farklı kalibrasyon seti çekip test ölçütlerinin ortalamasını alıyoruz (test seti sabit, 20000 örnek; gerçek olasılığın ölçütleri ECE ≈ 0.008, log-kayıp ≈ 0.483, Brier ≈ 0.159).

```python

def bozuk_skor(z):
    """Yalnızca pozitif tarafta aşırı emin bir model: sigmoid'le düzeltilemeyen tek yönlü bozulma."""
    return sigmoid(z if z < 0 else 4 * z)

rng = random.Random(3)
_, yte, zte = veri(20000, rng)
s_te = [bozuk_skor(z) for z in zte]
rapor("ham model", yte, s_te)
rapor("gerçek olasılık", yte, [sigmoid(z) for z in zte])
print()
print(f"{'n_kal':>6} | {'Platt ECE':>9} {'Platt LL':>9} | {'İzo ECE':>8} {'İzo LL':>8} {'İzo Brier':>9} {'Platt Brier':>11}")
for n_kal in (50, 200, 1000, 5000):
    sonuc = {"pe": [], "pl": [], "pb": [], "ie": [], "il": [], "ib": []}
    for tekrar in range(20):
        r = random.Random(100 + tekrar)
        _, ycal, zcal = veri(n_kal, r)
        s_cal = [bozuk_skor(z) for z in zcal]
        pp = platt_tahmin(platt_fit(s_cal, ycal), s_te)
        pi = izotonik_tahmin(izotonik_fit(s_cal, ycal), s_te)
        pi = [min(max(p, 1e-3), 1 - 1e-3) for p in pi]
        sonuc["pe"].append(ece(yte, pp)); sonuc["pl"].append(log_kayip(yte, pp)); sonuc["pb"].append(brier(yte, pp))
        sonuc["ie"].append(ece(yte, pi)); sonuc["il"].append(log_kayip(yte, pi)); sonuc["ib"].append(brier(yte, pi))
    o = {k: sum(v) / len(v) for k, v in sonuc.items()}
    print(f"{n_kal:>6} | {o['pe']:>9.4f} {o['pl']:>9.4f} | {o['ie']:>8.4f} {o['il']:>8.4f} {o['ib']:>9.4f} {o['pb']:>11.4f}")
```

```
ham model                  Brier=0.1767  LogKayıp=0.7080  ECE=0.0901  AUC=0.8454
gerçek olasılık            Brier=0.1592  LogKayıp=0.4829  ECE=0.0076  AUC=0.8454

 n_kal | Platt ECE  Platt LL |  İzo ECE   İzo LL İzo Brier Platt Brier
    50 |    0.0718    0.5238 |   0.0951   0.7240    0.1779      0.1707
   200 |    0.0486    0.5092 |   0.0512   0.5366    0.1656      0.1664
  1000 |    0.0448    0.5058 |   0.0275   0.4938    0.1613      0.1654
  5000 |    0.0393    0.5051 |   0.0152   0.4864    0.1599      0.1652
```

### 5.5 Deney 4: İki pratik tuzak

**(a)** Kalibratörü modelin **eğitildiği** veride öğrenmek. k-NN ($k = 5$) eğitim noktasını tahmin ederken noktanın **kendisini** de komşu sayar, bu yüzden eğitim setindeki olasılıkları gerçekte olduğundan iyi görünür.
**(b)** Nadir sınıf için negatifleri **alt örnekleyip** (yalnızca %5'ini tutup) eğitmek ve olasılıkları düzeltmeyi unutmak.

```python

# --- (a) Kalibratörü eğitim verisinde fit etmek: k-NN örneği ---
def knn_olasilik(Xtr, ytr, X, k):
    out = []
    for x in X:
        d = sorted(((x[0] - a[0]) ** 2 + (x[1] - a[1]) ** 2, yi) for a, yi in zip(Xtr, ytr))
        out.append(sum(yi for _, yi in d[:k]) / k)
    return out

rng = random.Random(11)
Xtr, ytr, _ = veri(1500, rng)
Xcal, ycal, _ = veri(1500, rng)
Xte, yte, _ = veri(4000, rng)
k = 5
p_tr = knn_olasilik(Xtr, ytr, Xtr, k)      # her nokta kendini de komşu sayıyor!
p_cal = knn_olasilik(Xtr, ytr, Xcal, k)
p_te = knn_olasilik(Xtr, ytr, Xte, k)
rapor("k-NN ham", yte, p_te)
for ad, s, yy in (("izotonik @ eğitim verisi", p_tr, ytr), ("izotonik @ ayrı kal. seti", p_cal, ycal)):
    m = izotonik_fit(s, yy)
    print(" ", ad, "->", [round(v, 3) for v in m[1]])
    p = [min(max(q, 1e-3), 1 - 1e-3) for q in izotonik_tahmin(m, p_te)]
    rapor(ad, yte, p)

# --- (b) Alt örnekleme sonrası olasılık düzeltmesi ---
print()
rng = random.Random(5)
def nadir_veri(n, rng):
    z, y = [], []
    for _ in range(n):
        zi = 2.0 * rng.gauss(0, 1) - 4.0
        z.append(zi); y.append(1 if rng.random() < sigmoid(zi) else 0)
    return z, y
z, y = nadir_veri(200000, rng)
print("pozitif oranı:", round(sum(y) / len(y), 4))
beta = 0.05                         # negatiflerin yalnızca %5'i tutuluyor
zs, ys = zip(*[(zi, yi) for zi, yi in zip(z, y) if yi == 1 or rng.random() < beta])
print("alt örneklenmiş pozitif oranı:", round(sum(ys) / len(ys), 4), "n =", len(ys))
a, b = platt_fit(list(zs), list(ys))   # 1 değişkenli lojistik regresyon
print(f"öğrenilen: a={a:.3f}, b={b:.3f}   (gerçek: a=1, b=0; beklenen kayma ln(1/β)={math.log(1/beta):.3f})")
zt, yt = nadir_veri(100000, random.Random(9))
p_s = [sigmoid(a * zi + b) for zi in zt]
p_d = [sigmoid(logit(p) + math.log(beta)) for p in p_s]
rapor("alt örneklenmiş model", yt, p_s)
rapor("ln(β) ile düzeltilmiş", yt, p_d)
print("ortalama tahmin:", round(sum(p_s)/len(p_s), 4), round(sum(p_d)/len(p_d), 4), " gerçek oran:", round(sum(yt)/len(yt), 4))
```

```
k-NN ham                   Brier=0.1955  LogKayıp=1.7471  ECE=0.0876  AUC=0.7845
  izotonik @ eğitim verisi -> [0.0, 0.207, 0.452, 0.582, 0.78, 1.0]
izotonik @ eğitim verisi   Brier=0.1945  LogKayıp=0.7502  ECE=0.0797  AUC=0.7845
  izotonik @ ayrı kal. seti -> [0.145, 0.255, 0.447, 0.576, 0.759, 0.889]
izotonik @ ayrı kal. seti  Brier=0.1867  LogKayıp=0.5554  ECE=0.0283  AUC=0.7845

pozitif oranı: 0.0672
alt örneklenmiş pozitif oranı: 0.59 n = 22778
öğrenilen: a=0.987, b=2.951   (gerçek: a=1, b=0; beklenen kayma ln(1/β)=2.996)
alt örneklenmiş model      Brier=0.1728  LogKayıp=0.5176  ECE=0.2835  AUC=0.8872
ln(β) ile düzeltilmiş      Brier=0.0479  LogKayıp=0.1702  ECE=0.0024  AUC=0.8872
ortalama tahmin: 0.352 0.0664  gerçek oran: 0.0684
```

## 6. Sonuçları Okumak

### 6.1 AUC kalibrasyonu görmez, Brier ve log-kayıp görür

Deney 1'de üç modelin AUC'si 0.8458 ile birebir aynı; ama aşırı emin modelin ECE'si 0.140, log-kaybı 0.695 (gerçek olasılık: 0.007 ve 0.481). Güvenilirlik tablosu tipik "aşırı emin" imzasını gösteriyor: model "%2" dediği 5691 örneğin **%17'si** pozitif, "%98" dediği 8097 örneğin yalnızca **%85'i** pozitif. Yalnızca AUC'ye bakan biri bu üç modeli ayırt edemez.

### 6.2 Korelasyonlu özellikler Naive Bayes'i aşırı emin yapar ve Platt bunu tek sayıyla onarır

Kopyasız Naive Bayes zaten neredeyse kusursuz (ECE 0.006; Platt'ın bulduğu $a = 0.92$, 1'e yakın, yani "neredeyse hiçbir şey yapma"). Kopyalarla birlikte NB aynı kanıtı 4 kez sayar ve ECE 0.104'e, log-kayıp 0.663'e çıkar. Platt'ın bulduğu $a = 0.259$, "log-odds'u kabaca 4'e böl" demektir; ECE 0.007'ye, log-kayıp 0.336'ya iner.

Ama dikkat: AUC **0.9308'de kalıyor**, Bayes-optimal 0.9426'ya dönmüyor. Kopyalar sadece güveni değil, **$x_1$ ile $x_2$'nin göreli ağırlığını** da bozdu ($x_1$ fazla ağırlık aldı); bu bir sıralama hatasıdır ve monoton bir kalibratör sıralamayı değiştiremez. Kalibrasyon olasılıkların ölçeğini düzeltir, modelin ne öğrendiğini düzeltmez. Kalan farkı kapatmak için özellik seçimi veya lojistik regresyon gibi korelasyona dayanıklı bir model gerekir.

### 6.3 İzotonik regresyonun tam 0 ve 1 sorunu

Deney 2'de izotonik kalibratör 20000 test örneğinin **4054'üne** tam 0 veya tam 1 verdi. Bunların arasında yanlış olan birkaç tane bile log-kaybı patlatır (kod `1e-12`'ye kırptığı için sonsuz yerine 0.39 görüyoruz). Tahminleri $[0.001, 0.999]$ aralığına kırpınca log-kayıp 0.343'e iniyor. Brier skoru bu sorundan neredeyse etkilenmez; o yüzden yalnızca Brier'e bakan biri bunu fark etmez. sklearn'ün `IsotonicRegression`'ı da aynı uç değerleri üretebilir; log-kayıp veya log-olasılık kullanacaksanız kırpın.

### 6.4 Platt mı, izotonik mi? Veri miktarı karar verir

Deney 3'ün tablosu klasik bir yanlılık–varyans takası:

- **50 örnekte** izotonik Platt'tan belirgin şekilde kötü (ECE 0.095 vs 0.072, log-kayıp 0.724 vs 0.524): az sayıda basamak gürültüyü ezberliyor.
- **200 civarında** ikisi başa baş.
- **1000 ve 5000 örnekte** izotonik açık ara önde (5000'de ECE 0.015 vs 0.039, log-kayıp 0.486 vs 0.505), gerçek olasılığın değerlerine (0.008 / 0.483) yaklaşıyor. Platt ise ne kadar veri verilirse verilsin ECE ≈ 0.04'te takılıyor: yanlılığı, yani sigmoid biçim varsayımı, veriyle azalmaz.

Pratik kural (sklearn belgeleri de aynısını söyler): kalibrasyon setinde birkaç yüzden az örnek varsa Platt (veya sıcaklık ölçeklemesi), binlerce örnek varsa izotonik.

Not: Bu deneyde Platt'a olasılığın kendisini skor olarak verdik ($s \in [0, 1]$). Skor log-odds ölçeğinde verilseydi ($s = \text{logit}(\hat p)$) sigmoid simetrik bozulmalara çok daha iyi uyardı; tek yönlü bozulmayı ise yine düzeltemezdi. Platt'a hangi ölçekte skor verdiğiniz önemlidir.

### 6.5 Kalibratörü eğitim verisinde öğrenmek

Deney 4a'da eğitim verisinde öğrenilen izotonik eşleme 0 → **0.000** ve 1 → **1.000** diyor: eğitim noktaları kendilerini komşu saydığı için "5 komşunun hepsi pozitif" durumu eğitimde gerçekten neredeyse hep pozitif. Ayrı kalibrasyon setinde ise aynı durum 0.889, "hepsi negatif" durumu 0.145 çıkıyor; gerçeğe uygun olan budur. Sonuç: eğitim verisinde öğrenilen kalibratörle test ECE'si 0.080 ve log-kayıp 0.750; ayrı setle 0.028 ve 0.555. Ezberleyen her model (derin ağaç, $k$ küçük k-NN, büyük sinir ağı) için aynı şey geçerlidir: **kalibratör modelin görmediği veride öğrenilmelidir**, ayrı bir set veya çapraz doğrulama ile.

### 6.6 Alt örnekleme olasılıkları kaydırır, tek bir terimle geri alınır

Gerçek pozitif oranı %6.7 iken negatiflerin %5'ini tutunca eğitim setinde pozitif oranı %59'a çıkıyor. Bu sette öğrenilen lojistik model, log-odds'a sabit bir $\ln(1/\beta) = 3.0$ ekliyor (öğrenilen $b = 2.95$). Test setinde ortalama tahmin 0.352, gerçek oran 0.068: ECE 0.284. AUC ise 0.8872 ile aynı. Düzeltme tek satırdır:

$$\text{logit}(p) = \text{logit}(p_s) + \ln \beta \quad\Longleftrightarrow\quad p = \frac{\beta\, p_s}{\beta\, p_s - p_s + 1}$$

Düzeltilmiş modelde ortalama tahmin 0.066, ECE 0.002, Brier 0.173 → 0.048. `class_weight="balanced"` veya SMOTE gibi yöntemler de olasılıkları aynı yönde kaydırır; bunlarla eğitilmiş modelin olasılığını doğrudan kullanacaksanız ya bu düzeltmeyi uygulayın ya da gerçek dağılımı yansıtan bir kalibrasyon setinde yeniden kalibre edin (bkz. 2026-11-17 dengesiz veri notu).

## 7. sklearn Karşılığı

```python
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.naive_bayes import GaussianNB

# 1) Çapraz doğrulama ile: her katta model K-1 katta eğitilir, kalibratör kalan katta öğrenilir.
kal = CalibratedClassifierCV(GaussianNB(), method="sigmoid", cv=5)   # veya method="isotonic"
kal.fit(X_egitim, y_egitim)
p = kal.predict_proba(X_test)[:, 1]

# 2) Zaten eğitilmiş bir modeli ayrı bir kalibrasyon setiyle kalibre etmek
#    (sklearn ≥ 1.6: FrozenEstimator; eski sürümlerde cv="prefit")
from sklearn.frozen import FrozenEstimator
kal = CalibratedClassifierCV(FrozenEstimator(egitilmis_model), method="isotonic")
kal.fit(X_kal, y_kal)

# Ölçütler ve güvenilirlik diyagramı verisi
print(brier_score_loss(y_test, p), log_loss(y_test, p), roc_auc_score(y_test, p))
gozlenen, ort_tahmin = calibration_curve(y_test, p, n_bins=10, strategy="uniform")
# Çizim: from sklearn.calibration import CalibrationDisplay
#        CalibrationDisplay.from_predictions(y_test, p, n_bins=10)
```

Bazı ayrıntılar:

- `method="sigmoid"` bizim `platt_fit`'imizdir (sklearn de Platt'ın yumuşatılmış hedeflerini kullanır); skor olarak varsa `decision_function`, yoksa `predict_proba` kullanılır.
- `method="isotonic"` bizim `izotonik_fit`'imizdir, tek farkla: sklearn basamaklar arasında **doğrusal enterpolasyon** yapar.
- `cv=5` ile varsayılan `ensemble=True`: 5 ayrı (model, kalibratör) çifti saklanır ve olasılıkları ortalanır. `ensemble=False` tek bir model eğitip kalibratörü çapraz doğrulama tahminleriyle öğrenir.
- Çok sınıflı durumda sklearn her sınıf için ayrı bir bire-karşı-hepsi kalibratör öğrenip normalize eder. Sinir ağlarında ise tek parametreli **sıcaklık ölçeklemesi** (logitleri $T$'ye bölmek) standarttır.
- `strategy="quantile"` kutuları eşit **sayıda** örnek içerecek şekilde seçer; tahminler uçlarda yoğunlaştığında (Deney 1'deki gibi ortada çok az örnek) daha kararlı bir diyagram verir.

## 8. Sık Yapılan Hatalar

- ❌ **Yalnızca AUC/accuracy'ye bakıp olasılıkları kullanmak.** Deney 1: aynı AUC, ECE 0.007 ile 0.140 arası. Olasılık bir karara sayı olarak giriyorsa Brier, log-kayıp ve güvenilirlik diyagramına da bakın.
- ❌ **Kalibratörü eğitim verisinde öğrenmek.** Deney 4a: ECE 0.028 yerine 0.080. Ayrı bir kalibrasyon seti veya `CalibratedClassifierCV(cv=...)` kullanın.
- ❌ **Kalibrasyon setini test seti olarak da kullanmak.** Kalibratör o sette öğrenildi; aynı sette ölçülen ECE iyimserdir. Eğitim / kalibrasyon / test üç ayrı parça olmalı (veri sızıntısı notundaki "önce böl" kuralının aynısı).
- ❌ **Az veriyle izotonik regresyon.** Deney 3: 50 örnekte Platt'tan belirgin kötü. Birkaç yüz örneğin altında Platt veya sıcaklık ölçeklemesi.
- ❌ **İzotonik çıktıyı kırpmadan log-kayıpta kullanmak.** Tam 0 / tam 1 tahminler (Deney 2'de 20000'de 4054) log-kaybı sonsuza iter.
- ❌ **Kalibrasyonun AUC'yi artırmasını beklemek.** Monoton bir dönüşüm sıralamayı değiştirmez; NB'nin kopyalardan gelen sıralama hatası (0.9308 vs 0.9426) kalibrasyondan sonra da duruyor.
- ❌ **Alt örnekleme / sınıf ağırlığı sonrası olasılıkları düzeltmemek.** Deney 4b: ortalama tahmin 0.35, gerçek oran 0.07. $\text{logit}(p) = \text{logit}(p_s) + \ln\beta$ veya yeniden kalibrasyon.
- ❌ **ECE'yi kesin bir sayı sanmak.** Kutu sayısına ve örneklem boyutuna duyarlıdır; kusursuz bir model bile 500 örnekle 50 kutuda ECE ≈ 0.11 verir (Alıştırma b). Modelleri karşılaştırırken aynı kutulamayı ve aynı test setini kullanın, mümkünse Brier/log-kayıp ile birlikte raporlayın.
- ❌ **Dağılım kaydığında eski kalibrasyona güvenmek.** Kalibrasyon, öğrenildiği verinin sınıf oranına ve dağılımına bağlıdır. Churn oranı mevsimsel değişiyorsa kalibratörü düzenli yenileyin.

## 9. Alıştırma

**a)** Sıcaklık ölçeklemesini yazın: $p = \sigma(\ell / T)$, $\ell$ modelin log-odds çıktısı, tek parametre $T > 0$. Deney 1'deki aşırı emin ($\ell = 3z$) ve çekingen ($\ell = 0.4z$) modeller için $T$'yi 5000 örneklik bir kalibrasyon setinde log-kaybı küçülterek bulun. Hangi $T$ değerlerini beklersiniz? İki model kalibrasyondan sonra neden aynı ölçütleri veriyor?

**b)** Kusursuz kalibre modelin ($p = \sigma(z)$) ECE'sini $n = 500$ ve $n = 20000$ test örneği ile, 5, 10, 20 ve 50 kutu için hesaplayın. Ne gözlüyorsunuz?

**c)** Alt örnekleme düzeltmesinin olasılık biçimini ($p = \frac{\beta p_s}{\beta p_s - p_s + 1}$) Bayes kuralından türetin.

<details>
<summary>Çözüm</summary>

**a)** Gerçek log-odds $z$ olduğuna göre $\ell / T = z$ olmalı: aşırı emin model için $T \approx 3$, çekingen için $T \approx 0.4$.

```python
# a) Sıcaklık ölçeklemesi: p = sigmoid(logit / T), tek parametre
def sicaklik_fit(logitler, y):
    """log-kayıp T'ye göre altın oran aramasıyla küçültülür (log T ekseninde)."""
    def kayip(T):
        return log_kayip(y, [sigmoid(l / T) for l in logitler])
    lo, hi = math.log(0.05), math.log(20)
    g = (math.sqrt(5) - 1) / 2
    for _ in range(60):
        m1, m2 = hi - g * (hi - lo), lo + g * (hi - lo)
        if kayip(math.exp(m1)) < kayip(math.exp(m2)):
            hi = m2
        else:
            lo = m1
    return math.exp((lo + hi) / 2)

rng = random.Random(42)
_, ycal, zcal = veri(5000, rng)
_, yte, zte = veri(20000, rng)
for ad, carpan in (("aşırı emin", 3.0), ("çekingen", 0.4)):
    T = sicaklik_fit([carpan * z for z in zcal], ycal)
    p = [sigmoid(carpan * z / T) for z in zte]
    rapor(f"{ad}: T = {T:.3f}", yte, p)

# b) ECE'nin kutu sayısına ve örneklem boyutuna duyarlılığı (kusursuz kalibre model!)
for n in (500, 20000):
    _, y, z = veri(n, random.Random(1))
    p = [sigmoid(zi) for zi in z]
    print(n, [round(ece(y, p, m), 4) for m in (5, 10, 20, 50)])
```

```
aşırı emin: T = 2.919      Brier=0.1593  LogKayıp=0.4819  ECE=0.0093  AUC=0.8454
çekingen: T = 0.389        Brier=0.1593  LogKayıp=0.4819  ECE=0.0093  AUC=0.8454
500 [0.0313, 0.0479, 0.0853, 0.1067]
20000 [0.0041, 0.0043, 0.0074, 0.0123]
```

Bulunan değerler 2.92 ve 0.389: beklenen 3 ve 0.4'e çok yakın (kalibrasyon setinin gürültüsü kadar fark). $3z / 2.919$ ile $0.4z / 0.389$ ikisi de $\approx 1.03\,z$ olduğundan, kalibre edilmiş iki model aslında **aynı model** oluyor ve ölçütleri birebir aynı. Gerçek olasılığa çok yakınlar (ECE 0.009, log-kayıp 0.482). Bu yapı tam olarak sıcaklık ölçeklemesinin varsayımıdır: bozulma log-odds'u sabit bir katsayıyla çarpıyorsa tek parametre yeter.

**b)** Çıktının son iki satırı: kusursuz modelin ECE'si $n = 500$'de 5 kutuda 0.031'den 50 kutuda **0.107**'ye çıkıyor; $n = 20000$'de 0.004'ten 0.012'ye. Kutu başına örnek azaldıkça her kutudaki gözlenen oran gürültülüleşir ve $\lvert \cdot \rvert$ bu gürültüyü hep pozitif sayar. Yani ECE yanlıdır; küçük test setinde çok kutu kullanmak, mükemmel bir modeli bile kötü gösterir. Birkaç yüz örnek için 5–10 kutu ve `strategy="quantile"` daha anlamlıdır.

**c)** Alt örneklemede pozitifler hep, negatifler $\beta$ olasılıkla tutulur. $s$ = "örnek tutuldu" olayı olsun. Bayes kuralıyla

$$p_s = P(y{=}1 \mid x, s) = \frac{1 \cdot p}{1 \cdot p + \beta (1 - p)} \quad\Rightarrow\quad \frac{p_s}{1 - p_s} = \frac{1}{\beta} \cdot \frac{p}{1 - p}.$$

Log alınca $\text{logit}(p_s) = \text{logit}(p) - \ln \beta$, yani $\text{logit}(p) = \text{logit}(p_s) + \ln \beta$ (Deney 4b'deki kayma: $\ln(1/0.05) = 3.0$, öğrenilen $b = 2.95$). İlk eşitliği $p$ için çözersek $p_s(p + \beta - \beta p) = p$ → $p\,(1 - p_s + \beta p_s) = \beta p_s$ → $p = \dfrac{\beta p_s}{\beta p_s - p_s + 1}$.

</details>

## 10. Özet

- **Ayırt etme** (AUC) ile **kalibrasyon** ayrı şeylerdir: aynı AUC'ye sahip modellerin olasılıkları çok farklı olabilir. Olasılığı bir sayı olarak kullanıyorsanız (beklenen maliyet, eşik, risk raporu) kalibrasyonu ölçün.
- Ölçmek için **güvenilirlik diyagramı**, **Brier**, **log-kayıp** ve **ECE**; ECE kutulamaya ve örneklem boyutuna duyarlıdır.
- **Platt** ($\sigma(as + b)$, 2 parametre) az veride kararlı ama sigmoid dışı bozulmada takılır (Deney 3'te ECE ≈ 0.04'te kaldı). **İzotonik** (PAV) her monoton bozulmayı düzeltir ama veri ister (50 örnekte kötü, 5000'de ECE 0.015) ve uçlarda tam 0/1 üretir.
- Korelasyonlu özellikler Naive Bayes'i aşırı emin yapar (ECE 0.104); Platt bunu $a = 0.26$ ile onardı (0.007). Ama monoton bir kalibratör **sıralamayı düzeltemez**: AUC 0.931'de kaldı.
- Kalibratör **modelin görmediği** veride öğrenilmelidir (k-NN'de eğitim verisiyle ECE 0.080, ayrı setle 0.028).
- Alt örnekleme olasılıkları kaydırır; $\text{logit}(p) = \text{logit}(p_s) + \ln \beta$ ile geri alınır (ECE 0.284 → 0.002).
- sklearn'de `CalibratedClassifierCV(method="sigmoid" | "isotonic", cv=5)`, `calibration_curve`, `brier_score_loss`; sinir ağlarında sıcaklık ölçeklemesi.
