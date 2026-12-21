# Yanlılık–Varyans Ayrışımını Sıfırdan Ölçmek: Monte Carlo ile Bias², Varyans ve Gürültü, Polinom Derecesi ve Ridge

> **Bağlantılı olduğu dersler:** Ders 4 – Bölüm 4.1: Yanlılık-Varyans İkilemi, aşırı ve eksik uyum · Ders 2 – Denetimli Öğrenme (Curve Fitting) · Ders 5 – Regresyonda Düzenlileştirme · Ek not 2026-11-21 (K-Katlı Çapraz Doğrulama), Ek not 2026-11-25 (Ridge ve Lasso), Ek not 2026-12-01 (Bagging)
> **Seviye:** Başlangıç / Orta · **Gereksinim:** Python 3.8+ ve NumPy (Bölüm 4'teki betik tek başına çalışır, ~0.5 saniye sürer)

## 1. Neden Ayrı Bir Not?

"Basit model yanlıdır, karmaşık model varyanslıdır" cümlesi önceki notların çoğunda geçti (çapraz doğrulama, ridge, bagging, k-NN). Ama bu iki terim çoğu zaman **ölçülmeden** anılır. Bu notta onları gerçekten ölçüyoruz:

1. Beklenen test hatasının $\text{bias}^2 + \text{varyans} + \sigma^2$ olarak ayrışmasını türetmek,
2. En basit örnekte (büzülen ortalama $c\,\bar{x}$) yanlı bir tahmincinin yansızdan **daha iyi** olabildiğini görmek,
3. 2 000 eğitim seti üreten bir Monte Carlo deneyiyle polinom derecesi taramasında üç terimi ayrı ayrı ölçmek ve kapalı formlarla (varyans $= \sigma^2 p / n$) **dört basamağa kadar** karşılaştırmak,
4. Ridge'in $\lambda$'sının aynı ödünleşimi nasıl kaydırdığını (etkin serbestlik derecesi $\operatorname{tr}(H)$),
5. Eğitim hatasının neden tam $2\sigma^2 p/n$ kadar iyimser olduğunu,
6. Rastgele $x$ ile "ortalama varyans"ın neden birkaç şanssız eğitim setinin eline geçtiğini

göstermek.

## 2. Ayrışımın Türetilmesi

Veri $y = f(x) + \varepsilon$, $\mathbb{E}[\varepsilon] = 0$, $\operatorname{Var}(\varepsilon) = \sigma^2$. Bir eğitim seti $\mathcal{D}$ çekip model $\hat f_{\mathcal{D}}$'yi uyduruyoruz. Sabit bir $x$ noktasında, **yeni** bir etiket $y$ için beklenen kare hata (beklenti hem $\mathcal{D}$ hem yeni gürültü üzerinden):

$$
\mathbb{E}\big[(y - \hat f_{\mathcal{D}}(x))^2\big].
$$

$\bar f(x) = \mathbb{E}_{\mathcal{D}}[\hat f_{\mathcal{D}}(x)]$ ("ortalama model") tanımlayıp iki kez ekle-çıkar yapalım:

$$
y - \hat f = \underbrace{(y - f)}_{\varepsilon} + \underbrace{(f - \bar f)}_{\text{sabit}} + \underbrace{(\bar f - \hat f)}_{\text{ortalaması } 0}.
$$

Karesini alıp beklenti alınca çapraz terimler düşer: $\varepsilon$ yeni gürültüdür, $\mathcal{D}$'den bağımsızdır ve ortalaması 0'dır; $(f - \bar f)$ sabittir ve $\mathbb{E}[\bar f - \hat f] = 0$'dır. Geriye kalan:

$$
\boxed{\;\mathbb{E}\big[(y - \hat f_{\mathcal{D}}(x))^2\big] = \underbrace{\big(f(x) - \bar f(x)\big)^2}_{\text{bias}^2} + \underbrace{\mathbb{E}_{\mathcal{D}}\big[(\hat f_{\mathcal{D}}(x) - \bar f(x))^2\big]}_{\text{varyans}} + \underbrace{\sigma^2}_{\text{indirgenemez gürültü}}\;}
$$

- **bias²:** Sonsuz sayıda eğitim setinin ortalaması bile gerçeği tutturamıyorsa modelin **ailesi** yetersizdir.
- **varyans:** Model, aynı dağılımdan gelen farklı eğitim setlerinde ne kadar oynuyor?
- **$\sigma^2$:** Hiçbir model bunun altına inemez (bu notta $\sigma^2 = 0.09$).

Bu ayrışım **kare hataya** özgüdür. 0-1 kaybında (sınıflandırma doğruluğu) toplamsal böyle bir ayrışım yoktur; orada varyans bazen hatayı **azaltabilir** (Bölüm 7).

> **Dikkat:** Ayrışımı ölçmek için tek bir eğitim seti yetmez. "Eğitim setinin dağılımı" üzerinden beklenti lazım. Gerçekte elimizde tek set vardır; bu yüzden ayrışım bir **düşünce deneyi**dir ve ancak $f$'yi bildiğimiz yapay veride birebir ölçülebilir. Aşağıda yaptığımız tam olarak bu.

## 3. Elle Örnek: Yanlı Tahminci Kazanabilir

$x_1, \dots, x_n \sim \mathcal{N}(\mu, s^2)$ ve $\mu$'yü $\hat\theta = c\,\bar{x}$ ile tahmin edelim ($0 < c \le 1$, "sıfıra büzülme"):

$$
\text{bias} = \mathbb{E}[c\bar x] - \mu = -(1-c)\mu, \qquad
\text{varyans} = c^2 \frac{s^2}{n}, \qquad
\text{MSE}(c) = (1-c)^2 \mu^2 + c^2 \frac{s^2}{n}.
$$

$c$'ye göre türev alıp sıfıra eşitlersek:

$$
-2(1-c)\mu^2 + 2c\frac{s^2}{n} = 0 \quad\Longrightarrow\quad c^* = \frac{\mu^2}{\mu^2 + s^2/n}.
$$

$\mu = 1$, $s = 2$, $n = 10$ için $s^2/n = 0.4$ ve $c^* = 1/1.4 = 0.714$:

| $c$ | bias² (teori/ölçüm) | varyans (teori/ölçüm) | MSE (teori/ölçüm) |
|---|---|---|---|
| 1.000 (yansız $\bar x$) | 0.0000 / 0.0000 | 0.4000 / 0.3985 | 0.4000 / 0.3985 |
| 0.800 | 0.0400 / 0.0391 | 0.2560 / 0.2573 | 0.2960 / 0.2964 |
| **0.714** ($c^*$) | 0.0816 / 0.0818 | 0.2041 / 0.2032 | **0.2857 / 0.2850** |
| 0.500 | 0.2500 / 0.2496 | 0.1000 / 0.0996 | 0.3500 / 0.3492 |

(Ölçüm: 200 000 tekrar.) Yansız tahminci $\bar x$'in MSE'si 0.400; biraz yanlılık kabul edip varyansı keserek 0.286'ya iniyoruz (%29 daha iyi). Ridge, Lasso, dropout, erken durdurma ve büzülme (shrinkage) yapan her yöntemin özü budur. Not: $c^*$, bilinmeyen $\mu$'ye bağlıdır; gerçek yöntemler bu yüzden $\lambda$'yı çapraz doğrulamayla seçer.

## 4. Betik

Gerçek fonksiyon $f(x) = \sin(2\pi x)$, $\sigma = 0.3$, $n = 30$. **Sabit tasarım** kullanıyoruz: $x_i = (i + 0.5)/30$ hep aynı kalıyor, yalnızca $y$'deki gürültü her eğitim setinde yeniden çekiliyor. Test hatası, aynı $x_i$'lerde **yeni** gürültüyle ölçülüyor. Bu kurulumda üç terimin de kapalı formu var, böylece Monte Carlo'yu teoriyle karşılaştırabiliyoruz.

Doğrusal bir yumuşatıcıda $\hat{\mathbf y} = H \mathbf y$ (en küçük kareler için $H = X X^{+}$, ridge için $H = X (X^\top X + \lambda D)^{-1} X^\top$):

$$
\bar{\mathbf f} = H \mathbf f, \qquad
\text{bias}^2 = \tfrac{1}{n}\lVert H\mathbf f - \mathbf f \rVert^2, \qquad
\text{varyans} = \tfrac{1}{n}\operatorname{tr}\!\big(\operatorname{Cov}(H\boldsymbol\varepsilon)\big) = \tfrac{\sigma^2}{n}\operatorname{tr}(H H^\top).
$$

En küçük karelerde $H$ simetrik ve idempotenttir ($H^2 = H$), dolayısıyla $\operatorname{tr}(HH^\top) = \operatorname{tr}(H) = p$ (parametre sayısı). Yani **ortalama varyans tam olarak $\sigma^2 p / n$**: her ek katsayı $\sigma^2/n = 0.003$ varyans ekler.

```python
import numpy as np

f = lambda x: np.sin(2 * np.pi * x)          # gerçek fonksiyon (normalde bilinmez)
SIGMA, N, M = 0.3, 30, 2000                   # gürültü std, eğitim boyutu, eğitim seti sayısı
x = (np.arange(N) + 0.5) / N                  # sabit tasarım: x'ler hep aynı, y gürültüsü değişir

def tasarim(x, d):
    return np.vander(2 * x - 1, d + 1, increasing=True)   # [-1, 1]'e ölçekli polinom

def sapka(d, lam=0.0):
    """ŷ = H y. lam > 0 ise ridge (sabit terim cezasız)."""
    X = tasarim(x, d)
    if lam == 0:
        return X @ np.linalg.pinv(X)
    D = np.eye(d + 1); D[0, 0] = 0
    return X @ np.linalg.solve(X.T @ X + lam * D, X.T)

# --- 1) Büzülen ortalama: θ̂ = c · x̄ -----------------------------------
rng = np.random.default_rng(1)
mu, s, n = 1.0, 2.0, 10
print("1) c·x̄ tahmincisi (μ=1, σ=2, n=10)")
for c in [1.0, 0.8, mu**2 / (mu**2 + s**2 / n), 0.5]:
    est = c * rng.normal(mu, s, (200_000, n)).mean(1)
    print(f"  c={c:.3f}  bias²={(1-c)**2*mu**2:.4f}/{(est.mean()-mu)**2:.4f}"
          f"  var={c**2*s**2/n:.4f}/{est.var():.4f}"
          f"  MSE={(1-c)**2*mu**2 + c**2*s**2/n:.4f}/{np.mean((est-mu)**2):.4f}   (teori/ölçüm)")

# --- 2) Polinom derecesi taraması --------------------------------------
rng = np.random.default_rng(0)
Y  = f(x) + rng.normal(0, SIGMA, (M, N))      # M bağımsız eğitim seti
Yt = f(x) + rng.normal(0, SIGMA, (M, N))      # her biri için bağımsız test etiketleri
print("\n2) Derece taraması (n=30, σ²=0.09)        teori / ölçüm")
print("   d   p   bias²            var              test             eğitim")
for d in [0, 1, 2, 3, 4, 5, 6, 7, 9, 12, 15, 20]:
    H = sapka(d); p = np.trace(H)
    P = Y @ H.T                                # M × N tahmin matrisi
    b2_t, v_t = np.mean((H @ f(x) - f(x))**2), SIGMA**2 * p / N
    b2_m, v_m = np.mean((P.mean(0) - f(x))**2), np.mean(P.var(0))
    print(f"  {d:2d} {p:3.0f}   {b2_t:.4f}/{b2_m:.4f}  {v_t:.4f}/{v_m:.4f}"
          f"  {b2_t+v_t+SIGMA**2:.4f}/{np.mean((P-Yt)**2):.4f}"
          f"  {b2_t+SIGMA**2*(1-p/N):.4f}/{np.mean((P-Y)**2):.4f}")

# --- 3) Ridge: aynı d=15, λ taraması -----------------------------------
print("\n3) Ridge, d=15")
for lam in [0, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10]:
    H = sapka(15, lam); P = Y @ H.T
    b2 = np.mean((H @ f(x) - f(x))**2); v = SIGMA**2 * np.trace(H @ H.T) / N
    print(f"  λ={lam:<6g} tr(H)={np.trace(H):5.2f}  bias²={b2:.4f}  var={v:.4f}"
          f"  test={b2+v+SIGMA**2:.4f}/{np.mean((P-Yt)**2):.4f}")

# --- 4) Rastgele x: ortalama varyans ağır kuyruklu ----------------------
print("\n4) Rastgele x ~ U(0,1), 200 noktalık ızgarada ||f̂ − f||² (500 set)")
xt = np.linspace(0, 1, 200)
for d in [3, 5, 7]:
    e = []
    for _ in range(500):
        xr = rng.uniform(0, 1, N); yr = f(xr) + rng.normal(0, SIGMA, N)
        w = np.linalg.lstsq(tasarim(xr, d), yr, rcond=None)[0]
        e.append(np.mean((tasarim(xt, d) @ w - f(xt))**2))
    e = np.sort(e)
    print(f"  d={d}  ortalama={e.mean():.4f}  medyan={np.median(e):.4f}"
          f"  en kötü={e[-1]:.1f}  en kötü 5 setin payı={e[-5:].sum()/e.sum():.2f}")
```

## 5. Sonuçlar

### 5.1 Derece taraması

```
2) Derece taraması (n=30, σ²=0.09)        teori / ölçüm
   d   p   bias²            var              test             eğitim
   0   1   0.5000/0.5000  0.0030/0.0032  0.5930/0.5953  0.5870/0.5880
   1   2   0.1946/0.1946  0.0060/0.0060  0.2906/0.2912  0.2786/0.2801
   2   3   0.1946/0.1946  0.0090/0.0089  0.2936/0.2940  0.2756/0.2773
   3   4   0.0042/0.0042  0.0120/0.0118  0.1062/0.1060  0.0822/0.0824
   4   5   0.0042/0.0042  0.0150/0.0148  0.1092/0.1089  0.0792/0.0795
   5   6   0.0000/0.0000  0.0180/0.0178  0.1080/0.1080  0.0720/0.0723
   6   7   0.0000/0.0000  0.0210/0.0208  0.1110/0.1111  0.0690/0.0693
   7   8   0.0000/0.0000  0.0240/0.0237  0.1140/0.1140  0.0660/0.0664
   9  10   0.0000/0.0000  0.0300/0.0300  0.1200/0.1200  0.0600/0.0600
  12  13   0.0000/0.0000  0.0390/0.0391  0.1290/0.1291  0.0510/0.0509
  15  16   0.0000/0.0000  0.0480/0.0479  0.1380/0.1380  0.0420/0.0421
  20  21   0.0000/0.0000  0.0630/0.0629  0.1530/0.1522  0.0270/0.0272
```

Okuma:

- **Ayrışım tutuyor.** Her satırda bias² + varyans + 0.09, ölçülen test hatasıyla üçüncü basamakta örtüşüyor (fark yalnızca 2 000 setlik Monte Carlo gürültüsü).
- **En iyi derece $d = 3$** (0.1062). $d = 0$'da hata neredeyse tamamen bias (0.500 = $\sin^2$'nin ortalaması); $d \ge 5$'te bias pratikte sıfır (tam değerler: $d=5$ için $1.6 \times 10^{-5}$, $d=7$ için $1.8 \times 10^{-8}$), hata tamamen varyans artışından geliyor.
- **Çift dereceler bedava değil, işe de yaramıyor.** $d = 1 \to 2$ ve $d = 3 \to 4$ geçişlerinde bias **hiç değişmiyor** (0.1946 → 0.1946, 0.0042 → 0.0042), varyans 0.003 artıyor. Nedeni simetri: $z = 2x - 1$ değişkeninde $\sin(2\pi x) = -\sin(\pi z)$ **tek** bir fonksiyondur ve simetrik ızgarada çift kuvvetlere izdüşümü sıfırdır. Bias–varyans tablosu, "bu terim neden işe yaramıyor?" sorusunu doğrudan yanıtlıyor.
- **Varyans doğrusal büyüyor.** Varyans sütunu tam $0.003 \cdot p$: 0.0030, 0.0060, …, 0.0630. Bu, en küçük karelerin varyansının yalnızca **parametre sayısına** bağlı olduğunu (sabit tasarımda, verinin şeklinden bağımsız) gösteriyor.

### 5.2 Eğitim hatası neden yalan söyler?

Son sütun: eğitim hatası $d$ arttıkça hiç durmadan düşüyor (0.587 → 0.027). Kapalı form:

$$
\mathbb{E}[\text{eğitim MSE}] = \text{bias}^2 + \sigma^2\Big(1 - \frac{p}{n}\Big), \qquad
\mathbb{E}[\text{test MSE}] - \mathbb{E}[\text{eğitim MSE}] = \frac{2\sigma^2 p}{n}.
$$

Model, eğitim gürültüsünün $p$ boyutlu bir kısmını "ezberleyip" eğitim hatasından düşer; aynı miktarı test hatasına varyans olarak ekler. $d = 20$ ($p = 21$) için iyimserlik $2 \cdot 0.09 \cdot 21/30 = 0.126$: ölçülen $0.1522 - 0.0272 = 0.125$. $p = n$ olduğunda eğitim hatası sıfıra iner, test hatası $\sigma^2 + \sigma^2 = 2\sigma^2$'ye çıkar. Mallows $C_p$ ve AIC tam bu düzeltme terimini ($2\sigma^2 p/n$) eğitim hatasına geri ekler.

### 5.3 Ridge: aynı ödünleşim, sürekli bir düğme

```
3) Ridge, d=15
  λ=0      tr(H)=16.00  bias²=0.0000  var=0.0480  test=0.1380/0.1380
  λ=1e-06  tr(H)=12.08  bias²=0.0000  var=0.0350  test=0.1250/0.1250
  λ=0.0001 tr(H)= 9.90  bias²=0.0000  var=0.0282  test=0.1182/0.1182
  λ=0.001  tr(H)= 8.66  bias²=0.0001  var=0.0243  test=0.1144/0.1145
  λ=0.01   tr(H)= 7.33  bias²=0.0015  var=0.0201  test=0.1116/0.1116
  λ=0.1    tr(H)= 5.85  bias²=0.0123  var=0.0155  test=0.1178/0.1174
  λ=1      tr(H)= 4.21  bias²=0.0742  var=0.0104  test=0.1746/0.1742
  λ=10     tr(H)= 2.46  bias²=0.2618  var=0.0052  test=0.3570/0.3583
```

- 16 katsayılı modeli silmeden $\lambda$ ile "küçültüyoruz". $\operatorname{tr}(H)$, **etkin serbestlik derecesi**: $\lambda = 0.01$'de 16 parametrelik model 7.3 parametrelik gibi davranıyor.
- $\lambda$ büyüdükçe bias² monoton artıyor, varyans monoton azalıyor; toplam U çiziyor ve en iyisi $\lambda = 0.01$ (0.1116). Bölüm 3'teki $c$ ile aynı hikâye.
- Ridge'de $H$ idempotent değildir; varyans $\sigma^2 \operatorname{tr}(H^2)/n$ ile, $\operatorname{tr}(H)$ ile değil, hesaplanır. Teori ve ölçümün birebir tutması bunu doğruluyor.
- Dürüst sonuç: en iyi ridge (0.1116) en iyi derece seçiminden (0.1062) biraz kötü. Ridge, "yanlış" bir temeli (ham polinomlar) kurtarır ama doğru karmaşıklığı seçmenin yerini her zaman tutmaz.

### 5.4 Eğitim boyutu: bias kalır, varyans 1/n ile erir

$d = 3$ için kapalı formla: $n = 10$'da bias² 0.0027, varyans 0.0360; $n = 100$'de bias² 0.0044, varyans 0.0036; $n = 1000$'de bias² 0.0044, varyans 0.0004. **Daha fazla veri yalnızca varyansı azaltır**; bias, ailenin $f$'ye en iyi yaklaşımıyla sınırlıdır. Bu yüzden optimal karmaşıklık $n$ ile büyür (Alıştırma c: $n \approx 43$'ten sonra $d = 5$, $d = 3$'ü geçer).

### 5.5 Rastgele $x$: ortalamayı birkaç şanssız set belirler

Sabit tasarım öğretici ama gerçekte $x$'ler de rastgeledir ve model **eğitim noktaları dışında** (özellikle uçlarda) da kullanılır:

```
4) Rastgele x ~ U(0,1), 200 noktalık ızgarada ||f̂ − f||² (500 set)
  d=3  ortalama=0.0216  medyan=0.0171  en kötü=0.4  en kötü 5 setin payı=0.07
  d=5  ortalama=0.0600  medyan=0.0215  en kötü=3.8  en kötü 5 setin payı=0.38
  d=7  ortalama=0.3968  medyan=0.0450  en kötü=60.9  en kötü 5 setin payı=0.47
```

$d = 7$'de 500 setin **en kötü 5'i** toplam hatanın yarısını (%47) üretiyor. Bu setlerde rastgele olarak $[0, 1]$'in bir ucunda hiç nokta yoktur ve yüksek dereceli polinom oraya doğru patlar (dışdeğerleme). Medyan (0.045) ile ortalama (0.397) arasında 9 kat fark var. Sonuçlar:

- Yüksek esneklikli modellerin varyansı **ağır kuyrukludur**; "ortalama varyans" tek sayısı tipik davranışı değil, felaket olasılığını ölçer.
- Ayrışım yine geçerlidir (beklenti beklentidir), ama Monte Carlo tahmini yavaş yakınsar; tohumu değiştirince $d \ge 7$ satırları belirgin oynar.
- Pratikte: girdi aralığının dışında tahmin yapmayın, girdileri ölçekleyin, yüksek dereceli ham polinom yerine spline veya düzenlileştirme kullanın.

## 6. Kütüphane Karşılığı

- `sklearn` ayrışımı doğrudan vermez (gerçek $f$'yi bilmez). Yapay veride yukarıdaki döngüyü `PolynomialFeatures` + `LinearRegression`/`Ridge` ile kurmak aynı sonuçları verir.
- `mlxtend.evaluate.bias_variance_decomp(model, X_train, y_train, X_test, y_test, loss="mse", num_rounds=200)` gerçek veride yaklaşık bir sürüm sunar: $f$ yerine test etiketlerini kullanır ve eğitim setlerini **bootstrap** ile üretir. Bu yüzden onun "bias" terimi gürültüyü de içerir ($\text{bias}^2 + \sigma^2$), ve bootstrap setleri bağımsız setlerden daha benzer olduğu için varyans biraz küçük çıkar.
- `sklearn.model_selection.validation_curve`: tek bir hiperparametreye göre eğitim/doğrulama skorları. Bölüm 5.1'deki "eğitim" ve "test" sütunlarının pratikteki karşılığıdır.

## 7. Sık Yapılan Hatalar

1. **Eğitim hatasını varyansın ölçüsü sanmak.** Eğitim ve test hatası arasındaki boşluk varyansla ilişkilidir ($2\sigma^2 p / n$ vs $\sigma^2 p/n$) ama aynı şey değildir; varyans, tek bir eğitim setinden doğrudan ölçülemez.
2. **"Yüksek test hatası = aşırı öğrenme" demek.** $d = 0$'ın test hatası (0.593), $d = 20$'ninkinden (0.153) çok daha yüksek; ama sebebi tamamen bias. Eğitim hatası da yüksekse (0.587) sorun eksik öğrenmedir; daha çok veri burada **işe yaramaz** (Bölüm 5.4).
3. **Gürültüyü bias sanmak.** Test hatası 0.09'un altına hiç inmiyor. Gürültüsü 0.09 olan veride 0.106'lık bir test MSE'si, kalan payın yalnızca 0.016 olduğunu söyler; daha karmaşık model aramak boşunadır.
4. **Ayrışımı 0-1 kaybına toplamsal olarak uygulamak.** Sınıflandırmada, ortalama modelin yanlış tarafta olduğu bir noktada varyans, bazı eğitim setlerinin doğru tahmin etmesini sağlayarak hatayı **azaltabilir**. Kare hata veya log-kayıp gibi sürekli bir kayıpla çalışın, ya da sınıflandırmaya özel (Domingos tipi) tanımları kullanın.
5. **Çok az Monte Carlo tekrarıyla ölçmek.** 20–50 eğitim setiyle varyans tahmini (özellikle Bölüm 5.5'teki ağır kuyrukta) çok oynak olur. Ortalamanın yanında medyanı ve en kötü değerleri de raporlayın.
6. **Ödünleşimi kaçınılmaz bir yasa sanmak.** Bias ve varyans aynı anda azalabilir: daha çok veri (varyans ↓, bias sabit), daha iyi özellikler (bias ↓) ya da bagging (varyans ↓, bias ≈ sabit; bkz. Ek not 2026-12-01). Ödünleşim, **sabit veri ve sabit model ailesi** içinde karmaşıklık düğmesini çevirirken geçerlidir.

## 8. Alıştırma

**a)** Bölüm 3'te $\mu = 0.5$ olsaydı ($s = 2$, $n = 10$) $c^*$ ve en iyi MSE ne olurdu? Yansız $\bar x$'e göre yüzde kaç iyileşme sağlanır? $\mu$ küçüldükçe büzülmenin faydası neden artıyor?

**b)** En küçük kareler şapka matrisi $H = X(X^\top X)^{-1}X^\top$ için $H^\top = H$ ve $H^2 = H$ olduğunu gösterin. Buradan, gürültü $\mathcal{N}(0, \sigma^2 I)$ iken $\frac{1}{n}\mathbb{E}\lVert H\boldsymbol\varepsilon\rVert^2 = \sigma^2 p / n$ olduğunu türetin.

**c)** $d = 3$ ile $d = 5$'i karşılaştırın: bias² farkı yaklaşık $0.0042$, varyans farkı $2\sigma^2/n$. Hangi $n$'den sonra $d = 5$ daha iyi olur? Betikle doğrulayın.

**d)** (Kodla) Aynı sabit tasarımda **k-NN regresyonu** (komşulara kendisi de dahil) için ortalama varyansın yaklaşık $\sigma^2 / k$ olduğunu gösterin ($H$'nin her satırında $k$ tane $1/k$ var). $k = 1, 3, 5, 10, 30$ için bias², varyans ve test hatasını hesaplayın; en iyi $k$ hangisi?

<details>
<summary>Çözümler</summary>

**a)** $c^* = 0.25/(0.25 + 0.4) = 0.385$. $\text{MSE}(c^*) = (0.615)^2 \cdot 0.25 + (0.385)^2 \cdot 0.4 = 0.0947 + 0.0592 = 0.154$; yansız tahmincinin MSE'si yine 0.400, iyileşme %62. Genel olarak $\text{MSE}(c^*) = \frac{\mu^2 \cdot s^2/n}{\mu^2 + s^2/n}$; gerçek değer gürültüye göre küçükse ($\mu^2 \ll s^2/n$), sıfıra büzmek az bias bedeliyle çok varyans keser. Zayıf sinyalli katsayılarda düzenlileştirmenin en çok işe yaradığı durum budur.

**b)** $H^\top = X(X^\top X)^{-\top}X^\top = H$ ($X^\top X$ simetrik). $H^2 = X(X^\top X)^{-1}(X^\top X)(X^\top X)^{-1}X^\top = H$. Gürültü bağımsız olduğu için $\mathbb{E}\lVert H\boldsymbol\varepsilon\rVert^2 = \mathbb{E}[\boldsymbol\varepsilon^\top H^\top H \boldsymbol\varepsilon] = \mathbb{E}[\boldsymbol\varepsilon^\top H \boldsymbol\varepsilon] = \sigma^2 \operatorname{tr}(H)$. İzin döngüsellik özelliğiyle $\operatorname{tr}(H) = \operatorname{tr}((X^\top X)^{-1} X^\top X) = \operatorname{tr}(I_p) = p$. $n$'e bölünce $\sigma^2 p/n$.

**c)** $d=5$ iki parametre fazla: varyans farkı $2 \cdot 0.09 / n = 0.18/n$. Bias farkı $\approx 0.0042$ ($n$ ile biraz değişir, $n = 100$'de 0.0044). $0.18 / n < 0.0042 \Rightarrow n > 43$. Kapalı formla tarama: $n = 42$'de $d=3$ (0.01285) hâlâ biraz iyi, $n = 44$'te $d=5$ (0.01229 vs 0.01247) öne geçiyor. (Sayılar yalnızca bias² + varyans; ikisine de aynı 0.09 eklenir.) Veri arttıkça doğru karmaşıklık artar; "en iyi derece" sabit bir model özelliği değil, $n$'e ve $\sigma$'ya bağlıdır.

**d)** İpucu: `D = np.abs(x[:, None] - x[None, :])`, her satır için `np.argsort(D[i])[:k]` indislerine $1/k$ yazarak $H$'yi kurun; sonra Bölüm 4'teki `b2` ve `v` formülleri aynen geçerlidir. Bu ızgarada her satırda $k$ eşit ağırlık olduğu için $\operatorname{tr}(HH^\top)/n = 1/k$, yani varyans tam $\sigma^2/k$ (ör. $k = 5$'te 0.018). Bias² $k$ ile hızla büyür (komşuluk genişledikçe $\sin$ eğrisinin tepeleri düzleşir ve uçlarda komşuluk tek taraflı kalır). Kapalı formla ölçüm:

| $k$ | bias² | varyans | test (+0.09) |
|---|---|---|---|
| 1 | 0.0000 | 0.0900 | 0.1800 |
| 3 | 0.0028 | 0.0300 | 0.1228 |
| **5** | 0.0122 | 0.0180 | **0.1202** |
| 10 | 0.0508 | 0.0090 | 0.1498 |
| 30 | 0.5000 | 0.0030 | 0.5930 |

En iyisi $k = 5$ (0.1202), ama en iyi polinomdan (0.1062) kötü: $\sin$ pürüzsüz bir fonksiyon ve 4 parametreli polinom onu k-NN'nin yerel ortalamasından daha verimli temsil ediyor. $k = 1$ eğitim verisini ezberler (bias 0, test $= 2\sigma^2$); $k = 30$'da model sabit ortalamaya döner ve $d = 0$ satırıyla (bias² 0.500, varyans 0.003) birebir aynı sonucu verir.

</details>

## 9. Özet

- Beklenen kare test hatası = bias² + varyans + $\sigma^2$; çapraz terimler, test gürültüsünün bağımsızlığı ve $\mathbb{E}[\hat f - \bar f] = 0$ sayesinde düşer.
- Yanlı tahminci kazanabilir: $c\,\bar x$ ile MSE 0.400 → 0.286.
- Sabit tasarımlı en küçük karelerde varyans tam $\sigma^2 p/n$; Monte Carlo bunu dört basamakta doğruluyor. En iyi derece $d = 3$ (0.1062); çift dereceler simetri yüzünden bias'ı hiç azaltmıyor.
- Eğitim hatası $2\sigma^2 p/n$ kadar iyimser; $C_p$/AIC bu terimi geri ekler.
- Ridge, ödünleşimi sürekli bir düğmeye çevirir: etkin serbestlik derecesi $\operatorname{tr}(H)$, en iyi $\lambda = 0.01$ (0.1116).
- Veri artınca yalnızca varyans azalır; optimal karmaşıklık $n$ ile büyür ($n > 43$'te $d = 5 > d = 3$).
- Rastgele girdiyle yüksek dereceli modellerin varyansı ağır kuyrukludur: $d = 7$'de 500 setin en kötü 5'i hatanın %47'si.
