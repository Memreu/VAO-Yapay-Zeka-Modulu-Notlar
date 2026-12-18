# Softmax ve Çapraz Entropiyi Sıfırdan Yazmak: Log-Sum-Exp, $p - y$ Gradyanı, Sıcaklık ve Etiket Yumuşatma

> **Bağlantılı olduğu dersler:** Ders 3 – Derin Öğrenme Mimarileri · Ders 6 – Yapay Sinir Ağları · Ek not 2026-12-04 (Lojistik Regresyon), Ek not 2026-12-10 (Olasılık Kalibrasyonu), Ek not 2026-11-28 (Dikkat Mekanizması)
> **Seviye:** Orta · **Gereksinim:** Python 3.8+ ve NumPy (Bölüm 4'teki betik tek başına çalışır, birkaç saniye sürer)

## 1. Neden Ayrı Bir Not?

Önceki notlarda softmax'ı hep bir "araç" olarak kullandık: dikkat ağırlıklarında (2026-11-28), çok sınıflı çıkışlarda, LSTM/RNN görevlerinin sonunda. Lojistik regresyon notunda (2026-12-04) ise iki sınıflı hâlini, sigmoid + log-kaybı türettik. Bu not çok sınıflı durumu tek başına ele alıyor:

1. Softmax'ı **sayısal olarak kararlı** yazmak (log-sum-exp hilesi) ve `log(softmax(z))` yazmanın neden tehlikeli olduğu.
2. Çapraz entropinin logit'lere göre gradyanının neden bu kadar sade olduğu: $\partial L/\partial z = p - y$.
3. Softmax çıkışına neden MSE değil çapraz entropi uygulandığı: "emin ve yanlış" modelde MSE gradyanı $3 \times 10^{-4}$'e düşerken CE gradyanı $\sqrt 2$'ye yaklaşıyor.
4. **Sıcaklık** (temperature) ve sıcaklık ölçeklemesiyle kalibrasyon.
5. **Etiket yumuşatma** (label smoothing): ayrılabilir veride sonsuza kaçan logit'leri nasıl sabitlediği.
6. En yaygın kütüphane hatası: modelin sonuna softmax koyup üstüne `CrossEntropyLoss` kullanmak ("çift softmax").

## 2. Tanımlar

$K$ sınıf, bir örnek için logit vektörü $z \in \mathbb R^K$:

$$
p_k = \operatorname{softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}, \qquad
L(z, y) = -\log p_y = -z_y + \log\sum_j e^{z_j}.
$$

Hedef bir olasılık vektörü $t$ olduğunda (ör. etiket yumuşatma) genel biçim $L = -\sum_k t_k \log p_k$'dır; tek-sıcak (one-hot) $t$ için yukarıdaki ifadeye iner.

### 2.1 Kaydırma değişmezliği ve log-sum-exp

Her logit'e aynı $c$ eklenirse $e^{c}$ pay ve paydada sadeleşir: $\operatorname{softmax}(z + c) = \operatorname{softmax}(z)$. Bu iki sonuç doğurur:

- **Kararlılık:** $m = \max_j z_j$ seçip $e^{z - m}$ hesaplarız. En büyük üs $e^0 = 1$ olur; taşma (overflow) imkânsız, payda en az 1 olduğu için sıfıra bölme de imkânsız.
  $$\log\sum_j e^{z_j} = m + \log\sum_j e^{z_j - m}.$$
- **Tanımlanabilirlik:** $K$ sınıf için $K$ logit vardır ama yalnızca $K-1$ farkı önemlidir. Softmax regresyonunda $W$'nin sütunlarına aynı vektörü eklemek modeli değiştirmez; anlamlı olan sütun **farklarıdır** (Bölüm 5.3). $K = 2$'de bu, sigmoid'e iner: $p_1 = \sigma(z_1 - z_0)$.

**Log-olasılığı ayrı hesaplayın.** `np.log(softmax(z))` yazmak, $p$ çok küçükken $0$'a yuvarlanıp $\log 0 = -\infty$ üretir. Doğrusu $\log p = z - \operatorname{logsumexp}(z)$ biçiminde doğrudan hesaplamaktır (`log_softmax`).

### 2.2 Elle bir örnek

$z = (2,\ 1,\ 0.1)$, doğru sınıf $y = 0$:

- $e^{z} = (7.389,\ 2.718,\ 1.105)$, toplam $11.212$
- $p = (0.659,\ 0.242,\ 0.099)$
- $L = -\log 0.659 = 0.417$
- $\partial L/\partial z = p - y = (0.659 - 1,\ 0.242,\ 0.099) = (-0.341,\ 0.242,\ 0.099)$

Gradyanın bileşenleri toplamı **sıfırdır** (kaydırma değişmezliğinin gradyandaki karşılığı). Gradyan inişi doğru sınıfın logit'ini yükseltir, diğerlerini olasılıklarıyla orantılı düşürür. $z + 100 = (102, 101, 100.1)$ için aynı $p$ çıkar.

### 2.3 $p - y$ nereden geliyor?

Softmax'ın Jakobiyeni $\partial p_k/\partial z_j = p_k(\delta_{kj} - p_j)$, yani $J = \operatorname{diag}(p) - p\,p^\top$. Ama CE için bu matrise ihtiyacımız yok; doğrudan $L = -z_y + \operatorname{logsumexp}(z)$'den türetelim:

$$
\frac{\partial L}{\partial z_j} = -\delta_{jy} + \frac{e^{z_j}}{\sum_i e^{z_i}} = p_j - y_j.
$$

Genel hedef $t$ için (toplamı 1 olduğu sürece) aynı şekilde $\partial L/\partial z = p - t$. Lojistik regresyondaki $(p - y)\,x$ gradyanı bunun $K = 2$ hâlidir. $N$ örnekli bir yığında ortalama kayıp için $G = (P - Y)/N$ ve doğrusal model $z = xW + b$ için $\partial L/\partial W = X^\top G$, $\partial L/\partial b = \sum_i G_i$.

### 2.4 Neden MSE değil?

MSE kaybı $\lVert p - y \rVert^2$'nin logit gradyanı zincir kuralıyla $J^\top \cdot 2(p - y)$'dir. $J$'nin her girdisi $p_k$ ile çarpıldığından, model yanlış bir sınıfa **eminse** ($p_y \to 0$, $p_{\text{yanlış}} \to 1$) $J \to 0$ olur ve gradyan söner: model en çok düzeltilmesi gereken anda en az düzeltilir. CE'de $J$ sadeleştiği için gradyan $p - y$ kalır ve normu $\sqrt 2$'ye yaklaşır. Sayılar Bölüm 5.2'de.

### 2.5 Sıcaklık

$\operatorname{softmax}(z/T)$: $T \to 0$ en büyük logit'e tüm olasılığı verir (argmax), $T \to \infty$ düzgün dağılıma ($\log K$ entropi) gider. $T$ sıralamayı değiştirmediği için **doğruluğu değiştirmez**, yalnızca güven düzeyini değiştirir. Bu yüzden:

- **Sıcaklık ölçeklemesi** (Guo vd. 2017): eğitilmiş modelin logit'lerini doğrulama setinde CE'yi en küçükleyen tek bir $T$ ile bölmek. 2026-12-10 notundaki Platt ölçeklemesinin çok sınıflı, tek parametreli karşılığıdır.
- Dil modellerinde örnekleme çeşitliliği, bilgi damıtmada (distillation) "yumuşak hedefler" de aynı düğmedir.

### 2.6 Etiket yumuşatma

Hedef $t = (1-\varepsilon)\,y + \varepsilon/K$. Ayrılabilir veride tek-sıcak hedefle CE'nin infimumu $0$'dır ve yalnızca logit farkları sonsuza giderken yaklaşılır; ağırlıklar sınırsız büyür (2026-12-04'teki ikili durumun aynısı). Yumuşatılmış hedefle en iyi çözüm **sonludur**: $p = t$ olmalıdır, yani doğru sınıf ile her yanlış sınıf arasındaki logit farkı

$$
\Delta^* = \log\frac{1 - \varepsilon + \varepsilon/K}{\varepsilon/K}.
$$

$K = 3$, $\varepsilon = 0.1$ için $\Delta^* = \log(0.9333/0.0333) = \log 28 = 3.33$. Bu, L2 cezası gibi bir düzenlileştiricidir ama ağırlıklara değil **çıktı güvenine** etki eder.

## 3. Neyi Ölçeceğiz?

| Bölüm | Deney | Beklenti |
|---|---|---|
| 5.1 | Naif vs kararlı softmax, $z = (1000, 999, 998)$ | naif `nan`, kararlı doğru |
| 5.1 | $p - y$ gradyan kontrolü | göreli hata $\sim 10^{-9}$ |
| 5.2 | MSE vs CE gradyan normu, emin ve yanlış model | MSE söner, CE sönmez |
| 5.3 | Softmax regresyonu sıfırdan, 3 Gauss sınıfı | Bayes-optimale yakın doğruluk ve CE |
| 5.4 | Sıcaklık taraması | entropi $\to \log 3$ |
| 5.5 | Ayrılabilir veri, $\varepsilon = 0$ vs $0.1$ | $\varepsilon=0$'da logit farkı büyümeye devam eder, $0.1$'de $\approx 3.33$'te durur |
| 5.6 | Çift softmax | CE'nin altında sabit bir taban, doğruluk aynı, olasılıklar bozuk |
| 5.7 | Aşırı emin modelde sıcaklık ölçeklemesi | doğruluk aynı, test CE düşer |

## 4. Kod

```python
import numpy as np
np.set_printoptions(precision=4, suppress=True)

def softmax_naive(z):
    e = np.exp(z); return e / e.sum(axis=-1, keepdims=True)
def logsumexp(z):
    m = z.max(axis=-1, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(axis=-1, keepdims=True)))
def softmax(z):
    return np.exp(z - logsumexp(z))
def log_softmax(z):
    return z - logsumexp(z)
def ce(z, y):  # y: tamsayı etiketler
    return -log_softmax(z)[np.arange(len(y)), y].mean()

print("== 1. Kararlılık ==")
z = np.array([[1000., 999., 998.]])
with np.errstate(all="ignore"):
    print("naif:", softmax_naive(z))
print("kararlı:", softmax(z))
z2 = np.array([[0., -800.]])
with np.errstate(all="ignore"):
    print("log(softmax) naif:", np.log(softmax(z2)), " log_softmax:", log_softmax(z2))

print("== 2. Elle örnek ==")
z = np.array([[2., 1., 0.1]])
p = softmax(z); print("p =", p, " CE(y=0)=", ce(z, np.array([0])), " grad=", p - np.eye(3)[0])
print("kaydırma:", softmax(z + 100))

print("== 3. Gradyan kontrolü ==")
rng = np.random.default_rng(0)
Z = rng.normal(size=(5, 4)); y = rng.integers(0, 4, 5)
G = (softmax(Z) - np.eye(4)[y]) / 5
num = np.zeros_like(Z); h = 1e-6
for i in range(5):
    for j in range(4):
        Zp = Z.copy(); Zp[i, j] += h; Zm = Z.copy(); Zm[i, j] -= h
        num[i, j] = (ce(Zp, y) - ce(Zm, y)) / (2 * h)
print("maks göreli hata:", np.abs(G - num).max() / np.abs(G).max())

print("== 4. MSE vs CE, emin ve yanlış ==")
for a in [0, 2, 5, 10]:
    z = np.array([[a, 0., 0.]]); y = np.array([1])  # doğru sınıf 1, model 0'a emin
    p = softmax(z); Y = np.eye(3)[y]
    g_ce = p - Y
    J = np.diag(p[0]) - np.outer(p[0], p[0])        # softmax Jakobiyeni
    g_mse = J @ (2 * (p[0] - Y[0]))
    print(f"a={a:2d} p_dogru={p[0,1]:.2e} |g_CE|={np.linalg.norm(g_ce):.3f} |g_MSE|={np.linalg.norm(g_mse):.2e}")

print("== 5. Softmax regresyonu sıfırdan ==")
K, d = 3, 2
means = np.array([[0, 0], [2.5, 0], [1.25, 2.2]])
def data(n, rng):
    y = rng.integers(0, K, n); X = means[y] + rng.normal(size=(n, d)); return X, y
rng = np.random.default_rng(42)
Xtr, ytr = data(600, rng); Xva, yva = data(600, rng); Xte, yte = data(5000, rng)
def fit(X, y, lr=0.5, epochs=2000, lam=0.0, eps=0.0):
    W = np.zeros((d, K)); b = np.zeros(K); n = len(y)
    T = np.full((n, K), eps / K); T[np.arange(n), y] += 1 - eps   # (yumuşatılmış) hedef
    for _ in range(epochs):
        P = softmax(X @ W + b); G = (P - T) / n
        W -= lr * (X.T @ G + lam * W); b -= lr * G.sum(0)
    return W, b
W, b = fit(Xtr, ytr)
acc = lambda W, b, X, y: (np.argmax(X @ W + b, 1) == y).mean()
print("test acc:", acc(W, b, Xte, yte), " test CE:", ce(Xte @ W + b, yte))
# Bayes-optimal (birim kovaryans, eşit öncelik): z_k = mu_k·x − |mu_k|²/2
Zb = Xte @ means.T - 0.5 * (means ** 2).sum(1)
print("Bayes acc:", (np.argmax(Zb, 1) == yte).mean(), " Bayes CE:", ce(Zb, yte))
print("W farkları (sınıf1−sınıf0):", W[:, 1] - W[:, 0], " gerçek:", means[1] - means[0])
print("logit + c aynı olasılık?", np.allclose(softmax(Xte@W+b), softmax(Xte@W+b+7)))

print("== 6. Sıcaklık ==")
z = np.array([[2., 1., 0.1]])
for T in [0.25, 0.5, 1, 2, 5]:
    p = softmax(z / T); H = -(p * np.log(p)).sum()
    print(f"T={T}: p={p[0]} H={H:.3f}")
print("ln3 =", np.log(3))

print("== 7. Ayrılabilir veride logit büyümesi ve etiket yumuşatma ==")
means_far = means * 4
rng = np.random.default_rng(1)
y = rng.integers(0, K, 300); X = means_far[y] + rng.normal(size=(300, d))
for eps in [0.0, 0.1]:
    for ep in [500, 2000, 8000]:
        W, b = fit(X, y, lr=0.5, epochs=ep, eps=eps)
        Z = X @ W + b; P = softmax(Z)
        gap = np.sort(Z, 1)[:, -1] - np.sort(Z, 1)[:, -2]
        print(f"eps={eps} ep={ep}: |W|={np.linalg.norm(W):.2f} medyan logit farkı={np.median(gap):.2f} "
              f"ortalama max p={P.max(1).mean():.4f} train acc={(P.argmax(1)==y).mean():.3f}")
eps = 0.1
print("teorik en iyi logit farkı (eps=0.1, K=3):", np.log((1 - eps + eps / K) / (eps / K)))

print("== 8. Çift softmax hatası ==")
z = np.array([[8., 0., 0.]]); y = np.array([0])
p = softmax(z)
print("doğru CE:", ce(z, y), " çift softmax CE:", ce(p, y), " alt sınır ln(1+2/e)=", np.log(1 + 2/np.e))
def fit_double(X, y, lr=0.5, epochs=2000):
    W = np.zeros((d, K)); b = np.zeros(K); n = len(y); Y = np.eye(K)[y]
    for _ in range(epochs):
        Z = X @ W + b; P = softmax(Z); Q = softmax(P)         # kayıp, P'yi logit sanıyor
        gq = (Q - Y) / n                                       # dL/dP
        gz = P * (gq - (gq * P).sum(1, keepdims=True))         # softmax Jakobiyeni ile geri
        W -= lr * X.T @ gz; b -= lr * gz.sum(0)
    return W, b
W2, b2 = fit_double(Xtr, ytr)
P2 = softmax(Xte @ W2 + b2)
print("çift softmax test acc:", acc(W2, b2, Xte, yte),
      " CE (modelin gerçek olasılıklarıyla):", -np.log(P2[np.arange(len(yte)), yte]).mean(),
      " |W|:", np.linalg.norm(W2), " vs normal |W|:", np.linalg.norm(fit(Xtr, ytr)[0]))

print("== 9. Sıcaklık ölçeklemesi (doğrulama seti) ==")
W, b = fit(Xtr, ytr)
Zva = 3 * (Xva @ W + b); Zte = 3 * (Xte @ W + b)   # yapay olarak 3 kat aşırı emin model
Ts = np.linspace(0.5, 6, 551)
best = Ts[np.argmin([ce(Zva / T, yva) for T in Ts])]
print("T* =", best, " test CE önce:", ce(Zte, yte), " sonra:", ce(Zte / best, yte),
      " acc önce/sonra:", (Zte.argmax(1)==yte).mean(), ((Zte/best).argmax(1)==yte).mean())
```

Çıktı (NumPy 2.5):

```text
== 1. Kararlılık ==
naif: [[nan nan nan]]
kararlı: [[0.6652 0.2447 0.09  ]]
log(softmax) naif: [[  0. -inf]]  log_softmax: [[   0. -800.]]
== 2. Elle örnek ==
p = [[0.659  0.2424 0.0986]]  CE(y=0)= 0.41703001627783376  grad= [[-0.341   0.2424  0.0986]]
kaydırma: [[0.659  0.2424 0.0986]]
== 3. Gradyan kontrolü ==
maks göreli hata: 1.490932359678366e-09
== 4. MSE vs CE, emin ve yanlış ==
a= 0 p_dogru=3.33e-01 |g_CE|=0.816 |g_MSE|=5.44e-01
a= 2 p_dogru=1.07e-01 |g_CE|=1.195 |g_MSE|=5.08e-01
a= 5 p_dogru=6.65e-03 |g_CE|=1.400 |g_MSE|=4.85e-02
a=10 p_dogru=4.54e-05 |g_CE|=1.414 |g_MSE|=3.40e-04
== 5. Softmax regresyonu sıfırdan ==
test acc: 0.8232  test CE: 0.4412231605100091
Bayes acc: 0.8258  Bayes CE: 0.4349761546086348
W farkları (sınıf1−sınıf0): [ 2.2998 -0.3036]  gerçek: [2.5 0. ]
logit + c aynı olasılık? True
== 6. Sıcaklık ==
T=0.25: p=[0.9815 0.018  0.0005] H=0.094
T=0.5: p=[0.8638 0.1169 0.0193] H=0.454
T=1: p=[0.659  0.2424 0.0986] H=0.847
T=2: p=[0.5017 0.3043 0.194 ] H=1.026
T=5: p=[0.3996 0.3272 0.2733] H=1.087
ln3 = 1.0986122886681098
== 7. Ayrılabilir veride logit büyümesi ve etiket yumuşatma ==
eps=0.0 ep=500: |W|=1.52 medyan logit farkı=7.08 ortalama max p=0.9948 train acc=1.000
eps=0.0 ep=2000: |W|=1.85 medyan logit farkı=8.68 ortalama max p=0.9984 train acc=1.000
eps=0.0 ep=8000: |W|=2.22 medyan logit farkı=10.52 ortalama max p=0.9995 train acc=1.000
eps=0.1 ep=500: |W|=0.70 medyan logit farkı=3.23 ortalama max p=0.9271 train acc=1.000
eps=0.1 ep=2000: |W|=0.70 medyan logit farkı=3.23 ortalama max p=0.9271 train acc=1.000
eps=0.1 ep=8000: |W|=0.70 medyan logit farkı=3.23 ortalama max p=0.9271 train acc=1.000
teorik en iyi logit farkı (eps=0.1, K=3): 3.332204510175204
== 8. Çift softmax hatası ==
doğru CE: 0.0006707002860757427  çift softmax CE: 0.5518711422532397  alt sınır ln(1+2/e)= 0.5514447139320511
çift softmax test acc: 0.8242  CE (modelin gerçek olasılıklarıyla): 0.5756698700720242  |W|: 5.433565508490756  vs normal |W|: 2.5825781169290507
== 9. Sıcaklık ölçeklemesi (doğrulama seti) ==
T* = 3.22  test CE önce: 0.7513371638330258  sonra: 0.44166131543731524  acc önce/sonra: 0.8232 0.8232
```

## 5. Sonuçları Okumak

### 5.1 Kararlılık ve gradyan kontrolü

- $e^{1000}$ float64'te taşar (`inf`), `inf/inf = nan`. Maksimumu çıkarınca aynı girdi sorunsuz: $(0.665, 0.245, 0.090)$, ki bu tam olarak $\operatorname{softmax}(2, 1, 0)$'dır.
- $z = (0, -800)$'de ikinci olasılık $e^{-800} \approx 10^{-348}$, float64'ün en küçük değerinin ($\sim 10^{-308}$, alt-normallerle $\sim 10^{-324}$) altındadır; `log(softmax)` $-\infty$ verir ve eğitimde `nan` kaybına dönüşür. `log_softmax` doğru değeri ($-800$) verir.
- Analitik $(P - Y)/N$ ile merkezî farklar arasında göreli hata $1.5 \times 10^{-9}$: türetme doğru.

### 5.2 Emin ve yanlış model: MSE neden öğrenemez?

Doğru sınıf 1 iken model sınıf 0'a $a$ logit üstünlük veriyor:

| $a$ | $p_{\text{doğru}}$ | $\lVert\nabla_z\rVert$ CE | $\lVert\nabla_z\rVert$ MSE |
|---|---|---|---|
| 0 | 0.333 | 0.816 | 0.544 |
| 2 | 0.107 | 1.195 | 0.508 |
| 5 | 0.0067 | 1.400 | 0.049 |
| 10 | 0.000045 | 1.414 | 0.00034 |

Model ne kadar yanlışa eminse CE o kadar güçlü iter (üst sınır $\sqrt{1^2 + 1^2} = \sqrt 2$), MSE ise o kadar zayıf. Aynı olgu, 2026-12-04 notunda ikili durumda da görülmüştü; softmax'ta Jakobiyendeki $p_k$ çarpanları yüzünden aynen tekrar eder.

### 5.3 Softmax regresyonu

Üç birim-kovaryanslı Gauss sınıfında 600 eğitim örneğiyle test doğruluğu **0.8232**, test CE **0.441**; gerçek dağılımdan hesaplanan Bayes-optimal sınıflandırıcı 0.8258 ve 0.435. Bu veride Bayes sınırı tam olarak doğrusal olduğundan softmax regresyonu doğru model ailesidir; aradaki fark örneklem gürültüsüdür.

Ağırlıkların kendisine değil **farklarına** bakın: $W_{:,1} - W_{:,0} = (2.30, -0.30)$, teorideki $\mu_1 - \mu_0 = (2.5, 0)$'a yakın. Tek tek sütunlar anlamsızdır, çünkü tüm logit'lere sabit eklemek ($+7$) olasılıkları değiştirmez (`True`).

### 5.4 Sıcaklık

$T = 0.25$'te dağılım neredeyse tek-sıcak (entropi 0.094), $T = 5$'te neredeyse düzgün (1.087, üst sınır $\ln 3 = 1.099$). Sıralama hep aynı: argmax değişmez.

### 5.5 Etiket yumuşatma logit'leri sabitler

Sınıflar 4 kat uzaklaştırılınca veri (pratikte) ayrılabilir hâle gelir ve eğitim doğruluğu 1.000 olur.

- $\varepsilon = 0$: 500 → 2000 → 8000 dönemde $\lVert W \rVert$ 1.52 → 1.85 → 2.22, medyan logit farkı 7.1 → 8.7 → 10.5 ve ortalama maksimum olasılık 0.9995'e çıkıyor. Durma noktası yok; ne kadar eğitirseniz o kadar emin olur (CE'nin infimumu sonsuzda).
- $\varepsilon = 0.1$: 500. dönemde zaten yakınsamış, sonraki dönemlerde hiçbir şey değişmiyor: medyan logit farkı **3.23** (teorik $\Delta^* = 3.33$; doğrusal model her noktada tam optimuma ulaşamadığı için medyan biraz altında), ortalama maksimum olasılık **0.927** (teorik $1 - \varepsilon + \varepsilon/K = 0.933$).

Dikkat: etiket yumuşatma, modelin olasılıklarını sistematik olarak $1 - \varepsilon + \varepsilon/K$'ye doğru çeker. Kalibre olasılık gerekiyorsa sonradan sıcaklık ölçeklemesiyle kontrol edin; damıtmada (distillation) öğretmen modeli etiket yumuşatmayla eğitmenin, öğrenciye giden "karanlık bilgiyi" azalttığı da bilinir (Müller, Kornblith & Hinton 2019).

### 5.6 Çift softmax: sessiz ama zararlı

Model çıkışı zaten olasılık $p \in [0,1]^K$ iken kayıp onları yeniden logit sanıp softmax uygularsa ("modelin sonunda `Softmax` + `nn.CrossEntropyLoss`"):

- Mükemmel tahminde ($p \approx (1, 0, 0)$) bile kayıp $-\log\frac{e^1}{e^1 + 2e^0} = \log(1 + 2/e) = 0.551$'in altına inemez. Doğru hesaplanan CE ise $0.0007$. Eğitim eğrisi "0.55'te takıldı" gibi görünür.
- Doğruluk etkilenmeyebilir (0.8242 vs 0.8232): argmax hâlâ doğru tarafta. Hata bu yüzden gözden kaçar.
- Ama olasılıklar bozulur: kayıp tabanını zorlamak için ağırlıklar normalin iki katından fazla büyür ($\lVert W\rVert$ 5.43 vs 2.58) ve modelin gerçek olasılıklarıyla ölçülen test CE **0.576**'ya çıkar (doğru eğitimde 0.441): model aşırı emin hâle gelir.

### 5.7 Sıcaklık ölçeklemesi

Logit'leri yapay olarak 3 ile çarparak aşırı emin bir model ürettik (test CE 0.751). Doğrulama setinde tek parametre taranınca $T^* = 3.22$ bulundu (gerçek bozulma 3); test CE **0.442**'ye indi, yani bozulmamış modelin değerine (0.441) döndü. Doğruluk iki durumda da 0.8232: sıcaklık sıralamayı değiştirmez. $T$ mutlaka eğitim setinden **ayrı** bir setle seçilmelidir (2026-12-10 notundaki "eğitim verisinde kalibrasyon" tuzağı).

## 6. Kütüphanelerdeki Karşılığı

| Ne | PyTorch | Keras / TF |
|---|---|---|
| Kararlı log-olasılık | `torch.log_softmax(z, dim=-1)`, `torch.logsumexp` | `tf.nn.log_softmax`, `tf.reduce_logsumexp` |
| Logit alan CE | `nn.CrossEntropyLoss()` (girdi **logit**, içeride log_softmax + NLL) | `SparseCategoricalCrossentropy(from_logits=True)` |
| Olasılık alan CE | `nn.NLLLoss()` (girdi **log-olasılık**) | `from_logits=False` (varsayılan; içeride `log`'dan önce kırpma yapar) |
| Etiket yumuşatma | `nn.CrossEntropyLoss(label_smoothing=0.1)` | `CategoricalCrossentropy(label_smoothing=0.1)` (tek-sıcak etiket ister) |

Kurallar:

- PyTorch'ta modelin son katmanına `Softmax` **koymayın**; `CrossEntropyLoss` logit bekler. Olasılık gerektiğinde çıkarımda `softmax` uygulayın.
- Keras'ta son katman `activation="softmax"` ise `from_logits=False`, son katman doğrusal ise `from_logits=True`. İkisinin karışması Bölüm 5.6'daki hatayı (ya da tersini) üretir.
- PyTorch `label_smoothing` tanımı bu nottakiyle aynıdır: $t = (1-\varepsilon)y + \varepsilon/K$.
- Çok etiketli (multi-label) problemlerde (bir örnek birden çok sınıfa ait olabiliyorsa) softmax değil, her sınıf için ayrı sigmoid + ikili CE (`BCEWithLogitsLoss`) kullanılır; softmax sınıfları birbirine rakip yapar.

## 7. Sık Yapılan Hatalar

1. **Naif `exp`.** Büyük logit'lerde `nan`. Her zaman maksimumu çıkarın ya da kütüphanenin `log_softmax`/`logsumexp` fonksiyonunu kullanın.
2. **`log(softmax(z))`.** Küçük olasılıklarda $-\infty$. Log-olasılığı doğrudan hesaplayın.
3. **Çift softmax.** Kayıp 0.55 civarında takılır, doğruluk normal görünür, olasılıklar bozulur.
4. **Softmax çıkışına MSE.** Emin-yanlış örneklerde gradyan söner; sınıflandırmada CE kullanın.
5. **Tek tek ağırlık sütunlarını yorumlamak.** Softmax regresyonunda yalnızca sütun farkları (veya bir referans sınıfa göre) anlamlıdır.
6. **Ayrılabilir veride "kayıp hâlâ düşüyor, demek ki model iyileşiyor" sanmak.** Doğruluk 1.000'de dururken kayıp, logit'ler büyüdükçe düşmeye devam eder; bu iyileşme değil aşırı güvendir. L2, erken durdurma veya etiket yumuşatma kullanın.
7. **Sıcaklığı test setinde seçmek.** Ayrı doğrulama seti kullanın.
8. **Çok etiketli probleme softmax.** Sınıflar birbirini dışlamıyorsa sigmoid kullanın.

## 8. Alıştırma

**a)** $z = (3, 1, -1)$, $y = 1$ için $p$, $L$ ve $\partial L/\partial z$'yi elle hesaplayın. Gradyan bileşenlerinin toplamını kontrol edin.

**b)** $K$ sınıflı problemde tüm logit'ler eşitken (ör. sıfır başlatma) CE kaybı nedir? $K = 10$ ve $K = 1000$ için sayısal değer verin. Bu değerin eğitimin ilk adımında bir hata ayıklama kontrolü olarak neden işe yaradığını açıklayın.

**c)** Etiket yumuşatmayla elde edilen en küçük CE değeri nedir? ($K = 3$, $\varepsilon = 0.1$, $p = t$ iken $-\sum_k t_k \log t_k$.) Bölüm 5.5'teki eğitim kaybının neden 0'a inemeyeceğini bununla açıklayın.

**d)** $K = 2$ için $\operatorname{softmax}(z_0, z_1)_1 = \sigma(z_1 - z_0)$ olduğunu gösterin ve $\partial L/\partial z = p - y$'nin lojistik regresyondaki gradyana indiğini doğrulayın.

**e)** (Kodla) Bölüm 4'teki `fit`'e `lam=0.01` (L2) verin ve Bölüm 5.5'teki ayrılabilir veride $\varepsilon = 0$ ile 500/2000/8000 dönem çalıştırın. Logit farkı durur mu? Etiket yumuşatmadan farkı nedir?

<details>
<summary>Çözümler</summary>

**a)** $e^z = (20.086,\ 2.718,\ 0.368)$, toplam $23.172$; $p = (0.8668,\ 0.1173,\ 0.0159)$. $L = -\log 0.1173 = 2.143$. $\partial L/\partial z = (0.8668,\ 0.1173 - 1,\ 0.0159) = (0.8668,\ -0.8827,\ 0.0159)$; toplam $0$.

**b)** $p_k = 1/K$, $L = \log K$: $K = 10$ için $2.303$, $K = 1000$ için $6.908$. Rastgele/küçük başlatılmış bir ağın ilk kaybı bu değere yakın olmalıdır. Çok daha büyükse başlatma aşırı emin (ör. büyük son katman ağırlıkları), çok daha küçükse muhtemelen etiket sızıntısı veya kayıp hesabında bir hata vardır.

**c)** $t = (0.9333,\ 0.0333,\ 0.0333)$. $-\,[0.9333\log 0.9333 + 2 \cdot 0.0333 \log 0.0333] = 0.0644 + 0.2267 = 0.291$. Yumuşatılmış hedefle CE, $H(t) + \mathrm{KL}(t\,\Vert\,p)$'ye ayrılır; ilk terim modelden bağımsızdır, bu yüzden kayıp $0.291$'in altına inemez. Kaybı 0 ile değil bu tabanla karşılaştırın.

**d)** $\frac{e^{z_1}}{e^{z_0} + e^{z_1}} = \frac{1}{1 + e^{-(z_1 - z_0)}} = \sigma(z_1 - z_0)$. Tek bir logit $s = z_1 - z_0$ tanımlarsak $\partial L/\partial s = \partial L/\partial z_1 = p_1 - y_1$ ve $s = w^\top x$ için $\nabla_w L = (p - y)\,x$: lojistik regresyonun gradyanı.

**e)** L2 ile kayıp artık sonlu bir noktada en küçüktür. Ölçüm (aynı veri ve tohum): 500 / 2000 / 8000 dönemde $\lVert W \rVert$ = 1.29 / 1.39 / 1.42, medyan logit farkı 6.13 / 6.63 / 6.76; yani büyüme yavaşlayıp ~6.8 civarında duruyor (ortalama maksimum olasılık 0.996). Fark: L2 ağırlıkları doğrudan küçültür ve **özellik ölçeğine** bağlıdır (özellikler büyütülürse etkisi değişir); etiket yumuşatma ise doğrudan **çıktı güvenini** hedefler ve hedef logit farkı $\Delta^*$ özellik ölçeğinden bağımsızdır.

</details>

## 9. Özet

- $\operatorname{softmax}(z + c) = \operatorname{softmax}(z)$. Bu özellik hem kararlı hesaplamayı (maksimumu çıkar, log-sum-exp) hem de softmax regresyonunda yalnızca ağırlık **farklarının** anlamlı olmasını açıklar.
- Log-olasılığı `log_softmax` ile doğrudan hesaplayın: $z = (1000, 999, 998)$'de naif softmax `nan`, $z = (0, -800)$'de `log(softmax)` $-\infty$ veriyor.
- CE'nin logit gradyanı $p - y$ (yumuşatılmış hedefte $p - t$), gradyan kontrolü $1.5 \times 10^{-9}$. Emin ve yanlış bir modelde CE gradyanı $\sqrt 2$'ye yaklaşırken MSE gradyanı $3.4 \times 10^{-4}$'e düşüyor.
- Doğrusal sınırlı 3 sınıflı veride sıfırdan softmax regresyonu Bayes-optimale yakın: doğruluk 0.8232 vs 0.8258, CE 0.441 vs 0.435.
- Ayrılabilir veride $\varepsilon = 0$ ile logit farkı 7.1 → 10.5 diye büyümeye devam ediyor; $\varepsilon = 0.1$ ile 3.23'te (teorik 3.33) duruyor.
- Çift softmax kaybı $\log(1 + 2/e) = 0.551$'in altına indirmez, doğruluğu bozmaz ama olasılıkları bozar (test CE 0.441 → 0.576).
- Sıcaklık doğruluğu değiştirmez; doğrulama setinde seçilen $T^* = 3.22$, yapay olarak 3 kat aşırı emin modelin test CE'sini 0.751'den 0.442'ye indirdi.
