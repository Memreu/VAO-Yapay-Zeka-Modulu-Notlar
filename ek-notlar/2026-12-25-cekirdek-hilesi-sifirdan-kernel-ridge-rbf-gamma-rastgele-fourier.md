# Çekirdek Hilesini (Kernel Trick) Sıfırdan Yazmak: Çekirdek Ridge Regresyonu, RBF'de γ ve λ Seçimi, Geçerli Çekirdek Testi ve Rastgele Fourier Özellikleri

> **Bağlantılı olduğu dersler:** Ders 6 – SVM ve çekirdek numarası · Ek not 2026-11-25 (Ridge ve Lasso), Ek not 2026-11-29 (Doğrusal SVM), Ek not 2026-11-21 (K-Katlı Çapraz Doğrulama), Ek not 2026-12-07 (k-NN ve ölçekleme)
> **Seviye:** Orta · **Gereksinim:** Python 3.8+ ve NumPy (Bölüm 4'teki betik tek başına çalışır, ~2 saniye sürer)

## 1. Neden Ayrı Bir Not?

Doğrusal SVM notunun sonunda "çekirdek numarası için yalnızca `kernel="rbf"` yazmak yeterlidir" dedik ve geçtik. Ama bu tek kelimenin arkasında şaşırtıcı bir fikir var: **Bir modeli özellikleri hiç hesaplamadan, yalnızca örnek çiftlerinin iç çarpımlarıyla eğitebiliriz.** Böylece sonsuz boyutlu bir özellik uzayında doğrusal model kurmak mümkün olur.

Hileyi SVM yerine **ridge regresyonu** üzerinde göstereceğiz, çünkü orada her şey kapalı formda çözülür ve sonuçları doğrudan kontrol edebiliriz. Bu notta:

1. $(x\cdot z + 1)^2$ çekirdeğinin 6 boyutlu açık bir özellik haritasının iç çarpımına **tam olarak** eşit olduğunu elle ve kodla göstereceğiz,
2. Ridge'in **dual** (çekirdekli) çözümünün $\alpha = (K + \lambda I)^{-1} y$ olduğunu türetip primal çözümle $10^{-14}$ farkla aynı tahmini verdiğini doğrulayacağız,
3. RBF çekirdeğinde γ ve λ'nın yanlılık–varyans dengesini nasıl kurduğunu ölçeceğiz (test MSE 0.432 → **0.022** → 0.373),
4. İç içe halkalarda doğrusal modelin %50.7'de kaldığını, çekirdekli modelin %100'e çıktığını, **ölçeklemeyi unutunca** %85.6'ya düştüğünü göreceğiz,
5. Her simetrik fonksiyonun çekirdek olmadığını (tanh "çekirdeği" 100 noktada 49 negatif özdeğer) ve $O(n^3)$ maliyetini **rastgele Fourier özellikleriyle** nasıl aşabileceğimizi göstereceğiz.

## 2. Teori

### 2.1 Özellik haritası ve çekirdek

Doğrusal bir model $f(x) = w^\top \varphi(x)$ biçimindedir. $\varphi$ girdiyi daha zengin bir özellik uzayına taşır (örneğin polinom terimleri). Sorun, $\varphi(x)$'in boyutunun hızla patlamasıdır: $p$ girdide $d$. dereceye kadar tüm terimler $\binom{p+d}{d}$ tanedir. $p = 100$, $d = 3$ için bu **176 851** özellik eder.

**Çekirdek** (kernel), özellik uzayındaki iç çarpımı doğrudan veren bir fonksiyondur:

$$
k(x, z) = \varphi(x)^\top \varphi(z).
$$

Örnek: 2 boyutlu girdide $k(x, z) = (x^\top z + 1)^2$ açılırsa

$$
\varphi(x) = \big(1,\ \sqrt2\,x_1,\ \sqrt2\,x_2,\ x_1^2,\ x_2^2,\ \sqrt2\,x_1 x_2\big)
$$

haritası elde edilir. $\sqrt2$ çarpanları açılımdaki $2x_1z_1$ ve $2x_1x_2z_1z_2$ gibi çapraz terimlerden gelir. Çekirdeği hesaplamak $p$ işlem sürer, $\varphi$'yi hesaplamak ise $\binom{p+d}{d}$.

**RBF (Gauss) çekirdeği** $k(x, z) = \exp(-\gamma \lVert x - z \rVert^2)$'nin özellik haritası **sonsuz boyutludur** (Taylor açılımı tüm derecelerden polinom terimleri içerir). Yani bu modeli $\varphi$ ile hiç yazamayız, yalnızca çekirdekle yazabiliriz.

### 2.2 Ridge'in dual çözümü

$n$ örnek ve $m$ boyutlu özellik matrisi $\Phi$ ($n \times m$) için ridge:

$$
w = (\Phi^\top \Phi + \lambda I_m)^{-1} \Phi^\top y.
$$

$(\Phi^\top \Phi + \lambda I)\,\Phi^\top = \Phi^\top (\Phi \Phi^\top + \lambda I)$ eşitliğinden ("itme" özdeşliği) şu sonuç çıkar:

$$
w = \Phi^\top \underbrace{(\Phi\Phi^\top + \lambda I_n)^{-1} y}_{\alpha} = \sum_{i=1}^n \alpha_i\, \varphi(x_i).
$$

$\Phi\Phi^\top$'nin $(i, j)$ elemanı $\varphi(x_i)^\top\varphi(x_j) = k(x_i, x_j)$, yani **Gram matrisi** $K$'dır. Tahmin de çekirdekle yazılır:

$$
\boxed{\alpha = (K + \lambda I)^{-1} y, \qquad f(x) = \sum_{i=1}^n \alpha_i\, k(x_i, x).}
$$

$\varphi$ hiçbir yerde geçmiyor. Bedeli şu: $m \times m$ sistemin yerine $n \times n$ sistem çözüyoruz ve tahmin için **tüm eğitim verisini** saklamamız gerekiyor. SVM'de aynı fikir $\alpha_i$'lerin çoğunun sıfır olmasıyla (destek vektörleri) daha seyrek bir model verir.

### 2.3 Hangi fonksiyon çekirdektir?

$k$'nın bir $\varphi$'nin iç çarpımı olması için (Mercer koşulu) **her** nokta kümesi için Gram matrisinin simetrik ve **pozitif yarı tanımlı** (tüm özdeğerler $\ge 0$) olması gerekir ve yeterlidir. Geçerli çekirdeklerin toplamı, pozitif katsayılı çarpımı ve üsteli de çekirdektir. RBF ve polinom çekirdekleri bu yüzden geçerlidir. $\tanh(a\,x^\top z + c)$ ("sigmoid çekirdeği") ise çoğu $a, c$ için değildir.

### 2.4 γ ve λ ne yapar?

- **γ (RBF genişliği):** $1/\sqrt{2\gamma}$ kabaca bir eğitim noktasının "etki yarıçapıdır". γ küçükse her nokta her yeri etkiler ve model neredeyse sabite (doğrusala) iner, yani **eksik öğrenme** olur. γ büyükse her nokta yalnızca kendi çevresini etkiler, model noktaların üstünden geçen sivri tepecikler çizer ve **aşırı öğrenme** olur.
- **λ:** $K + \lambda I$'nin koşulunu iyileştirir ve $\alpha$'ları küçültür. $\lambda \to 0$'da model eğitim verisini interpolasyonla geçer.
- RBF, mesafeye dayandığı için **özellik ölçeğine duyarlıdır** (k-NN ile aynı sorun).

## 3. Elle Bir Örnek

**(a) Özellik haritası.** $a = (1, 2)$, $b = (3, -1)$ olsun. $a^\top b = 3 - 2 = 1$, yani $k(a, b) = (1 + 1)^2 = 4$.

$\varphi(a) = (1, \sqrt2, 2\sqrt2, 1, 4, 2\sqrt2)$, $\varphi(b) = (1, 3\sqrt2, -\sqrt2, 9, 1, -3\sqrt2)$:

$$
\varphi(a)^\top\varphi(b) = 1 + 6 - 4 + 9 + 4 - 12 = 4. \ ✓
$$

**(b) Üç noktalı çekirdek ridge.** $x = (0, 1, 2)$, $y = (0, 1, 0)$, RBF γ = 1, λ = 0.1. Mesafe kareleri 0, 1 ve 4 olduğu için $e^{-1} = 0.3679$, $e^{-4} = 0.0183$:

$$
K = \begin{pmatrix} 1 & 0.3679 & 0.0183 \\ 0.3679 & 1 & 0.3679 \\ 0.0183 & 0.3679 & 1 \end{pmatrix}.
$$

Simetri nedeniyle $\alpha_1 = \alpha_3 = a$, $\alpha_2 = b$. $(K + 0.1I)\alpha = y$ şu iki denkleme iner:

- $1.1183\,a + 0.3679\,b = 0$, buradan $a = -0.3290\,b$,
- $0.7358\,a + 1.1\,b = 1$, buradan $0.8579\,b = 1$.

Sonuç $b = 1.1656$, $a = -0.3835$. Tahminler:

- $f(1) = 1.1656 + 2 \cdot 0.3679 \cdot (-0.3835) = \mathbf{0.883}$. λ yüzünden 1'e tam ulaşmıyor (büzülme).
- $f(1.5) = 1.1656\,e^{-0.25} - 0.3835\,(e^{-2.25} + e^{-0.25}) = \mathbf{0.569}$.

Yan noktaların $\alpha$'sı negatif çıkıyor: ortadaki tepeciğin eteklerini 0'a çekmek için.

## 4. Kod

Tek dosya, yalnızca NumPy, ~2 saniye.

```python
import numpy as np, time

# ---------- 1. Çekirdekler ----------
def k_lin(A, B):            return A @ B.T
def k_poli(A, B, d=2, c=1): return (A @ B.T + c) ** d
def k_rbf(A, B, gamma=1.0):
    kare = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(kare, 0))

def phi_poli2(X):           # (x·z + 1)^2 için açık özellik haritası, 2B
    x1, x2 = X[:, 0], X[:, 1]
    r2 = np.sqrt(2)
    return np.c_[np.ones(len(X)), r2*x1, r2*x2, x1**2, x2**2, r2*x1*x2]

# ---------- 2. Çekirdek ridge ----------
def kr_fit(K, y, lam):
    return np.linalg.solve(K + lam * np.eye(len(K)), y)
def kr_predict(K_test_train, alfa):
    return K_test_train @ alfa

rng = np.random.default_rng(0)

# 5.1 Özellik haritası = çekirdek
X = rng.normal(size=(5, 2))
P = phi_poli2(X)
print("5.1 max|phi·phi - (x·z+1)^2| =", f"{np.abs(P @ P.T - k_poli(X, X)).max():.1e}")
a, b = np.array([[1., 2.]]), np.array([[3., -1.]])
print("    elle: k(a,b) =", k_poli(a, b)[0, 0], " phi(a)·phi(b) =", (phi_poli2(a) @ phi_poli2(b).T)[0, 0])

# 5.2 Elle 3 noktalı örnek (1B, RBF gamma=1, lam=0.1)
Xe = np.array([[0.], [1.], [2.]]); ye = np.array([0., 1., 0.])
Ke = k_rbf(Xe, Xe, 1.0)
al = kr_fit(Ke, ye, 0.1)
print("5.2 K =\n", np.round(Ke, 4))
print("    alfa =", np.round(al, 4), " f(1) =", round(kr_predict(k_rbf(np.array([[1.]]), Xe), al)[0], 4),
      " f(1.5) =", round(kr_predict(k_rbf(np.array([[1.5]]), Xe), al)[0], 4))

# 5.3 Primal = dual (poli-2 özellikleri)
n = 200
X = rng.uniform(-2, 2, size=(n, 2))
y = X[:, 0]**2 - X[:, 1] + 0.5 * X[:, 0] * X[:, 1] + 0.1 * rng.normal(size=n)
Xt = rng.uniform(-2, 2, size=(50, 2))
lam = 0.5
P, Pt = phi_poli2(X), phi_poli2(Xt)
w = np.linalg.solve(P.T @ P + lam * np.eye(P.shape[1]), P.T @ y)        # 6×6 sistem
alfa = kr_fit(k_poli(X, X), y, lam)                                       # 200×200 sistem
print("5.3 primal vs dual tahmin farkı:", f"{np.abs(Pt @ w - k_poli(Xt, X) @ alfa).max():.1e}",
      " | w ile Φᵀα farkı:", f"{np.abs(w - P.T @ alfa).max():.1e}")
print("    w =", np.round(w, 3))

# 5.4 1B sinüs: gamma ve lambda taraması
def f_gercek(x): return np.sin(2 * x) + 0.3 * x
ntr = 40
xtr = np.sort(rng.uniform(-3, 3, ntr))[:, None]; ytr = f_gercek(xtr[:, 0]) + 0.3 * rng.normal(size=ntr)
xte = np.linspace(-3, 3, 500)[:, None]; yte = f_gercek(xte[:, 0])
yte_noisy = yte + 0.3 * rng.normal(size=500)
print("5.4 gamma taraması (lam=0.1): gamma | eğitim MSE | test MSE (gürültüsüz f'e göre)")
for g in [0.01, 0.1, 1, 10, 100, 1000]:
    al = kr_fit(k_rbf(xtr, xtr, g), ytr, 0.1)
    tr = np.mean((k_rbf(xtr, xtr, g) @ al - ytr)**2)
    te = np.mean((k_rbf(xte, xtr, g) @ al - yte)**2)
    print(f"    {g:>7} | {tr:.4f} | {te:.4f}")
print("    lambda taraması (gamma=1): lam | eğitim | test")
for l in [1e-6, 1e-3, 1e-2, 0.1, 1, 10, 100]:
    al = kr_fit(k_rbf(xtr, xtr, 1), ytr, l)
    tr = np.mean((k_rbf(xtr, xtr, 1) @ al - ytr)**2)
    te = np.mean((k_rbf(xte, xtr, 1) @ al - yte)**2)
    print(f"    {l:>7g} | {tr:.4f} | {te:.4f} | max|alfa| {np.abs(al).max():.1f}")
# 5-katlı CV ızgara araması
idx = rng.permutation(ntr); katlar = np.array_split(idx, 5)
en = None
for g in [0.1, 0.3, 1, 3, 10]:
    for l in [1e-3, 1e-2, 0.1, 1]:
        h = []
        for k in katlar:
            m = np.setdiff1d(idx, k)
            al = kr_fit(k_rbf(xtr[m], xtr[m], g), ytr[m], l)
            h.append(np.mean((k_rbf(xtr[k], xtr[m], g) @ al - ytr[k])**2))
        cv = np.mean(h)
        if en is None or cv < en[0]: en = (cv, g, l)
al = kr_fit(k_rbf(xtr, xtr, en[1]), ytr, en[2])
print(f"    CV seçimi: gamma={en[1]}, lam={en[2]}, CV MSE={en[0]:.4f}, test MSE={np.mean((k_rbf(xte, xtr, en[1]) @ al - yte)**2):.4f}")
# Uzak noktada tahmin: RBF sıfıra döner
for xq in [3.0, 5.0, 10.0]:
    print(f"    x={xq}: f_gerçek={f_gercek(xq):.3f}, RBF tahmini={(k_rbf(np.array([[xq]]), xtr, en[1]) @ al)[0]:.3f}")

# 5.5 İç içe halkalar: doğrusal vs poli-2 vs RBF (±1 hedefe çekirdek ridge)
def halkalar(n, rng):
    r = np.r_[rng.normal(1, 0.15, n//2), rng.normal(2.2, 0.15, n//2)]
    t = rng.uniform(0, 2*np.pi, n)
    X = np.c_[r*np.cos(t), r*np.sin(t)]; y = np.r_[-np.ones(n//2), np.ones(n//2)]
    return X, y
Xh, yh = halkalar(400, rng); Xht, yht = halkalar(2000, rng)
print("5.5 halkalar: çekirdek | test doğruluğu")
for ad, kf in [("doğrusal", k_lin), ("poli d=2", k_poli), ("RBF γ=1", lambda A, B: k_rbf(A, B, 1.0))]:
    al = kr_fit(kf(Xh, Xh), yh, 0.1)
    acc = np.mean(np.sign(kf(Xht, Xh) @ al) == yht)
    print(f"    {ad:10s} | {acc:.3f}")

# 5.6 Ölçekleme tuzağı
Xs = Xh.copy(); Xs[:, 1] *= 100; Xst = Xht.copy(); Xst[:, 1] *= 100
for ad, A, At in [("ölçeksiz (x2·100)", Xs, Xst)]:
    al = kr_fit(k_rbf(A, A, 1.0), yh, 0.1)
    print(f"5.6 {ad}: RBF γ=1 doğruluk {np.mean(np.sign(k_rbf(At, A, 1.0) @ al) == yht):.3f}", end="")
mu, sd = Xs.mean(0), Xs.std(0)
A, At = (Xs - mu) / sd, (Xst - mu) / sd
al = kr_fit(k_rbf(A, A, 1.0), yh, 0.1)
print(f" | standartlaştırınca {np.mean(np.sign(k_rbf(At, A, 1.0) @ al) == yht):.3f}")
K = k_rbf(Xs, Xs, 1.0)
print(f"    ölçeksizde K'nın köşegen dışı ortalaması {(K.sum() - np.trace(K)) / (len(K)**2 - len(K)):.2e}")

# 5.7 Geçerli çekirdek mi? Gram matrisinin özdeğerleri
Z = rng.normal(size=(100, 2))
for ad, K in [("RBF", k_rbf(Z, Z, 1.0)), ("poli d=3", k_poli(Z, Z, 3)),
              ("tanh(x·z−1)", np.tanh(Z @ Z.T - 1)), ("−‖x−z‖", -np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1)))]:
    ev = np.linalg.eigvalsh(K)
    print(f"5.7 {ad:12s}: en küçük özdeğer {ev.min():+.3e}, negatif özdeğer sayısı {(ev < -1e-9).sum()}")

# 5.8 Maliyet: n büyüdükçe
print("5.8 n | Gram+çözüm süresi (s) | bellek (MB)")
for nn in [500, 1000, 2000, 4000]:
    A = rng.normal(size=(nn, 5)); yy = rng.normal(size=nn)
    t0 = time.perf_counter(); kr_fit(k_rbf(A, A, 0.5), yy, 0.1); t1 = time.perf_counter()
    print(f"    {nn} | {t1-t0:.3f} | {nn*nn*8/1e6:.0f}")

# 5.9 Rastgele Fourier özellikleri (RBF yaklaşımı)
g = 1.0
Z = rng.normal(size=(300, 2)); Kz = k_rbf(Z, Z, g)
print("5.9 RFF: D | max |K - K_RFF| | ortalama mutlak hata")
for D in [10, 100, 1000, 10000]:
    W = rng.normal(scale=np.sqrt(2*g), size=(2, D)); bb = rng.uniform(0, 2*np.pi, D)
    F = np.sqrt(2.0 / D) * np.cos(Z @ W + bb)
    E = np.abs(F @ F.T - Kz)
    print(f"    {D:>5} | {E.max():.3f} | {E.mean():.4f}")
# RFF ile halkalar (primal ridge, D=300)
D = 300; W = rng.normal(scale=np.sqrt(2), size=(2, D)); bb = rng.uniform(0, 2*np.pi, D)
F = np.sqrt(2.0/D) * np.cos(Xh @ W + bb); Ft = np.sqrt(2.0/D) * np.cos(Xht @ W + bb)
w = np.linalg.solve(F.T @ F + 0.1*np.eye(D), F.T @ yh)
print(f"    halkalar RFF D=300 (primal {D}×{D} çözüm): doğruluk {np.mean(np.sign(Ft @ w) == yht):.3f}")
```

## 5. Sonuçlar

### 5.1 Özellik haritası = çekirdek

5 rastgele noktada $\lvert \Phi\Phi^\top - (XX^\top + 1)^2 \rvert$'nin en büyük değeri **4.4e-16**. Fark yalnızca kayan nokta yuvarlamasından geliyor. Elle örnekteki $k(a,b) = 4$ da aynen çıkıyor.

### 5.2 Üç noktalı örnek

Betik $\alpha = (-0.3834,\ 1.1655,\ -0.3834)$, $f(1) = 0.8834$, $f(1.5) = 0.5687$ veriyor. Bunlar Bölüm 3'teki elle hesapla aynı.

### 5.3 Primal = dual

200 örnek, $y = x_1^2 - x_2 + 0.5\,x_1x_2 + $ gürültü, λ = 0.5:

- primal: 6 × 6 sistem, dual: 200 × 200 sistem,
- 50 test noktasında tahminlerin en büyük farkı **3.3e-14**, $w$ ile $\Phi^\top\alpha$ arasındaki fark **2.8e-15**,
- $w = (-0.002,\ 0,\ -0.706,\ 0.997,\ 0.003,\ 0.353)$. $\sqrt2$ çarpanlarını geri alınca $x_2$ katsayısı $-0.706\sqrt2 = -0.998$, $x_1x_2$ katsayısı $0.353\sqrt2 = 0.499$ ve $x_1^2$ katsayısı 0.997. Gerçek katsayılar bulunmuş.

İki çözüm aynı modeldir. Hangisinin ucuz olduğu $m$ ile $n$'nin karşılaştırmasına bağlıdır.

### 5.4 RBF'de γ ve λ (1B, $f(x) = \sin 2x + 0.3x$, 40 örnek, gürültü σ = 0.3)

Test MSE, gürültüsüz $f$'e göre ölçülmüştür (en iyi olası değer 0).

| γ (λ = 0.1) | eğitim MSE | test MSE |
|---|---|---|
| 0.01 | 0.381 | 0.432 |
| 0.1 | 0.282 | 0.263 |
| **1** | 0.086 | **0.022** |
| 10 | 0.066 | 0.051 |
| 100 | 0.027 | 0.210 |
| 1000 | 0.013 | 0.373 |

| λ (γ = 1) | eğitim MSE | test MSE | max $\lvert\alpha\rvert$ |
|---|---|---|---|
| 1e-6 | 0.072 | **0.578** | 581 513 |
| 1e-3 | 0.076 | 0.052 | 663 |
| 0.01 | 0.078 | 0.032 | 71 |
| **0.1** | 0.086 | **0.022** | 7.8 |
| 1 | 0.116 | 0.052 | 1.0 |
| 100 | 0.412 | 0.450 | 0.0 |

- γ büyüdükçe eğitim hatası **hep** düşüyor, test hatası U çiziyor. Klasik aşırı öğrenme.
- γ = 1000'de etki yarıçapı ~0.02. Noktalar arası ortalama boşluk 0.15 olduğu için model eğitim noktaları arasında 0'a çöküyor.
- λ = 1e-6'da $\alpha$'lar 580 binlere çıkıyor: $K$ neredeyse tekil ve model büyük pozitif/negatif katsayıların birbirini götürmesiyle gürültüyü ezberliyor. $\max\lvert\alpha\rvert$, aşırı öğrenmenin pratik bir göstergesi.
- 5 katlı CV ızgara araması (γ ∈ {0.1 … 10}, λ ∈ {1e-3 … 1}) **γ = 0.3, λ = 0.01** seçiyor. Test MSE **0.021**, tablodaki en iyiyle aynı düzeyde.

**Dış değerleme (ekstrapolasyon):** Eğitim aralığı [−3, 3]. x = 3'te tahmin 0.584 (gerçek 0.621). x = 5'te 1.671 (gerçek 0.956), yani eğri kontrolsüz. x = 10'da tahmin **tam 0.000** (gerçek 3.913). RBF modeli eğitim verisinden uzaklaştıkça her zaman sıfıra (ya da λ ile verilen önsel ortalamaya) döner. Doğrusal eğilimi "bilmez".

### 5.5 İç içe halkalar (400 eğitim, 2000 test, ±1 hedefe çekirdek ridge, λ = 0.1)

| çekirdek | test doğruluğu |
|---|---|
| doğrusal $x^\top z$ | 0.507 |
| polinom $(x^\top z + 1)^2$ | **1.000** |
| RBF γ = 1 | **1.000** |

Doğrusal model yazı-tura düzeyinde, çünkü halkaları ayıran düz bir çizgi yok. 2. derece polinom çekirdeğinin özellik uzayında $x_1^2 + x_2^2 = r^2$ doğrusal bir özellik olduğundan sınır orada bir düzlem olur. (Burada sınıflandırma için ridge'i ±1 hedefine uyguladık. SVM'de aynı çekirdekler hinge kaybıyla kullanılır.)

### 5.6 Ölçekleme tuzağı

$x_2$ 100 ile çarpıldığında (örneğin "cm" yerine "mm") RBF γ = 1 ile doğruluk **0.856**'ya iniyor. $K$'nın köşegen dışı ortalaması 1.9e-3'e düşüyor, yani her nokta yalnızca kendine benziyor. Standartlaştırınca doğruluk yeniden **1.000** oluyor. γ'yı seçmeden önce özellikleri ölçeklemek gerekir. sklearn'ün `gamma="scale"` varsayılanı da bu yüzden $1/(p \cdot \mathrm{Var}(X))$ kullanır.

### 5.7 Geçerli çekirdek testi (100 rastgele 2B nokta)

| fonksiyon | en küçük özdeğer | negatif özdeğer sayısı |
|---|---|---|
| RBF | +2.9e-13 | 0 |
| polinom d = 3 | −7.6e-13 (yuvarlama) | 0 |
| $\tanh(x^\top z - 1)$ | **−54.0** | **49** |
| $-\lVert x - z\rVert$ | **−193.1** | 1 |

Negatif özdeğerli bir "çekirdek" iç çarpım olamaz, çünkü $\sum_{ij} c_i c_j k(x_i, x_j) = \lVert\sum_i c_i\varphi(x_i)\rVert^2 \ge 0$ olmak zorundadır. Bu durumda $K + \lambda I$ λ küçükken tekil ya da belirsiz olabilir ve ridge/SVM'in dışbükeylik garantisi kaybolur. Yeni bir çekirdek tanımladığınızda bu testi bir örneklem üzerinde çalıştırmak ucuz bir sağlamadır.

### 5.8 Maliyet

| n | Gram + çözüm süresi | $K$ belleği |
|---|---|---|
| 500 | 0.004 s | 2 MB |
| 1000 | 0.023 s | 8 MB |
| 2000 | 0.120 s | 32 MB |
| 4000 | 0.646 s | 128 MB |

$n$ iki katına çıkınca süre ~5–6 kat (kübik çözüm), bellek 4 kat (kare) artıyor. 100 000 örnekte $K$ tek başına 80 GB eder. Tam çekirdek yöntemleri bu yüzden orta boy verilerle sınırlıdır. (Süreler makineye göre değişir.)

### 5.9 Rastgele Fourier özellikleri (RFF)

Bochner teoremine göre RBF, $w \sim \mathcal N(0, 2\gamma I)$ ve $b \sim U(0, 2\pi)$ için $\varphi(x) = \sqrt{2/D}\,\cos(W^\top x + b)$ özelliklerinin iç çarpımının **beklentisidir**. Sonsuz boyutu $D$ rastgele özellikle yaklaşıklarız:

| D | max $\lvert K - K_{\text{RFF}}\rvert$ | ortalama hata |
|---|---|---|
| 10 | 1.222 | 0.379 |
| 100 | 0.321 | 0.074 |
| 1000 | 0.110 | 0.021 |
| 10 000 | 0.030 | 0.006 |

Ortalama hata yaklaşık $1/\sqrt D$ hızında azalıyor (D 100 katına çıkınca ~10 kat). D = 300 RFF ile **primal** ridge (400 × 400 yerine 300 × 300 sistem, ve $n$ büyüse de sabit) halkalarda yine **1.000** doğruluk veriyor. RFF ile maliyet $O(nD^2)$ olur, yani $n$'de doğrusaldır.

## 6. Kütüphanelerde Karşılığı

```python
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVC, SVR
from sklearn.kernel_approximation import RBFSampler, Nystroem
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

KernelRidge(kernel="rbf", gamma=1.0, alpha=0.1)          # bu nottaki model (alpha = λ)
make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1, gamma="scale"))
make_pipeline(StandardScaler(), RBFSampler(gamma=1.0, n_components=300), Ridge(alpha=0.1))  # RFF
make_pipeline(StandardScaler(), Nystroem(gamma=1.0, n_components=300), Ridge(alpha=0.1))    # Nyström
```

- `KernelRidge`'in `alpha` parametresi bu nottaki λ'dır. Öğrenilen katsayılar `dual_coef_`'te durur (bizim $\alpha$).
- `SVC`'de `C` ters yönde çalışır: büyük `C` = az düzenlileştirme. `gamma` aynı anlamdadır.
- `polynomial` çekirdeğinde sklearn $(\gamma\,x^\top z + c_0)^d$ kullanır. Varsayılan `gamma` 1 değildir.
- **Nyström** yöntemi, RFF'ye alternatif olarak $K$'yı rastgele seçilen $D$ eğitim noktası üzerinden düşük ranklı yaklaşıklar. Genellikle aynı $D$ ile daha isabetlidir.
- Gauss süreç regresyonundaki (`GaussianProcessRegressor`) ortalama tahmin, gürültü varyansı = λ alındığında çekirdek ridge ile **aynı formüldür**.

## 7. Sık Yapılan Hatalar

1. **Ölçeklemeden RBF kullanmak.** Bölüm 5.6: tek bir sütunun birimi değişince doğruluk 1.000'den 0.856'ya iniyor. `StandardScaler` her zaman pipeline'ın içinde olmalı (ve veri sızıntısı notundaki gibi yalnızca eğitime fit edilmeli).
2. **γ ve C/λ'yı ayrı ayrı ayarlamak.** İkisi etkileşir. Büyük γ küçük λ ile felakettir, büyük λ ile kurtarılabilir. Logaritmik bir ızgarada **birlikte** arayın (Bölüm 5.4'teki CV).
3. **Çekirdek modeliyle dış değerleme yapmak.** RBF veriden uzakta 0'a döner (x = 10'da 0.000). Eğilimli veride ya bir doğrusal terim ekleyin (doğrusal + RBF toplam çekirdeği) ya da hedeften eğilimi önce çıkarın.
4. **$K$'yı açıkça tersine çevirmek** (`np.linalg.inv`). `solve` daha hızlı ve kararlıdır. λ çok küçükse $K$ sayısal olarak tekildir (Bölüm 5.4'te max |α| = 581 513).
5. **Test için yeni bir Gram matrisi yerine $K$'yı kullanmak.** Tahminde gereken $k(x_{\text{test}}, x_{\text{eğitim}})$, yani $n_{\text{test}} \times n_{\text{eğitim}}$ matrisidir. Test noktalarının kendi aralarındaki çekirdek değerleri hiç kullanılmaz.
6. **Her benzerlik fonksiyonunu çekirdek sanmak.** $\tanh$, negatif mesafe veya elle yazılmış "benzerlik skorları" pozitif yarı tanımlı olmayabilir (Bölüm 5.7).
7. **Büyük veride tam çekirdek denemek.** 50 000 örnekte $K$ 20 GB eder. RFF/Nyström + doğrusal model ya da gradyan artırma gibi başka yöntemler daha uygundur.
8. **Mesafe karesini çıkarma ile hesaplarken negatif değerleri kırpmamak.** $\lVert a\rVert^2 + \lVert b\rVert^2 - 2a^\top b$ yuvarlama yüzünden $-10^{-15}$ çıkabilir. Koddaki `np.maximum(kare, 0)` bunun içindir.

## 8. Alıştırma

**Soru.** 1 boyutlu girdide $k(x, z) = (xz + 1)^3$ çekirdeği verilmiş olsun.
(a) Bu çekirdeğin açık özellik haritası $\varphi(x)$'i yazın ve boyutunu bulun.
(b) $n = 10\,000$ örnek varken ridge'i primal mi dual mı çözmek daha ucuzdur? Peki $p = 1000$ boyutlu girdi ve $(x^\top z + 1)^3$ için?
(c) RBF çekirdeğinde $k(x, x) = 1$ olduğuna göre her $\varphi(x)$'in uzunluğu nedir? İki nokta arasındaki özellik uzayı mesafesi $\lVert\varphi(x) - \varphi(z)\rVert$ en fazla ne olabilir?

**Çözüm.**

(a) $(xz + 1)^3 = x^3z^3 + 3x^2z^2 + 3xz + 1$. Her terimi $\varphi(x)_i\,\varphi(z)_i$ biçiminde yazarsak
$\varphi(x) = (1,\ \sqrt3\,x,\ \sqrt3\,x^2,\ x^3)$ olur. Boyut $\binom{1+3}{3} = 4$'tür.

(b) İlk durumda $m = 4 \ll n = 10\,000$. Primal 4 × 4 sistem, dual 10 000 × 10 000 sistem (800 MB) gerektirir, yani **primal** çok daha ucuzdur. İkinci durumda $m = \binom{1003}{3} \approx 1.7 \times 10^8$ olur. Bu $n$'den çok büyüktür ve $\Phi$'yi saklamak bile mümkün değildir, dolayısıyla **dual** (çekirdek) tek seçenektir. Kural: $m < n$ ise primal, $m > n$ ise dual. $m = \infty$ (RBF) ise her zaman dual ya da RFF.

(c) $\lVert\varphi(x)\rVert^2 = k(x, x) = e^0 = 1$, yani tüm noktalar özellik uzayında **birim küre** üzerindedir. $\lVert\varphi(x) - \varphi(z)\rVert^2 = k(x,x) + k(z,z) - 2k(x,z) = 2 - 2e^{-\gamma\lVert x - z\rVert^2} < 2$. Mesafe en fazla $\sqrt2$'ye yaklaşır, bu da uzak noktaların özellik uzayında **dik** olduğu anlamına gelir. Bölüm 5.6'daki ölçeklenmemiş veride neredeyse tüm çiftler bu sınırdadır ($K$ köşegen dışı ≈ 0). Model her noktayı yalnızca kendine benzer gördüğü için genelleyemez.

**Ek deneme:** Betikteki `k_rbf` yerine doğrusal + RBF toplam çekirdeğini (`k_lin(A, B) + k_rbf(A, B, 0.3)`) kullanıp Bölüm 5.4'teki x = 10 tahminine yeniden bakın. Gerçek değer 3.913'e yaklaşıyor mu? Sonra 5.7'deki özdeğer testini bu toplam çekirdek için çalıştırın.
