# Gauss Süreci Regresyonunu Sıfırdan Yazmak: Sonsal Ortalama ve Varyans, Cholesky, Marjinal Olabilirlikle Hiperparametre Seçimi ve Bayesçi Optimizasyon

> **Bağlantılı olduğu dersler:** Ders 2 – Denetimli öğrenme (curve fitting) · Ek not 2026-12-25 (Çekirdek hilesi ve kernel ridge), Ek not 2026-12-21 (Yanlılık–varyans), Ek not 2026-12-10 (Olasılık kalibrasyonu), Ek not 2026-11-30 (Keşif–sömürü ve UCB), Ek not 2026-11-21 (Çapraz doğrulama)
> **Seviye:** Orta · **Gereksinim:** Python 3.8+ ve NumPy (Bölüm 4'teki betik tek başına çalışır, ~3 saniye sürer; son bölüm için isteğe bağlı scikit-learn)

## 1. Neden Ayrı Bir Not?

Çekirdek hilesi notunda kernel ridge regresyonu yazmış, $f(x) = k(x, X)(K + \lambda I)^{-1} y$ formülüne ulaşmıştık. O model bize **tek bir eğri** verir. "Bu tahmine ne kadar güvenmeliyim?" sorusuna cevabı yoktur.

Gauss süreci (GP) regresyonu **aynı formülü** sonsal ortalama olarak verir, ama yanına her noktada bir **sonsal varyans** ekler: veri olan yerde dar, verinin olmadığı yerde geniş bir belirsizlik bandı. Bu bant üç işe yarar:

1. Tahminle birlikte güven aralığı raporlamak,
2. Hiperparametreleri (uzunluk ölçeği, gürültü) çapraz doğrulama yapmadan **marjinal olabilirlikle** seçmek,
3. Pahalı bir fonksiyonu (ör. bir modelin hiperparametre ayarı) **az denemeyle** optimize etmek: Bayesçi optimizasyon.

Bu notta:

1. 3 noktalı elle bir örnekte $\mu$ ve $\sigma^2$'yi hesaplayacağız ($x^* = 0.5$'te $\mu = 0.600$, $\sigma_f^2 = 0.025$; $x^* = 5$'te $\mu = 0$, $\sigma_f^2 = 1$),
2. GP ortalamasının kernel ridge ile $3 \cdot 10^{-15}$ farkla aynı olduğunu göreceğiz,
3. Log marjinal olabilirliği "uyum" ve "karmaşıklık cezası" terimlerine ayırıp uzunluk ölçeği taramasında ikisinin çekişmesini izleyeceğiz,
4. Güven aralığının gerçekten %95 kapsayıp kapsamadığını ölçeceğiz (iyi ayarda 0.950, $\ell = 10$'da 0.525, $\sigma_n = 10^{-4}$'te 0.004),
5. GP'nin veri dışında **ön ortalamaya (0'a) dönüşünü** ve $y$'yi merkezlemeyi unutmanın bedelini göreceğiz ($x = 8$'de 13.39 yerine 2.83),
6. Beklenen iyileşme (EI) ile Bayesçi optimizasyonu rastgele aramayla karşılaştıracağız (15 denemede pişmanlık 0.061 vs 0.127).

## 2. Teori

### 2.1 Fonksiyonlar üzerinde bir dağılım

Gauss süreci, bir fonksiyonun **herhangi** sonlu sayıda noktadaki değerlerinin ortak dağılımının çok değişkenli normal olduğunu söyler:

$$
f \sim \mathcal{GP}(m(x),\ k(x, x')), \qquad [f(x_1), \dots, f(x_n)] \sim \mathcal N(\mathbf m,\ K), \quad K_{ij} = k(x_i, x_j).
$$

Genellikle $m(x) = 0$ alınır (bu yüzden $y$'yi merkezlemek önemlidir, Bölüm 5.5). Çekirdek, "iki noktanın fonksiyon değerleri ne kadar benzer olmalı" bilgisini taşır. Bu notta RBF (kare üstel) çekirdeği kullanıyoruz:

$$
k(x, x') = \sigma_f^2 \exp\!\left(-\frac{(x - x')^2}{2\ell^2}\right).
$$

- $\ell$ (**uzunluk ölçeği**): fonksiyonun ne kadar uzaklıkta "unuttuğu". Küçük $\ell$ kıpır kıpır, büyük $\ell$ düz fonksiyonlar demektir.
- $\sigma_f^2$ (**sinyal varyansı**): fonksiyonun 0 etrafında ne kadar salındığı.

Gözlemler gürültülüdür: $y_i = f(x_i) + \varepsilon_i$, $\varepsilon_i \sim \mathcal N(0, \sigma_n^2)$.

### 2.2 Sonsal: koşullu normal dağılım

Eğitim çıktıları $y$ ile yeni bir noktadaki $f_* = f(x^*)$'ın ortak dağılımı:

$$
\begin{bmatrix} y \\ f_* \end{bmatrix} \sim \mathcal N\!\left(0,\ \begin{bmatrix} K + \sigma_n^2 I & k_* \\ k_*^\top & k(x^*, x^*) \end{bmatrix}\right), \qquad k_* = k(X, x^*).
$$

Çok değişkenli normalde koşullamanın kapalı formu bize doğrudan sonsalı verir:

$$
\boxed{\ \mu(x^*) = k_*^\top (K + \sigma_n^2 I)^{-1} y, \qquad \sigma^2(x^*) = k(x^*, x^*) - k_*^\top (K + \sigma_n^2 I)^{-1} k_*\ }
$$

- Ortalama, $\lambda = \sigma_n^2$ alınmış **kernel ridge tahminiyle aynıdır**. Ridge'deki $\lambda$ burada "gürültü varyansı" diye bir anlam kazanır.
- Varyans **$y$'ye hiç bağlı değildir**: yalnızca eğitim noktalarının nerede olduğuna bakar. $x^*$ veriden uzaklaştıkça $k_* \to 0$ ve $\sigma^2 \to \sigma_f^2$ (ön varyans).
- $\sigma^2$, gizli fonksiyon $f_*$'ın varyansıdır. Yeni bir **gözlemin** $y_*$ tahmin aralığı için $\sigma_n^2$ eklenir: $\sigma_y^2 = \sigma^2 + \sigma_n^2$.

### 2.3 Hesap: tersini değil, Cholesky'yi al

$(K + \sigma_n^2 I)^{-1}$'i açıkça hesaplamak hem yavaş hem kararsızdır. Bunun yerine $K + \sigma_n^2 I = L L^\top$ Cholesky ayrışımı yapılır:

1. $\alpha = L^{-\top}(L^{-1} y)$ (iki üçgen sistem),
2. $\mu = k_*^\top \alpha$,
3. $v = L^{-1} k_*$, $\sigma^2 = k(x^*, x^*) - v^\top v$.

Maliyet: ayrışım $O(n^3)$, her yeni nokta için ortalama $O(n)$, varyans $O(n^2)$.

### 2.4 Log marjinal olabilirlik

$f$ integralle çıkarıldığında $y \sim \mathcal N(0, K + \sigma_n^2 I)$ olur. Hiperparametreler $\theta = (\ell, \sigma_f, \sigma_n)$ için:

$$
\log p(y \mid X, \theta) = \underbrace{-\tfrac12 y^\top (K + \sigma_n^2 I)^{-1} y}_{\text{veri uyumu}}\ \underbrace{-\ \tfrac12 \log |K + \sigma_n^2 I|}_{\text{karmaşıklık cezası}}\ -\ \tfrac n2 \log 2\pi .
$$

Cholesky ile $\tfrac12 \log|K + \sigma_n^2 I| = \sum_i \log L_{ii}$.

- **Uyum terimi** esnek modelde (küçük $\ell$) yüksektir: veri kolayca açıklanır.
- **Karmaşıklık terimi** esnek modelde düşüktür: $K$'nın özdeğerleri yayıldığı için determinant büyür. Esnek bir model "her şeyi" açıklayabildiği için gözlenen veriye düşük olasılık yoğunluğu ayırır.

Bu ikisinin dengesi, ayrı bir doğrulama seti olmadan **Occam'ın usturası** gibi çalışır (Bölüm 5.2). Dikkat: model çok yanlışsa (çok büyük $\ell$) uyum terimi o kadar kötüleşir ki ceza avantajı önemini yitirir.

### 2.5 Bayesçi optimizasyon ve beklenen iyileşme

Pahalı bir $g(x)$'i maksimize etmek istiyoruz. Elimizdeki denemelere bir GP uydurup bir sonraki denemeyi bir **edinim fonksiyonu**nu maksimize ederek seçeriz. En yaygını beklenen iyileşmedir (Expected Improvement). Şimdiye kadarki en iyi değer $y^+$, $z = (\mu - y^+ - \xi)/\sigma$ olmak üzere:

$$
\mathrm{EI}(x) = (\mu - y^+ - \xi)\,\Phi(z) + \sigma\,\varphi(z).
$$

İlk terim **sömürü** (ortalaması yüksek yer), ikinci terim **keşif**tir (belirsizliği yüksek yer). Haydut notundaki UCB ile aynı ikilem: yalnızca $\mu$'yü maksimize eden açgözlü strateji bilinen en iyi noktanın etrafına takılır (Bölüm 5.6).

## 3. Elle Bir Örnek

Veri $X = (-1, 0, 1)$, $y = (-0.5, 0.2, 0.8)$; $\ell = 1$, $\sigma_f = 1$, $\sigma_n = 0.1$.

**Çekirdek matrisi.** $k(0, \pm1) = e^{-1/2} = 0.6065$, $k(-1, 1) = e^{-2} = 0.1353$:

$$
K = \begin{bmatrix} 1 & 0.6065 & 0.1353 \\ 0.6065 & 1 & 0.6065 \\ 0.1353 & 0.6065 & 1 \end{bmatrix}, \qquad \alpha = (K + 0.01 I)^{-1} y = (-0.6714,\ 0.1119,\ 0.8149).
$$

**$x^* = 0$ (bir eğitim noktası).** $k_* = (0.6065, 1, 0.6065)$:
$\mu = 0.6065 \cdot (-0.6714) + 0.1119 + 0.6065 \cdot 0.8149 = \mathbf{0.1989}$. Gözlenen $y = 0.2$'ye çok yakın ama tam eşit değil: model gözlemin $\sigma_n = 0.1$ gürültü taşıdığını biliyor. $\sigma_f^2 = 0.0097$, yeni gözlemin standart sapması $\sqrt{0.0097 + 0.01} = 0.140$.

Aynı hesap birkaç nokta için:

| $x^*$ | $k_*$ | $\mu$ | $\sigma_f^2$ | $\sigma_y$ |
|---|---|---|---|---|
| 0.0 | (0.607, 1.000, 0.607) | 0.199 | 0.010 | 0.140 |
| 0.5 | (0.325, 0.882, 0.882) | 0.600 | 0.025 | 0.187 |
| 2.0 | (0.011, 0.135, 0.607) | 0.502 | 0.531 | 0.735 |
| 5.0 | (0.000, 0.000, 0.000) | **0.000** | **1.000** | 1.005 |

$x^* = 2$'de tahmin hâlâ son noktanın (0.8) etkisinde ama belirsizlik ön varyansın yarısına çıkmış. $x^* = 5$'te model veriyi "unutmuş": ortalama ön ortalamaya (0), varyans ön varyansa (1) dönmüş. Kernel ridge burada da 0 der, ama bunun bir **bilgisizlik** olduğunu söylemez.

## 4. Kod

```python
import numpy as np, math, time
t0 = time.time()

def rbf(A, B, ell=1.0, sf=1.0):
    A = np.atleast_1d(A).reshape(len(np.atleast_1d(A)), -1)
    B = np.atleast_1d(B).reshape(len(np.atleast_1d(B)), -1)
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    return sf**2 * np.exp(-0.5 * d2 / ell**2)

def gp_fit(X, y, ell, sf, sn):
    K = rbf(X, X, ell, sf) + sn**2 * np.eye(len(X))
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    return L, alpha

def gp_predict(X, Xs, L, alpha, ell, sf, sn=0.0):
    Ks = rbf(X, Xs, ell, sf)
    mu = Ks.T @ alpha
    v = np.linalg.solve(L, Ks)
    var = sf**2 - (v**2).sum(0)          # gizli f'nin varyansı
    return mu, np.maximum(var, 0)

def lml(X, y, ell, sf, sn):
    n = len(X)
    L, alpha = gp_fit(X, y, ell, sf, sn)
    fit = -0.5 * y @ alpha
    comp = -np.log(np.diag(L)).sum()
    return fit + comp - 0.5 * n * np.log(2*np.pi), fit, comp

print("=== 1) Elle örnek ===")
X = np.array([-1.0, 0.0, 1.0]); y = np.array([-0.5, 0.2, 0.8])
ell, sf, sn = 1.0, 1.0, 0.1
K = rbf(X, X, ell, sf)
print("K =\n", np.round(K, 4))
L, alpha = gp_fit(X, y, ell, sf, sn)
print("alpha =", np.round(alpha, 4))
for xs in [0.0, 0.5, 2.0, 5.0]:
    mu, var = gp_predict(X, np.array([xs]), L, alpha, ell, sf)
    print(f"x*={xs}: k*={np.round(rbf(X,[xs]).ravel(),4)}, mu={mu[0]:.4f}, var_f={var[0]:.4f}, sd_y={np.sqrt(var[0]+sn**2):.4f}")

print("\n=== 2) Kernel ridge eşdeğerliği ve Cholesky/LML ===")
rng = np.random.default_rng(0)
f = lambda x: np.sin(x) + 0.3*x   # gerçek fonksiyon
n = 25
Xtr = np.sort(rng.uniform(-4, 4, n)); ytr = f(Xtr) + rng.normal(0, 0.3, n)
Xte = np.linspace(-4, 4, 400); yte_f = f(Xte)
ell, sf, sn = 1.0, 1.0, 0.3
L, alpha = gp_fit(Xtr, ytr, ell, sf, sn)
mu, var = gp_predict(Xtr, Xte, L, alpha, ell, sf)
alpha_krr = np.linalg.solve(rbf(Xtr, Xtr, ell, sf) + sn**2*np.eye(n), ytr)
mu_krr = rbf(Xte, Xtr, ell, sf) @ alpha_krr
print("max|GP mu - KRR| =", np.abs(mu - mu_krr).max())
Kn = rbf(Xtr, Xtr, ell, sf) + sn**2*np.eye(n)
direct = -0.5*ytr@np.linalg.solve(Kn, ytr) - 0.5*np.linalg.slogdet(Kn)[1] - 0.5*n*np.log(2*np.pi)
print("LML cholesky =", lml(Xtr, ytr, ell, sf, sn)[0], " direct =", direct)

print("\n=== 3) Uzunluk ölçeği taraması (sf=1, sn=0.3) ===")
Xva = np.sort(rng.uniform(-4, 4, 2000)); yva = f(Xva) + rng.normal(0, 0.3, 2000)
def nlpd(mu, var, yy, sn):  # negatif log tahmin yoğunluğu (ortalama)
    s2 = var + sn**2
    return np.mean(0.5*np.log(2*np.pi*s2) + 0.5*(yy-mu)**2/s2)
for ell in [0.05, 0.1, 0.3, 0.6, 1.0, 1.5, 2.0, 4.0, 10.0]:
    tot, fit, comp = lml(Xtr, ytr, ell, 1.0, 0.3)
    L, a = gp_fit(Xtr, ytr, ell, 1.0, 0.3)
    m, v = gp_predict(Xtr, Xva, L, a, ell, 1.0)
    cov = np.mean(np.abs(yva - m) <= 1.96*np.sqrt(v + 0.09))
    print(f"ell={ell:5}: LML={tot:8.3f} (uyum {fit:8.3f}, karmaşıklık {comp:7.3f})  testMSE_f={np.mean((m-f(Xva))**2):.4f}  NLPD={nlpd(m,v,yva,0.3):.3f}  kapsama95={cov:.3f}")

print("\n=== 4) LML ile tüm hiperparametreleri seçmek (ızgara) ===")
best = None
for ell in np.geomspace(0.1, 10, 41):
    for sf in np.geomspace(0.1, 10, 31):
        for sn in np.geomspace(0.01, 2, 31):
            v = lml(Xtr, ytr, ell, sf, sn)[0]
            if best is None or v > best[0]: best = (v, ell, sf, sn)
print("en iyi: LML=%.3f ell=%.3f sf=%.3f sn=%.3f" % best)
_, ell_b, sf_b, sn_b = best
L, a = gp_fit(Xtr, ytr, ell_b, sf_b, sn_b)
m, v = gp_predict(Xtr, Xva, L, a, ell_b, sf_b)
print("testMSE_f=%.4f NLPD=%.3f kapsama95=%.3f" % (np.mean((m-f(Xva))**2), nlpd(m,v,yva,sn_b), np.mean(np.abs(yva-m)<=1.96*np.sqrt(v+sn_b**2))))

print("\n=== 5) Gürültü varsayımı: sn çok küçük ===")
for sn in [1e-4, 0.01, 0.1, 0.3, 1.0]:
    Kn = rbf(Xtr, Xtr, 1.0, 1.0) + sn**2*np.eye(n)
    L, a = gp_fit(Xtr, ytr, 1.0, 1.0, sn)
    m, v = gp_predict(Xtr, Xva, L, a, 1.0, 1.0)
    cov = np.mean(np.abs(yva - m) <= 1.96*np.sqrt(v + sn**2))
    print(f"sn={sn:7}: kosul={np.linalg.cond(Kn):.2e}  testMSE_f={np.mean((m-f(Xva))**2):.4f}  kapsama95={cov:.3f}  max|alpha|={np.abs(a).max():.1f}")
# çakışan noktalar
Xd = np.array([0.0, 0.0, 1.0]); yd = np.array([0.1, 0.3, 0.5])
try:
    np.linalg.cholesky(rbf(Xd, Xd))
    print("cholesky ok?")
except np.linalg.LinAlgError as e:
    print("çakışan x, sn=0: Cholesky hatası ->", e)
L, a = gp_fit(Xd, yd, 1.0, 1.0, 1e-3)
print("jitter 1e-3 ile mu(0) =", gp_predict(Xd, np.array([0.0]), L, a, 1.0, 1.0)[0])

print("\n=== 6) Dış değerleme: ortalamaya dönüş ===")
L, a = gp_fit(Xtr, ytr, ell_b, sf_b, sn_b)
for xs in [4.0, 6.0, 8.0, 12.0]:
    m1, v1 = gp_predict(Xtr, np.array([xs]), L, a, ell_b, sf_b)
    print(f"x={xs}: gerçek={f(xs):.3f} mu={m1[0]:.3f} sd={np.sqrt(v1[0]):.3f}")
# y ortalaması çıkarılmış veri: veri kaydırılmışsa
ysh = ytr + 10
best2=None
for ell in np.geomspace(0.1, 10, 41):
    for sf in np.geomspace(0.1, 30, 41):
        v = lml(Xtr, ysh, ell, sf, 0.3)[0]
        if best2 is None or v>best2[0]: best2=(v,ell,sf)
print("y+10, ortalama çıkarılmadan: ell=%.3f sf=%.3f" % best2[1:])
L2,a2=gp_fit(Xtr, ysh, best2[1], best2[2], 0.3)
m2,_=gp_predict(Xtr, np.array([0.5*(Xtr[3]+Xtr[4]), 8.0]), L2,a2,best2[1],best2[2])
print("  aralarda ve x=8'de tahmin:", np.round(m2,3), " gerçek:", np.round(f(np.array([0.5*(Xtr[3]+Xtr[4]),8.0]))+10,3))

print("\n=== 7) Bayesçi optimizasyon (EI) vs rastgele arama ===")
def hedef(x):  # [0,10] aralığında, çok tepeli; maksimize et
    return np.sin(3*x) * np.exp(-0.1*x) + 0.3*np.cos(0.7*x) + 0.05*x
grid = np.linspace(0, 10, 2001); gmax = hedef(grid).max(); xstar = grid[hedef(grid).argmax()]
print("gerçek max: x*=%.3f f*=%.4f" % (xstar, gmax))
Phi = np.vectorize(lambda z: 0.5*(1+math.erf(z/math.sqrt(2))))
def ei(mu, sd, best, xi=0.01):
    sd = np.maximum(sd, 1e-12); z = (mu - best - xi)/sd
    return (mu - best - xi)*Phi(z) + sd*np.exp(-0.5*z**2)/np.sqrt(2*np.pi)
def bo(seed, butce=15, acq="ei"):
    r = np.random.default_rng(seed)
    Xs = list(r.uniform(0, 10, 3)); Ys = [hedef(x) for x in Xs]
    while len(Xs) < butce:
        Xa, Ya = np.array(Xs), np.array(Ys); ym = Ya.mean(); ys = Ya.std()+1e-9
        yn = (Ya-ym)/ys
        bb=None
        for ell in [0.2,0.3,0.5,0.8,1.2,2.0]:
            v=lml(Xa, yn, ell, 1.0, 1e-3)[0]
            if bb is None or v>bb[0]: bb=(v,ell)
        L,a=gp_fit(Xa, yn, bb[1], 1.0, 1e-3)
        m,v=gp_predict(Xa, grid, L,a,bb[1],1.0)
        if acq=="ei": sc = ei(m, np.sqrt(v), yn.max())
        elif acq=="mean": sc = m
        Xs.append(grid[sc.argmax()]); Ys.append(hedef(Xs[-1]))
    return np.maximum.accumulate(Ys)
def rs(seed, butce=15):
    r = np.random.default_rng(seed)
    return np.maximum.accumulate(hedef(r.uniform(0, 10, butce)))
S=30
B = np.array([bo(s) for s in range(S)]); M=np.array([bo(s,acq="mean") for s in range(S)]); R = np.array([rs(s) for s in range(S)])
for k in [3,5,8,10,15]:
    print(f"{k:2d} değerlendirme: pişmanlık EI={np.mean(gmax-B[:,k-1]):.4f}  açgözlü(mu)={np.mean(gmax-M[:,k-1]):.4f}  rastgele={np.mean(gmax-R[:,k-1]):.4f}")
print("15'te f*'a 0.01 içinde: EI %d/%d, açgözlü %d/%d, rastgele %d/%d" % ((gmax-B[:,-1]<0.01).sum(),S,(gmax-M[:,-1]<0.01).sum(),S,(gmax-R[:,-1]<0.01).sum(),S))
R100 = np.array([rs(s,100) for s in range(S)])
print("rastgele 100 değerlendirmede 0.01 içinde: %d/%d" % ((gmax-R100[:,-1]<0.01).sum(),S))

print("\n=== 8) O(n^3) ===")
for nn in [500, 1000, 2000, 4000]:
    Xb = rng.uniform(-4,4,nn); yb=f(Xb)+rng.normal(0,0.3,nn)
    t=time.time(); gp_fit(Xb,yb,1.0,1.0,0.3); print(f"n={nn}: {time.time()-t:.3f} s")
print("toplam süre %.1f s" % (time.time()-t0))
```

**Çıktı (özet):**

```text
=== 1) Elle örnek ===
alpha = [-0.6714  0.1119  0.8149]
x*=0.0: mu=0.1989, var_f=0.0097, sd_y=0.1405
x*=0.5: mu=0.5999, var_f=0.0250, sd_y=0.1871
x*=2.0: mu=0.5019, var_f=0.5308, sd_y=0.7354
x*=5.0: mu=0.0003, var_f=1.0000, sd_y=1.0050

=== 2) Kernel ridge eşdeğerliği ve Cholesky/LML ===
max|GP mu - KRR| = 3.1086244689504383e-15
LML cholesky = -13.427946830388526  direct = -13.427946830388528

=== 3) Uzunluk ölçeği taraması (sf=1, sn=0.3) ===
ell= 0.05: LML= -35.189 (uyum  -14.117, karmaşıklık   1.901)  testMSE_f=0.7902  NLPD=1.272  kapsama95=0.992
ell=  0.1: LML= -31.529 (uyum  -12.917, karmaşıklık   4.361)  testMSE_f=0.5066  NLPD=1.056  kapsama95=0.990
ell=  0.3: LML= -24.024 (uyum  -10.511, karmaşıklık   9.460)  testMSE_f=0.1094  NLPD=0.639  kapsama95=0.982
ell=  0.6: LML= -17.442 (uyum   -8.536, karmaşıklık  14.067)  testMSE_f=0.0433  NLPD=0.431  kapsama95=0.960
ell=  1.0: LML= -13.428 (uyum   -8.219, karmaşıklık  17.764)  testMSE_f=0.0446  NLPD=0.398  kapsama95=0.950
ell=  1.5: LML= -11.096 (uyum   -8.358, karmaşıklık  20.235)  testMSE_f=0.0433  NLPD=0.391  kapsama95=0.938
ell=  2.0: LML= -10.460 (uyum   -9.124, karmaşıklık  21.637)  testMSE_f=0.0448  NLPD=0.402  kapsama95=0.926
ell=  4.0: LML= -26.626 (uyum  -27.692, karmaşıklık  24.039)  testMSE_f=0.2087  NLPD=1.188  kapsama95=0.730
ell= 10.0: LML= -53.364 (uyum  -56.158, karmaşıklık  25.768)  testMSE_f=0.5445  NLPD=3.017  kapsama95=0.525

=== 4) LML ile tüm hiperparametreleri seçmek (ızgara) ===
en iyi: LML=-9.180 ell=1.995 sf=1.166 sn=0.240
testMSE_f=0.0442 NLPD=0.487 kapsama95=0.851

=== 5) Gürültü varsayımı: sn çok küçük ===
sn= 0.0001: kosul=8.59e+08  testMSE_f=0.1563  kapsama95=0.004  max|alpha|=52138636.0
sn=   0.01: kosul=8.59e+04  testMSE_f=0.0818  kapsama95=0.061  max|alpha|=5639.4
sn=    0.1: kosul=8.60e+02  testMSE_f=0.0429  kapsama95=0.513  max|alpha|=58.0
sn=    0.3: kosul=9.64e+01  testMSE_f=0.0446  kapsama95=0.950  max|alpha|=6.0
sn=    1.0: kosul=9.59e+00  testMSE_f=0.0452  kapsama95=1.000  max|alpha|=0.5
çakışan x, sn=0: Cholesky hatası -> Matrix is not positive definite
jitter 1e-3 ile mu(0) = [0.20000008]

=== 6) Dış değerleme: ortalamaya dönüş ===
x=4.0: gerçek=0.443 mu=0.872 sd=0.289
x=6.0: gerçek=1.521 mu=0.208 sd=0.949
x=8.0: gerçek=3.389 mu=0.037 sd=1.156
x=12.0: gerçek=3.063 mu=0.000 sd=1.166
y+10, ortalama çıkarılmadan: ell=4.467 sf=9.587
  aralarda ve x=8'de tahmin: [9.242 2.829]  gerçek: [ 9.421 13.389]

=== 7) Bayesçi optimizasyon (EI) vs rastgele arama ===
gerçek max: x*=0.510 f*=1.2561
 3 değerlendirme: pişmanlık EI=0.5332  açgözlü(mu)=0.5332  rastgele=0.5332
 5 değerlendirme: pişmanlık EI=0.3127  açgözlü(mu)=0.3745  rastgele=0.3682
 8 değerlendirme: pişmanlık EI=0.1310  açgözlü(mu)=0.2392  rastgele=0.2610
10 değerlendirme: pişmanlık EI=0.1185  açgözlü(mu)=0.2269  rastgele=0.2056
15 değerlendirme: pişmanlık EI=0.0614  açgözlü(mu)=0.2269  rastgele=0.1270
15'te f*'a 0.01 içinde: EI 11/30, açgözlü 7/30, rastgele 7/30
rastgele 100 değerlendirmede 0.01 içinde: 18/30

=== 8) O(n^3) ===
n=500: 0.010 s
n=1000: 0.044 s
n=2000: 0.222 s
n=4000: 1.002 s
```

(Süreler makineye göre değişir, oranlar değişmez.)

## 5. Sonuçları Okumak

### 5.1 Doğrulamalar

- GP ortalaması ile $\lambda = \sigma_n^2$ alınmış kernel ridge tahmini arasındaki en büyük fark $3.1 \cdot 10^{-15}$: **aynı model**, farklı yorum.
- Cholesky ile hesaplanan log marjinal olabilirlik, `slogdet` ve `solve` ile doğrudan hesaplananla 15. basamağa kadar aynı (−13.42795).

### 5.2 Uzunluk ölçeği: uyum ve ceza çekişmesi

Gerçek fonksiyon $\sin x + 0.3x$, $n = 25$ gürültülü nokta ($\sigma_n = 0.3$). Tablodaki iki terime bakın:

- $\ell$ büyüdükçe **karmaşıklık terimi** sürekli artıyor (1.9 → 25.8): düz bir model veriye daha yüksek olasılık ayırıyor.
- **Uyum terimi** önce iyileşiyor (−14.1 → −8.2, $\ell = 1$'de en iyi), sonra $\ell = 4$'te çöküyor (−27.7): bu kadar düz bir fonksiyon sinüsü izleyemiyor.
- Toplam LML $\ell = 2.0$'de en yüksek (−10.46). Test hatası $\ell \in [0.6, 2]$ aralığında neredeyse sabit (0.043–0.045), $\ell = 0.05$'te 0.79 ve $\ell = 10$'da 0.54. LML, doğrulama verisi görmeden doğru bölgeyi buldu.

Uyum teriminin $\ell = 0.05$'te bile kötü olduğuna dikkat (−14.1): $\sigma_n$ sabit 0.3 olduğundan model veriyi ezberleyemiyor, her noktayı komşusundan bağımsız gürültülü bir ölçüm gibi açıklıyor. Bu yüzden küçük $\ell$'de ortalama ön ortalamaya çöküyor ve test hatası büyüyor.

### 5.3 Güven aralığı gerçekten %95 mi?

"kapsama95" sütunu, 2000 yeni gözlemin $\mu \pm 1.96\sigma_y$ bandına düşme oranıdır. Kalibrasyon notundaki soru burada aralıklar için soruluyor:

- $\ell = 1$, $\sigma_n = 0.3$ (gerçek gürültü): **0.950**, tam olması gerektiği gibi.
- $\ell = 10$: **0.525**. Model hem yanlış hem de kendinden emin; bant gerçek fonksiyonu kaçırıyor.
- $\ell = 0.05$: 0.992. Model belirsiz olduğunu biliyor, bant gereğinden geniş.

Ortalama negatif log tahmin yoğunluğu (NLPD) hem doğruluğu hem belirsizliği tek sayıda ölçer: en iyi $\ell = 1.5$'te 0.391.

### 5.4 Üç hiperparametreyi birden seçmek ve küçük $n$'nin tuzağı

$(\ell, \sigma_f, \sigma_n)$ üzerinde 41 × 31 × 31'lik ızgarada LML'nin en iyisi $\ell = 1.995$, $\sigma_f = 1.166$, $\sigma_n = 0.240$. Test MSE iyi (0.044), ama **kapsama 0.851**'e düştü: 25 noktayla gürültü 0.3 yerine 0.24 tahmin edildi ve bantlar daraldı. LML bir nokta tahminidir; küçük veride hiperparametre belirsizliğini yok sayar. Az veriyle çalışırken:

- $\sigma_n$ için makul bir alt sınır koyun ya da bilinen ölçüm hatasını sabitleyin,
- çok başlangıçlı optimizasyon yapın (LML çok tepeli olabilir),
- kritik uygulamalarda hiperparametreleri de bir ön dağılımla integralleyin (MCMC) ya da kapsamayı ayrı bir veride kontrol edin.

### 5.5 Gürültüyü yok saymak: sayısal ve istatistiksel çöküş

$\sigma_n$ küçüldükçe:

- Koşul sayısı $96 \to 8.6 \cdot 10^8$'e, $\max|\alpha|$ 6'dan **52 milyona** çıkıyor (kernel ridge notundaki $\lambda \to 0$ patlamasının aynısı).
- Ortalama her gürültülü noktadan geçmeye çalışıyor: test MSE 0.045 → 0.156.
- Bant gözlemlerin etrafında sıfıra büzülüyor: kapsama **0.004**. Model "bu noktaların aynen bu değerde olduğundan eminim" diyor.

Aynı $x$'te iki farklı gözlem varsa ($y = 0.1$ ve $0.3$) ve $\sigma_n = 0$ ise $K$ tekildir, Cholesky hata verir. Küçük bir **jitter** ($\sigma_n = 10^{-3}$) sorunu çözer ve ortalama doğal olarak iki gözlemin ortalamasına (0.200) gider. Kütüphaneler bu yüzden köşegene her zaman küçük bir sayı ekler (sklearn'de `alpha=1e-10`).

### 5.6 Veri dışı: GP "bilmiyorum" der, ama ortalaması 0'a döner

Eğitim verisi $[-4, 4]$'te. Gerçek fonksiyonun $0.3x$ eğilimi var:

| $x$ | 4 | 6 | 8 | 12 |
|---|---|---|---|---|
| Gerçek | 0.443 | 1.521 | 3.389 | 3.063 |
| $\mu$ | 0.872 | 0.208 | 0.037 | **0.000** |
| $\sigma$ | 0.29 | 0.95 | 1.16 | 1.17 |

Ortalama eğilimi sürdürmüyor, ön ortalama 0'a dönüyor; dürüst kısım şu ki $\sigma$ da ön değerine (1.17) çıkıyor. RBF çekirdeği "uzak noktalar ilişkisizdir" der; dış değerleme yapamaz. Eğilim bekliyorsanız çekirdeğe doğrusal bir bileşen ekleyin (`DotProduct`) ya da önce doğrusal bir model uydurup GP'yi artıklara uygulayın.

**Merkezlemeyi unutmak.** Aynı veriye 10 eklenince ($y + 10$) sıfır ortalamalı GP, 10'luk kaymayı da "sinyal" diye açıklamak zorunda kalır: LML $\sigma_f = 9.6$ ve $\ell = 4.5$ seçer (gerçek yapının ölçeği $\sim 1$ ve $\sim 2$). Veri arasında tahmin hâlâ makul (9.24 vs 9.42), ama $x = 8$'de tahmin **2.83**, gerçek 13.39. Çözüm: $y$'den ortalamayı çıkarıp tahmine geri ekleyin (sklearn'de `normalize_y=True`).

### 5.7 Bayesçi optimizasyon

Hedef $[0, 10]$'da çok tepeli bir fonksiyon, gerçek maksimum $x^* = 0.510$'da $1.2561$. Her yöntem 3 rastgele noktayla başlar, sonra toplam 15 denemeye kadar devam eder. GP'nin uzunluk ölçeği her adımda LML ile seçilir. 30 tohum ortalamasıyla **pişmanlık** ($f^* - $ şimdiye kadarki en iyi):

| Deneme | 5 | 8 | 10 | 15 |
|---|---|---|---|---|
| EI | **0.313** | **0.131** | **0.119** | **0.061** |
| Açgözlü ($\max \mu$) | 0.375 | 0.239 | 0.227 | 0.227 |
| Rastgele | 0.368 | 0.261 | 0.206 | 0.127 |

- EI 15 denemede rastgele aramanın pişmanlığını yarıya indiriyor. Rastgele arama, EI'nin 15 denemede maksimuma 0.01 yakınlaştığı 11/30 tohumu ancak 100 denemede 18/30'a çıkarabiliyor.
- **Açgözlü strateji 10. denemeden sonra hiç ilerlemiyor** (0.227 → 0.227): belirsizliği yok saydığı için bulduğu ilk iyi tepenin üstünde aynı noktayı tekrar tekrar deniyor. Rastgele aramadan bile kötü.
- Maksimum sınırın yakınında (x = 0.51) olduğu için EI de her tohumda bulamıyor: 30 tohumun 19'unda 15 deneme yetmedi. Bayesçi optimizasyon bir garanti değil, **deneme bütçesini daha iyi harcamanın** bir yoludur.

Deneme başına maliyet saatler süren bir model eğitimiyse, birkaç milisaniyelik GP hesabı tamamen önemsizdir. Bu yüzden Optuna, scikit-optimize, Ax gibi araçlar hiperparametre ayarında GP ya da benzeri vekil modeller kullanır.

### 5.8 Ölçeklenme

Cholesky $O(n^3)$: $n$ ikiye katlandıkça süre ~4.5–5 kat artıyor (0.044 → 0.222 → 1.002 s). $n = 40\,000$ için yalnızca $K$ matrisi 12.8 GB yer tutar ve ayrışım ~1000 kat (dakikalar) sürer. Büyük veride seyrek/indükleyici noktalı GP'ler (SVGP), rastgele Fourier özellikleri (çekirdek notu) ya da GPyTorch'un eşlenik gradyan tabanlı çözücüleri kullanılır.

## 6. Kütüphanelerde Karşılığı

```python
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel

cekirdek = C(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1)
gp = GaussianProcessRegressor(cekirdek, n_restarts_optimizer=5,
                              normalize_y=True, random_state=0).fit(X_egitim, y_egitim)
print(gp.kernel_)                          # öğrenilen hiperparametreler
mu, std = gp.predict(X_test, return_std=True)
```

Aynı 25 noktalık veride (`normalize_y=False`) sklearn'ün L-BFGS ile bulduğu çekirdek `1.21**2 * RBF(length_scale=2.12) + WhiteKernel(noise_level=0.0525)`, LML = **−9.103**. Bizim kaba ızgaramız $\sigma_f = 1.166$, $\ell = 1.995$, $\sigma_n^2 = 0.240^2 = 0.058$ ve −9.180 bulmuştu: aynı tepe. $\sigma_n^2 = 0.0525$, gerçek $0.09$'un yine altında (Bölüm 5.4).

- **`WhiteKernel` vs `alpha`:** `alpha` köşegene sabit, **öğrenilmeyen** bir sayı ekler (varsayılan $10^{-10}$, sadece jitter). Gürültüyü öğrenmek için `WhiteKernel` ekleyin. `WhiteKernel` çekirdeğin parçası olduğundan `predict`'in `std`'si gözlem gürültüsünü **içerir** ($\sigma_y$); `alpha` ile verilen gürültü ise içermez ($\sigma_f$).
- `noise_level` bir **varyanstır** ($\sigma_n^2$), standart sapma değil. `ConstantKernel` da $\sigma_f^2$'dir; `print` çıktısındaki `1.21**2` bu yüzden kare biçimindedir.
- Çok boyutlu girdide `RBF(length_scale=[1.0]*d)` her özelliğe ayrı uzunluk ölçeği verir (ARD). Öğrenilen büyük $\ell$ "bu özellik önemsiz" demektir. Girdileri ölçeklemek yine de optimizasyonu kolaylaştırır.
- Büyük veri ve GPU için GPyTorch, Bayesçi optimizasyon için BoTorch/Ax, scikit-optimize (`gp_minimize`) ve Optuna (`GPSampler`).

## 7. Sık Yapılan Hatalar

1. **$y$'yi merkezlememek / ölçeklememek.** Sıfır ortalamalı ön dağılım veri dışında ve seyrek bölgelerde 0'a çeker (Bölüm 5.6: 13.39 yerine 2.83). `normalize_y=True` kullanın.
2. **Gürültüyü sıfır ya da çok küçük kabul etmek.** Model gürültüyü ezberler, bantlar çöker (kapsama 0.004) ve $K$ sayısal olarak tekilleşir.
3. **$(K + \sigma_n^2 I)^{-1}$'i `np.linalg.inv` ile hesaplamak.** Cholesky + üçgen çözüm hem daha hızlı hem daha kararlı; log-determinantı da bedavaya verir.
4. **$\sigma_f^2$ ile $\sigma_y^2$'yi karıştırmak.** "Fonksiyon nerede?" için $\sigma^2$, "yeni ölçüm nereye düşer?" için $\sigma^2 + \sigma_n^2$ kullanılır. Yanlışını seçmek kapsamayı bozar.
5. **LML ile seçilen hiperparametrelere körü körüne güvenmek.** Az veride gürültü düşük tahmin edilebilir (kapsama 0.851) ve LML çok tepeli olabilir. Birkaç başlangıç noktası deneyin, kapsamayı ayrı veride ölçün.
6. **RBF'den dış değerleme beklemek.** Veri aralığının dışında ortalama ön ortalamaya döner. Eğilim için doğrusal çekirdek ya da açık bir ortalama fonksiyonu ekleyin.
7. **Bayesçi optimizasyonda yalnızca $\mu$'yü maksimize etmek.** Keşif olmadan ilk iyi tepeye takılır (pişmanlık 0.227'de durdu). EI, UCB ya da Thompson örneklemesi kullanın.
8. **On binlerce noktaya tam GP uygulamak.** $O(n^3)$ zaman, $O(n^2)$ bellek. Yaklaşık yöntemlere geçin.

## 8. Alıştırma

**Soru.** Tek bir eğitim noktası var: $x_1 = 0$, $y_1 = 1$. RBF çekirdeği $\ell = 1$, $\sigma_f = 1$, gürültü $\sigma_n^2 = 0.25$.

(a) $x^* = 0$ ve $x^* = 1$'de sonsal ortalama $\mu$ ve gizli fonksiyonun varyansı $\sigma^2$ nedir?
(b) $\sigma_n^2 \to 0$ limitinde $x^* = 0$'daki $\mu$ ve $\sigma^2$ ne olur? Neden?
(c) Bu tek noktalı verinin log marjinal olabilirliğini hesaplayın.
(d) Tam GP'nin $n = 4000$'de 1 s sürdüğünü varsayın. $n = 40\,000$ için süre ve $K$ matrisinin (float64) bellek ihtiyacı kabaca nedir?

**Çözüm.**

(a) $K + \sigma_n^2 = 1.25$.
- $x^* = 0$: $k_* = 1$, $\mu = 1/1.25 = \mathbf{0.8}$, $\sigma^2 = 1 - 1/1.25 = \mathbf{0.2}$. Ortalama gözleme değil 0.8'e gider: ön ortalama 0 ile gürültülü gözlem arasında, ağırlıkları $\sigma_f^2 : \sigma_n^2 = 1 : 0.25$ olan bir uzlaşma.
- $x^* = 1$: $k_* = e^{-1/2} = 0.6065$, $\mu = 0.6065 / 1.25 = \mathbf{0.485}$, $\sigma^2 = 1 - 0.6065^2 / 1.25 = 1 - 0.294 = \mathbf{0.706}$.

(b) $\mu \to 1$, $\sigma^2 \to 0$: gürültü yoksa model gözlenen değerden tamamen emindir, eğri noktadan geçer ve belirsizlik sıfırlanır (Bölüm 5.5'in tek noktalı hâli).

(c) $\log p(y) = -\tfrac12 \cdot \tfrac{1^2}{1.25} - \tfrac12 \ln 1.25 - \tfrac12 \ln 2\pi = -0.400 - 0.112 - 0.919 = \mathbf{-1.431}$.

(d) Süre $10^3$ kat: **~1000 s** (~17 dakika). Bellek $40\,000^2 \times 8$ bayt $= \mathbf{12.8}$ **GB**; Cholesky çarpanı için bir o kadar daha gerekebilir.

**Ek deneme:** Betiğin 3. bölümünde $\sigma_n$'yi gerçek değer 0.3 yerine 0.1'e sabitleyip $\ell$ taramasını tekrarlayın. (i) LML'nin seçtiği $\ell$ küçülüyor mu? (ii) Kapsama nasıl değişiyor? (iii) 7. bölümde `xi`'yi 0.01'den 0.1'e çıkarın: EI daha çok mu keşfediyor, 15. denemedeki pişmanlık iyileşiyor mu?
