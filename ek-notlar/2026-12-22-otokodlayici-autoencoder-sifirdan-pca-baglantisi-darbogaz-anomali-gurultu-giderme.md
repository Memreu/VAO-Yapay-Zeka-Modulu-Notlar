# Otokodlayıcıyı (Autoencoder) Sıfırdan Yazmak: Doğrusal AE = PCA, Darboğaz Boyutu, Anomali Tespiti ve Gürültü Giderme

> **Bağlantılı olduğu dersler:** Ders 2 – Denetimsiz Öğrenme · Ders 3 – Data Augmentation · Ek not 2026-11-24 (PCA ve Güç Yinelemesi), Ek not 2026-11-27 (Geri Yayılım), Ek not 2026-12-06 (Adam), Ek not 2026-11-17 (Dengesiz Veride Metrik / AUC)
> **Seviye:** Orta · **Gereksinim:** Python 3.8+ ve NumPy (Bölüm 4'teki betik tek başına çalışır, ~6 saniye sürer)

## 1. Neden Ayrı Bir Not?

Otokodlayıcı (autoencoder, AE) etiketsiz veriden öğrenen en basit sinir ağıdır: girdiyi **kendisine** eşlemeye çalışır, ama arada dar bir "darboğaz" (bottleneck) katmanından geçmek zorundadır:

$$
\mathbf{x} \;\xrightarrow{\;\text{kodlayıcı } g\;}\; \mathbf{z} \in \mathbb{R}^k \;\xrightarrow{\;\text{çözücü } h\;}\; \hat{\mathbf{x}} = h(g(\mathbf{x})), \qquad
L = \frac{1}{n}\sum_{i=1}^n \lVert \mathbf{x}_i - \hat{\mathbf{x}}_i \rVert^2 .
$$

$k < d$ olduğu için ağ her şeyi ezberleyemez; verinin **en çok bilgi taşıyan** $k$ boyutlu özetini bulmak zorundadır. Bu notta:

1. Doğrusal bir AE'nin gradyan inişiyle **tam olarak PCA'nın alt uzayını** bulduğunu (ama PCA eksenlerini değil) sayılarla göstereceğiz,
2. Doğrusal olmayan bir AE'nin (tanh) geri yayılımını yazıp gradyan kontrolüyle doğrulayacağız,
3. 3B'de bir eğri üzerindeki veride tek boyutlu kodla PCA'nın 100 kat altına inen hatayı göreceğiz,
4. Yeniden oluşturma (reconstruction) hatasını **anomali skoru** olarak kullanıp darboğaz boyutunun bu işi nasıl bozduğunu ölçeceğiz,
5. Gürültü giderici otokodlayıcının (denoising AE) sıradan AE'den neden farklı bir şey öğrendiğini göreceğiz.

## 2. Doğrusal Otokodlayıcı Neden PCA'dır?

Merkezlenmiş veri $X \in \mathbb{R}^{n\times d}$, kodlayıcı $W_e \in \mathbb{R}^{d\times k}$, çözücü $W_d \in \mathbb{R}^{k\times d}$, aktivasyon yok: $\hat X = X W_e W_d$. $M = W_e W_d$ matrisinin rankı en fazla $k$'dır. Kayıp

$$
L = \tfrac{1}{n}\lVert X - XM \rVert_F^2
$$

rankı $\le k$ olan matrisler arasında **Eckart–Young** teoremine göre $M = V_k V_k^\top$ iken en küçüktür ($V_k$: kovaryansın ilk $k$ özvektörü). En küçük değer de **atılan özdeğerlerin toplamıdır**:

$$
L^* = \sum_{j=k+1}^{d} \lambda_j .
$$

Önemli ince nokta: $W_e W_d = V_k V_k^\top$ koşulunu sağlayan **sonsuz** $(W_e, W_d)$ çifti vardır. Herhangi bir tersinir $A \in \mathbb{R}^{k\times k}$ için $W_e A$ ve $A^{-1} W_d$ aynı çarpımı verir. Yani AE PCA'nın **alt uzayını** bulur, ama tek tek eksenlerin dönmüş/eğilmiş bir karışımını öğrenir; kod $\mathbf{z}$'nin bileşenleri birbirinden bağımsız ya da varyansa göre sıralı değildir.

Gradyanlar ($R = XW_eW_d - X$ artık matrisi):

$$
\frac{\partial L}{\partial W_d} = \frac{2}{n} (XW_e)^\top R, \qquad
\frac{\partial L}{\partial W_e} = \frac{2}{n} X^\top (R\, W_d^\top).
$$

Doğrusal olmayan sürümde ($\mathbf{h}_1 = \tanh(\mathbf{x}W_1 + \mathbf{b}_1)$ vb.) zincir kuralı aynı kalır; her tanh katmanında gradyan $(1 - \mathbf{h}^2)$ ile çarpılır (ek not 2026-11-27).

## 3. Elle Örnek: Kod Neden Bir Boyutta Yeter?

Noktalar $\mathbf{x}(t) = (t,\ 1.5t^2,\ \sin 2t)$, $t \in [-1, 1]$ eğrisi üzerinde olsun (artı küçük gürültü). Bu veri 3B'dir ama **tek bir sayı** ($t$) her noktayı belirler. PCA ise yalnızca **düzlem/doğru** arar:

- $t = -1 \Rightarrow (-1,\ 1.5,\ -0.91)$, $t = 0 \Rightarrow (0, 0, 0)$, $t = 1 \Rightarrow (1,\ 1.5,\ 0.91)$.
- Bu üç nokta bir doğru üzerinde değildir: uçlar $y = 1.5$'te, orta $y = 0$'da. Tek bir doğruya izdüşüm, ya $x$–$z$ yönündeki yayılmayı ya $y$ yönündeki bükülmeyi kaybeder.

Kovaryansın özdeğerleri (Bölüm 5.3) $0.935,\ 0.191,\ 0.010$ çıkar: PCA $k = 1$ ile $0.191 + 0.010 \approx 0.201$ hata **bırakmak zorundadır**. Doğrusal olmayan çözücü ise $z \mapsto (z,\ 1.5z^2,\ \sin 2z)$ benzeri bir eğri çizebilir; o zaman hata yalnızca gürültü kadar kalır. Gürültü her eksende $\sigma = 0.03$; eğriye **dik** iki yöndeki gürültü kurtarılamaz, eğri boyunca olan kısmı kod tarafından "emilir". Beklenen taban yaklaşık $2\sigma^2 = 0.0018$'dir.

## 4. Betik

```python
import numpy as np, time
t0 = time.time()
rng = np.random.default_rng(0)

# ---------- 1) Doğrusal otokodlayıcı = PCA alt uzayı ----------
n, d, k = 500, 10, 3
Z = rng.normal(size=(n, 3)) * np.array([3.0, 2.0, 1.0])
A = np.linalg.qr(rng.normal(size=(d, d)))[0][:, :3]
X = Z @ A.T + 0.3 * rng.normal(size=(n, d))
X = X - X.mean(0)

def train_linear(X, k, lr=0.01, epochs=3000, seed=1):
    r = np.random.default_rng(seed)
    n, d = X.shape
    We = r.normal(scale=0.1, size=(d, k)); Wd = r.normal(scale=0.1, size=(k, d))
    for _ in range(epochs):
        H = X @ We; R = H @ Wd - X
        gWd = H.T @ R * (2 / n); gWe = X.T @ (R @ Wd.T) * (2 / n)
        We -= lr * gWe; Wd -= lr * gWd
    return We, Wd

We, Wd = train_linear(X, k)
mse_ae = np.mean(np.sum((X @ We @ Wd - X) ** 2, 1))
C = X.T @ X / n
ev, V = np.linalg.eigh(C); ev, V = ev[::-1], V[:, ::-1]
mse_pca = ev[k:].sum()
print("1) AE MSE (satır başı toplam):", round(mse_ae, 5), " PCA atılan özdeğer toplamı:", round(mse_pca, 5))
Q = np.linalg.qr(Wd.T)[0]
s = np.linalg.svd(Q.T @ V[:, :k], compute_uv=False)
print("   asal açılar (derece):", np.round(np.degrees(np.arccos(np.clip(s, -1, 1))), 3))
G = Wd @ Wd.T
print("   Wd satırlarının iç çarpımları (diyagonal dışı max):", round(np.abs(G - np.diag(np.diag(G))).max(), 3))
print("   Wd satırı ile PC1 kosinüsleri:", np.round(np.abs(Wd / np.linalg.norm(Wd, axis=1, keepdims=True) @ V[:, 0]), 3))
print("   We·Wd ≈ izdüşüm mü? ||P - P²|| =", f"{np.linalg.norm((We@Wd) - (We@Wd)@(We@Wd)):.2e}",
      " ||We@Wd - VkVk^T|| =", f"{np.linalg.norm(We@Wd - V[:, :k]@V[:, :k].T):.2e}")

# ---------- 2) Gradyan kontrolü (tanh kodlayıcı) ----------
def ae_forward(P, X):
    W1, b1, W2, b2 = P
    H = np.tanh(X @ W1 + b1)
    Y = H @ W2 + b2
    return H, Y

def ae_loss_grad(P, X):
    W1, b1, W2, b2 = P
    n = len(X)
    H, Y = ae_forward(P, X)
    R = Y - X
    L = np.mean(np.sum(R ** 2, 1))
    dY = 2 * R / n
    gW2 = H.T @ dY; gb2 = dY.sum(0)
    dH = dY @ W2.T * (1 - H ** 2)
    gW1 = X.T @ dH; gb1 = dH.sum(0)
    return L, [gW1, gb1, gW2, gb2]

def init(d, h, k, seed):
    r = np.random.default_rng(seed)
    # kodlayıcı d->h (tanh) -> k (doğrusal kod) ; çözücü k->h (tanh) -> d
    return [r.normal(scale=np.sqrt(1/d), size=(d, h)), np.zeros(h),
            r.normal(scale=np.sqrt(1/h), size=(h, k)), np.zeros(k),
            r.normal(scale=np.sqrt(1/k), size=(k, h)), np.zeros(h),
            r.normal(scale=np.sqrt(1/h), size=(h, d)), np.zeros(d)]

def deep_fwd(P, X):
    W1, b1, W2, b2, W3, b3, W4, b4 = P
    H1 = np.tanh(X @ W1 + b1); Zc = H1 @ W2 + b2
    H2 = np.tanh(Zc @ W3 + b3); Y = H2 @ W4 + b4
    return H1, Zc, H2, Y

def deep_lg(P, X):
    W1, b1, W2, b2, W3, b3, W4, b4 = P
    n = len(X)
    H1, Zc, H2, Y = deep_fwd(P, X)
    R = Y - X; L = np.mean(np.sum(R ** 2, 1))
    dY = 2 * R / n
    gW4 = H2.T @ dY; gb4 = dY.sum(0)
    dA2 = dY @ W4.T * (1 - H2 ** 2)
    gW3 = Zc.T @ dA2; gb3 = dA2.sum(0)
    dZ = dA2 @ W3.T
    gW2 = H1.T @ dZ; gb2 = dZ.sum(0)
    dA1 = dZ @ W2.T * (1 - H1 ** 2)
    gW1 = X.T @ dA1; gb1 = dA1.sum(0)
    return L, [gW1, gb1, gW2, gb2, gW3, gb3, gW4, gb4]

Xs = rng.normal(size=(7, 3))
P = init(3, 4, 1, 5)
_, g = deep_lg(P, Xs)
num, ana = [], []
eps = 1e-6
for pi, p in enumerate(P):
    for idx in np.ndindex(p.shape):
        old = p[idx]
        p[idx] = old + eps; Lp, _ = deep_lg(P, Xs)
        p[idx] = old - eps; Lm, _ = deep_lg(P, Xs)
        p[idx] = old
        num.append((Lp - Lm) / (2 * eps)); ana.append(g[pi][idx])
num, ana = np.array(num), np.array(ana)
print("2) gradyan kontrolü göreli hata:", f"{np.linalg.norm(num-ana)/np.linalg.norm(num+ana):.1e}", " parametre sayısı:", len(num))

def adam_train(P, X, epochs, lr=0.01, bs=64, seed=0, Xclean=None):
    r = np.random.default_rng(seed)
    m = [np.zeros_like(p) for p in P]; v = [np.zeros_like(p) for p in P]
    t = 0; n = len(X)
    for ep in range(epochs):
        perm = r.permutation(n)
        for i in range(0, n, bs):
            b = perm[i:i+bs]; t += 1
            _, g = deep_lg(P, X[b])
            for j in range(len(P)):
                m[j] = 0.9*m[j] + 0.1*g[j]; v[j] = 0.999*v[j] + 0.001*g[j]**2
                P[j] -= lr * (m[j]/(1-0.9**t)) / (np.sqrt(v[j]/(1-0.999**t)) + 1e-8)
    return P

# ---------- 3) Eğri üzerinde veri: PCA(1) vs doğrusal olmayan AE(1) ----------
n = 1000
tt = rng.uniform(-1, 1, n)
Xc = np.c_[tt, tt**2 * 1.5, np.sin(2*tt)] + 0.03 * rng.normal(size=(n, 3))
tr, te = Xc[:800], Xc[800:]          # PCA ve AE yalnızca tr ile uydurulur
mu = tr.mean(0); tr0 = tr - mu
ev3, V3 = np.linalg.eigh(tr0.T @ tr0 / len(tr)); ev3, V3 = ev3[::-1], V3[:, ::-1]
def pca_mse(k):
    Vk = V3[:, :k]; R = (te-mu) @ Vk @ Vk.T - (te-mu)
    return np.mean(np.sum(R**2, 1))
print("3) toplam varyans:", round(ev3.sum(), 4), " özdeğerler:", np.round(ev3, 4))
print("   PCA k=1 test MSE:", round(pca_mse(1), 4), "  k=2:", round(pca_mse(2), 4))
res = []
for seed in range(3):
    P = init(3, 32, 1, seed)
    P = adam_train(P, tr, 300, lr=0.005, seed=seed)
    L_te, _ = deep_lg(P, te); res.append(L_te)
print("   AE (3-32-1-32-3) k=1 test MSE, 3 tohum:", np.round(res, 4))
print("   gürültü tabanı 3·0.03² =", 3*0.03**2)
# kodun t ile ilişkisi
_, Zc, _, _ = deep_fwd(P, te)
print("   kod ile gerçek t arasındaki Spearman:", round(abs(np.corrcoef(np.argsort(np.argsort(Zc[:,0])), np.argsort(np.argsort(tt[800:])))[0,1]), 4))
Pc = P

# ---------- 4) Darboğaz boyutu ve anomali tespiti ----------
def auc(score_norm, score_anom):
    s = np.r_[score_norm, score_anom]; y = np.r_[np.zeros(len(score_norm)), np.ones(len(score_anom))]
    rk = np.argsort(np.argsort(s)) + 1
    n1 = y.sum(); n0 = len(y) - n1
    return (rk[y == 1].sum() - n1*(n1+1)/2) / (n1*n0)
# anomaliler: aynı aralıkta, ama eğriden uzak (aynı genlik)
m = 200
ta = rng.uniform(-1, 1, m)
anom = np.c_[ta, rng.uniform(0, 1.5, m), rng.uniform(-0.9, 0.9, m)]
dist_ok = np.min(np.linalg.norm(anom[:, None, :] - Xc[None, :, :], axis=2), 1) > 0.15
anom = anom[dist_ok][:150]
print("4) anomali sayısı:", len(anom))
def rec_err_pca(Z, k):
    Vk = V3[:, :k]; R = (Z-mu) @ Vk @ Vk.T - (Z-mu); return np.sum(R**2, 1)
def rec_err_ae(P, Z):
    _, _, _, Y = deep_fwd(P, Z); return np.sum((Y - Z)**2, 1)
for k_ in [1, 2, 3]:
    print(f"   PCA k={k_}: AUC = {auc(rec_err_pca(te, k_), rec_err_pca(anom, k_)):.3f}  normal ort. hata {rec_err_pca(te,k_).mean():.4f}")
for k_ in [1, 2, 3]:
    P = init(3, 32, k_, 0); P = adam_train(P, tr, 300, lr=0.005, seed=0)
    en, ea = rec_err_ae(P, te), rec_err_ae(P, anom)
    print(f"   AE  k={k_}: AUC = {auc(en, ea):.3f}  normal ort. hata {en.mean():.4f}  anomali ort. hata {ea.mean():.4f}")
    if k_ == 3: P3 = P
print("   (d) k=1 AE, max-öznitelik skoru AUC:", round(auc(np.abs(deep_fwd(Pc, te)[3]-te).max(1), np.abs(deep_fwd(Pc, anom)[3]-anom).max(1)), 3))
print("   PCA k=3 hataların maksimumu:", f"{max(rec_err_pca(te,3).max(), rec_err_pca(anom,3).max()):.1e}")
# k=3: dağılım dışı rastgele noktalar
far = rng.uniform(-3, 3, size=(5, 3))
print("   k=3 AE, [-3,3]^3 rastgele noktalarda ort hata:", round(rec_err_ae(P3, far).mean(), 4), " k=1:", round(rec_err_ae(Pc, far).mean(), 4))

# ---------- 5) Gürültü giderici AE ----------
noisy_tr = tr + 0.15 * rng.normal(size=tr.shape)
noisy_te = te + 0.15 * rng.normal(size=te.shape)
def dae_train(P, Xin, Xout, epochs, lr=0.005, bs=64, seed=0):
    r = np.random.default_rng(seed)
    m = [np.zeros_like(p) for p in P]; v = [np.zeros_like(p) for p in P]; t = 0
    for ep in range(epochs):
        perm = r.permutation(len(Xin))
        for i in range(0, len(Xin), bs):
            b = perm[i:i+bs]; t += 1
            W1, b1, W2, b2, W3, b3, W4, b4 = P
            H1, Zc, H2, Y = deep_fwd(P, Xin[b]); nb = len(b)
            dY = 2*(Y - Xout[b])/nb
            gW4 = H2.T@dY; gb4 = dY.sum(0); dA2 = dY@W4.T*(1-H2**2)
            gW3 = Zc.T@dA2; gb3 = dA2.sum(0); dZ = dA2@W3.T
            gW2 = H1.T@dZ; gb2 = dZ.sum(0); dA1 = dZ@W2.T*(1-H1**2)
            gW1 = Xin[b].T@dA1; gb1 = dA1.sum(0)
            g = [gW1, gb1, gW2, gb2, gW3, gb3, gW4, gb4]
            for j in range(8):
                m[j] = 0.9*m[j]+0.1*g[j]; v[j] = 0.999*v[j]+0.001*g[j]**2
                P[j] -= lr*(m[j]/(1-0.9**t))/(np.sqrt(v[j]/(1-0.999**t))+1e-8)
    return P
te_clean = te  # 0.03 gürültülü "temiz"
print("5) gürültülü girdi ile temiz arasındaki MSE:", round(np.mean(np.sum((noisy_te-te_clean)**2,1)),4))
for k_ in [3, 8]:
    Pd = dae_train(init(3, 32, k_, 1), noisy_tr, tr, 300, seed=1)
    _, _, _, Yd = deep_fwd(Pd, noisy_te)
    Pi = adam_train(init(3, 32, k_, 1), tr, 300, lr=0.005, seed=1)
    _, _, _, Yi = deep_fwd(Pi, noisy_te)
    print(f"   k={k_}: DAE çıktısı–temiz MSE {np.mean(np.sum((Yd-te_clean)**2,1)):.4f}   sıradan AE çıktısı–temiz MSE {np.mean(np.sum((Yi-te_clean)**2,1)):.4f}")
print("süre:", round(time.time()-t0, 1), "sn")
```

## 5. Sonuçlar

### 5.1 Doğrusal AE, PCA alt uzayını buluyor

10 boyutlu, 3 gizli boyutlu (standart sapmalar 3, 2, 1) ve $\sigma = 0.3$ gürültülü veride, $k = 3$'lük doğrusal AE'yi 3 000 adım düz gradyan inişiyle eğittik:

| Ölçüm | Değer |
|---|---|
| AE yeniden oluşturma MSE'si | **0.62619** |
| PCA: atılan 7 özdeğerin toplamı | **0.62619** |
| AE çözücü alt uzayı ile $V_3$ arasındaki asal açılar | 0.000°, 0.001°, 0.009° |
| $\lVert W_eW_d - V_3V_3^\top \rVert$ | $2.9 \times 10^{-3}$ |
| $\lVert M - M^2 \rVert$ ($M$ bir izdüşüm mü?) | $1.9 \times 10^{-7}$ |
| $W_d$ satırlarının PC1 ile kosinüsü | 0.19, 0.96, 0.22 |

Hata beş basamağa kadar Eckart–Young sınırına eşit ve alt uzay ($0.01°$'nin altında) aynı. Ama $W_d$'nin satırları PC eksenleri **değil**: PC1 ile kosinüsler 1, 0, 0 yerine 0.19, 0.96, 0.22. AE'nin kodu, PCA bileşenlerinin bir karışımıdır. "Kod bileşenlerini önem sırasına göre yorumlamak" doğrusal AE'de bile geçersizdir.

### 5.2 Gradyan kontrolü

3-4-1-4-3 mimarili (iki tanh katmanı, doğrusal 1 boyutlu kod) ağın 44 parametresinin hepsinde merkezi farkla sayısal gradyan ile analitik gradyan arasındaki göreli hata $2.9 \times 10^{-10}$. Geri yayılım doğru.

### 5.3 Eğri üzerindeki veri: tek boyutlu kodla PCA'nın 100 kat altı

Toplam varyans 1.136; özdeğerler (yalnızca eğitim setinden) 0.935, 0.191, 0.010. 800 eğitim / 200 test noktası; PCA da AE de yalnızca eğitim setiyle uyduruldu:

| Model | Kod boyutu $k$ | Test MSE |
|---|---|---|
| PCA | 1 | 0.2266 |
| PCA | 2 | 0.0105 |
| AE 3-32-**1**-32-3 (3 tohum) | 1 | **0.0021 / 0.0025 / 0.0022** |
| Teorik taban (eğriye dik gürültü, $2\sigma^2$) | – | ≈ 0.0018 |

Tek sayılık kodla AE, iki boyut kullanan PCA'yı bile 5 kat geçiyor ve gürültü tabanına çok yakın. Öğrenilen kod $z$ ile gerçek parametre $t$ arasındaki Spearman sıra korelasyonu **0.9995**: ağ, hiç görmediği $t$'yi (işaret/ölçek belirsizliğiyle) yeniden keşfetmiş. Bu, AE'nin "doğrusal olmayan PCA" olarak anılmasının sebebidir.

> **Dikkat:** Tohumlar arasında küçük farklar var (0.0021–0.0025). Doğrusal AE'nin tek bir küresel optimumu (alt uzay anlamında) vardır; doğrusal olmayanın yoktur. Kapalı uçlu bir eğride (ör. çember) 1 boyutlu sürekli kod bir yerde "yırtılmak" zorundadır ve orada hata büyür.

### 5.4 Yeniden oluşturma hatası ile anomali tespiti

Fikir: AE yalnızca normal veriyi iyi yeniden kurmayı öğrenir; normal dağılımın dışındaki bir nokta kötü kurulur. Skor $s(\mathbf{x}) = \lVert \mathbf{x} - \hat{\mathbf{x}} \rVert^2$. Aynı kutu içinde ama eğriden en az 0.15 uzakta 150 anomali ürettik ve 200 normal test noktasıyla AUC hesapladık:

| Model | $k$ | Normal ort. hata | Anomali ort. hata | AUC |
|---|---|---|---|---|
| PCA | 1 | 0.2266 | – | 0.766 |
| PCA | 2 | 0.0105 | – | 0.935 |
| PCA | 3 (= $d$) | ~0 | ~0 | **0.285** (anlamsız) |
| AE | 1 | 0.0021 | 0.8147 | **1.000** |
| AE | 2 | 0.0013 | 0.3659 | 0.994 |
| AE | 3 (= $d$) | 0.0001 | 0.0297 | 0.996 |

Üç ders:

1. **Darboğaz yoksa ayırt etme yok.** PCA $k = d$'de $V V^\top = I$ olur; her nokta mükemmel kurulur (en büyük hata $2.6 \times 10^{-31}$, yani yuvarlama gürültüsü). 0.285'lik AUC tamamen kayan nokta gürültüsünün sıralamasıdır; veriyi biraz değiştirince 0.5'in altına da üstüne de rastgele düşer.
2. **Kod büyüdükçe anomaliler de iyi kurulmaya başlar.** AE'de anomali hatası $k = 1 \to 3$ giderken 0.81 → 0.37 → 0.03'e iniyor. $k = 3$'te AUC hâlâ yüksek, çünkü sonlu eğitimle tanh ağı kimlik fonksiyonunu ancak eğitim verisinin çevresinde öğrenebildi; bu bir **şans**, tasarım değildir. Daha uzun eğitim veya daha geniş ağ bu marjı daha da eritir.
3. **Dağılımın çok dışında AE sınırlıdır.** $[-3, 3]^3$ küpünden rastgele noktalar $k = 3$ AE'de bile 3.54 hatayla kurulur (tanh doygunlaşır, çıktı eğitim aralığına kıstırılır). Bu, anomali tespiti için iyidir ama "ağ kimliği öğrendi" sanmayın.

### 5.5 Gürültü giderici otokodlayıcı (denoising AE)

Girdiye $\sigma = 0.15$ gürültü ekleyip hedef olarak **temiz** veriyi verdik ($L = \lVert \mathbf{x}_\text{temiz} - h(g(\mathbf{x}_\text{gürültülü})) \rVert^2$). Gürültülü girdi ile temiz veri arasındaki MSE 0.070:

| $k$ | DAE çıktısı – temiz | Sıradan AE çıktısı – temiz |
|---|---|---|
| 3 | **0.0266** | 0.0660 |
| 8 (aşırı tam, $k > d$) | **0.0259** | 0.0662 |

Sıradan AE gürültülü girdiyi neredeyse olduğu gibi geçiriyor (0.066 ≈ 0.070): ona hiç "gürültüyü at" denmedi. DAE ise hatayı yaklaşık üçte bire indiriyor ve bunu **$k = 8 > d = 3$ olsa bile** yapıyor. Çünkü DAE'de kimlik fonksiyonu artık optimum değildir: kayıp, ağı noktayı veri eğrisine geri **çekmeye** zorlar. Darboğaz tek düzenlileştirme yolu değildir; görevin kendisi de olabilir.

## 6. Kütüphane Karşılığı

```python
import torch, torch.nn as nn
ae = nn.Sequential(
    nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 1),    # kodlayıcı
    nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 3))    # çözücü
opt = torch.optim.Adam(ae.parameters(), lr=5e-3)
for xb in loader:                       # xb: (B, 3)
    x_in = xb + 0.15 * torch.randn_like(xb)   # DAE için; sıradan AE'de x_in = xb
    loss = ((ae(x_in) - xb) ** 2).sum(1).mean()
    opt.zero_grad(); loss.backward(); opt.step()
score = ((ae(x_test) - x_test) ** 2).sum(1)   # anomali skoru
```

Keras'ta aynı yapı `Sequential([Dense(32, "tanh"), Dense(1), Dense(32, "tanh"), Dense(3)])` ve `model.fit(X_noisy, X_clean)` şeklindedir. `nn.MSELoss()` varsayılan olarak **öğe başına** ortalama alır (bizim satır başı toplamımızın $1/d$'si); sayıları karşılaştırırken buna dikkat edin.

## 7. Sık Yapılan Hatalar

- **Doğrusal AE'nin kodunu PCA bileşeni sanmak.** Alt uzay aynı, eksenler değil (Bölüm 5.1, kosinüsler 0.19/0.96/0.22). Sıralı, dik bileşen istiyorsanız PCA kullanın.
- **Darboğazı büyük tutup anomali tespiti yapmak.** $k \ge d$'de PCA tamamen kördür (AUC 0.285 = yuvarlama gürültüsü); AE'de marj eğitim süresine bağlı bir şansa dönüşür.
- **Anomali içeren veriyle eğitmek.** AE eğitimde gördüğü anomalileri de kurmayı öğrenir ve skorları düşer. Eğitim seti mümkün olduğunca temiz olmalı; eşik, temiz bir doğrulama setinin hata yüzdeliğinden (ör. %99) seçilmeli.
- **Ölçeklemeyi unutmak.** Kayıp kare hata olduğu için büyük ölçekli bir öznitelik hem kaybı hem anomali skorunu domine eder (PCA notundaki ölçekleme tuzağının aynısı).
- **Eğitim kaybına bakıp "iyi model" demek.** Kimlik fonksiyonu eğitim kaybını sıfırlar ama hiçbir şey öğrenmez. Kod boyutunu ve test/anomali davranışını mutlaka ayrı ölçün.
- **Çıkış aktivasyonunu veriyle uyumsuz seçmek.** Çıkışta sigmoid kullanırsanız $[0, 1]$ dışındaki (ör. standartlaştırılmış) veriyi asla kuramazsınız; burada çıkış katmanı doğrusal.

## 8. Alıştırma

**a)** Bölüm 5.3'teki özdeğerlerle PCA $k = 1$ için **eğitim** setindeki hatayı hesaplayın. Test MSE'si (0.2266) neden bu sayıdan büyük?

**b)** $W_e W_d = V_k V_k^\top$ ise, bir tersinir $A$ için $(W_e A,\ A^{-1} W_d)$ çiftinin kaybı nedir? Bu, doğrusal AE'nin kodu hakkında ne söyler?

**c)** 3-32-1-32-3 ağının toplam parametre sayısını (ağırlık + sapma) hesaplayın. Aynı veride PCA $k = 1$ kaç sayı saklar?

**d)** Betikte anomali skorunda satır başı toplam yerine **en büyük öznitelik hatasını** ($\max_j |x_j - \hat x_j|$) kullanın. $k = 1$ AE için AUC değişir mi? Ne zaman bu skor daha iyi olabilir?

<details>
<summary>Çözümler</summary>

**a)** Özdeğerler eğitim setinden hesaplandığı için eğitim hatası tam olarak atılan özdeğerlerin toplamıdır: $0.1906 + 0.0103 = 0.2009$. Eckart–Young bu sayının **uydurulan veri için** en küçük olduğunu garanti eder; test noktaları PCA'nın görmediği noktalardır, bu yüzden hataları (0.2266) biraz daha büyüktür. Fark küçüktür çünkü PCA'nın yalnızca 6 serbest sayısı vardır; esnek modellerde (AE) bu fark aşırı uyumun göstergesidir.

**b)** $(W_eA)(A^{-1}W_d) = W_eW_d$ olduğu için kayıp **aynıdır**. Kod $\mathbf{z}' = \mathbf{z}A$ ise herhangi bir tersinir dönüşümle değişebilir: ölçek, dönme, eğme. Kayıp bu seçenekler arasında ayrım yapmaz; gradyan inişi hangi birinin bulunacağını başlangıç değerleri belirler. Kod bileşenleri arasında diklik veya varyansa göre sıra beklenemez (Bölüm 5.1'deki 0.19/0.96/0.22 kosinüsleri tam bunun izidir). Ek bir ceza, ör. bağlı ağırlıklar ($W_d = W_e^\top$) ve $W_e^\top W_e = I$ kısıtı, belirsizliği dik dönmelere indirir.

**c)** $3\cdot32 + 32 = 128$, $32\cdot1 + 1 = 33$, $1\cdot32 + 32 = 64$, $32\cdot3 + 3 = 99$ → toplam **324** parametre. PCA $k = 1$ yalnızca ortalama (3) ve bir birim vektör (3) saklar: 6 sayı. AE'nin daha düşük hatası bedavaya gelmiyor; daha esnek bir model daha fazla veri ister ve aşırı uyum riskini taşır (burada 800 nokta 324 parametreye yetiyor).

**d)** Değiştirmek için `rec_err_ae` içinde `np.sum((Y - Z)**2, 1)` yerine `np.abs(Y - Z).max(1)` yazın. Bu veride anomaliler eğriden genelde tek bir eksende ($y$ veya $z$) uzaklaştığı için iki skor neredeyse aynı sıralamayı verir: betikte ölçülen AUC yine **1.000**. Maksimum skor, anomalinin **tek bir öznitelikte büyük** sapma olarak ortaya çıktığı durumlarda (ör. bir sensörün bozulması) daha duyarlıdır; toplam skor ise birçok küçük sapmanın biriktiği durumlarda daha iyidir.

</details>

## 9. Özet

- Otokodlayıcı girdiyi kendine eşler; öğrenme darboğazdan (veya görevin kendisinden) gelir.
- Doğrusal AE'nin optimumu PCA alt uzayıdır: hata atılan özdeğerlerin toplamına beş basamak eşit (0.62619), asal açılar < 0.01°. Ama kod, PC eksenlerinin rastgele bir tersinir karışımıdır.
- Doğrusal olmayan AE eğri üzerindeki veriyi tek sayıyla kodlar: test MSE 0.0021 (PCA $k=1$: 0.2266, $k=2$: 0.0105) ve kodun gerçek parametreyle sıra korelasyonu 0.9995.
- Yeniden oluşturma hatası iyi bir anomali skorudur (AE $k=1$: AUC 1.000), ama darboğaz büyüdükçe anomaliler de iyi kurulur; PCA $k=d$'de tamamen kördür.
- Gürültü giderici AE kimliği optimum olmaktan çıkarır: aşırı tam kodla ($k=8$) bile hatayı 0.066'dan 0.026'ya indirir.
