# t-SNE'yi Sıfırdan Yazmak: Perplexity ile σ'nın İkili Aranması, Kalabalık Sorunu, Student-t Çekirdeği ve Haritayı Yanlış Okumamak

> **Bağlantılı olduğu dersler:** Ders 2 – Denetimsiz öğrenme · Ek not 2026-11-24 (PCA), Ek not 2026-12-07 (k-NN ve boyut laneti), Ek not 2026-12-18 (Softmax, entropi ve sıcaklık), Ek not 2026-12-22 (Otokodlayıcı)
> **Seviye:** Orta · **Gereksinim:** Python 3.8+ ve NumPy (Bölüm 4'teki betik tek başına çalışır, ~40 saniye sürer)

## 1. Neden Ayrı Bir Not?

PCA notunda yüksek boyutlu veriyi en çok varyansı taşıyan **doğrusal** bir düzleme izdüşürmüştük. PCA büyük mesafeleri korumaya çalışır. Birbirinden uzak iki kümeyi uzak tutar ama bir kümenin içindeki komşuluk ilişkilerini ezebilir. t-SNE ise tam tersini hedefler: **yakın olan yakın kalsın**, uzak olanların ne kadar uzak olduğu umurunda değildir.

Bu yüzden t-SNE grafikleri hem çok güzel hem de çok kolay yanlış okunur. Bu notta:

1. Her noktanın kendi Gauss genişliğini $\sigma_i$ **perplexity** hedefine göre ikili aramayla bulacağız ve elle bir örnekte $\sigma = 1$'in perplexity'yi 1.73'te bıraktığını, 2 için $\sigma = 1.1386$ gerektiğini göreceğiz,
2. KL ıraksamasının gradyanını türetip $8 \cdot 10^{-10}$ farkla sayısal olarak doğrulayacağız,
3. 10 boyutlu 3 kümede t-SNE'nin 10 en yakın komşunun %47'sini koruduğunu, PCA'nın %26'da kaldığını göreceğiz,
4. 10 kat sıkı bir kümenin t-SNE'de **aynı boyutta** çizildiğini (yayılım oranı 0.10 → 1.01) ve 1'e 5 olan kümeler arası mesafelerin **1'e 1**'e döndüğünü ölçeceğiz,
5. Gauss yerine Student-t çekirdeği kullanmanın (SNE → t-SNE) **kalabalık sorununu** nasıl çözdüğünü göreceğiz,
6. Perplexity'nin küçük seçilmesinin gerçek bir kümeyi onlarca sahte parçaya böldüğünü (perp = 2'de 3 küme → 63 parça) göstereceğiz,
7. Erken abartmanın (early exaggeration) ve rastgele tohumun etkisini ölçeceğiz.

## 2. Teori

### 2.1 Yüksek boyutta benzerlik: koşullu olasılıklar

Her $x_i$ noktası için diğer noktalara bir olasılık dağılımı tanımlarız: "$i$ komşu seçecek olsa $j$'yi seçme olasılığı"

$$
p_{j \mid i} = \frac{\exp\!\big(-\lVert x_i - x_j \rVert^2 / 2\sigma_i^2\big)}{\sum_{k \ne i} \exp\!\big(-\lVert x_i - x_k \rVert^2 / 2\sigma_i^2\big)}, \qquad p_{i \mid i} = 0.
$$

Bu, softmax notundaki sıcaklıklı softmax'ın ta kendisidir: logitler $-d_{ij}^2$, sıcaklık $2\sigma_i^2$. Küçük $\sigma_i$ dağılımı tek komşuya yığar, büyük $\sigma_i$ herkese yayar.

### 2.2 Perplexity: "kaç etkin komşu?"

Her nokta için **ayrı** bir $\sigma_i$ seçilir, çünkü yoğun bölgelerdeki noktaların komşuları yakındır, seyrek bölgedekilerin uzak. Kullanıcı $\sigma$ yerine **perplexity** verir:

$$
\text{Perp}(P_i) = 2^{H(P_i)}, \qquad H(P_i) = -\sum_j p_{j \mid i} \log_2 p_{j \mid i}.
$$

Perplexity, dağılımın "kaç eşit olasılıklı komşuya denk" olduğudur: $k$ komşuya eşit $1/k$ olasılık verirsek $H = \log_2 k$ ve perplexity tam $k$ çıkar. Entropi $\sigma_i$ ile tekdüze arttığı için doğru $\sigma_i$ **ikili aramayla** (bisection) bulunur. Perplexity en fazla $n - 1$ olabilir (herkese eşit olasılık).

### 2.3 Simetrik ortak olasılıklar

$p_{j \mid i} \ne p_{i \mid j}$ olduğundan t-SNE simetrik bir ortak dağılım kullanır:

$$
p_{ij} = \frac{p_{j \mid i} + p_{i \mid j}}{2n}, \qquad \sum_{i,j} p_{ij} = 1.
$$

Böylece aykırı bir nokta bile en az $1/2n$ kadar toplam olasılık taşır ve haritada bir yere bağlanır.

### 2.4 Düşük boyutta benzerlik: neden Student-t?

2 boyuttaki $y_i$ noktaları için benzerlik **serbestlik derecesi 1 olan Student-t** (Cauchy) çekirdeğiyle tanımlanır ve tüm çiftler üzerinden normalize edilir:

$$
q_{ij} = \frac{(1 + \lVert y_i - y_j \rVert^2)^{-1}}{\sum_{k \ne l} (1 + \lVert y_k - y_l \rVert^2)^{-1}}.
$$

**Kalabalık sorunu (crowding problem):** 10 boyutta birbirine eşit uzaklıkta 11 nokta yerleştirebilirsiniz, 2 boyutta yalnızca 3. Yüksek boyutta bir noktanın "orta uzaklıktaki" komşuları için çok yer vardır, 2 boyutta yoktur. Gauss çekirdeği kullanan eski SNE bu komşuları yakına sığdırmak zorunda kalır, kümeler merkeze doğru ezilir. Student-t'nin kuyruğu kalındır: $d^{-2}$ hızında söner, Gauss gibi $e^{-d^2}$ hızında değil. Böylece yüksek boyutta "orta uzak" olan bir çift, 2 boyutta **çok daha uzağa** konarak aynı $q$ değerine ulaşabilir. Sonuç: kümeler arası boşluk açılır.

### 2.5 Amaç fonksiyonu ve gradyan

$Y$, $P$ ile $Q$ arasındaki KL ıraksamasını en küçükleyecek biçimde gradyan inişiyle bulunur:

$$
C = \mathrm{KL}(P \,\Vert\, Q) = \sum_{i \ne j} p_{ij} \log \frac{p_{ij}}{q_{ij}},
\qquad
\frac{\partial C}{\partial y_i} = 4 \sum_{j} (p_{ij} - q_{ij})\,(1 + \lVert y_i - y_j \rVert^2)^{-1}\,(y_i - y_j).
$$

Fiziksel yorum: her çift arasında bir yay vardır. $p_{ij} > q_{ij}$ ise (haritada olması gerekenden uzak) yay çeker, $p_{ij} < q_{ij}$ ise iter. KL **asimetriktir**: büyük $p_{ij}$'yi küçük $q_{ij}$ ile temsil etmek (yakınları uzağa koymak) çok pahalıdır, küçük $p_{ij}$'yi büyük $q_{ij}$ ile temsil etmek (uzakları yakına koymak) ucuzdur. t-SNE'nin "yerel yapıyı korur, küresel yapıyı umursamaz" davranışının kaynağı budur.

Gauss çekirdekli simetrik SNE'de çarpan $(1 + d^2)^{-1}$ ortadan kalkar: $4\sum_j (p_{ij} - q_{ij})(y_i - y_j)$.

### 2.6 Optimizasyon hileleri

- **Küçük rastgele başlangıç:** $y_i \sim \mathcal{N}(0, 10^{-4})$.
- **Erken abartma (early exaggeration):** ilk 250 adımda $P$ 12 ile çarpılır. Çekim kuvvetleri büyür, kümeler önce sıkı birer top olarak oluşur, aralarında boşluk açılır, sonra ince ayar yapılır.
- **Momentum** (0.5 → 0.8) ve koordinat başına uyarlanan **kazançlar** (gains): gradyanın işareti değişirse kazanç artar, değişmezse azalır.
- Öğrenme oranı: `sklearn`'ün `learning_rate="auto"` kuralı $\max(n / \text{ee} / 4,\ 50)$'dir, betikte de bu kullanılıyor.

## 3. Elle Bir Örnek: Perplexity'den σ'ya

$x_0$ noktasının dört komşusuna uzaklıkları $d = (1, 2, 3, 4)$ olsun. Önce $\sigma = 1$ deneyelim. Paylar $e^{-d^2/2}$:

$$
e^{-0.5} = 0.6065,\quad e^{-2} = 0.1353,\quad e^{-4.5} = 0.0111,\quad e^{-8} = 0.0003, \qquad \text{toplam} = 0.7533.
$$

$$
p_{\cdot \mid 0} = (0.8052,\ 0.1797,\ 0.0147,\ 0.0004).
$$

Entropi: $H = -(0.8052 \log_2 0.8052 + 0.1797 \log_2 0.1797 + 0.0147 \log_2 0.0147 + 0.0004 \log_2 0.0004) = 0.2518 + 0.4451 + 0.0895 + 0.0050 = 0.791$ bit, yani perplexity $2^{0.791} = 1.73$.

Hedefimiz perplexity = 2 ise dağılım **fazla sivri**: $\sigma$'yı büyütmek gerekir. İkili arama $\sigma = 1.1386$'da durur ve $p = (0.7336,\ 0.2306,\ 0.0335,\ 0.0023)$ verir. Hedefleri değiştirince:

| Hedef perplexity | $\sigma$ | $p_{\cdot \mid 0}$ |
|---|---|---|
| 1.5 | 0.8774 | (0.871, 0.124, 0.005, 0.000) |
| 2.0 | 1.1386 | (0.734, 0.231, 0.034, 0.002) |
| 3.0 | 1.7082 | (0.519, 0.310, 0.132, 0.040) |

Perplexity arttıkça olasılık kütlesi uzak komşulara da yayılıyor. Aynı perplexity, yoğun bir bölgede küçük, seyrek bir bölgede büyük $\sigma$ demektir. Bölüm 5.3'te bunun bir yan etkisini göreceğiz.

## 4. Kod

```python
import numpy as np, time
t0 = time.time()

def kare_mesafe(X):
    s = (X**2).sum(1)
    D = s[:, None] + s[None, :] - 2 * X @ X.T
    np.fill_diagonal(D, 0.0)
    return np.maximum(D, 0.0)

def sigma_bul(d2, hedef_perp, tol=1e-5, maxit=100):
    """Bir noktanın diğerlerine kare mesafeleri d2 için 2^H(P_i) = perplexity olacak beta=1/(2σ²)'yı ikili aramayla bul."""
    beta, lo, hi = 1.0, 0.0, np.inf
    hedefH = np.log(hedef_perp)              # nat cinsinden
    for _ in range(maxit):
        p = np.exp(-(d2 - d2.min()) * beta)  # kaydırma: taşmayı önler, oranları değiştirmez
        p /= p.sum()
        H = -(p * np.log(np.maximum(p, 1e-300))).sum()
        if abs(H - hedefH) < tol: break
        if H > hedefH:   # dağılım fazla yayvan -> σ küçült -> β büyüt
            lo = beta; beta = beta * 2 if hi == np.inf else (beta + hi) / 2
        else:
            hi = beta; beta = (beta + lo) / 2
    return p, beta, np.exp(H)

def P_matrisi(X, perp):
    D = kare_mesafe(X); n = len(X)
    P = np.zeros((n, n)); betalar = np.zeros(n)
    for i in range(n):
        idx = np.r_[0:i, i+1:n]
        p, b, _ = sigma_bul(D[i, idx], perp)
        P[i, idx] = p; betalar[i] = b
    P = (P + P.T) / (2 * n)                  # simetrik t-SNE
    return np.maximum(P, 1e-12), np.sqrt(1 / (2 * betalar))

def kl_ve_grad(Y, P, dagilim="t"):
    D = kare_mesafe(Y)
    if dagilim == "t":
        W = 1 / (1 + D)
    else:                                    # simetrik SNE: Gauss çekirdek
        with np.errstate(over="ignore"):
            W = np.exp(-D)
    np.fill_diagonal(W, 0.0)
    Q = np.maximum(W / W.sum(), 1e-12)
    kl = (P * np.log(P / Q)).sum()
    if dagilim == "t":
        M = (P - Q) * W
    else:
        M = (P - Q)
    np.fill_diagonal(M, 0.0)
    G = 4 * (M.sum(1)[:, None] * Y - M @ Y)   # 4 Σ_j M_ij (y_i − y_j)
    return kl, G

def tsne(X, perp=30, iters=1000, ee=12.0, ee_it=250, lr=None, seed=0, dagilim="t", P=None):
    rng = np.random.default_rng(seed)
    n = len(X)
    if P is None: P, _ = P_matrisi(X, perp)
    lr = lr if lr is not None else max(n / ee / 4, 50)
    Y = rng.normal(0, 1e-4, (n, 2)); V = np.zeros_like(Y); gains = np.ones_like(Y)
    for it in range(iters):
        carpan = ee if it < ee_it else 1.0
        kl, G = kl_ve_grad(Y, P * carpan, dagilim)
        mom = 0.5 if it < ee_it else 0.8
        gains = np.where(np.sign(G) != np.sign(V), gains + 0.2, gains * 0.8).clip(0.01)
        V = mom * V - lr * gains * G
        Y = Y + V
        Y -= Y.mean(0)
    kl, _ = kl_ve_grad(Y, P, dagilim)
    return Y, kl

def knn_korunma(X, Y, k=10):
    DX, DY = kare_mesafe(X), kare_mesafe(Y)
    np.fill_diagonal(DX, np.inf); np.fill_diagonal(DY, np.inf)
    nx = np.argsort(DX, 1)[:, :k]; ny = np.argsort(DY, 1)[:, :k]
    return np.mean([len(set(a) & set(b)) / k for a, b in zip(nx, ny)])

def pca2(X):
    Xc = X - X.mean(0); U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:2].T

def merkez_ve_yayilim(Y, lab):
    m = np.array([Y[lab == c].mean(0) for c in np.unique(lab)])
    s = np.array([np.sqrt(((Y[lab == c] - m[i])**2).sum(1).mean()) for i, c in enumerate(np.unique(lab))])
    return m, s

def en_yakin_merkez_dogruluk(Y, lab):
    m, _ = merkez_ve_yayilim(Y, lab)
    tahmin = np.argmin(((Y[:, None, :] - m[None])**2).sum(2), 1)
    return (tahmin == lab).mean()

def parca_sayisi(Y, lab, kat=3.0):
    """Her gerçek kümenin 2B'de kaç kopuk parçaya bölündüğü (eşik: 3 × medyan en yakın komşu mesafesi)."""
    D = np.sqrt(kare_mesafe(Y)); np.fill_diagonal(D, np.inf)
    esik = kat * np.median(D.min(1)); toplam = 0
    for c in np.unique(lab):
        idx = np.where(lab == c)[0]; A = D[np.ix_(idx, idx)] < esik
        gor = np.zeros(len(idx), bool)
        for s0 in range(len(idx)):
            if gor[s0]: continue
            toplam += 1; yigin = [s0]; gor[s0] = True
            while yigin:
                u = yigin.pop()
                for v in np.where(A[u] & ~gor)[0]: gor[v] = True; yigin.append(v)
    return toplam

np.set_printoptions(precision=4, suppress=True)

print("=== 1) Elle örnek: perplexity ve σ ===")
d = np.array([1.0, 2.0, 3.0, 4.0])   # x0=0'dan 4 komşuya mesafe
for perp in [1.5, 2.0, 3.0]:
    p, b, pp = sigma_bul(d**2, perp)
    print(f"perp={perp}: sigma={np.sqrt(1/(2*b)):.4f}  p={p}  2^H={pp:.4f}")
sig = 1.0
p = np.exp(-d**2 / (2*sig**2)); p /= p.sum()
H = -(p*np.log2(p)).sum()
print("sigma=1 elle: p=", p, " H(bit)=%.4f perp=%.4f" % (H, 2**H))

print("\n=== 2) Gradyan kontrolü ===")
rng = np.random.default_rng(1)
Xg = rng.normal(size=(8, 5)); Pg, _ = P_matrisi(Xg, 3); Yg = rng.normal(size=(8, 2))
_, G = kl_ve_grad(Yg, Pg); Gn = np.zeros_like(Yg); h = 1e-6
for i in range(8):
    for j in range(2):
        Yp = Yg.copy(); Yp[i, j] += h; Ym = Yg.copy(); Ym[i, j] -= h
        Gn[i, j] = (kl_ve_grad(Yp, Pg)[0] - kl_ve_grad(Ym, Pg)[0]) / (2*h)
print("t-SNE göreli hata: %.2e" % (np.abs(G-Gn).max() / np.abs(Gn).max()))
_, G = kl_ve_grad(Yg, Pg, "gauss")
for i in range(8):
    for j in range(2):
        Yp = Yg.copy(); Yp[i, j] += h; Ym = Yg.copy(); Ym[i, j] -= h
        Gn[i, j] = (kl_ve_grad(Yp, Pg, "gauss")[0] - kl_ve_grad(Ym, Pg, "gauss")[0]) / (2*h)
print("SNE   göreli hata: %.2e" % (np.abs(G-Gn).max() / np.abs(Gn).max()))

print("\n=== 3) 10 boyutta 3 küme: PCA vs t-SNE ===")
rng = np.random.default_rng(0)
n_k = 100; d = 10
merk = np.zeros((3, d)); merk[1, 0] = 6; merk[2, 1] = 6
X = np.vstack([rng.normal(merk[c], 1.0, (n_k, d)) for c in range(3)])
lab = np.repeat(np.arange(3), n_k)
Yp = pca2(X)
Yt, kl = tsne(X, perp=30, seed=0)
print("PCA  10-NN korunma: %.3f" % knn_korunma(X, Yp))
print("tSNE 10-NN korunma: %.3f   KL=%.4f" % (knn_korunma(X, Yt), kl))
print("Merkez-doğruluk PCA %.3f  t-SNE %.3f" % (en_yakin_merkez_dogruluk(Yp, lab), en_yakin_merkez_dogruluk(Yt, lab)))

print("\n=== 4) Küme boyutu ve arası mesafe anlamsız ===")
rng = np.random.default_rng(2)
d = 10
merk = np.zeros((3, d)); merk[1, 0] = 10; merk[2, 0] = 60   # A-B: 10, B-C: 50
stds = [1.0, 0.1, 1.0]                                       # B 10 kat sıkı
X4 = np.vstack([rng.normal(merk[c], stds[c], (100, d)) for c in range(3)])
lab4 = np.repeat(np.arange(3), 100)
m, s = merkez_ve_yayilim(X4, lab4)
print("Orijinal: yayılım", s, " A-B %.1f  B-C %.1f  oran %.2f" % (np.linalg.norm(m[0]-m[1]), np.linalg.norm(m[1]-m[2]), np.linalg.norm(m[1]-m[2])/np.linalg.norm(m[0]-m[1])))
Y4, kl4 = tsne(X4, perp=30, seed=0)
m, s = merkez_ve_yayilim(Y4, lab4)
print("t-SNE   : yayılım", s, " A-B %.1f  B-C %.1f  oran %.2f  (yayılım oranı A/B %.2f)" % (np.linalg.norm(m[0]-m[1]), np.linalg.norm(m[1]-m[2]), np.linalg.norm(m[1]-m[2])/np.linalg.norm(m[0]-m[1]), s[0]/s[1]))
_, sig4 = P_matrisi(X4, 30)
print("σ ortalamaları: A %.3f  B %.3f  C %.3f" % tuple(sig4[lab4 == c].mean() for c in range(3)))

print("\n=== 5) Kalabalık sorunu: Gauss (SNE) vs Student-t ===")
for dag in ["gauss", "t"]:
    Yd, kld = tsne(X, perp=30, seed=0, dagilim=dag) if dag == "t" else tsne(X, perp=30, seed=0, dagilim=dag, lr=5, ee=4)
    m, s = merkez_ve_yayilim(Yd, lab)
    ara = np.mean([np.linalg.norm(m[a]-m[b]) for a, b in [(0,1),(0,2),(1,2)]])
    print(f"{dag:5s}: KL={kld:.4f}  küme arası / küme içi yayılım = {ara/s.mean():.2f}  10-NN={knn_korunma(X, Yd):.3f}")
m, s = merkez_ve_yayilim(X, lab)
ara = np.mean([np.linalg.norm(m[a]-m[b]) for a, b in [(0,1),(0,2),(1,2)]])
print(f"orijinal 10B: küme arası / küme içi = {ara/s.mean():.2f}")

print("\n=== 6) Perplexity taraması ===")
for perp in [2, 5, 30, 100]:
    Yc, klc = tsne(X, perp=perp, seed=0)
    print(f"perp={perp:3d}: 10-NN={knn_korunma(X, Yc):.3f}  merkez-doğruluk={en_yakin_merkez_dogruluk(Yc, lab):.3f}  parça sayısı (3 küme)={parca_sayisi(Yc, lab)}  KL={klc:.3f}")
_, b50, pp50 = sigma_bul(kare_mesafe(X[:50])[0, 1:], 60)
print("n=50, perp=60 için ulaşılan perplexity: %.2f (en fazla n−1 = 49)" % pp50)

print("\n=== 7) Erken abartma (early exaggeration), 20 küme × 20 nokta ===")
rng = np.random.default_rng(4)
merk20 = rng.normal(0, 1.5, (20, 20))
X20 = np.vstack([rng.normal(merk20[c], 1.0, (20, 20)) for c in range(20)])
lab20 = np.repeat(np.arange(20), 20)
P20, _ = P_matrisi(X20, 30)
for ee in [1.0, 12.0]:
    kls = [tsne(X20, P=P20, ee=ee, iters=600, seed=sd)[1] for sd in range(5)]
    print(f"ee={ee:4.1f}: KL (5 tohum) = {np.round(kls, 3).tolist()}  ort={np.mean(kls):.3f}")

print("\n=== 8) Tohum: yerleşim değişir, komşuluk değişmez ===")
Ya, kla = tsne(X, perp=30, seed=0); Yb, klb = tsne(X, perp=30, seed=1)
ma, _ = merkez_ve_yayilim(Ya, lab); mb, _ = merkez_ve_yayilim(Yb, lab)
print("seed0 KL=%.4f seed1 KL=%.4f; iki gömme arası 10-NN örtüşme=%.3f" % (kla, klb, knn_korunma(Ya, Yb)))
print("seed0 merkezler", ma.round(1).tolist()); print("seed1 merkezler", mb.round(1).tolist())
print("\nSüre: %.1f s" % (time.time() - t0))
```

Çıktı (özet):

```
=== 1) Elle örnek: perplexity ve σ ===
perp=1.5: sigma=0.8774  p=[0.871  0.1241 0.0048 0.0001]  2^H=1.5000
perp=2.0: sigma=1.1386  p=[0.7336 0.2306 0.0335 0.0023]  2^H=2.0000
perp=3.0: sigma=1.7082  p=[0.5185 0.3101 0.1317 0.0397]  2^H=3.0000
sigma=1 elle: p= [0.8052 0.1797 0.0147 0.0004]  H(bit)=0.7914 perp=1.7307

=== 2) Gradyan kontrolü ===
t-SNE göreli hata: 7.79e-10
SNE   göreli hata: 5.60e-10

=== 3) 10 boyutta 3 küme: PCA vs t-SNE ===
PCA  10-NN korunma: 0.256
tSNE 10-NN korunma: 0.472   KL=0.6619
Merkez-doğruluk PCA 1.000  t-SNE 0.997

=== 4) Küme boyutu ve arası mesafe anlamsız ===
Orijinal: yayılım [3.1704 0.3094 3.1763]  A-B 10.0  B-C 50.1  oran 5.03
t-SNE   : yayılım [3.235  3.2104 3.2508]  A-B 45.8  B-C 44.9  oran 0.98  (yayılım oranı A/B 1.01)
σ ortalamaları: A 1.268  B 0.122  C 1.253

=== 5) Kalabalık sorunu: Gauss (SNE) vs Student-t ===
gauss: KL=0.7199  küme arası / küme içi yayılım = 4.26  10-NN=0.322
t    : KL=0.6619  küme arası / küme içi yayılım = 9.62  10-NN=0.472
orijinal 10B: küme arası / küme içi = 2.21

=== 6) Perplexity taraması ===
perp=  2: 10-NN=0.344  merkez-doğruluk=0.980  parça sayısı (3 küme)=63  KL=0.825
perp=  5: 10-NN=0.411  merkez-doğruluk=0.997  parça sayısı (3 küme)=31  KL=0.974
perp= 30: 10-NN=0.472  merkez-doğruluk=0.997  parça sayısı (3 küme)=7  KL=0.662
perp=100: 10-NN=0.334  merkez-doğruluk=1.000  parça sayısı (3 küme)=15  KL=0.163
n=50, perp=60 için ulaşılan perplexity: 49.00 (en fazla n−1 = 49)

=== 7) Erken abartma (early exaggeration), 20 küme × 20 nokta ===
ee= 1.0: KL (5 tohum) = [0.301, 0.309, 0.315, 0.306, 0.307]  ort=0.308
ee=12.0: KL (5 tohum) = [0.285, 0.286, 0.285, 0.285, 0.285]  ort=0.285

=== 8) Tohum: yerleşim değişir, komşuluk değişmez ===
seed0 KL=0.6619 seed1 KL=0.6739; iki gömme arası 10-NN örtüşme=0.556
seed0 merkezler [[11.8, 10.4], [-15.6, 15.6], [3.9, -26.0]]
seed1 merkezler [[12.8, -11.0], [-16.9, -14.1], [4.1, 25.1]]

Süre: 39.6 s
```

## 5. Sonuçlar

### 5.1 Gradyan doğru

8 nokta üzerinde merkezi farkla sayısal gradyan ile analitik gradyan arasındaki en büyük göreli fark t-SNE için **7.8e-10**, Gauss çekirdekli SNE için **5.6e-10**. Formüldeki $4$ katsayısı ve $(1 + d^2)^{-1}$ çarpanı doğru.

### 5.2 PCA'ya karşı t-SNE: yerel komşuluk

10 boyutta, her biri 100 noktalı, merkezleri birbirinden 6 birim uzak, birim varyanslı 3 Gauss kümesi:

| Yöntem | 10-NN korunma oranı | En yakın küme merkezi doğruluğu |
|---|---|---|
| PCA (2 bileşen) | 0.256 | 1.000 |
| t-SNE (perp = 30) | **0.472** | 0.997 |

İki yöntem de kümeleri ayırıyor (kümeler zaten doğrusal olarak ayrılabilir). Fark, kümenin **içinde**: PCA, kümeyi oluşturan 10 boyutlu Gauss bulutunu iki eksene ezdiği için bir noktanın 2B'deki 10 komşusundan ortalama yalnızca 2.6'sı gerçek komşusu. t-SNE bunu 4.7'ye çıkarıyor. 10 boyutlu bir bulutun komşuluklarını 2 boyutta tamamen korumak zaten imkânsız: 1.0 beklemeyin.

### 5.3 Küme boyutu ve kümeler arası mesafe anlamsızdır

A, B, C kümeleri bir doğru üzerinde: A–B arası 10, B–C arası 50 birim. B kümesi diğerlerinden **10 kat sıkı** ($\sigma = 0.1$ vs 1).

| | A yayılımı | B yayılımı | C yayılımı | A–B | B–C | (B–C)/(A–B) |
|---|---|---|---|---|---|---|
| Orijinal 10B | 3.17 | **0.31** | 3.18 | 10.0 | 50.1 | **5.03** |
| t-SNE 2B | 3.24 | **3.21** | 3.25 | 45.8 | 44.9 | **0.98** |

İki ders birden:

1. **Küme boyutları eşitleniyor.** Perplexity her noktaya yaklaşık 30 etkin komşu verdiği için B'deki noktaların $\sigma$'sı otomatik olarak küçülüyor (ortalama $\sigma_B = 0.122$ vs $\sigma_A = 1.268$). Yani t-SNE yoğunluk farkını **bilerek siler**. Haritada "B kümesi daha dağınık değil" sonucuna varamazsınız.
2. **Kümeler arası mesafeler eşitleniyor.** 5 kat uzak olan C, haritada B'ye A kadar yakın. Kümeler birbirinden yeterince uzaksa aralarındaki $p_{ij}$ zaten $\approx 0$'dır ve KL "ne kadar uzak" bilgisini taşımaz. Haritada "C, A'dan daha farklı" diyemezsiniz.

### 5.4 Kalabalık sorunu: Gauss (SNE) vs Student-t (t-SNE)

Bölüm 5.2'deki veri, aynı $P$ ve aynı başlangıçla:

| Düşük boyut çekirdeği | KL | Küme arası mesafe / küme içi yayılım | 10-NN korunma |
|---|---|---|---|
| (Orijinal 10B veri) | | 2.21 | |
| Gauss (simetrik SNE) | 0.720 | 4.26 | 0.322 |
| Student-t (t-SNE) | **0.662** | **9.62** | **0.472** |

Student-t hem daha düşük KL'ye ulaşıyor hem de kümeleri belirgin biçimde ayırıyor (oran 4.3 → 9.6). İki şeye dikkat: (i) her iki yöntemde de oran orijinaldekinden (2.21) büyük; t-SNE'de kümeler arasındaki **boşluk abartılır**, (ii) Gauss sürümünde öğrenme oranı 5'e, abartma 4'e indirildi. Varsayılan ayarlarla $e^{-d^2}$ terimleri ilk adımlarda sıfıra düşüp $Q = 0/0$ veriyor ve optimizasyon çöküyor. Ağır kuyruklu çekirdek sayısal olarak da daha uysal.

### 5.5 Perplexity seçimi

Aynı 3 küme, farklı perplexity değerleri. "Parça sayısı": her gerçek kümenin 2B'de kaç kopuk parçaya bölündüğünün toplamı (eşik: 3 × medyan en yakın komşu mesafesi, kaba bir sezgisel ölçü). İdeal değer 3.

| Perplexity | 10-NN korunma | Merkez doğruluğu | Parça sayısı |
|---|---|---|---|
| 2 | 0.344 | 0.980 | **63** |
| 5 | 0.411 | 0.997 | 31 |
| 30 | **0.472** | 0.997 | **7** |
| 100 | 0.334 | 1.000 | 15 |

- **Çok küçük perplexity** her noktaya 2 komşu bırakıyor. Harita gerçekte var olmayan onlarca küçük "alt küme" gösteriyor. Yani t-SNE'deki küçük kümeler tek başına **kanıt değildir**.
- **Çok büyük perplexity** küresel yapıyı biraz daha iyi koruyor (merkez doğruluğu 1.000) ama yerel komşulukları kaybediyor.
- KL değerleri (0.825, 0.974, 0.662, 0.163) **farklı perplexity'ler arasında karşılaştırılamaz**, çünkü her biri farklı bir $P$ ile hesaplanıyor. Perplexity 100'ün KL'si küçük diye o daha iyi değildir.
- Perplexity $n - 1$'den büyük olamaz: $n = 50$'de 60 isteyince ikili arama 49'da takılıyor. `sklearn` bu durumda hata verir.

Yaygın tavsiye: 5–50 arasında birkaç değer deneyin. Sadece hepsinde görünen yapıya güvenin.

### 5.6 Erken abartma

20 boyutta birbirine yakın 20 küme (her biri 20 nokta), aynı $P$, 600 adım, 5 farklı tohum:

| Abartma | KL (5 tohum) | Ortalama |
|---|---|---|
| Yok (1.0) | 0.301, 0.309, 0.315, 0.306, 0.307 | 0.308 |
| 12 | 0.285, 0.286, 0.285, 0.285, 0.285 | **0.285** |

Abartma hem daha iyi bir yerel minimuma ulaştırıyor hem de sonucu tohumdan neredeyse bağımsız kılıyor (yayılım 0.014 → 0.001). Abartma olmadan kümeler baştan birbirinin içinde oluşmaya başlıyor ve optimizasyon tohuma göre farklı, biraz daha kötü yerel minimumlarda duruyor.

### 5.7 Tohum: yerleşim değişir, komşuluk değişmez

İki farklı tohumla aynı veri: KL 0.662 ve 0.674. Küme merkezleri:

```
seed0: [11.8, 10.4], [-15.6, 15.6], [3.9, -26.0]
seed1: [12.8, -11.0], [-16.9, -14.1], [4.1, 25.1]
```

İkinci harita birincinin aşağı yukarı **y eksenine göre aynası**. KL dönme ve yansımaya karşı değişmez, bu yüzden eksenlerin ve yönlerin hiçbir anlamı yoktur. İki haritadaki 10-NN komşulukların örtüşmesi 0.556: kümeler aynı ama küme içindeki ince yerleşim tohumdan tohuma değişiyor.

## 6. Kütüphanelerde Karşılığı

```python
from sklearn.manifold import TSNE
Y = TSNE(n_components=2, perplexity=30, early_exaggeration=12.0,
         learning_rate="auto", init="pca", random_state=0).fit_transform(X)
```

- `sklearn` varsayılan olarak **Barnes–Hut** yaklaşımı kullanır (`method="barnes_hut"`): $O(n^2)$ yerine $O(n \log n)$, ama yalnızca 2–3 boyutlu çıktı için. Betikteki tam sürüm `method="exact"`e karşılık gelir.
- `init="pca"` (sklearn ≥ 1.2'de varsayılan) rastgele başlangıç yerine PCA koordinatlarını kullanır. Küresel yapıyı daha iyi korur ve sonuçları tekrarlanabilir kılar.
- Büyük veride hız için **openTSNE** ve FIt-SNE (FFT ile hızlandırılmış) yaygındır.
- **UMAP** benzer bir fikrin (yerel komşuluk grafiği + düşük boyutta çekici/itici kuvvetler) daha hızlı ve küresel yapıyı biraz daha iyi koruyan bir sürümüdür. Bu nottaki uyarıların hepsi (küme boyutu, aradaki mesafe, sahte küçük kümeler) UMAP için de geçerlidir.
- Çok boyutlu veride (ör. 784 boyutlu MNIST) önce PCA ile 50 boyuta inip sonra t-SNE uygulamak standarttır: gürültüyü azaltır, mesafe hesabını hızlandırır.
- `TSNE`'nin `transform` yöntemi **yoktur**: yeni bir noktayı mevcut haritaya yerleştiremez. t-SNE bir görselleştirme aracıdır, öznitelik çıkarıcı değildir.

## 7. Sık Yapılan Hatalar

1. **Küme boyutlarını yorumlamak.** Bölüm 5.3: 10 kat sıkı küme haritada aynı boyutta. Yoğunluk bilgisi perplexity tarafından bilerek siliniyor.
2. **Kümeler arası mesafeleri yorumlamak.** 1'e 5 olan mesafeler 1'e 1 çıktı. "Bu iki küme birbirine daha benzer" demek için t-SNE haritasına değil, orijinal uzaydaki mesafelere bakın.
3. **Küçük kümeleri gerçek sanmak.** Perplexity 2'de 3 küme 63 parçaya bölündü. Bir yapının gerçek olduğunu söylemeden önce birkaç perplexity ve birkaç tohumla tekrarlayın.
4. **Eksenlere anlam yüklemek.** t-SNE'nin eksenleri PCA bileşenleri gibi bir yönü temsil etmez. Dönme ve yansıma serbesttir (Bölüm 5.7).
5. **t-SNE çıktısını bir modele girdi olarak kullanmak.** Yeni veriye uygulanamaz (`transform` yok), stokastiktir ve mesafeleri bozar. Kümeleme gerekiyorsa orijinal ya da PCA uzayında yapın, t-SNE'yi yalnızca göstermek için kullanın.
6. **KL değerini perplexity'ler arasında karşılaştırmak.** Her perplexity farklı bir $P$ demektir (Bölüm 5.5).
7. **Ölçeklemeyi unutmak.** t-SNE Öklid mesafesi kullanır. Birimleri farklı özellikler (gelir ve yaş gibi) standartlaştırılmazsa k-NN notundaki ölçekleme tuzağının aynısı yaşanır.
8. **Az adımla durdurmak.** Erken abartma aşaması bitmeden (250 adım) durdurulan harita sıkışık toplar gösterir. KL'nin yataylaştığını kontrol edin.

## 8. Alıştırma

**Soru.**
(a) Bir noktanın 3 komşusu var ve hepsine eşit uzaklıkta. Hangi $\sigma$ değeri için olursa olsun perplexity kaçtır?
(b) Bir noktanın komşularına uzaklıkları $d = (1, 1, 3)$. $\sigma = 1$ için $p_{\cdot \mid i}$'yi ve perplexity'yi hesaplayın. Hedef perplexity 2.5 ise $\sigma$ büyümeli mi küçülmeli mi?
(c) 2B haritada iki nokta arasındaki uzaklık 1'den 3'e çıkarsa, normalizasyon öncesi benzerlik Gauss çekirdeğinde ($e^{-d^2}$) ve Student-t çekirdeğinde ($(1+d^2)^{-1}$) kaç kat azalır? Bu, kalabalık sorunuyla nasıl ilişkilidir?
(d) $n = 1000$ noktalı bir veri setinde tam (exact) t-SNE her adımda kaç çift benzerlik hesaplar? 1000 adım için toplam ne kadardır?

**Çözüm.**

(a) Tüm uzaklıklar eşitse $p = (1/3, 1/3, 1/3)$, $H = \log_2 3$ ve perplexity **3**. $\sigma$ hiçbir şeyi değiştirmez. İkili arama bu durumda hiçbir $\sigma$ ile 3'ten farklı bir hedefe ulaşamaz, uygulamalar bunu en yakın değerde bırakır.

(b) Paylar $e^{-0.5} = 0.6065$, $0.6065$, $e^{-4.5} = 0.0111$. Toplam 1.2241. $p = (0.4955,\ 0.4955,\ 0.0091)$.
$H = -(2 \cdot 0.4955 \log_2 0.4955 + 0.0091 \log_2 0.0091) = 2 \cdot 0.5020 + 0.0617 = 1.066$ bit, perplexity $2^{1.066} = 2.09$. Hedef 2.5 > 2.09, yani dağılım üçüncü komşuya da kütle vermeli: **$\sigma$ büyümeli**. (Betikteki `sigma_bul(np.array([1., 1., 9.]), 2.5)` ile kontrol edebilirsiniz: $\sigma \approx 1.51$ çıkar.)

(c) Gauss: $e^{-1} / e^{-9} = e^{8} \approx \mathbf{2981}$ kat. Student-t: $(1 + 9)/(1 + 1) = \mathbf{5}$ kat. Gauss çekirdeğinde orta uzaklıktaki bir komşuyu biraz uzağa koymak bile benzerliğini neredeyse sıfıra indirir ve KL'de büyük bir ceza doğurur. Bu yüzden SNE orta uzaklıktaki noktaları yakına sıkıştırır (kalabalık). Student-t ile aynı $q$ değerini çok daha büyük bir mesafede elde etmek mümkündür, kümeler arası boşluk açılabilir.

(d) $n(n-1) = 999\,000 \approx 10^6$ (simetrik olduğu için yarısı yeter: 499 500) çift, 1000 adımda $\approx 10^9$ çift. $n = 100\,000$ için adım başına $10^{10}$ çift: bu yüzden büyük veride Barnes–Hut ($O(n \log n)$) ya da FFT tabanlı yöntemler kullanılır.

**Ek deneme:** Betikteki Bölüm 4 deneyinde B kümesinin standart sapmasını 0.1'den 0.01'e indirin ve perplexity'yi 5 ile 100 arasında değiştirin. Haritada B kümesinin boyutu değişiyor mu? Sonra `P_matrisi`'nde her nokta için aynı sabit $\sigma = 1$ kullanacak şekilde kodu değiştirin (perplexity araması olmadan). B kümesi şimdi nasıl görünüyor, neden?
