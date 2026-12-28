# Matris Ayrıştırma ile Öneri Sistemini Sıfırdan Yazmak: İşbirlikçi Filtreleme, Sapma Terimleri, SGD ve ALS, Boşları 0 Saymanın Bedeli ve Soğuk Başlangıç

> **Bağlantılı olduğu dersler:** Ders 5 – Müşteri segmentasyonu · Ek not 2026-11-24 (PCA), Ek not 2026-11-25 (Ridge ve Lasso), Ek not 2026-11-20 (Gradyan inişi), Ek not 2026-12-21 (Yanlılık–varyans)
> **Seviye:** Orta · **Gereksinim:** Python 3.8+ ve NumPy (Bölüm 4'teki betik tek başına çalışır, ~50 saniye sürer, sürenin çoğu saf Python SGD döngüsüdür)

## 1. Neden Ayrı Bir Not?

Müşteri segmentasyonunda kullanıcıları benzer gruplara ayırmıştık. Öneri sistemleri bir adım öteye gider. Her kullanıcı–ürün çifti için "bu kişi bu ürüne kaç puan verirdi?" sorusunu yanıtlamaya çalışır. Elimizde ise yalnızca küçük bir parça vardır: tipik bir puan matrisinin %1–10'u doludur.

**İşbirlikçi filtreleme (collaborative filtering)** ürün içeriğine (tür, fiyat, açıklama) hiç bakmaz. "Sana benzeyenler bunu sevdi" bilgisini puan matrisinin kendisinden çıkarır. Bunun en yaygın ve en sağlam yolu **matris ayrıştırma (matrix factorization, MF)**: her kullanıcıya ve her ürüne $k$ boyutlu gizli bir vektör verip puanı bunların iç çarpımıyla açıklamak.

Bu notta:

1. Sapmalı (biased) MF modelini kurup kayıp fonksiyonunun gradyanını türetecek, elle bir SGD adımında hatanın 0.710'dan 0.560'a indiğini göreceğiz,
2. Gradyanı $4.5 \cdot 10^{-9}$ göreli farkla sayısal olarak doğrulayacağız,
3. Gürültü tabanı 0.492 olan yapay bir veri setinde genel ortalama (1.076) → sapma modeli (0.891) → MF (0.677) sıralamasını ölçeceğiz,
4. $\lambda = 0$'da eğitim hatası 0.272'ye inerken test hatasının 0.869'a çıktığını, $k$ büyüdükçe neden kötüleşmediğini (düzenlileştirme sayesinde) göreceğiz,
5. Aynı modeli **ALS** (dönüşümlü en küçük kareler) ile 5 turda çözüp SGD ile karşılaştıracağız,
6. Boş hücreleri 0 sayıp klasik SVD uygulamanın test hatasını **3.03**'e fırlattığını göreceğiz,
7. Yeni bir kullanıcının (soğuk başlangıç) 0, 1, 3, … 20 puanla ne kadar iyi tanındığını ölçeceğiz,
8. RMSE dışında asıl iş olan "ilk 10 öneri" kalitesini ölçecek ve popülerliğe göre önermenin (0.051) MF'nin (0.354) çok gerisinde kaldığını göreceğiz.

## 2. Teori

### 2.1 Model: sapmalar + gizli faktörler

$r_{ui}$, $u$ kullanıcısının $i$ ürününe verdiği puan olsun. Sapmalı MF modeli:

$$
\hat r_{ui} = \mu + b_u + b_i + \mathbf p_u^\top \mathbf q_i .
$$

- $\mu$: tüm puanların ortalaması ("ortalama bir puan 3.5'tir"),
- $b_u$: kullanıcı sapması ("bu kişi herkese 0.4 puan cömert davranır"),
- $b_i$: ürün sapması ("bu film genelde 0.6 puan fazla alır"),
- $\mathbf p_u, \mathbf q_i \in \mathbb R^k$: kullanıcının ve ürünün gizli "zevk" vektörleri. Bir boyut "aksiyon sever / aksiyon içerir", bir başkası "uzun film" gibi bir şeye karşılık gelebilir, ama bu anlamları model kendisi bulur ve genelde yorumlanamaz.

Matris biçiminde: $R \approx \mu \mathbf 1 \mathbf 1^\top + \mathbf b_U \mathbf 1^\top + \mathbf 1 \mathbf b_I^\top + P Q^\top$. $P Q^\top$ en fazla $k$ ranklı bir matristir. Model "zevklerin az sayıda ortak etkene indirgenebildiğini" varsayar.

Sapmalar neden ayrı? Puanların değişkenliğinin büyük kısmı etkileşimden değil, "bu kişi cömert", "bu ürün iyi" gibi tek taraflı etkilerden gelir. Bunları $\mathbf p^\top \mathbf q$'ya yüklemek faktörleri boşa harcar. Bölüm 5.2'de sapma modelinin tek başına hatanın büyük kısmını açıkladığını göreceğiz.

### 2.2 Kayıp: yalnızca gözlenen hücreler

$\Omega$ gözlenen $(u, i)$ çiftlerinin kümesi olsun:

$$
L = \frac12 \sum_{(u,i) \in \Omega} \big(r_{ui} - \hat r_{ui}\big)^2 + \frac{\lambda}{2}\Big(\sum_u \lVert \mathbf p_u \rVert^2 + \sum_i \lVert \mathbf q_i \rVert^2 + \sum_u b_u^2 + \sum_i b_i^2\Big).
$$

İki kritik nokta:

1. **Toplam yalnızca $\Omega$ üzerinden.** Boş hücre "0 puan" değil, "bilinmiyor" demektir. Klasik SVD tüm hücreleri kullanmak zorunda olduğu için doğrudan uygulanamaz (Bölüm 5.6).
2. **Düzenlileştirme şart.** Puanı 2 olan bir kullanıcının $k = 20$ boyutlu vektörü 2 denklemle 20 bilinmeyen demektir. $\lambda$ olmadan model eğitim puanlarını ezberler (Bölüm 5.3). Ridge notundaki $\lambda \lVert w \rVert^2$'nin aynısıdır.

$L$, $P$ ve $Q$'ya göre birlikte **dışbükey değildir** ($\mathbf p^\top \mathbf q$ çarpımı yüzünden), ama birini sabitleyince diğerine göre sıradan bir ridge regresyonudur. ALS bu gözleme dayanır.

### 2.3 Gradyan ve SGD güncellemesi

Tek bir gözlem için hata $e_{ui} = r_{ui} - \hat r_{ui}$ olsun. Zincir kuralıyla:

$$
\frac{\partial}{\partial \mathbf p_u} \tfrac12 e_{ui}^2 = -e_{ui}\, \mathbf q_i, \qquad
\frac{\partial}{\partial \mathbf q_i} \tfrac12 e_{ui}^2 = -e_{ui}\, \mathbf p_u, \qquad
\frac{\partial}{\partial b_u} \tfrac12 e_{ui}^2 = -e_{ui}.
$$

Rastgele sırayla her gözlem için (Funk'ın Netflix Prize'da yaygınlaştırdığı güncelleme):

$$
\begin{aligned}
b_u &\leftarrow b_u + \eta\,(e_{ui} - \lambda b_u), \qquad b_i \leftarrow b_i + \eta\,(e_{ui} - \lambda b_i),\\
\mathbf p_u &\leftarrow \mathbf p_u + \eta\,(e_{ui}\, \mathbf q_i - \lambda \mathbf p_u), \qquad
\mathbf q_i \leftarrow \mathbf q_i + \eta\,(e_{ui}\, \mathbf p_u - \lambda \mathbf q_i).
\end{aligned}
$$

Dikkat: $\mathbf q_i$ güncellemesinde $\mathbf p_u$'nun **eski** değeri kullanılmalı (kodda `pu = P[uu].copy()`).

**$\lambda$'nın ölçeği:** SGD'de ceza her gözlemde bir kez uygulanır. Yani 30 puanı olan bir kullanıcının vektörü bir epokta 30 kez küçültülür. Bu, toplam kayıpta $\lambda_{\text{SGD}} \cdot n_u$ kadar bir cezaya denk gelir (ALS-WR'deki "ağırlıklı $\lambda$"). Bu yüzden SGD'de iyi olan $\lambda = 0.1$ ile ALS'de iyi olan $\lambda \approx 1$–$5$ aynı büyüklükte cezalardır. Kütüphaneler arasında $\lambda$ değerleri doğrudan taşınamaz.

### 2.4 ALS: dönüşümlü kapalı çözüm

$Q$ ve $\mathbf b_I$ sabitken $u$ kullanıcısının parametreleri $\mathbf w_u = [\mathbf p_u;\, b_u]$, özellikleri $\mathbf x_i = [\mathbf q_i;\, 1]$ ve hedefi $y_{ui} = r_{ui} - \mu - b_i$ olan bir ridge regresyonudur:

$$
\mathbf w_u = \big(X_u^\top X_u + \lambda I\big)^{-1} X_u^\top \mathbf y_u ,
$$

burada $X_u$, $u$'nun puanladığı ürünlerin $\mathbf x_i$ satırlarıdır. Sonra $P$ sabitlenip aynı şey ürünler için yapılır. Her adım $L$'yi kesinlikle azaltır (ya da korur), bu yüzden ALS öğrenme oranı gerektirmez ve birkaç turda durur. Ayrıca her kullanıcının çözümü diğerlerinden bağımsızdır: kolayca paralelleşir (Spark MLlib'in seçimi bu yüzden ALS'dir).

### 2.5 Soğuk başlangıç

Hiç puanı olmayan yeni bir kullanıcı için $X_u$ boştur. Ridge çözümü $\mathbf w_u = 0$ verir ve tahmin $\mu + b_i$'ye, yani "herkesin sevdiği"ne düşer. Birkaç puan geldikçe ALS adımı (Bölüm 2.4) **modeli yeniden eğitmeden** yalnızca o kullanıcının vektörünü çözer. Buna "fold-in" denir.

## 3. Elle Bir SGD Adımı

$\mu = 3.0$, $b_u = 0.5$, $b_i = -0.2$, $\mathbf p_u = (0.1,\ 0.3)$, $\mathbf q_i = (0.2,\ -0.1)$, gerçek puan $r_{ui} = 4$, $\eta = 0.1$, $\lambda = 0.1$.

1. **Tahmin:** $\mathbf p_u^\top \mathbf q_i = 0.02 - 0.03 = -0.01$, $\hat r = 3.0 + 0.5 - 0.2 - 0.01 = 3.29$.
2. **Hata:** $e = 4 - 3.29 = 0.71$.
3. **Sapmalar:** $b_u \leftarrow 0.5 + 0.1(0.71 - 0.05) = 0.566$, $b_i \leftarrow -0.2 + 0.1(0.71 + 0.02) = -0.127$.
4. **Faktörler** (eski $\mathbf p_u$ ile):
   - $\mathbf p_u \leftarrow (0.1 + 0.1(0.142 - 0.01),\ 0.3 + 0.1(-0.071 - 0.03)) = (0.1132,\ 0.2899)$
   - $\mathbf q_i \leftarrow (0.2 + 0.1(0.071 - 0.02),\ -0.1 + 0.1(0.213 + 0.01)) = (0.2051,\ -0.0777)$
5. **Yeni tahmin:** $3.0 + 0.566 - 0.127 + (0.1132 \cdot 0.2051 + 0.2899 \cdot (-0.0777)) = 3.4397$, yeni hata **0.560**.

Adımın büyük kısmını sapmalar yaptı (+0.139), faktörlerin katkısı küçük (+0.011). Bu, eğitimin ilk evrelerinde de böyledir: model önce sapmaları öğrenir, sonra etkileşimleri (Bölüm 5.4'teki SGD platosu).

## 4. Kod

Betik yapay bir veri üretir: 500 kullanıcı, 300 ürün, gerçek rank 4, kullanıcı ve ürün sapmaları, $\sigma = 0.5$ gürültü. Ürünler Pareto dağılımına göre popülerdir, yani bazı ürünler çok, çoğu az puan alır (gerçek sistemlerdeki "uzun kuyruk"). Gerçek, gürültüsüz zevk matrisi `R_tam` elimizde olduğu için hem gürültü tabanını hem de "gerçek ilk 10"u biliyoruz.

```python
import numpy as np
import time

t0 = time.time()

# ---------------------------------------------------------------
# 0) Yapay veri: gerçek puan = μ + b_u + b_i + p_u·q_i + gürültü
# ---------------------------------------------------------------
def veri_uret(n_u=500, n_i=300, k_gercek=4, yogunluk=0.10, sigma=0.5, seed=0):
    rng = np.random.default_rng(seed)
    mu = 3.5
    bu = rng.normal(0, 0.4, n_u)
    bi = rng.normal(0, 0.5, n_i)
    P = rng.normal(0, 0.6, (n_u, k_gercek))
    Q = rng.normal(0, 0.6, (n_i, k_gercek))
    R_tam = mu + bu[:, None] + bi[None, :] + P @ Q.T          # gürültüsüz "gerçek zevk"
    # Popüler ürünler daha çok puanlanır (gerçekçi seyreklik)
    pop = rng.pareto(1.5, n_i) + 0.2
    pop = pop / pop.mean()
    olas = np.clip(yogunluk * pop[None, :] * np.ones((n_u, 1)), 0, 0.9)
    maske = rng.random((n_u, n_i)) < olas
    for u in range(n_u):                                     # herkesin en az 3 puanı olsun
        if maske[u].sum() < 3:
            maske[u, rng.choice(n_i, 3, replace=False)] = True
    u_idx, i_idx = np.nonzero(maske)
    r = R_tam[u_idx, i_idx] + rng.normal(0, sigma, len(u_idx))
    return u_idx, i_idx, r, R_tam


def bol(u, i, r, oran=0.2, seed=1):
    rng = np.random.default_rng(seed)
    test = rng.random(len(r)) < oran
    return (u[~test], i[~test], r[~test]), (u[test], i[test], r[test])


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ---------------------------------------------------------------
# 1) Taban çizgileri
# ---------------------------------------------------------------
def sapma_modeli(u, i, r, n_u, n_i, lam=5.0, tur=10):
    """r ≈ μ + b_u + b_i, düzenlileştirilmiş, dönüşümlü kapalı çözüm."""
    mu = r.mean()
    bu = np.zeros(n_u); bi = np.zeros(n_i)
    for _ in range(tur):
        res = r - mu - bi[i]
        bu = np.bincount(u, res, n_u) / np.maximum(np.bincount(u, minlength=n_u) + lam, 1e-12)
        res = r - mu - bu[u]
        bi = np.bincount(i, res, n_i) / np.maximum(np.bincount(i, minlength=n_i) + lam, 1e-12)
    return mu, bu, bi


# ---------------------------------------------------------------
# 2) Kayıp ve gradyan (gradyan kontrolü için)
# ---------------------------------------------------------------
def kayip(params, u, i, r, lam):
    mu, bu, bi, P, Q = params
    tah = mu + bu[u] + bi[i] + np.sum(P[u] * Q[i], 1)
    e = r - tah
    return 0.5 * np.sum(e ** 2) + 0.5 * lam * (np.sum(P ** 2) + np.sum(Q ** 2) + np.sum(bu ** 2) + np.sum(bi ** 2))


def gradyan(params, u, i, r, lam):
    mu, bu, bi, P, Q = params
    tah = mu + bu[u] + bi[i] + np.sum(P[u] * Q[i], 1)
    e = r - tah
    gbu = -np.bincount(u, e, len(bu)) + lam * bu
    gbi = -np.bincount(i, e, len(bi)) + lam * bi
    gP = lam * P.copy(); gQ = lam * Q.copy()
    np.add.at(gP, u, -e[:, None] * Q[i])
    np.add.at(gQ, i, -e[:, None] * P[u])
    return gbu, gbi, gP, gQ


# ---------------------------------------------------------------
# 3) SGD ile matris ayrıştırma (Funk SVD / biased MF)
# ---------------------------------------------------------------
def mf_sgd(tr, n_u, n_i, k=4, lam=0.05, lr=0.02, epok=60, seed=0, te=None, sapma=True, init=0.1):
    u, i, r = tr
    rng = np.random.default_rng(seed)
    mu = r.mean() if sapma else 0.0
    bu = np.zeros(n_u); bi = np.zeros(n_i)
    P = rng.normal(0, init, (n_u, k)); Q = rng.normal(0, init, (n_i, k))
    gecmis = []
    for ep in range(epok):
        for t in rng.permutation(len(r)):
            uu, ii = u[t], i[t]
            pu = P[uu].copy()
            e = r[t] - (mu + bu[uu] + bi[ii] + pu @ Q[ii])
            if sapma:
                bu[uu] += lr * (e - lam * bu[uu])
                bi[ii] += lr * (e - lam * bi[ii])
            P[uu] += lr * (e * Q[ii] - lam * pu)
            Q[ii] += lr * (e * pu - lam * Q[ii])
        if te is not None:
            gecmis.append((rmse(tahmin((mu, bu, bi, P, Q), tr[0], tr[1]), tr[2]),
                           rmse(tahmin((mu, bu, bi, P, Q), te[0], te[1]), te[2])))
    return (mu, bu, bi, P, Q), gecmis


def tahmin(params, u, i):
    mu, bu, bi, P, Q = params
    return mu + bu[u] + bi[i] + np.sum(P[u] * Q[i], 1)


# ---------------------------------------------------------------
# 4) ALS (dönüşümlü en küçük kareler), sapmalı sürüm
# ---------------------------------------------------------------
def mf_als(tr, n_u, n_i, k=4, lam=5.0, tur=15, seed=0, te=None):
    """Her kullanıcı için [p_u, b_u] satırı ridge ile kapalı biçimde çözülür,
    sonra her ürün için [q_i, b_i]. lam burada toplam kayıptaki λ'dır."""
    u, i, r = tr
    rng = np.random.default_rng(seed)
    mu = r.mean()
    bu = np.zeros(n_u); bi = np.zeros(n_i)
    P = rng.normal(0, 0.1, (n_u, k)); Q = rng.normal(0, 0.1, (n_i, k))
    kul_listesi = [np.nonzero(u == a)[0] for a in range(n_u)]
    urun_listesi = [np.nonzero(i == b)[0] for b in range(n_i)]
    I = np.eye(k + 1)
    gecmis = []
    for _ in range(tur):
        for a in range(n_u):
            idx = kul_listesi[a]
            X = np.hstack([Q[i[idx]], np.ones((len(idx), 1))])   # özellik: [q_i, 1]
            y = r[idx] - mu - bi[i[idx]]
            w = np.linalg.solve(X.T @ X + lam * I, X.T @ y)
            P[a], bu[a] = w[:k], w[k]
        for b in range(n_i):
            idx = urun_listesi[b]
            if len(idx) == 0:
                Q[b] = 0; bi[b] = 0; continue
            X = np.hstack([P[u[idx]], np.ones((len(idx), 1))])
            y = r[idx] - mu - bu[u[idx]]
            w = np.linalg.solve(X.T @ X + lam * I, X.T @ y)
            Q[b], bi[b] = w[:k], w[k]
        if te is not None:
            pr = (mu, bu, bi, P, Q)
            gecmis.append((rmse(tahmin(pr, tr[0], tr[1]), tr[2]), rmse(tahmin(pr, te[0], te[1]), te[2])))
    return (mu, bu, bi, P, Q), gecmis


# ===============================================================
print("=" * 64)
print("A) Elle bir SGD adımı")
mu, bu_, bi_ = 3.0, 0.5, -0.2
pu = np.array([0.1, 0.3]); qi = np.array([0.2, -0.1])
r_ui, lr, lam = 4.0, 0.1, 0.1
tah = mu + bu_ + bi_ + pu @ qi
e = r_ui - tah
print(f"tahmin = {tah:.4f}, hata e = {e:.4f}")
bu_n = bu_ + lr * (e - lam * bu_)
bi_n = bi_ + lr * (e - lam * bi_)
pu_n = pu + lr * (e * qi - lam * pu)
qi_n = qi + lr * (e * pu - lam * qi)
print("b_u ->", round(bu_n, 4), " b_i ->", round(bi_n, 4))
print("p_u ->", np.round(pu_n, 4), " q_i ->", np.round(qi_n, 4))
tah2 = mu + bu_n + bi_n + pu_n @ qi_n
print(f"yeni tahmin = {tah2:.4f}, yeni hata = {r_ui - tah2:.4f}")

# ===============================================================
print("=" * 64)
print("B) Gradyan kontrolü")
rng = np.random.default_rng(5)
nu, ni, kk = 6, 5, 3
uu = rng.integers(0, nu, 20); ii = rng.integers(0, ni, 20); rr = rng.normal(3, 1, 20)
par = [2.9, rng.normal(0, .3, nu), rng.normal(0, .3, ni), rng.normal(0, .5, (nu, kk)), rng.normal(0, .5, (ni, kk))]
g = gradyan(par, uu, ii, rr, 0.3)
eps = 1e-6
en_buyuk = 0.0
for j, arr in enumerate(par[1:]):
    it = np.nditer(arr, flags=["multi_index"])
    for _ in it:
        ix = it.multi_index
        old = arr[ix]
        arr[ix] = old + eps; lp = kayip(par, uu, ii, rr, 0.3)
        arr[ix] = old - eps; lm = kayip(par, uu, ii, rr, 0.3)
        arr[ix] = old
        num = (lp - lm) / (2 * eps)
        en_buyuk = max(en_buyuk, abs(num - g[j][ix]) / max(1e-8, abs(num) + abs(g[j][ix])))
print(f"en büyük göreli fark = {en_buyuk:.1e}")

# ===============================================================
u, i, r, R_tam = veri_uret()
n_u, n_i = R_tam.shape
tr, te = bol(u, i, r)
print("=" * 64)
print(f"Veri: {n_u} kullanıcı × {n_i} ürün, {len(r)} puan (doluluk %{100*len(r)/(n_u*n_i):.1f}), "
      f"eğitim {len(tr[2])}, test {len(te[2])}")
print(f"Gürültü tabanı: gerçek zevk R_tam ile test RMSE = {rmse(R_tam[te[0], te[1]], te[2]):.3f}")

print("=" * 64)
print("C) Taban çizgileri (test RMSE)")
mu_g = tr[2].mean()
print(f"genel ortalama μ          : {rmse(np.full(len(te[2]), mu_g), te[2]):.3f}")
for lam_b in [0.0, 5.0]:
    m, b1, b2 = sapma_modeli(*tr, n_u, n_i, lam=lam_b)
    print(f"μ + b_u + b_i (λ={lam_b:>3})   : {rmse(m + b1[te[0]] + b2[te[1]], te[2]):.3f}")

print("=" * 64)
print("D) SGD ile MF: λ taraması (k=10, 60 epok)")
for lam_s in [0.0, 0.02, 0.1, 0.3]:
    pr, h = mf_sgd(tr, n_u, n_i, k=10, lam=lam_s, lr=0.02, epok=60, te=te)
    en_iyi = int(np.argmin([x[1] for x in h]))
    print(f"λ={lam_s:<5} eğitim {h[-1][0]:.3f}  test {h[-1][1]:.3f}   (en iyi test {h[en_iyi][1]:.3f} @ epok {en_iyi+1})")

print("=" * 64)
print("E) k (gizli boyut) taraması (λ=0.1, 60 epok)")
for kk in [1, 2, 4, 8, 20, 50]:
    pr, h = mf_sgd(tr, n_u, n_i, k=kk, lam=0.1, lr=0.02, epok=60, te=te)
    print(f"k={kk:<3} eğitim {h[-1][0]:.3f}  test {h[-1][1]:.3f}")

print("=" * 64)
print("F) ALS (k=4, λ=5) ve yakınsama")
pr_als, h_als = mf_als(tr, n_u, n_i, k=4, lam=5.0, tur=15, te=te)
for t in [0, 1, 2, 4, 9, 14]:
    print(f"tur {t+1:>2}: eğitim {h_als[t][0]:.3f} test {h_als[t][1]:.3f}")
pr_sgd, h_sgd = mf_sgd(tr, n_u, n_i, k=4, lam=0.1, lr=0.02, epok=60, te=te)
print(f"SGD (k=4, λ=0.1, lr=0.02, 60 epok): test {h_sgd[-1][1]:.3f}")
for t in [0, 4, 9, 29, 59]:
    print(f"   SGD epok {t+1:>2}: test {h_sgd[t][1]:.3f}")
print("ALS λ taraması (k=4, 15 tur):")
for lam_a in [0.1, 1.0, 5.0, 20.0, 100.0]:
    _, h = mf_als(tr, n_u, n_i, k=4, lam=lam_a, tur=15, te=te)
    print(f"   λ={lam_a:<6} eğitim {h[-1][0]:.3f} test {h[-1][1]:.3f}")

print("=" * 64)
print("G) Boşları 0 saymak: dolgulu SVD vs MF")
R0 = np.zeros((n_u, n_i)); R0[tr[0], tr[1]] = tr[2]
for kk in [4, 20]:
    U, s, Vt = np.linalg.svd(R0, full_matrices=False)
    Rk = (U[:, :kk] * s[:kk]) @ Vt[:kk]
    print(f"0 dolgulu SVD k={kk:<2}: test {rmse(Rk[te[0], te[1]], te[2]):.3f}")
m, b1, b2 = sapma_modeli(*tr, n_u, n_i, lam=5.0)
Rb = m + b1[:, None] + b2[None, :]
Rf = Rb.copy(); Rf[tr[0], tr[1]] = tr[2]
res = Rf - Rb
U, s, Vt = np.linalg.svd(res, full_matrices=False)
for kk in [4, 20]:
    Rk = Rb + (U[:, :kk] * s[:kk]) @ Vt[:kk]
    print(f"sapma dolgulu SVD k={kk:<2}: test {rmse(Rk[te[0], te[1]], te[2]):.3f}")
print(f"ALS MF k=4             : test {h_als[-1][1]:.3f}")

print("=" * 64)
print("H) Soğuk başlangıç: yeni kullanıcının puan sayısına göre hata")
# 40 test kullanıcısının tüm eğitim puanlarını çıkar, n tanesini geri ver
rng = np.random.default_rng(3)
yeni = np.argsort(-np.bincount(u, minlength=n_u))[:40]          # en çok puanı olan 40 kullanıcı
yeni_mask = np.isin(u, yeni)
# Bu kullanıcıların değerlendirme puanları: her birinin 10 puanı ayrılır
deg_idx, ver_havuz = [], {}
for a in yeni:
    idx = rng.permutation(np.nonzero(u == a)[0])
    deg_idx.extend(idx[:10]); ver_havuz[a] = idx[10:]
deg_idx = np.array(deg_idx)
taban = (u[~yeni_mask], i[~yeni_mask], r[~yeni_mask])
prb, _ = mf_als(taban, n_u, n_i, k=4, lam=5.0, tur=15)
mu0, bu0, bi0, P0, Q0 = prb
for n_ver in [0, 1, 3, 5, 10, 20]:
    P1 = P0.copy(); bu1 = bu0.copy()
    for a in yeni:
        idx = ver_havuz[a][:n_ver]
        if len(idx) == 0:
            P1[a] = 0; bu1[a] = 0; continue
        X = np.hstack([Q0[i[idx]], np.ones((len(idx), 1))])
        y = r[idx] - mu0 - bi0[i[idx]]
        w = np.linalg.solve(X.T @ X + 5.0 * np.eye(5), X.T @ y)
        P1[a], bu1[a] = w[:4], w[4]
    e_mf = rmse(tahmin((mu0, bu1, bi0, P1, Q0), u[deg_idx], i[deg_idx]), r[deg_idx])
    e_pop = rmse(mu0 + bi0[i[deg_idx]], r[deg_idx])
    print(f"{n_ver:>2} puan: MF {e_mf:.3f}   (yalnız ürün sapması {e_pop:.3f})")

print("=" * 64)
print("I) Öneri kalitesi: görülmemiş ürünlerde gerçek ilk-10'u yakalama")
mu_, bu_a, bi_a, P_a, Q_a = pr_als
Rh = mu_ + bu_a[:, None] + bi_a[None, :] + P_a @ Q_a.T
gorulen = np.zeros((n_u, n_i), bool); gorulen[tr[0], tr[1]] = True
def isabet(skor):
    s = []
    for a in range(n_u):
        aday = np.nonzero(~gorulen[a])[0]
        gercek = set(aday[np.argsort(-R_tam[a, aday])[:10]])
        oner = aday[np.argsort(-skor[a, aday])[:10]]
        s.append(len(gercek & set(oner)) / 10)
    return np.mean(s)
print(f"rastgele          : {isabet(np.random.default_rng(0).random((n_u, n_i))):.3f}")
print(f"popülerlik (sayı) : {isabet(np.tile(np.bincount(tr[1], minlength=n_i), (n_u, 1)).astype(float)):.3f}")
print(f"μ + b_i           : {isabet(np.tile(bi_a, (n_u, 1))):.3f}")
print(f"MF (ALS k=4)      : {isabet(Rh):.3f}")

print(f"\nToplam süre: {time.time()-t0:.1f} sn")
```

Çıktı (NumPy 2.x, ~48 saniye):

```
================================================================
A) Elle bir SGD adımı
tahmin = 3.2900, hata e = 0.7100
b_u -> 0.566  b_i -> -0.127
p_u -> [0.1132 0.2899]  q_i -> [ 0.2051 -0.0777]
yeni tahmin = 3.4397, yeni hata = 0.5603
================================================================
B) Gradyan kontrolü
en büyük göreli fark = 4.5e-09
================================================================
Veri: 500 kullanıcı × 300 ürün, 12658 puan (doluluk %8.4), eğitim 10135, test 2523
Gürültü tabanı: gerçek zevk R_tam ile test RMSE = 0.492
================================================================
C) Taban çizgileri (test RMSE)
genel ortalama μ          : 1.076
μ + b_u + b_i (λ=0.0)   : 0.905
μ + b_u + b_i (λ=5.0)   : 0.891
================================================================
D) SGD ile MF: λ taraması (k=10, 60 epok)
λ=0.0   eğitim 0.272  test 0.869   (en iyi test 0.800 @ epok 20)
λ=0.02  eğitim 0.296  test 0.777   (en iyi test 0.761 @ epok 33)
λ=0.1   eğitim 0.431  test 0.699   (en iyi test 0.699 @ epok 60)
λ=0.3   eğitim 0.763  test 0.857   (en iyi test 0.857 @ epok 60)
================================================================
E) k (gizli boyut) taraması (λ=0.1, 60 epok)
k=1   eğitim 0.739  test 0.858
k=2   eğitim 0.635  test 0.790
k=4   eğitim 0.488  test 0.677
k=8   eğitim 0.440  test 0.685
k=20  eğitim 0.400  test 0.695
k=50  eğitim 0.369  test 0.710
================================================================
F) ALS (k=4, λ=5) ve yakınsama
tur  1: eğitim 0.810 test 0.892
tur  2: eğitim 0.686 test 0.825
tur  3: eğitim 0.620 test 0.770
tur  5: eğitim 0.567 test 0.714
tur 10: eğitim 0.559 test 0.705
tur 15: eğitim 0.559 test 0.705
SGD (k=4, λ=0.1, lr=0.02, 60 epok): test 0.677
   SGD epok  1: test 0.931
   SGD epok  5: test 0.893
   SGD epok 10: test 0.892
   SGD epok 30: test 0.778
   SGD epok 60: test 0.677
ALS λ taraması (k=4, 15 tur):
   λ=0.1    eğitim 0.429 test 0.838
   λ=1.0    eğitim 0.451 test 0.722
   λ=5.0    eğitim 0.559 test 0.705
   λ=20.0   eğitim 0.865 test 0.905
   λ=100.0  eğitim 0.957 test 0.976
================================================================
G) Boşları 0 saymak: dolgulu SVD vs MF
0 dolgulu SVD k=4 : test 3.034
0 dolgulu SVD k=20: test 3.358
sapma dolgulu SVD k=4 : test 0.830
sapma dolgulu SVD k=20: test 0.873
ALS MF k=4             : test 0.705
================================================================
H) Soğuk başlangıç: yeni kullanıcının puan sayısına göre hata
 0 puan: MF 0.954   (yalnız ürün sapması 0.954)
 1 puan: MF 0.918   (yalnız ürün sapması 0.954)
 3 puan: MF 0.883   (yalnız ürün sapması 0.954)
 5 puan: MF 0.838   (yalnız ürün sapması 0.954)
10 puan: MF 0.741   (yalnız ürün sapması 0.954)
20 puan: MF 0.683   (yalnız ürün sapması 0.954)
================================================================
I) Öneri kalitesi: görülmemiş ürünlerde gerçek ilk-10'u yakalama
rastgele          : 0.035
popülerlik (sayı) : 0.051
μ + b_i           : 0.168
MF (ALS k=4)      : 0.354

Toplam süre: 48.0 sn
```

## 5. Sonuçlar

### 5.1 Gradyan doğru

Sayısal (merkezi fark) ve analitik gradyanlar arasındaki en büyük göreli fark $4.5 \cdot 10^{-9}$. `np.add.at` kullanımı önemli: aynı kullanıcı bir yığında birden çok kez geçtiğinde `gP[u] -= ...` yazmak tekrar eden indekslerde yalnızca **son** katkıyı tutar, gradyan sessizce yanlış çıkar.

### 5.2 Taban çizgileri: sapmalar işin yarısını yapar

| Model | Test RMSE | Gürültü tabanının üstündeki hata |
|---|---|---|
| Genel ortalama $\mu$ | 1.076 | 0.584 |
| $\mu + b_u + b_i$ | 0.891 | 0.399 |
| MF, SGD ($k = 4$, $\lambda = 0.1$) | **0.677** | 0.185 |
| (Gürültü tabanı, gerçek `R_tam`) | 0.492 | 0 |

Hiçbir model 0.492'nin altına inemez: o kısım puanlardaki saf gürültüdür. Sapma modeli tek başına "aşılabilir" hatanın üçte birini götürüyor. Gerçek veri setlerinde (MovieLens gibi) bu pay daha da büyüktür. Yeni bir öneri modelini her zaman $\mu + b_u + b_i$ ile kıyaslayın: onu geçemiyorsa bir şey yanlıştır.

### 5.3 Düzenlileştirme: ezberleme ve erken durdurma

$k = 10$ sabit, $\lambda$ değişiyor:

| $\lambda$ | Eğitim | Test (60. epok) | En iyi test |
|---|---|---|---|
| 0 | **0.272** | 0.869 | 0.800 (epok 20) |
| 0.02 | 0.296 | 0.777 | 0.761 (epok 33) |
| 0.1 | 0.431 | **0.699** | 0.699 (epok 60) |
| 0.3 | 0.763 | 0.857 | 0.857 |

- $\lambda = 0$'da eğitim hatası gürültü tabanının (0.49) bile **altına** iniyor: model gürültüyü ezberliyor. Test hatası 20. epoktan sonra artıyor, yani düzenlileştirmesiz MF ancak erken durdurmayla kullanılabilir.
- $\lambda = 0.3$ ise modeli fazla kısıtlıyor: eğitim hatası 0.763'te kalıyor, test hatası (0.857) sapma modelinden (0.891) ancak biraz iyi.
- Yanlılık–varyans notundaki U eğrisinin aynısı. Eğitim hatası düşük diye model iyi değildir.

### 5.4 Gizli boyut $k$

| $k$ | 1 | 2 | **4** | 8 | 20 | 50 |
|---|---|---|---|---|---|---|
| Eğitim | 0.739 | 0.635 | 0.488 | 0.440 | 0.400 | 0.369 |
| Test | 0.858 | 0.790 | **0.677** | 0.685 | 0.695 | 0.710 |

En iyi test hatası gerçek rank olan $k = 4$'te. Ama asıl dikkat çekici olan $k = 50$'nin bile felaket olmaması (0.710): her kullanıcının ortalama 20 eğitim puanı varken 50 boyutlu vektör, $\lambda$ olmasa tamamen ezberlerdi. $\lambda$ fazla boyutları sıfıra yakın tuttuğu için pratikte $k$'yı "biraz fazla" seçmek "az" seçmekten daha güvenlidir. $k = 1$ ve $2$'de ise model gerçek yapıyı taşıyamıyor (eksik öğrenme).

### 5.5 ALS ve SGD

| Tur / epok | 1 | 3 | 5 | 10 | 15 |
|---|---|---|---|---|---|
| ALS test | 0.892 | 0.770 | 0.714 | 0.705 | 0.705 |

| Epok | 1 | 5 | 10 | 30 | 60 |
|---|---|---|---|---|---|
| SGD test | 0.931 | 0.893 | 0.892 | 0.778 | 0.677 |

- **ALS 5 turda yakınsıyor**, öğrenme oranı yok. Her tur yalnızca $500 + 300$ tane $5 \times 5$ doğrusal sistem.
- **SGD ilk 10 epokta sapma modelinde (≈0.89) takılıyor.** Faktörler küçük başlatıldığı için ($\sigma = 0.1$) $\mathbf p^\top \mathbf q$ ve gradyanları başta neredeyse sıfır. Sapmalar hızla öğreniliyor, faktörler ancak simetri yavaş yavaş kırıldıktan sonra büyüyor (ağırlık başlatma notundaki küçük başlatma etkisi). Öğrenme oranı ve başlatma ölçeği SGD'de ayarlanması gereken iki ek hiperparametredir.
- Bu deneyde SGD sonunda daha iyi bir test hatasına ulaştı (0.677 vs 0.705). Bunun nedeni büyük ölçüde $\lambda$'nın ölçeği (Bölüm 2.3): SGD'nin ceza başına güncellemesi çok puanlı kullanıcıları daha çok küçültüyor. ALS'de en iyi $\lambda$ ise 1–5 aralığında (0.722, 0.705): $\lambda = 0.1$'de 0.838'e ezberliyor, $\lambda = 20$'de 0.905'e kısılıyor.

### 5.6 Boşları 0 saymak

| Yöntem | Test RMSE |
|---|---|
| Boşları 0 doldurup SVD, $k = 4$ | **3.034** |
| Boşları 0 doldurup SVD, $k = 20$ | 3.358 |
| Boşları sapma modeliyle doldurup artıklara SVD, $k = 4$ | 0.830 |
| MF (ALS), $k = 4$ | **0.705** |

Matrisin %92'si sıfır olunca SVD'nin en iyi düşük ranklı yaklaşımı "neredeyse her şey 0"dır. Model 4 yıldızlık bir filme ~1 puan tahmin ediyor. $k$ artınca durum düzelmiyor, kötüleşiyor (3.36), çünkü model sıfırları daha iyi taklit ediyor. Boşları sapma modeliyle doldurmak bu felaketi önler (0.830) ama yine de gözlenmemiş hücreleri "gerçekmiş gibi" kullandığı için gizli yapıyı sulandırır. Doğru çözüm kaybı yalnızca $\Omega$ üzerinden yazmaktır. Bu, PCA/SVD'nin doğrudan bir öneri modeli olmamasının nedenidir.

### 5.7 Soğuk başlangıç

En çok puanı olan 40 kullanıcının tüm puanları eğitimden çıkarıldı, model geri kalanlarla eğitildi. Sonra her birine $n$ puan geri verilip yalnızca kendi vektörü ALS adımıyla çözüldü (fold-in). Değerlendirme, her kullanıcının ayrılmış 10 puanında:

| Verilen puan sayısı | 0 | 1 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| MF test RMSE | 0.954 | 0.918 | 0.883 | 0.838 | 0.741 | **0.683** |

- 0 puanda MF tam olarak $\mu + b_i$'ye eşit (0.954): yeni kullanıcı için "en iyi bilinen ürünleri öner"den başka yapılacak bir şey yok.
- İlk birkaç puan en çok sapmayı ($b_u$) düzeltiyor. 10 puandan sonra zevk vektörü de anlamlı hale geliyor.
- Bu yüzden gerçek sistemler kayıt sırasında "beğendiğiniz 5–10 şeyi seçin" der. Model **yeniden eğitilmeden** yalnızca bir $5 \times 5$ sistemle yeni kullanıcı modele eklendi.
- Yeni **ürün** için de durum simetriktir: hiç puanı yoksa $\mathbf q_i = 0$. Bu açığı kapatmak için içerik özellikleri (tür, açıklama) gereken hibrit modeller kullanılır.

### 5.8 Asıl iş: ilk 10 öneri

RMSE bir puan tahmini ölçüsüdür, ama kullanıcı yalnızca listenin başını görür. Her kullanıcı için **henüz puanlamadığı** ürünler arasından, gerçek zevk matrisine göre en iyi 10 ürünün kaçının önerilen 10'da olduğunu ölçtük (isabet@10):

| Öneri yöntemi | İsabet@10 |
|---|---|
| Rastgele | 0.035 |
| En çok puanlananlar (popülerlik) | 0.051 |
| En yüksek ürün sapması ($\mu + b_i$) | 0.168 |
| MF (ALS, $k = 4$) | **0.354** |

- **Popülerlik neredeyse rastgele kadar kötü.** Bir ürünün çok puanlanması (Pareto yayılımı) ile iyi olması bu veride bağımsız. Gerçek hayatta ilişkili olsalar da "en çok satanlar" listesi kişiselleştirme değildir.
- $\mu + b_i$ herkese aynı listeyi veriyor. Kişiye özgü $\mathbf p_u^\top \mathbf q_i$ terimi isabeti iki katına çıkarıyor.
- Sıralamada $\mu$ ve $b_u$ hiçbir şeyi değiştirmez (kullanıcı için sabittir). Bu yüzden RMSE'yi en çok iyileştiren terimler sıralamaya hiç katkı yapmayabilir. Öneri sistemlerini RMSE ile değil, precision@k, recall@k, NDCG gibi sıralama metrikleriyle değerlendirin.

## 6. Kütüphanelerde Karşılığı

```python
# Surprise: Funk SVD (Bölüm 2.3'teki SGD'nin aynısı)
from surprise import SVD, Dataset, Reader
from surprise.model_selection import cross_validate
data = Dataset.load_from_df(df[["kullanici", "urun", "puan"]], Reader(rating_scale=(1, 5)))
algo = SVD(n_factors=4, reg_all=0.1, lr_all=0.02, n_epochs=60, biased=True)
cross_validate(algo, data, measures=["RMSE"], cv=5)

# PySpark: ALS
from pyspark.ml.recommendation import ALS
als = ALS(rank=4, regParam=0.1, maxIter=15, userCol="kullanici", itemCol="urun",
          ratingCol="puan", coldStartStrategy="drop")
```

- `surprise.SVD` adına rağmen SVD hesaplamaz, Bölüm 2.3'teki SGD'yi çalıştırır. `reg_all` SGD ölçeğindeki $\lambda$'dır.
- Spark ALS'de `regParam` her kullanıcının puan sayısıyla çarpılır (ALS-WR). Bu yüzden değeri betikteki ALS'nin $\lambda$'sından ~$n_u$ kat küçüktür.
- `coldStartStrategy="drop"` eğitimde görülmemiş kullanıcı/ürünler için NaN üreten satırları değerlendirmeden atar. Atılmazsa RMSE NaN çıkar.
- Tıklama, izleme, satın alma gibi **örtük** (implicit) geri bildirimde "puan" yoktur, yalnızca "etkileşim var/yok" vardır. Orada boş hücreler negatif ama düşük güvenli örnek olarak kullanılır: Spark'ta `implicitPrefs=True`, ayrıca `implicit` kütüphanesi ve BPR kaybı. Bölüm 5.6'daki "boşları 0 sayma" uyarısı açık (explicit) puanlar içindir.
- `sklearn.decomposition.TruncatedSVD` ve `NMF` boşları 0 kabul eder, yani açık puanlı öneri için doğrudan uygun değildir.

## 7. Sık Yapılan Hatalar

1. **Boş hücreleri 0 saymak.** Bölüm 5.6: test RMSE 0.705 yerine 3.03.
2. **Düzenlileştirmeyi kapatmak.** Eğitim hatası gürültünün altına iner, test hatası artar (Bölüm 5.3).
3. **Sapma terimlerini unutmak.** Faktörler "bu kişi cömert" bilgisini taşımakla meşgul olur. Yeni modeli her zaman $\mu + b_u + b_i$ ile kıyaslayın.
4. **Test kümesini rastgele bölmek ve bunu yeterli saymak.** Rastgele bölmede test puanlarının kullanıcıları ve ürünleri eğitimde de vardır. Gerçekte gelecekteki puanları tahmin edersiniz: zamana göre bölmek (geçmişle eğit, sonraki haftayı test et) daha dürüst sonuç verir. Veri sızıntısı notundaki ilkenin aynısı.
5. **Yalnızca RMSE'ye bakmak.** Kullanıcı listeyi görür, puanı görmez (Bölüm 5.8).
6. **$\mathbf q_i$ güncellemesinde yeni $\mathbf p_u$'yu kullanmak.** Gradyanın yanlış noktada hesaplanmasıdır. Küçük öğrenme oranlarında fark edilmez ama büyük $\eta$'da kararsızlık yaratır.
7. **$\lambda$'yı kütüphaneler arasında kopyalamak.** SGD (ceza her gözlemde), ALS (ceza kullanıcı başına bir kez) ve ALS-WR (ceza × puan sayısı) aynı sayıyı farklı yorumlar.
8. **Faktörleri sıfırdan başlatmak.** $P = Q = 0$ iken gradyanlar ($e \cdot \mathbf q_i$ ve $e \cdot \mathbf p_u$) tam sıfırdır, faktörler hiç öğrenilmez. Küçük rastgele değerlerle başlatın.

## 8. Alıştırma

**Soru.**
(a) $\mu = 3.5$, $b_u = -0.3$, $b_i = 0.4$, $\mathbf p_u = (1,\ 0.5)$, $\mathbf q_i = (0.2,\ -0.6)$. Tahmini hesaplayın. Gerçek puan 3 ise $\eta = 0.1$, $\lambda = 0$ ile bir SGD adımından sonra $b_u$ ve $\mathbf p_u$ ne olur?
(b) Bir kullanıcının yalnızca 1 puanı var. $k = 2$, $\lambda = 0$ ile ALS adımında $X_u^\top X_u$ matrisinin (sapma sütunu dahil $3 \times 3$) rankı en fazla kaçtır? Bu neden sorun yaratır, $\lambda > 0$ nasıl çözer?
(c) 1 milyon kullanıcı, 100 000 ürün, $k = 50$. Modelin kaç parametresi vardır (sapmalar dahil)? Tam puan matrisi kaç hücredir?
(d) Bir kullanıcı herkese 5 puan veriyor. Modelde bu bilgi hangi terime gitmeli? Bu kullanıcının sıralı öneri listesi $b_u$'dan etkilenir mi?

**Çözüm.**

(a) $\mathbf p_u^\top \mathbf q_i = 0.2 - 0.3 = -0.1$, $\hat r = 3.5 - 0.3 + 0.4 - 0.1 = \mathbf{3.5}$. Hata $e = 3 - 3.5 = -0.5$.
$b_u \leftarrow -0.3 + 0.1 \cdot (-0.5) = \mathbf{-0.35}$.
$\mathbf p_u \leftarrow (1, 0.5) + 0.1 \cdot (-0.5) \cdot (0.2, -0.6) = (1 - 0.01,\ 0.5 + 0.03) = \mathbf{(0.99,\ 0.53)}$.
Kontrol: $\mathbf q_i$'nin ikinci bileşeni negatif olduğu için, tahmini düşürmek isteyen model $\mathbf p_u$'nun ikinci bileşenini **artırıyor**.

(b) $X_u$ tek satırlı ($1 \times 3$) olduğundan $X_u^\top X_u = \mathbf x \mathbf x^\top$ rank **1**'dir. $3 \times 3$ bir matris için tekil, yani tersi yoktur ve sonsuz çözüm vardır: 3 bilinmeyenli 1 denklem. `np.linalg.solve` hata verir ya da anlamsız büyük sayılar döndürür. $\lambda I$ eklemek matrisi pozitif tanımlı yapar (özdeğerler en az $\lambda$). Çözüm tek olur ve en küçük normlu yöne çekilir. Ridge notundaki "$X^\top X$ tekilse $\lambda$ kurtarır" durumunun aynısı.

(c) $P$: $10^6 \cdot 50 = 5 \cdot 10^7$, $Q$: $10^5 \cdot 50 = 5 \cdot 10^6$, sapmalar $10^6 + 10^5$, artı $\mu$: toplam $\approx \mathbf{5.6 \cdot 10^7}$ parametre. Tam matris $10^6 \cdot 10^5 = \mathbf{10^{11}}$ hücre: yoğun saklansa 8 baytla 800 GB. Bu yüzden yalnızca gözlenen $(u, i, r)$ üçlüleri saklanır ve kayıp yalnızca onlar üzerinden hesaplanır.

(d) $b_u$'ya gitmeli (büyük pozitif). Ama $b_u$ bu kullanıcının **tüm** ürünlerine aynı miktarı eklediği için sıralamayı **değiştirmez**. Liste yalnızca $b_i + \mathbf p_u^\top \mathbf q_i$ ile belirlenir. Sapma terimi olmasaydı model bu "cömertliği" $\mathbf p_u$'ya yüklemeye çalışır ve zevk vektörü bozulurdu, sıralama da etkilenirdi.

**Ek deneme:** Betikteki `veri_uret`'te `yogunluk=0.10`'u `0.03`'e indirin. (i) En iyi $k$ ve $\lambda$ nasıl değişiyor? (ii) MF'nin sapma modeline karşı kazancı artıyor mu, azalıyor mu? (iii) SGD'de başlatma ölçeğini `init=0.1`'den `0.5`'e çıkarın: Bölüm 5.5'teki ilk 10 epokluk plato kısalıyor mu?
