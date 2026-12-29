# İzolasyon Ormanını (Isolation Forest) Sıfırdan Yazmak: Yol Uzunluğu, c(n) Normalleştirmesi, Alt Örneklem ψ, Maskeleme ve Eksen-Paralel Kesimlerin Kör Noktası

> **Bağlantılı olduğu dersler:** Ders 3 – Keşifsel veri analizi · Ek not 2026-11-22 (Karar ağaçları), Ek not 2026-12-01 (Bagging ve rastgele orman), Ek not 2026-12-07 (k-NN ve boyut laneti), Ek not 2026-12-22 (Otokodlayıcı ile anomali tespiti), Ek not 2026-11-17 (Dengesiz veride metrik)
> **Seviye:** Orta · **Gereksinim:** Python 3.8+ ve NumPy (Bölüm 4'teki betik tek başına çalışır, ~20 saniye sürer; son bölüm için isteğe bağlı scikit-learn)

## 1. Neden Ayrı Bir Not?

Otokodlayıcı notunda anomaliyi "iyi yeniden oluşturulamayan nokta" olarak tanımlamıştık. k-NN notunda ise "komşularından uzak nokta" fikri vardı. İkisi de önce **normal** veriyi modelleyip sonra ondan sapanı arar. İzolasyon Ormanı (Liu, Ting ve Zhou, 2008) tersini yapar: normali hiç modellemez, doğrudan anomaliyi **yalıtmaya** çalışır.

Fikir tek cümledir: *Rastgele kesimlerle bir noktayı diğerlerinden ayırmaya çalışırsanız, anomaliler az kesimle, normal noktalar çok kesimle yalıtılır.* Çünkü anomaliler hem **az** hem de **farklıdır**: seyrek bölgelerde dururlar ve rastgele bir kesimin onları kalabalıktan ayırma olasılığı yüksektir. Uzaklık, yoğunluk ya da kovaryans hesaplanmaz. Bu yüzden yöntem hızlıdır ve büyük veride ilk denenen anomali algoritmalarından biridir.

Bu notta:

1. Ortalama yol uzunluğunu normalleştiren $c(n)$'yi türetip tam büyütülmüş ağaçlarda ölçülen derinlikle karşılaştıracağız ($n = 256$'da 10.245 vs 10.215),
2. 1B elle örnekte $\{1, 2, 3, 4, 10\}$ için beklenen yol uzunluğunu **tam** hesaplayacak (10 için 1.379, 3 için 3.357) ve 20 000 ağaçlık Monte Carlo ile doğrulayacağız,
3. 2B veride İzolasyon Ormanı (AUC 0.947), 10-NN uzaklığı (0.942) ve tek Gauss Mahalanobis (0.847) karşılaştıracağız,
4. "$s > 0.5$ anomalidir" kuralının hiç anomali olmayan veride bile 87 noktayı $0.6$'nın üstünde işaretlediğini göreceğiz,
5. Sıkı bir anomali kümesinde **maskeleme**yi ve alt örneklem $\psi$ büyüdükçe anomali skorunun 0.715'ten 0.550'ye eridiğini ölçeceğiz,
6. Ağaç sayısı, yükseklik sınırı ve yapraklara eklenen $c(n)$ teriminin etkisini,
7. İlgisiz boyutlar eklendikçe AUC'nin 0.947'den 0.622'ye düştüğünü,
8. Eksen-paralel kesimlerin iki küme arasında oluşturduğu "hayalet" bölgeleri göreceğiz.

## 2. Teori

### 2.1 İzolasyon ağacı (iTree)

Bir veri alt kümesi $X$ verilsin. Ağaç şöyle büyütülür:

1. $X$'te tek nokta kaldıysa ya da yükseklik sınırına ulaşıldıysa **yaprak** yap (yapraktaki nokta sayısını sakla).
2. Aksi halde rastgele bir özellik $q$ seç, $[\min X_q,\ \max X_q]$ aralığından **düzgün** rastgele bir eşik $p$ seç.
3. $X_q < p$ olanları sola, diğerlerini sağa gönder ve iki tarafta tekrarla.

Karar ağacı notundaki ağaçtan iki farkı var: kesim **hiçbir ölçütle** (entropi, Gini) seçilmez ve **etiket kullanılmaz**. Ağaç tamamen rastgeledir, öğrenme yalnızca "hangi bölgede nokta var" bilgisinden gelir.

Bir $x$ noktasının **yol uzunluğu** $h(x)$, kökten $x$'in düştüğü yaprağa kadar geçilen kenar sayısıdır.

### 2.2 Neden anomaliler kısa yoldadır?

1B'de $\{1, 2, 3, 4, 10\}$ verisine bakın. Kök kesimi $[1, 10]$'dan düzgün seçilir. 10'un **ilk kesimde** yalıtılması için eşiğin $(4, 10)$ aralığına düşmesi yeterlidir: olasılık $6/9 = 0.667$. Buna karşılık 2'nin ilk kesimde yalıtılması imkânsızdır: her iki yanında da nokta vardır. Bir noktayı yalıtmak için "boşluklarının" kesilmesi gerekir. Anomalilerin çevresindeki boşluk geniştir, normal noktalarınki dardır.

### 2.3 $c(n)$: yol uzunluğunu normalleştirmek

Yol uzunluğu ağacın büyüklüğüne bağlıdır: 16 noktalı ağaçta 4, 1024 noktalı ağaçta 4 aynı anlama gelmez. Normalleştirmek için $n$ noktalı rastgele bir ağaçta **ortalama** yol uzunluğu gerekir. Rastgele bir ikili arama ağacında başarısız aramanın ortalama uzunluğu kullanılır:

$$
c(n) = 2H(n-1) - \frac{2(n-1)}{n}, \qquad H(i) \approx \ln i + 0.5772 \ \text{(Euler–Mascheroni)},
$$

$c(2) = 1$, $c(1) = 0$. Büyük $n$ için $c(n) \approx 2 \ln n \approx 1.39 \log_2 n$. Örnek: $c(256) = 10.245$.

### 2.4 Anomali skoru

$t$ ağaçlık bir ormanda $E[h(x)]$, ağaçlar üzerinden ortalama yol uzunluğudur. Her ağaç $\psi$ noktalı bir alt örneklemle kurulduysa:

$$
s(x, \psi) = 2^{-E[h(x)] / c(\psi)} .
$$

- $E[h] \to 0$ ise $s \to 1$: çok kolay yalıtılıyor, anomali.
- $E[h] = c(\psi)$ ise $s = 0.5$: ortalama bir nokta.
- $E[h] \to \psi - 1$ ise $s \to 0$: yalıtmak çok zor, yoğun bölgenin içinde.

Makaledeki öneri: $s$ 1'e yakınsa kesin anomali, hepsi 0.5 civarındaysa belirgin anomali yok. Bölüm 5.3'te bu eşiğin neden ezbere kullanılmaması gerektiğini göreceğiz.

### 2.5 İki hile: alt örneklem ve yükseklik sınırı

1. **Alt örneklem $\psi$** (varsayılan 256). Her ağaç verinin tamamıyla değil, yerine koymadan çekilmiş $\psi$ noktayla kurulur. Bu hem hızlıdır hem de **maskeleme** (birbirine yakın çok sayıda anomalinin birbirini "normal" göstermesi) ve **swamping** (normal noktaların anomalilere yakın oldukları için anomali sayılması) etkilerini azaltır: küçük örneklemde anomali kümesinin yalnızca birkaç üyesi bulunur ve kolayca yalıtılır (Bölüm 5.4).
2. **Yükseklik sınırı** $\lceil \log_2 \psi \rceil$ (256 için 8). Bizi ilgilendiren kısa yollardır, derin dalların ayrıntısı gereksizdir. Sınıra ulaşan yaprakta $n$ nokta kaldıysa yol uzunluğuna **$c(n)$ eklenir**: "bu yaprak tam büyütülseydi ortalama $c(n)$ kenar daha gerekirdi".

Eğitim maliyeti $O(t \psi \log \psi)$'dir ve **$n$'den bağımsızdır**. Skorlama $O(n\, t \log \psi)$'dir. k-NN'in $O(n^2)$ uzaklık matrisiyle kıyaslayın.

## 3. Elle Bir Örnek

Veri $\{1, 2, 3, 4, 10\}$, tam büyütülmüş ağaç (sınır yok). $x = 10$ için $E[h]$'yi kök kesiminin düştüğü aralığa göre ayıralım ($b - a = 9$):

1. $p \in (4, 10)$, olasılık $6/9$: 10 hemen yalıtılır, $h = 1$.
2. $p \in (3, 4)$, olasılık $1/9$: sağda $\{4, 10\}$ kalır, bir kesim daha: $h = 2$.
3. $p \in (2, 3)$, olasılık $1/9$: sağda $\{3, 4, 10\}$. Bu alt ağaçta 10, olasılık $6/7$ ile bir kesimde, $1/7$ ile iki kesimde yalıtılır: $8/7$. Toplam $h = 1 + 8/7 = 15/7$.
4. $p \in (1, 2)$, olasılık $1/9$: sağda $\{2, 3, 4, 10\}$. Aynı mantıkla $6/8 \cdot 1 + 1/8 \cdot 2 + 1/8 \cdot 15/7 = 1.268$. Toplam $h = 2.268$.

$$
E[h(10)] = \tfrac69 \cdot 1 + \tfrac19 \cdot 2 + \tfrac19 \cdot \tfrac{15}{7} + \tfrac19 \cdot 2.268 = \mathbf{1.379}.
$$

$c(5) = 2(\ln 4 + 0.5772) - 2 \cdot 4/5 = 2.327$, skor $s(10) = 2^{-1.379/2.327} = \mathbf{0.664}$.

Aynı hesap tüm noktalar için (betikteki `tam_beklenen_derinlik`):

| $x$ | 1 | 2 | 3 | 4 | 10 |
|---|---|---|---|---|---|
| Tam $E[h]$ | 2.500 | 3.250 | **3.357** | 2.833 | **1.379** |
| Monte Carlo (20 000 ağaç) | 2.504 | 3.254 | 3.357 | 2.830 | 1.377 |
| $s(x)$ | 0.474 | 0.379 | 0.368 | 0.430 | **0.664** |

Dikkat: uç noktalar (1 ve 4) ortadakilerden (2 ve 3) daha kolay yalıtılıyor. 4'ün sağında 6 birimlik boşluk olduğu için skoru 1'inkinden düşük ama 2–3'ünkinden yüksek. İzolasyon Ormanı "kümenin kenarı"nı da hafifçe şüpheli bulur.

## 4. Kod

Betik ağacı iç içe demetlerle (tuple) tutar. Yol uzunluğunu hesaplarken noktaları tek tek değil, **indeks dizileri** halinde ağaçtan aşağı gönderir: her düğümde bir NumPy karşılaştırması yapılır, bu yüzden saf Python ağaç olmasına rağmen hızlıdır.

```python
import numpy as np
import time

t0 = time.time()
EULER = 0.5772156649

# ---------------------------------------------------------------
# 1) c(n): n noktalı ağaçta ortalama yol uzunluğu (normalleştirici)
# ---------------------------------------------------------------
def c(n):
    n = np.asarray(n, dtype=float)
    out = np.zeros_like(n)
    m = n > 2
    out[m] = 2 * (np.log(n[m] - 1) + EULER) - 2 * (n[m] - 1) / n[m]
    out[n == 2] = 1.0
    return out

# ---------------------------------------------------------------
# 2) İzolasyon ağacı (iTree) ve orman
# ---------------------------------------------------------------
def agac_kur(X, derinlik, limit, rng):
    n = len(X)
    if derinlik >= limit or n <= 1:
        return ("yaprak", n)
    mn, mx = X.min(0), X.max(0)
    adaylar = np.flatnonzero(mx > mn)
    if len(adaylar) == 0:                       # tüm noktalar aynı
        return ("yaprak", n)
    q = rng.choice(adaylar)
    p = rng.uniform(mn[q], mx[q])
    sol = X[:, q] < p
    return ("dugum", q, p,
            agac_kur(X[sol], derinlik + 1, limit, rng),
            agac_kur(X[~sol], derinlik + 1, limit, rng))

def yol_uzunlugu(agac, X, idx, derinlik, h):
    if agac[0] == "yaprak":
        h[idx] = derinlik + c(np.array([agac[1]]))[0]
        return
    _, q, p, sol, sag = agac
    m = X[idx, q] < p
    yol_uzunlugu(sol, X, idx[m], derinlik + 1, h)
    yol_uzunlugu(sag, X, idx[~m], derinlik + 1, h)

class IForest:
    def __init__(self, t=100, psi=256, limit="log", seed=0):
        self.t, self.psi, self.limit, self.seed = t, psi, limit, seed

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        self.psi_ = min(self.psi, len(X))
        L = int(np.ceil(np.log2(self.psi_))) if self.limit == "log" else 10**9
        self.agaclar = []
        for _ in range(self.t):
            alt = X[rng.choice(len(X), self.psi_, replace=False)]
            self.agaclar.append(agac_kur(alt, 0, L, rng))
        return self

    def ortalama_yol(self, X):
        H = np.zeros((self.t, len(X)))
        for j, a in enumerate(self.agaclar):
            yol_uzunlugu(a, X, np.arange(len(X)), 0, H[j])
        return H

    def skor(self, X):
        return 2 ** (-self.ortalama_yol(X).mean(0) / c(np.array([self.psi_]))[0])

def auc(skor, y):
    # Mann–Whitney: rastgele bir anomalinin rastgele bir normalden yüksek skor alma olasılığı
    r = np.argsort(np.argsort(skor)) + 1.0
    # eşitlikler için ortalama sıra
    _, inv, say = np.unique(skor, return_inverse=True, return_counts=True)
    toplam = np.bincount(inv, weights=r)
    r = (toplam / say)[inv]
    n1, n0 = y.sum(), (1 - y).sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def knn_skor(X, k=10):
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    D.sort(1)
    return D[:, k]                      # 0. sütun kendisi

# ===============================================================
print("=== 1) c(n) ve tam büyütülmüş ağaçta ortalama derinlik ===")
rng = np.random.default_rng(1)
for n in [8, 64, 256, 1024]:
    d = []
    for s in range(200):
        X = rng.uniform(size=(n, 2))
        a = agac_kur(X, 0, 10**9, rng)
        h = np.zeros(n); yol_uzunlugu(a, X, np.arange(n), 0, h)
        d.append(h.mean())
    print(f"n={n:5d}  c(n)={c(np.array([n]))[0]:6.3f}  ölçülen ort. derinlik={np.mean(d):6.3f}  log2 n={np.log2(n):5.2f}")

# ===============================================================
print("\n=== 2) Elle örnek: 1B veri {1,2,3,4,10}, tam büyütülmüş ağaç ===")
def tam_beklenen_derinlik(noktalar, x):
    # 1B'de bölme noktası [min,max] üzerinde düzgün; tam beklenen derinlik (yinelemeli)
    noktalar = sorted(noktalar)
    if len(noktalar) <= 1:
        return 0.0
    a, b = noktalar[0], noktalar[-1]
    E = 0.0
    for i in range(len(noktalar) - 1):           # bölme (noktalar[i], noktalar[i+1]) aralığında
        olas = (noktalar[i + 1] - noktalar[i]) / (b - a)
        taraf = noktalar[: i + 1] if x <= noktalar[i] else noktalar[i + 1:]
        E += olas * (1 + tam_beklenen_derinlik(taraf, x))
    return E

veri = [1, 2, 3, 4, 10]
for x in veri:
    print(f"x={x:2d}  tam E[h]={tam_beklenen_derinlik(veri, x):.4f}")
Xv = np.array(veri, float)[:, None]
f = IForest(t=20000, psi=5, limit="tam", seed=0).fit(Xv)
print("Monte Carlo (20 000 ağaç) E[h]:", np.round(f.ortalama_yol(Xv).mean(0), 4))
print("skor s(x) = 2^(-E[h]/c(5)), c(5) =", round(c(np.array([5]))[0], 4), "->", np.round(f.skor(Xv), 3))

# ===============================================================
print("\n=== 3) 2B veri: iForest vs k-NN uzaklığı vs Mahalanobis ===")
def veri2b(rng, n_norm=1000, n_anom=50):
    A = rng.normal(size=(n_norm // 2, 2)) @ np.array([[1.0, 0.0], [0.8, 0.4]])
    B = rng.normal(size=(n_norm // 2, 2)) * 0.3 + np.array([4.0, 4.0])
    An = rng.uniform(-4, 8, size=(n_anom, 2))
    X = np.vstack([A, B, An]); y = np.r_[np.zeros(n_norm), np.ones(n_anom)]
    return X, y

X, y = veri2b(np.random.default_rng(2))
t1 = time.time()
s_if = IForest(seed=0).fit(X).skor(X)
print(f"iForest (t=100, ψ=256)  AUC={auc(s_if, y):.3f}  süre={time.time()-t1:.2f} sn")
t1 = time.time()
s_knn = knn_skor(X, 10)
print(f"10-NN uzaklığı          AUC={auc(s_knn, y):.3f}  süre={time.time()-t1:.2f} sn")
mu = X.mean(0); S = np.cov(X.T)
s_mah = np.einsum("ij,jk,ik->i", X - mu, np.linalg.inv(S), X - mu)
print(f"Mahalanobis (tek Gauss)  AUC={auc(s_mah, y):.3f}")
print(f"Ortalama skor: normal {s_if[y==0].mean():.3f}, anomali {s_if[y==1].mean():.3f}")
print(f"s > 0.5 kuralı: {np.sum(s_if>0.5)} nokta işaretli, bunların {int(y[s_if>0.5].sum())}'i anomali "
      f"(toplam {int(y.sum())} anomali)")
esik = np.quantile(s_if, 1 - 50/1050)
print(f"En yüksek 50 skor: {int(y[s_if>=esik].sum())}/50 anomali")

# ===============================================================
print("\n=== 4) Hiç anomali yoksa: skorlar ===")
Xn = np.random.default_rng(3).normal(size=(2000, 2))
sn = IForest(seed=0).fit(Xn).skor(Xn)
print(f"Gauss veri: ortalama {sn.mean():.3f}, en büyük {sn.max():.3f}, s>0.6 olan {np.sum(sn>0.6)}")

# ===============================================================
print("\n=== 5) Maskeleme: sıkı anomali kümesi ve alt örnekleme ψ ===")
rng = np.random.default_rng(4)
Xm = np.vstack([rng.normal(size=(4000, 2)), rng.normal(size=(200, 2)) * 0.1 + np.array([5.0, 5.0])])
ym = np.r_[np.zeros(4000), np.ones(200)]
for psi in [16, 64, 256, 1024, 4200]:
    f = IForest(psi=psi, seed=0).fit(Xm); s = f.skor(Xm)
    print(f"ψ={psi:5d}  AUC={auc(s, ym):.3f}  anomali ort. skor={s[ym==1].mean():.3f}  "
          f"normal ort.={s[ym==0].mean():.3f}")

# ===============================================================
print("\n=== 6) Ağaç sayısı t: skorun kararlılığı ===")
for t in [1, 10, 50, 100, 300]:
    ss = np.array([IForest(t=t, seed=sd).fit(X).skor(X) for sd in range(10)])
    a = [auc(s, y) for s in ss]
    print(f"t={t:3d}  tohumlar arası skor std (ort.)={ss.std(0).mean():.4f}  AUC={np.mean(a):.3f}±{np.std(a):.3f}")

# ===============================================================
print("\n=== 7) Yükseklik sınırı: log2 ψ vs tam büyütme ===")
for lim in ["log", "tam"]:
    t1 = time.time(); f = IForest(limit=lim, seed=0).fit(X); s = f.skor(X)
    print(f"sınır={lim:3s}  AUC={auc(s, y):.3f}  süre={time.time()-t1:.2f} sn")
f = IForest(limit="log", seed=0).fit(X)
H = f.ortalama_yol(X)
# yaprağa c(n) eklemeyi unutursak:
def yol_c_siz(agac, X, idx, d, h):
    if agac[0] == "yaprak":
        h[idx] = d; return
    _, q, p, sol, sag = agac
    m = X[idx, q] < p
    yol_c_siz(sol, X, idx[m], d + 1, h); yol_c_siz(sag, X, idx[~m], d + 1, h)
H2 = np.zeros_like(H)
for j, a in enumerate(f.agaclar):
    yol_c_siz(a, X, np.arange(len(X)), 0, H2[j])
s2 = 2 ** (-H2.mean(0) / c(np.array([256]))[0])
print(f"sınır=log ama yaprağa c(n) eklenmeden: AUC={auc(s2, y):.3f}, "
      f"farklı skor değeri sayısı {len(np.unique(np.round(s2, 10)))} vs {len(np.unique(np.round(f.skor(X), 10)))}")

# ===============================================================
print("\n=== 8) İlgisiz boyutlar ===")
rng = np.random.default_rng(5)
for ek in [0, 2, 8, 30]:
    Xe = np.hstack([X, rng.normal(size=(len(X), ek)) * X[:, :2].std()])
    a_if = auc(IForest(seed=0).fit(Xe).skor(Xe), y)
    a_knn = auc(knn_skor(Xe, 10), y)
    print(f"+{ek:2d} gürültü boyutu  iForest AUC={a_if:.3f}  10-NN AUC={a_knn:.3f}")

# ===============================================================
print("\n=== 9) Eksen-paralel kesimlerin 'hayalet' bölgesi ===")
rng = np.random.default_rng(6)
Xg = np.vstack([rng.normal(size=(500, 2)) * 0.3 + [0, 0], rng.normal(size=(500, 2)) * 0.3 + [4, 4]])
fg = IForest(seed=0).fit(Xg)
noktalar = np.array([[0, 0], [4, 4], [2, 2], [0, 4], [4, 0], [-2, -2]], float)
for p, s in zip(noktalar, fg.skor(noktalar)):
    print(f"nokta ({p[0]:+.0f}, {p[1]:+.0f})  skor={s:.3f}")

# ===============================================================
print("\n=== 10) scikit-learn ile karşılaştırma ===")
try:
    from sklearn.ensemble import IsolationForest
    sk = IsolationForest(n_estimators=100, max_samples=256, random_state=0).fit(X)
    s_sk = -sk.score_samples(X)
    print(f"sklearn AUC={auc(s_sk, y):.3f}  bizim AUC={auc(s_if, y):.3f}  "
          f"skor korelasyonu={np.corrcoef(s_sk, s_if)[0,1]:.3f}")
    print(f"sklearn offset_={sk.offset_:.3f} (contamination='auto' → −0.5)")
except ImportError:
    print("scikit-learn yüklü değil, atlandı")

print(f"\nToplam süre: {time.time()-t0:.1f} sn")
```

Çıktı:

```
=== 1) c(n) ve tam büyütülmüş ağaçta ortalama derinlik ===
n=    8  c(n)= 3.296  ölçülen ort. derinlik= 3.483  log2 n= 3.00
n=   64  c(n)= 7.472  ölçülen ort. derinlik= 7.522  log2 n= 6.00
n=  256  c(n)=10.245  ölçülen ort. derinlik=10.215  log2 n= 8.00
n= 1024  c(n)=13.017  ölçülen ort. derinlik=13.077  log2 n=10.00

=== 2) Elle örnek: 1B veri {1,2,3,4,10}, tam büyütülmüş ağaç ===
x= 1  tam E[h]=2.5000
x= 2  tam E[h]=3.2500
x= 3  tam E[h]=3.3571
x= 4  tam E[h]=2.8333
x=10  tam E[h]=1.3790
Monte Carlo (20 000 ağaç) E[h]: [2.5042 3.254  3.3574 2.8304 1.3769]
skor s(x) = 2^(-E[h]/c(5)), c(5) = 2.327 -> [0.474 0.379 0.368 0.43  0.664]

=== 3) 2B veri: iForest vs k-NN uzaklığı vs Mahalanobis ===
iForest (t=100, ψ=256)  AUC=0.947  süre=0.12 sn
10-NN uzaklığı          AUC=0.942  süre=0.03 sn
Mahalanobis (tek Gauss)  AUC=0.847
Ortalama skor: normal 0.439, anomali 0.625
s > 0.5 kuralı: 131 nokta işaretli, bunların 45'i anomali (toplam 50 anomali)
En yüksek 50 skor: 38/50 anomali

=== 4) Hiç anomali yoksa: skorlar ===
Gauss veri: ortalama 0.462, en büyük 0.740, s>0.6 olan 87

=== 5) Maskeleme: sıkı anomali kümesi ve alt örnekleme ψ ===
ψ=   16  AUC=1.000  anomali ort. skor=0.687  normal ort.=0.478
ψ=   64  AUC=1.000  anomali ort. skor=0.715  normal ort.=0.466
ψ=  256  AUC=0.992  anomali ort. skor=0.650  normal ort.=0.448
ψ= 1024  AUC=0.970  anomali ort. skor=0.594  normal ort.=0.445
ψ= 4200  AUC=0.958  anomali ort. skor=0.550  normal ort.=0.435

=== 6) Ağaç sayısı t: skorun kararlılığı ===
t=  1  tohumlar arası skor std (ort.)=0.0672  AUC=0.874±0.024
t= 10  tohumlar arası skor std (ort.)=0.0232  AUC=0.935±0.006
t= 50  tohumlar arası skor std (ort.)=0.0107  AUC=0.942±0.003
t=100  tohumlar arası skor std (ort.)=0.0086  AUC=0.943±0.002
t=300  tohumlar arası skor std (ort.)=0.0050  AUC=0.942±0.002

=== 7) Yükseklik sınırı: log2 ψ vs tam büyütme ===
sınır=log  AUC=0.947  süre=0.14 sn
sınır=tam  AUC=0.944  süre=0.44 sn
sınır=log ama yaprağa c(n) eklenmeden: AUC=0.948, farklı skor değeri sayısı 131 vs 1045

=== 8) İlgisiz boyutlar ===
+ 0 gürültü boyutu  iForest AUC=0.947  10-NN AUC=0.942
+ 2 gürültü boyutu  iForest AUC=0.884  10-NN AUC=0.886
+ 8 gürültü boyutu  iForest AUC=0.737  10-NN AUC=0.714
+30 gürültü boyutu  iForest AUC=0.622  10-NN AUC=0.624

=== 9) Eksen-paralel kesimlerin 'hayalet' bölgesi ===
nokta (+0, +0)  skor=0.430
nokta (+4, +4)  skor=0.424
nokta (+2, +2)  skor=0.705
nokta (+0, +4)  skor=0.618
nokta (+4, +0)  skor=0.639
nokta (-2, -2)  skor=0.709

=== 10) scikit-learn ile karşılaştırma ===
sklearn AUC=0.943  bizim AUC=0.947  skor korelasyonu=0.976
sklearn offset_=-0.500 (contamination='auto' → −0.5)

Toplam süre: 17.0 sn
```

## 5. Sonuçlar

### 5.1 $c(n)$ gerçekten ortalama derinlik

| $n$ | 8 | 64 | 256 | 1024 |
|---|---|---|---|---|
| $c(n)$ | 3.296 | 7.472 | 10.245 | 13.017 |
| Ölçülen ortalama derinlik | 3.483 | 7.522 | 10.215 | 13.077 |
| $\log_2 n$ | 3 | 6 | 8 | 10 |

Büyük $n$'de fark %1'in altında. Küçük $n$'de $H(i) \approx \ln i + 0.5772$ yaklaşımı ve iTree'nin kesimi "rastgele nokta" değil "aralıkta rastgele değer" olarak seçmesi farkı biraz büyütüyor, ama skor yalnızca bir ölçek olarak kullanıldığı için sıralamayı etkilemez. Ortalama derinliğin $\log_2 n$'den yaklaşık %30–40 fazla olması da beklenen bir şey: rastgele ağaç dengeli değildir.

### 5.2 2B veride karşılaştırma

Veri: biri eğik (korelasyonlu), biri küçük ve sıkı iki Gauss kümesi (1000 normal nokta) ve $[-4, 8]^2$'ye düzgün saçılmış 50 anomali.

| Yöntem | AUC | Süre |
|---|---|---|
| İzolasyon Ormanı ($t = 100$, $\psi = 256$) | **0.947** | 0.12 sn |
| 10-NN uzaklığı | 0.942 | 0.03 sn (ama $O(n^2)$ bellek) |
| Mahalanobis (tek Gauss) | 0.847 | – |

- Mahalanobis tek bir elips varsayıyor. İki küme arasındaki boşluğa düşen anomaliler elipsin içinde kalıyor ve kaçırılıyor.
- k-NN 1050 noktada hızlı, ama $n \times n$ uzaklık matrisi $n = 10^5$'te 80 GB demektir. İzolasyon Ormanının eğitimi $n$ büyüdükçe **hiç** yavaşlamaz.
- Anomalilerin bir kısmı rastgele saçıldığı için kümelerin içine düşüyor. Hiçbir yöntem bunları bulamaz: AUC'nin 1 olmaması doğal.

### 5.3 "$s > 0.5$" eşiği güvenilir değil

- 2B veride $s > 0.5$ kuralı **131** nokta işaretledi: 50 anomalinin 45'ini yakaladı ama 86 normal noktayı da (çoğu kümelerin kenarı) yanlış alarm olarak verdi.
- **Hiç anomali olmayan** 2000 noktalık standart Gauss veride ortalama skor 0.462, en büyük skor **0.740** ve 87 nokta $s > 0.6$. Gauss'un kuyruğu da "az ve farklı"dır.

Pratikte eşik ya beklenen anomali oranından (örneğin en yüksek %1) ya da etiketli küçük bir doğrulama kümesinden seçilir. Dengesiz veri notundaki gibi precision–recall dengesine bakılır. Skor bir **sıralama** aracıdır, kalibre edilmiş bir olasılık değildir.

### 5.4 Maskeleme ve alt örneklem $\psi$

4000 normal nokta ve $(5, 5)$ çevresinde $\sigma = 0.1$ ile **sıkı** 200 noktalık bir anomali kümesi (örneğin aynı hatalı sensörden gelen kayıtlar):

| $\psi$ | 16 | 64 | 256 | 1024 | 4200 (tümü) |
|---|---|---|---|---|---|
| AUC | **1.000** | **1.000** | 0.992 | 0.970 | 0.958 |
| Anomali ortalama skoru | 0.687 | **0.715** | 0.650 | 0.594 | 0.550 |
| Normal ortalama skoru | 0.478 | 0.466 | 0.448 | 0.445 | 0.435 |

Tüm veriyle kurulan ağaçta 200 anomali birbirine yakın, yalıtmak için kendi aralarında da çok kesim gerekiyor: skorları 0.550'ye, yani "ortalamanın biraz üstüne" iniyor. $\psi = 64$'te bir ağaca ortalama yalnızca $64 \cdot 200/4200 \approx 3$ anomali giriyor ve bunlar uzak bir köşede tek başına kaldığı için hemen yalıtılıyor. **Daha az veri burada daha iyi sonuç veriyor.** Bu, İzolasyon Ormanının en ters sezgili ve en önemli özelliğidir.

$\psi$ çok küçülünce (16) normal noktaların skoru da yükseliyor (0.478): ağaç normal yapıyı kaba temsil ediyor. 256 çoğu veri için makul bir varsayılandır.

### 5.5 Ağaç sayısı

| $t$ | 1 | 10 | 50 | 100 | 300 |
|---|---|---|---|---|---|
| Tohumlar arası skor std'si | 0.067 | 0.023 | 0.011 | 0.009 | 0.005 |
| AUC (10 tohum) | 0.874 ± 0.024 | 0.935 ± 0.006 | 0.942 ± 0.003 | 0.943 ± 0.002 | 0.942 ± 0.002 |

Tek ağaç çok gürültülü. Std yaklaşık $1/\sqrt t$ ile azalıyor (rastgele orman notundaki ortalama alma etkisi), AUC 50 ağaçtan sonra doyuyor. 100 varsayılanı yeterlidir. Daha fazla ağaç skoru kararlı hale getirir ama doğruluğu artırmaz.

### 5.6 Yükseklik sınırı ve yapraktaki $c(n)$

| Ayar | AUC | Süre |
|---|---|---|
| Sınır $\lceil \log_2 256 \rceil = 8$, yaprağa $c(n)$ eklenir | 0.947 | 0.15 sn |
| Sınırsız (tam büyütme) | 0.944 | 0.45 sn |
| Sınır 8, $c(n)$ **eklenmeden** | 0.948 | – |

- Sınır doğruluğu bozmadan 3 kat hız kazandırıyor: anomaliler zaten ilk birkaç kesimde yalıtılıyor.
- $c(n)$ eklenmeyince AUC değişmiyor ama skorlar **131 farklı değere** sıkışıyor (eklenince 1045). Sınıra ulaşan tüm normal noktalar 8 derinliğinde eşitleniyor. Sıralamaya dayalı kullanımda (en yüksek %1) eşitlikler keyfi seçime yol açar. Ayrıca $c(n)$'siz $E[h]$ en fazla 8 olabildiği için $s$ asla $2^{-8/10.245} = 0.582$'nin altına inemez ve 0.5 yorumu bozulur.

### 5.7 İlgisiz boyutlar

Aynı 2B veriye aynı ölçekte saf gürültü sütunları eklendi:

| Eklenen gürültü boyutu | 0 | 2 | 8 | 30 |
|---|---|---|---|---|
| İzolasyon Ormanı AUC | 0.947 | 0.884 | 0.737 | 0.622 |
| 10-NN AUC | 0.942 | 0.886 | 0.714 | 0.624 |

İzolasyon Ormanı kesim özelliğini **rastgele** seçtiği için 32 boyutun 30'u gürültüyse kesimlerin %94'ü boşa gider. Uzaklık tabanlı yöntemler gibi boyut lanetinden etkilenir. Çare özellik seçimi ya da alan bilgisiyle anlamlı özellikler kurmaktır. (Bazı sürümler kesim özelliğini basıklık (kurtosis) gibi bir ölçütle seçer.)

### 5.8 Eksen-paralel kesimlerin kör noktası

$(0, 0)$ ve $(4, 4)$ çevresinde iki sıkı küme ($\sigma = 0.3$). Altı noktanın skoru:

| Nokta | $(0, 0)$ | $(4, 4)$ | $(2, 2)$ | $(0, 4)$ | $(4, 0)$ | $(-2, -2)$ |
|---|---|---|---|---|---|---|
| En yakın küme merkezine uzaklık | 0 | 0 | 2.83 | **4.00** | **4.00** | 2.83 |
| Skor | 0.430 | 0.424 | 0.705 | **0.618** | **0.639** | 0.709 |

$(0, 4)$ ve $(4, 0)$, $(2, 2)$'den **daha uzak** olmalarına rağmen **daha düşük** skor alıyor. Neden? Kesimler eksenlere paraleldir. $(0, 4)$'ün $x$ koordinatı birinci kümeyle, $y$ koordinatı ikinci kümeyle aynı aralıkta. $x$ üzerindeki kesimler onu birinci kümeyle, $y$ üzerindeki kesimler ikinci kümeyle aynı tarafta bırakır. Bu "çapraz" köşeler (hayalet bölgeler) normal sanılır. Çözüm olarak **Extended Isolation Forest** (Hariri ve diğ., 2019) rastgele yönlü hiper düzlemlerle keser. Veriyi önce PCA ile döndürmek de korelasyonlu yapılarda kısmen yardımcı olur.

### 5.9 scikit-learn ile tutarlılık

`sklearn.ensemble.IsolationForest` aynı veride AUC 0.943 veriyor (bizimki 0.947), iki skorun korelasyonu **0.976**. Farkın kaynağı rastgelelik ve sklearn'ün ağaç başına yerine koymadan örneklemesinin ayrıntıları.

## 6. Kütüphanelerde Karşılığı

```python
from sklearn.ensemble import IsolationForest

iso = IsolationForest(
    n_estimators=100,      # t
    max_samples=256,       # ψ ("auto" = min(256, n))
    contamination="auto",  # eşik: "auto" → offset_ = −0.5, yani s > 0.5
    max_features=1.0,      # her ağaçta kullanılacak özellik oranı
    random_state=0,
).fit(X_egitim)

s = -iso.score_samples(X_test)       # = bizim s(x); büyük = anomali
d = iso.decision_function(X_test)    # = score_samples − offset_; negatif = anomali
etiket = iso.predict(X_test)         # −1 anomali, +1 normal
```

- **İşarete dikkat:** `score_samples` makaledeki skorun **eksisini** döndürür, yani küçük değer anomali demektir. `predict` de $-1$/$+1$ verir, $1$/$0$ değil.
- `contamination=0.01` verilirse eşik, **eğitim verisindeki** skorların %1'lik dilimine konur. Bu değer bir tahmindir: gerçek oran farklıysa precision/recall buna göre kayar.
- Extended Isolation Forest için `isotree` paketi (`ndim=2` ve üstü) ya da `eif` paketi kullanılabilir. `isotree` kategorik değişkenleri ve eksik değerleri de destekler.
- PyOD kütüphanesindeki `IForest`, sklearn'ü sarar ve aynı arayüzle LOF, k-NN, otokodlayıcı gibi yöntemlerle kıyaslamayı kolaylaştırır.

## 7. Sık Yapılan Hatalar

1. **$s > 0.5$'i evrensel eşik sanmak.** Anomalisiz Gauss veride bile en büyük skor 0.74 (Bölüm 5.3). Eşiği iş ihtiyacından ya da doğrulama verisinden seçin.
2. **`score_samples`'ın işaretini ters okumak.** sklearn'de düşük değer anomalidir. Bunu ters çevirip "en yüksek skorlu %1" alan biri en **normal** noktaları raporlar.
3. **Alt örneklemi "ne kadar çok o kadar iyi" sanmak.** $\psi$ büyüdükçe sıkı anomali kümeleri birbirini maskeler (Bölüm 5.4: 0.715 → 0.550).
4. **İlgisiz ya da kimlik benzeri sütunları bırakmak.** Müşteri numarası, zaman damgası, satır indeksi gibi sütunlar rastgele kesimlerin bir kısmını boşa harcatır, AUC hızla düşer (Bölüm 5.7).
5. **Kategorik değişkenleri etiket kodlamasıyla (0, 1, 2, …) vermek.** Sayısal sıra uydurulmuş olur ve "nadir kategori" ile "büyük kod numarası" karışır. Sık kategori kodlaması ya da `isotree`'nin kategorik desteği daha anlamlıdır.
6. **Ölçeklemeyi dert etmek ya da etmemek.** İzolasyon Ormanı her özellikte ayrı kestiği için doğrusal ölçeklemeden **etkilenmez** (k-NN'den farkı). Ama log dönüşümü gibi doğrusal olmayan dönüşümler kesimlerin dağılımını değiştirir: çarpık bir özellikte uzun kuyruk çok sayıda "kolay" kesim üretir.
7. **Eğitim verisindeki anomalileri dert etmemek / aşırı dert etmek.** Yöntem kirli veriyle eğitilmek üzere tasarlanmıştır, az sayıda anomali sorun değildir. Ama anomaliler **çok ve sıkı** ise maskeleme başlar (Bölüm 5.4).
8. **Korelasyonlu yapılarda eksen-paralel kesimlerin kör noktasını unutmak** (Bölüm 5.8). Şüpheli bir bölgede skor düşük çıkıyorsa Extended IF ya da LOF ile çapraz kontrol edin.

## 8. Alıştırma

**Soru.**
(a) 1B veri $\{0, 1, 2, 12\}$, tam büyütülmüş ağaç. 12'nin ilk kesimde yalıtılma olasılığı nedir? $E[h(12)]$'yi ve $s(12) = 2^{-E[h]/c(4)}$'ü hesaplayın.
(b) $\psi = 256$ için yükseklik sınırı kaçtır? Sınıra ulaşmış ve içinde 2 nokta kalmış bir yaprağa düşen bir noktanın yol uzunluğu kaçtır?
(c) Bir noktanın $E[h(x)]$'i tam olarak $c(\psi)$'ye eşitse skoru kaçtır? Ormanın her ağacında bu nokta kökte yalıtılıyorsa ($h = 1$) ve $\psi = 256$ ise skor kaçtır?
(d) Bir ödeme verisinde 1 milyon işlem var. k-NN uzaklığı ile İzolasyon Ormanı ($t = 100$, $\psi = 256$) arasında eğitim/skorlama maliyetini kabaca karşılaştırın.

**Çözüm.**

(a) Kesim $[0, 12]$'den düzgün seçilir. 12, $p \in (2, 12)$ ise yalıtılır: olasılık $10/12 = \mathbf{0.833}$.
- $p \in (1, 2)$, olasılık $1/12$: $\{2, 12\}$ kalır, $h = 2$.
- $p \in (0, 1)$, olasılık $1/12$: $\{1, 2, 12\}$ kalır. Bu alt ağaçta 12, $10/11$ olasılıkla bir, $1/11$ olasılıkla iki kesimde yalıtılır: $12/11$. Toplam $h = 1 + 12/11 = 23/11$.

$E[h(12)] = \tfrac{10}{12} + \tfrac{2}{12} + \tfrac{1}{12} \cdot \tfrac{23}{11} = 1 + \tfrac{23}{132} = \mathbf{1.174}$.
$c(4) = 2(\ln 3 + 0.5772) - 2 \cdot 3/4 = 1.852$, $s(12) = 2^{-1.174/1.852} = \mathbf{0.644}$.
(Betikteki `tam_beklenen_derinlik([0, 1, 2, 12], 12)` aynı sonucu verir. Diğer noktalar: 0 → 2.333, 1 → 2.909, 2 → 2.500.)

(b) $\lceil \log_2 256 \rceil = \mathbf 8$. Yol uzunluğu $8 + c(2) = 8 + 1 = \mathbf 9$.

(c) $s = 2^{-1} = \mathbf{0.5}$. Her ağaçta $h = 1$ ise $s = 2^{-1/10.245} = \mathbf{0.935}$. ($s = 1$'e ancak $E[h] \to 0$ ile ulaşılır, pratikte en uç anomaliler 0.8–0.95 bandındadır.)

(d) k-NN: tüm çiftler arası uzaklık $\approx 10^{12}/2$ işlem, yoğun matris $8 \cdot 10^{12}$ bayt (8 TB). KD-ağacı gibi yapılar düşük boyutta yardımcı olur ama yüksek boyutta $O(n^2)$'ye geri döner. İzolasyon Ormanı: eğitim $t \cdot \psi \log_2 \psi \approx 100 \cdot 256 \cdot 8 \approx 2 \cdot 10^5$ işlem (n'den bağımsız!), skorlama $n \cdot t \cdot 8 \approx 8 \cdot 10^8$ karşılaştırma. Yaklaşık **bin kat** daha az iş ve sabit bellek.

**Ek deneme:** Bölüm 5.4'teki sıkı anomali kümesinin standart sapmasını `0.1`'den `0.5`'e ve `1.0`'a çıkarın. (i) $\psi = 4200$'de maskeleme azalıyor mu? (ii) Anomali sayısını 200'den 1000'e çıkarınca $\psi = 64$ hâlâ kurtarıyor mu? (iii) Bölüm 5.8'de ikinci kümeyi $(4, 4)$ yerine $(4, 0)$'a taşıyın (iki küme artık aynı yatay eksende): $(0, 4)$ noktasının skoru nasıl değişiyor, hayalet bölge nereye kayıyor?
