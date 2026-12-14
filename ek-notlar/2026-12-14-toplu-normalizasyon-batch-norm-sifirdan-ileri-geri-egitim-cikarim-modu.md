# Toplu Normalizasyonu (Batch Normalization) Sıfırdan Yazmak: İleri/Geri Geçiş, Ölçek Değişmezliği ve Eğitim–Çıkarım Modu Tuzağı

> **Bağlantılı olduğu dersler:** Ders 3 – Derin Öğrenme Mimarileri · Ders 6 – Yapay Sinir Ağları · Ek not 2026-11-27 (Geri Yayılım), Ek not 2026-12-06 (Momentum/Adam), Ek not 2026-12-12 (Evrişim Katmanı), Ek not 2026-12-13 (Ağırlık Başlatma)
> **Seviye:** Orta · **Gereksinim:** Python 3.8+ ve NumPy (Bölüm 3, 4 ve 7'deki betikler tek başına çalışır; Bölüm 6'daki parça Bölüm 4 betiğinin sonuna eklenir)

## 1. Neden Ayrı Bir Not?

Dünkü notta (2026-12-13) ağırlıkları doğru ölçekle başlatarak aktivasyonların katman katman sönmesini ya da patlamasını önledik. Ama bu yalnızca **başlangıç** için bir garanti: eğitim ilerledikçe ağırlıklar değişir ve her katmanın gördüğü dağılım da kayar. Toplu normalizasyon (BN, Ioffe & Szegedy 2015) bu dağılımı **her adımda** ölçüp yeniden ölçekler. Bu notta:

1. BN'nin ileri geçişini ve bir elle örneği yazacağız.
2. Geri geçiş formülünü türetip gradyan kontrolüyle doğrulayacağız.
3. BN'nin ağırlık ölçeğine **duyarsız** olduğunu ve bunun öğrenme oranına etkisini göreceğiz.
4. 20 katmanlı bir ReLU ağını BN'li ve BN'siz, üç öğrenme oranı ve üç başlatmayla eğitip neyin değiştiğini ölçeceğiz.
5. En sık hatayı, **eğitim modu / çıkarım modu** karışıklığını sayılarla göstereceğiz.
6. Küçük yığın (batch) boyutunda istatistiklerin ne kadar gürültülü olduğunu ölçeceğiz.

## 2. İleri Geçiş

Bir yığında $N$ örnek, bir özellik (nöron/kanal) için değerler $x_1,\dots,x_N$ olsun. BN her özellik için ayrı ayrı:

$$\mu_B = \frac1N\sum_i x_i, \qquad \sigma_B^2 = \frac1N\sum_i (x_i-\mu_B)^2,$$

$$\hat x_i = \frac{x_i-\mu_B}{\sqrt{\sigma_B^2+\varepsilon}}, \qquad y_i = \gamma\,\hat x_i + \beta.$$

- $\hat x$'in yığın içinde ortalaması 0, varyansı (≈)1'dir.
- $\gamma$ ve $\beta$ **öğrenilen** parametrelerdir. Ağ isterse $\gamma=\sqrt{\sigma_B^2+\varepsilon}$, $\beta=\mu_B$ seçerek normalizasyonu geri alabilir; yani BN ifade gücünü azaltmaz, yalnızca **parametrelemeyi** değiştirir.
- $\varepsilon$ (PyTorch'ta $10^{-5}$, Keras'ta $10^{-3}$) sıfıra bölmeyi önler.
- Tam bağlı katmanda istatistikler yığın ekseninde ($N$), evrişimde yığın **ve** uzamsal eksenlerde ($N\cdot H\cdot W$) alınır; her kanalın tek bir $\gamma,\beta$'sı vardır.

### 2.1 Elle bir örnek

$x = [1, 2, 3, 6]$, $\gamma = 2$, $\beta = 0.5$, $\varepsilon = 0$:

- $\mu_B = 12/4 = 3$
- $\sigma_B^2 = (4 + 1 + 0 + 9)/4 = 3.5$, $\sqrt{3.5} \approx 1.8708$
- $\hat x = [-2, -1, 0, 3]/1.8708 = [-1.0690,\ -0.5345,\ 0,\ 1.6036]$
- $y = 2\hat x + 0.5 = [-1.6381,\ -0.5690,\ 0.5,\ 3.7071]$

Dikkat edin: $y$'nin ortalaması $\beta = 0.5$, standart sapması $\gamma = 2$'dir. Girdinin ölçeği ne olursa olsun, çıktının ölçeğini artık $\gamma,\beta$ belirler.

**Doğrudan bir sonuç:** BN'den önceki katmanın sapması ($b$) gereksizdir; $x_i + b$'nin ortalamasını çıkarınca $b$ yok olur. Bu yüzden evrişim katmanları BN'den önce genellikle `bias=False` ile yazılır; kaydırma işini $\beta$ üstlenir.

## 3. Geri Geçiş

Kayıptan gelen gradyan $g_i = \partial L/\partial y_i$ olsun. $\gamma$ ve $\beta$ kolaydır:

$$\frac{\partial L}{\partial \gamma} = \sum_i g_i\,\hat x_i, \qquad \frac{\partial L}{\partial \beta} = \sum_i g_i.$$

$x$'e göre türev zordur, çünkü **her** $x_i$ hem kendi $\hat x_i$'sini hem de $\mu_B$ ve $\sigma_B$ üzerinden **diğer bütün** $\hat x_j$'leri etkiler. $d_i = \partial L/\partial \hat x_i = \gamma g_i$ ve $s = \sqrt{\sigma_B^2+\varepsilon}$ yazalım. Zincir kuralı üç yolu toplar:

- doğrudan: $\partial \hat x_i/\partial x_i = 1/s$,
- ortalama üzerinden: $\partial \mu_B/\partial x_i = 1/N$,
- varyans üzerinden: $\partial \sigma_B^2/\partial x_i = 2(x_i-\mu_B)/N$.

Toplayıp sadeleştirince (ara adımlar Alıştırma e'de):

$$\boxed{\ \frac{\partial L}{\partial x_i} = \frac{1}{N s}\Big(N d_i - \sum_j d_j - \hat x_i \sum_j d_j \hat x_j\Big)\ }$$

Yorum: gelen gradyandan (1) **ortalaması** ve (2) $\hat x$ yönündeki **bileşeni** çıkarılır, kalan $1/s$ ile ölçeklenir. Dolayısıyla $\sum_i \partial L/\partial x_i = 0$: BN, girdisini topluca kaydırmaya karşı kördür, çünkü o kayma zaten ortalamayla birlikte silinecektir.

```python
import numpy as np

def bn_ileri(x, gamma, beta, eps=1e-5):
    mu = x.mean(axis=0)
    var = x.var(axis=0)                 # yanlı (1/N) varyans
    xhat = (x - mu) / np.sqrt(var + eps)
    y = gamma * xhat + beta
    return y, (xhat, var, gamma, eps)

def bn_geri(dy, cache):
    xhat, var, gamma, eps = cache
    N = dy.shape[0]
    dgamma = (dy * xhat).sum(axis=0)
    dbeta = dy.sum(axis=0)
    dxhat = dy * gamma
    dx = (N * dxhat - dxhat.sum(axis=0) - xhat * (dxhat * xhat).sum(axis=0)) / (N * np.sqrt(var + eps))
    return dx, dgamma, dbeta

# Elle örnek (Bölüm 2.1)
x = np.array([[1.0], [2.0], [3.0], [6.0]])
y, c = bn_ileri(x, np.array([2.0]), np.array([0.5]), eps=0.0)
print("xhat =", np.round(c[0].ravel(), 4))
print("y    =", np.round(y.ravel(), 4))

# Gradyan kontrolü: L = sum(W * y), yani dL/dy = W
rng = np.random.default_rng(0)
x = rng.normal(3, 2, size=(8, 5)); g = rng.normal(size=5); b = rng.normal(size=5)
W = rng.normal(size=(8, 5))
L = lambda: (W * bn_ileri(x, g, b)[0]).sum()
y, c = bn_ileri(x, g, b)
dx, dg, db = bn_geri(W, c)

def sayisal(f, a, h=1e-6):
    d = np.zeros_like(a)
    for i in np.ndindex(a.shape):
        a[i] += h; fp = f(); a[i] -= 2*h; fm = f(); a[i] += h
        d[i] = (fp - fm) / (2*h)
    return d

for ad, an, ar in [("dx", dx, x), ("dgamma", dg, g), ("dbeta", db, b)]:
    num = sayisal(L, ar)
    print(f"{ad:7s} göreli hata = {np.linalg.norm(an-num)/np.linalg.norm(an+num):.2e}")
print("sütun bazında |sum(dx)| en büyük:", np.abs(dx.sum(axis=0)).max().round(12))

# Ölçek değişmezliği: z = X @ (a*W) için
X = rng.normal(size=(32, 10)); Wk = rng.normal(size=(10, 4)); G = rng.normal(size=(32, 4))
for a in (1, 10, 100):
    y, c = bn_ileri(X @ (a * Wk), np.ones(4), np.zeros(4))
    dz, _, _ = bn_geri(G, c)
    print(f"a={a:<4} y[0,:2]={np.round(y[0,:2], 5)}  ||dL/dW||={np.linalg.norm(X.T @ dz):.5f}")
```

Çıktı:

```
xhat = [-1.069  -0.5345  0.      1.6036]
y    = [-1.6381 -0.569   0.5     3.7071]
dx      göreli hata = 6.49e-10
dgamma  göreli hata = 1.33e-10
dbeta   göreli hata = 8.63e-11
sütun bazında |sum(dx)| en büyük: 0.0
a=1    y[0,:2]=[-0.11332 -0.53988]  ||dL/dW||=9.23293
a=10   y[0,:2]=[-0.11332 -0.53988]  ||dL/dW||=0.92329
a=100  y[0,:2]=[-0.11332 -0.53988]  ||dL/dW||=0.09233
```

- Üç gradyan da $10^{-9}$ düzeyinde sayısal türevle örtüşüyor (geri yayılım notundaki eşik: $<10^{-7}$ iyi).
- **Ölçek değişmezliği:** $W$'yi 10 ya da 100 ile çarpmak çıktıyı **hiç** değiştirmiyor (BN ölçeği bölüp atıyor), ama gradyanı tam **1/a** kadar küçültüyor. Çünkü $\mathrm{BN}(aWx) = \mathrm{BN}(Wx)$ olduğundan $\nabla_W L(aW) = \tfrac1a \nabla_W L(W)$.

Bunun pratik sonucu: BN'li bir katmanda ağırlık normu $\|W\|$ büyüdükçe **etkin öğrenme oranı** $\eta/\|W\|^2$ gibi küçülür (yön değişimi $\eta\,\|\nabla\|/\|W\| \propto \eta/\|W\|^2$). Büyük başlatılmış ağ yavaş öğrenir; ağırlık çürümesi (weight decay) ise $\|W\|$'yi küçük tutarak etkin öğrenme oranını **artırır**. BN'li ağlarda weight decay'in "düzenlileştirme" değil, örtük bir öğrenme oranı ayarı gibi davranmasının nedeni budur.

## 4. Deney: 20 Katmanlı ReLU Ağı, BN'li ve BN'siz

İki iç içe spiral (2 sınıf, 2000 eğitim / 1000 test noktası), 20 gizli katman × 64 nöron, ReLU, sigmoid çıkış, mini-yığın 64, düz SGD, 30 epok. Beş yapılandırma × üç öğrenme oranı. BN'li modelde test değerlendirmesi **çıkarım modunda** (koşu ortalamalarıyla) yapılıyor.

```python
import numpy as np

def veri(n, rng):
    t = np.sqrt(rng.uniform(0, 1, n)) * 3 * np.pi
    s = rng.integers(0, 2, n)
    r = t / (3 * np.pi); ang = t + s * np.pi
    X = np.c_[r * np.cos(ang), r * np.sin(ang)] + rng.normal(0, 0.03, (n, 2))
    return X, s

class Ag:
    def __init__(self, derinlik, genislik, std, bn, rng):
        boyut = [2] + [genislik] * derinlik
        self.W, self.b, self.g, self.be = [], [], [], []
        for i in range(derinlik):
            s = std if std != "he" else np.sqrt(2 / boyut[i])
            self.W.append(rng.normal(0, s, (boyut[i], boyut[i+1])))
            self.b.append(np.zeros(boyut[i+1]))
            self.g.append(np.ones(boyut[i+1])); self.be.append(np.zeros(boyut[i+1]))
        self.Wo = rng.normal(0, np.sqrt(1 / genislik), (genislik, 1)); self.bo = np.zeros(1)
        self.bn = bn
        self.rm = [np.zeros(genislik) for _ in range(derinlik)]   # koşu ortalaması
        self.rv = [np.ones(genislik) for _ in range(derinlik)]    # koşu varyansı

    def ileri(self, X, egitim=True, mom=0.1, eps=1e-5):
        h = X; self.c = []
        for i in range(len(self.W)):
            z = h @ self.W[i] + self.b[i]
            if self.bn:
                if egitim:                       # yığının kendi istatistikleri
                    mu, var = z.mean(0), z.var(0)
                    n = z.shape[0]
                    self.rm[i] = (1 - mom) * self.rm[i] + mom * mu
                    self.rv[i] = (1 - mom) * self.rv[i] + mom * var * n / max(n - 1, 1)
                else:                            # çıkarım: koşu istatistikleri
                    mu, var = self.rm[i], self.rv[i]
                xh = (z - mu) / np.sqrt(var + eps)
                u = self.g[i] * xh + self.be[i]
                self.c.append((h, xh, var, eps))
            else:
                u = z; self.c.append((h, None, None, None))
            h = np.maximum(u, 0)
            self.c[-1] = self.c[-1] + (u,)
        self.hs = h
        return h @ self.Wo + self.bo

    def geri_ve_adim(self, logit, y, lr):
        N = len(y)
        p = 1 / (1 + np.exp(-np.clip(logit[:, 0], -50, 50)))
        d = ((p - y) / N)[:, None]
        dWo = self.hs.T @ d; dbo = d.sum(0)
        dh = d @ self.Wo.T
        self.Wo -= lr * dWo; self.bo -= lr * dbo
        for i in reversed(range(len(self.W))):
            h, xh, var, eps, u = self.c[i]
            du = dh * (u > 0)
            if self.bn:
                dg = (du * xh).sum(0); dbe = du.sum(0)
                dxh = du * self.g[i]
                dz = (N * dxh - dxh.sum(0) - xh * (dxh * xh).sum(0)) / (N * np.sqrt(var + eps))
                self.g[i] -= lr * dg; self.be[i] -= lr * dbe
            else:
                dz = du
            dW = h.T @ dz; db = dz.sum(0)
            dh = dz @ self.W[i].T
            self.W[i] -= lr * dW; self.b[i] -= lr * db

def kayip_dogruluk(ag, X, y, egitim=False):
    with np.errstate(all="ignore"):
        lo = ag.ileri(X, egitim=egitim)[:, 0]
        p = 1 / (1 + np.exp(-np.clip(lo, -50, 50)))
        L = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
        return L, np.mean((lo > 0) == y)

def egit(std, bn, lr, Xtr, ytr, epok=30, tohum=7):
    r = np.random.default_rng(tohum)
    ag = Ag(20, 64, std, bn, r)
    for ep in range(epok):
        idx = r.permutation(len(ytr))
        with np.errstate(all="ignore"):
            for k in range(0, len(ytr), 64):
                j = idx[k:k+64]
                ag.geri_ve_adim(ag.ileri(Xtr[j]), ytr[j], lr)
    return ag

rng = np.random.default_rng(1)
Xtr, ytr = veri(2000, rng); Xte, yte = veri(1000, rng)

if __name__ == "__main__":
    ayarlar = [("std=0.01, BN yok", 0.01, False), ("He, BN yok", "he", False),
               ("std=0.01, BN var", 0.01, True), ("He, BN var", "he", True),
               ("std=1, BN var", 1.0, True)]
    for lr in (0.02, 0.1, 0.5):
        for ad, std, bn in ayarlar:
            L, a = kayip_dogruluk(egit(std, bn, lr, Xtr, ytr), Xte, yte)
            print(f"lr={lr:<5}{ad:18s} test kaybı {L:.3f}  doğruluk {a:.3f}")
```

30 epok sonunda test **doğruluğu** (parantez içinde 5. epoktaki doğruluk):

| Yapılandırma | lr = 0.02 | lr = 0.1 | lr = 0.5 |
|---|---|---|---|
| std = 0.01, BN yok | 0.496 (0.496) | 0.496 (0.496) | 0.496 (0.496) |
| He, BN yok | **0.999** (0.629) | 0.504 (0.586) | 0.496 (0.496) |
| std = 0.01, BN var | 0.886 (0.911) | **0.997** (0.972) | 0.952 (0.903) |
| He, BN var | 0.994 (0.918) | 0.991 (0.991) | 0.947 (0.523) |
| std = 1, BN var | 0.794 (0.526) | 0.952 (0.684) | **0.986** (0.818) |

Tablonun dürüst okuması:

1. **BN başlatma hatasını affettiriyor.** std = 0.01 ile BN'siz ağ dünkü nottaki gibi hiç öğrenemiyor (0.496 = yazı tura). Aynı kötü başlatma BN ile 0.997'ye çıkıyor, çünkü her katman sinyali yeniden 1 ölçeğine çekiyor; 20 katman boyunca $0.01$'lik çarpan birikemiyor.
2. **BN daha büyük öğrenme oranlarına izin veriyor.** BN'siz He ağı lr = 0.1'de dağılıyor (30. epokta test kaybı 2.9'a çıktı, doğruluk 0.504) ve lr = 0.5'te hiç başlayamıyor. BN'li ağlar üç öğrenme oranının hepsinde öğreniyor ve 5. epokta çoğunlukla çok daha ileride (He + BN, lr = 0.1: 5. epokta zaten 0.991).
3. **BN sihirli değnek değil.** Doğru öğrenme oranıyla (0.02) He başlatmalı BN'siz ağ **en iyi** sonucu (0.999) verdi. BN'nin asıl kazancı, iyi bir ayarı bulmayı kolaylaştırması ve hassasiyeti azaltmasıdır.
4. **std = 1 + BN satırı Bölüm 3'teki ölçek değişmezliğinin canlı örneği.** Ağırlıklar He'den ~5.7 kat büyük, etkin öğrenme oranı ~$5.7^2 \approx 32$ kat küçük. Bu yüzden lr = 0.02'de yavaş (0.794) ama lr = 0.5'te en iyisi (0.986).
5. BN'li satırlarda epoklar arası dalgalanma var (ör. std = 0.01 + BN, lr = 0.02: 0.911 → 0.886). Bunun bir kısmı Bölüm 7'deki yığın gürültüsünden, bir kısmı da koşu ortalamalarının son birkaç yığına ağırlık vermesinden gelir.

## 5. Neden İşe Yarıyor? (Kısa ve Temkinli)

Orijinal makale etkiyi "iç kovaryat kayması"nın (internal covariate shift) azaltılmasıyla açıkladı: her katmanın girdisinin dağılımı eğitim boyunca kaymasın. Sonraki çalışmalar (Santurkar ve ark. 2018) bu açıklamanın zayıf olduğunu, asıl etkinin kayıp yüzeyini **daha düzgün** (gradyanlar daha öngörülebilir) yapması olduğunu savundu. Bu notta doğrudan gördüklerimiz:

- ileri sinyalin ölçeği katman sayısından bağımsız hâle geliyor (Bölüm 4, madde 1),
- ağırlık ölçeği çıktıyı etkilemiyor, yalnızca etkin öğrenme oranını etkiliyor (Bölüm 3),
- bu iki etki birlikte daha büyük ve daha az hassas öğrenme oranlarına izin veriyor (Bölüm 4, madde 2).

Ek bir yan etki: her örneğin çıktısı yığındaki **diğer örneklere** bağlı olduğu için eğitim sırasında küçük bir gürültü eklenir; bu, dropout'a benzer hafif bir düzenlileştirme etkisi yapar.

## 6. Eğitim Modu ve Çıkarım Modu

Eğitimde $\mu_B, \sigma_B^2$ yığından hesaplanır. Ama çıkarımda (test, canlı sistem) tek bir örnek gelebilir ya da sonuç, yanında hangi örneklerin olduğuna **bağlı olmamalıdır**. Bu yüzden eğitim boyunca üstel hareketli ortalama tutulur:

$$\hat\mu \leftarrow (1-m)\,\hat\mu + m\,\mu_B, \qquad \hat\sigma^2 \leftarrow (1-m)\,\hat\sigma^2 + m\,\tfrac{N}{N-1}\sigma_B^2$$

ve çıkarımda $\hat x = (x - \hat\mu)/\sqrt{\hat\sigma^2+\varepsilon}$ kullanılır. Bu artık **sabit bir doğrusal dönüşümdür**; bir önceki doğrusal katmana gömülebilir (folding): $W' = \tfrac{\gamma}{\sqrt{\hat\sigma^2+\varepsilon}}\,W$, $b' = \tfrac{\gamma\,(b-\hat\mu)}{\sqrt{\hat\sigma^2+\varepsilon}} + \beta$.

Aşağıdaki parçayı Bölüm 4 betiğinin **sonuna** ekleyin. He + BN, lr = 0.02 ile eğitilmiş ağı farklı biçimlerde değerlendiriyoruz (`egitim=True`, PyTorch'ta `model.eval()` çağırmayı **unutmak** demektir):

```python
ag = egit("he", True, 0.02, Xtr, ytr)

def dogruluk(boyut, sirala, egitim):
    rm, rv = [m.copy() for m in ag.rm], [v.copy() for v in ag.rv]   # koşu istatistiklerini koru
    Xs, ys = Xte, yte
    if sirala:
        o = np.argsort(ys, kind="stable"); Xs, ys = Xs[o], ys[o]
    tah = []
    with np.errstate(all="ignore"):
        for k in range(0, len(ys), boyut):
            tah.append(ag.ileri(Xs[k:k+boyut], egitim=egitim)[:, 0] > 0)
    ag.rm, ag.rv = rm, rv
    return np.mean(np.concatenate(tah) == ys)

print("eval modu,  yığın 1000                 :", dogruluk(1000, False, False))
print("eval modu,  yığın 1                    :", dogruluk(1, False, False))
print("train modu, yığın 1000 karışık         :", dogruluk(1000, False, True))
print("train modu, yığın 16 karışık           :", dogruluk(16, False, True))
print("train modu, yığın 16 sınıfa göre sıralı:", dogruluk(16, True, True))
print("train modu, yığın 1                    :", dogruluk(1, False, True))
```

```
eval modu,  yığın 1000                 : 0.994
eval modu,  yığın 1                    : 0.994
train modu, yığın 1000 karışık         : 0.979
train modu, yığın 16 karışık           : 0.772
train modu, yığın 16 sınıfa göre sıralı: 0.505
train modu, yığın 1                    : 0.504
```

- **Çıkarım modunda** sonuç yığın boyutundan bağımsız: 1000'lik yığın da tek tek örnek de 0.994.
- **Eğitim modunda** aynı ağ, aynı ağırlıklar: büyük karışık yığında 0.979'a, 16'lık yığında 0.772'ye düşüyor. Model artık bir örneğe değil, **yığına** tahmin üretiyor.
- Yığın tek sınıftan oluşursa (sıralı veri, ör. bir sınıfın dosyalarının art arda okunması) 0.505: yığın ortalaması çıkarılınca sınıfı ayıran bilgi de çıkarılmış oluyor.
- Yığın boyutu 1: $x - \mu_B = 0$, her katmanın çıktısı yalnızca $\beta$; ağ her girdiye aynı cevabı veriyor. (PyTorch eğitim modunda `BatchNorm1d`'e tek örnek verince bu yüzden *"Expected more than 1 value per channel"* hatası atar.)

## 7. Küçük Yığınlarda İstatistik Gürültüsü

Yığın ortalaması gerçek ortalamanın $\sigma/\sqrt N$ standart sapmalı bir tahminidir; yığın standart sapması ise küçük $N$'de sistematik olarak **küçük** çıkar.

```python
import numpy as np
r = np.random.default_rng(0)
pop = r.normal(2.0, 3.0, 1_000_000)          # gerçek μ = 2, σ = 3
for N in (2, 4, 8, 32, 128):
    mus, sds = [], []
    for _ in range(20000):
        s = pop[r.integers(0, len(pop), N)]
        mus.append(s.mean()); sds.append(s.std())
    print(f"N={N:<4} std(mu_B)={np.std(mus):.3f} (σ/√N={3/np.sqrt(N):.3f})  ort(σ_B)={np.mean(sds):.3f}")
```

```
N=2    std(mu_B)=2.117 (σ/√N=2.121)  ort(σ_B)=1.697
N=4    std(mu_B)=1.499 (σ/√N=1.500)  ort(σ_B)=2.388
N=8    std(mu_B)=1.064 (σ/√N=1.061)  ort(σ_B)=2.714
N=32   std(mu_B)=0.534 (σ/√N=0.530)  ort(σ_B)=2.935
N=128  std(mu_B)=0.265 (σ/√N=0.265)  ort(σ_B)=2.984
```

- $N = 2$'de yığın ortalamasının hatası neredeyse $\sigma$ kadar (2.1 vs 3), ve $\sigma_B$ gerçeğin %57'si. Normalizasyon her adımda bambaşka bir ölçekle yapılıyor.
- $N \ge 32$'de durum makul. Bu yüzden BN, büyük görüntülerle GPU belleği yalnızca 2–4 örneklik yığınlara yettiğinde (segmentasyon, tespit) kötüleşir.
- Çözümler: **Layer Norm** (istatistikleri örnek başına, özellik ekseninde alır; yığından bağımsızdır, Transformer'larda ve RNN'lerde standarttır, eğitim/çıkarım farkı yoktur), **Group Norm** (kanalları gruplara bölüp örnek başına normalize eder; küçük yığınlı CNN'lerde), çok GPU'da **SyncBatchNorm**.

| | Batch Norm | Layer Norm |
|---|---|---|
| İstatistik ekseni | yığın (+ uzamsal) | örneğin kendi özellikleri |
| Yığın boyutuna bağlı mı? | Evet | Hayır |
| Eğitim/çıkarım farkı | Var (koşu ortalaması) | Yok |
| Tipik kullanım | CNN, büyük yığın | Transformer, RNN, küçük yığın |

## 8. Kütüphanelerdeki Karşılığı

```python
# PyTorch
import torch.nn as nn
blok = nn.Sequential(
    nn.Conv2d(64, 128, 3, padding=1, bias=False),   # BN sapmayı zaten siler
    nn.BatchNorm2d(128, eps=1e-5, momentum=0.1),    # koşu = 0.9·eski + 0.1·yeni
    nn.ReLU(),
)
model.train()   # yığın istatistikleri + koşu ortalaması güncellenir
model.eval()    # koşu istatistikleri kullanılır  ← değerlendirmeden önce ŞART

# Keras
from tensorflow import keras
katman = keras.layers.BatchNormalization(momentum=0.99, epsilon=1e-3)
# koşu = 0.99·eski + 0.01·yeni → Keras'ın momentum'u = 1 − PyTorch'un momentum'u
# model.fit eğitim modunda, model.predict / model(x, training=False) çıkarım modunda çalışır
```

- **Momentum tanımları zıt:** PyTorch `momentum=0.1` ≡ Keras `momentum=0.9`. Bir modeli taşırken bunu ters çevirmeyi unutmak, koşu istatistiklerini ya çok yavaş ya çok hızlı günceller.
- PyTorch koşu varyansında yansız ($N-1$) tahmini kullanır, normalizasyonda yanlı ($N$) olanı; yukarıdaki NumPy kodu da öyle.
- İnce ayarda (fine-tuning) küçük veriyle çalışırken BN katmanlarını dondurmak (`eval` modunda tutmak) yaygın bir uygulamadır; Keras'ta `layer.trainable = False` BN'yi otomatik olarak çıkarım modunda çalıştırır.

## 9. Sık Yapılan Hatalar

1. **Değerlendirmeden önce `model.eval()` çağırmamak.** Sonuçlar yığın boyutuna ve yığının içeriğine bağlı hâle gelir; sıralı test verisinde doğruluk yazı turaya iner (Bölüm 6: 0.994 → 0.505).
2. **Doğrulama/test verisiyle koşu istatistiklerini güncellemek.** Eğitim modunda test verisinden geçmek, `torch.no_grad()` altında bile koşu ortalamalarını değiştirir; bu bir tür **veri sızıntısıdır** (bkz. 2026-11-18).
3. **Çok küçük yığınla BN kullanmak.** $N = 2$'de istatistikler neredeyse rastgele (Bölüm 7); Group/Layer Norm'a geçin.
4. **Yığın içi korelasyonu göz ardı etmek.** Aynı sınıftan ya da aynı kaynaktan gelen örneklerle dolu yığınlar BN istatistiklerini bozar; veriyi karıştırın (`shuffle=True`).
5. **BN'den önce sapma (bias) eklemek.** Zararsız ama boşa parametre; ortalama çıkarılırken silinir.
6. **BN'li ağda ağırlık ölçeğini anlamsız sanmak.** Çıktıyı etkilemez ama etkin öğrenme oranını $1/\|W\|^2$ ile ölçekler; weight decay ve öğrenme oranı birlikte ayarlanmalıdır (Bölüm 3, Bölüm 4 std = 1 satırı).
7. **Keras ve PyTorch momentum değerlerini birebir kopyalamak.** 0.1 ile 0.99 aynı anlamda değildir (Bölüm 8).
8. **BN'yi iyi başlatma ve doğru öğrenme oranının yerine koymak.** Hassasiyeti azaltır, ama iyi ayarlanmış BN'siz bir ağ da aynı (bu deneyde biraz daha iyi) sonuca ulaşabilir (Bölüm 4, madde 3).

## 10. Alıştırma

**a)** $x = [2, 4, 6, 8]$, $\gamma = 1$, $\beta = 0$, $\varepsilon = 0$ için $\hat x$'i hesaplayın. Aynı yığına her elemana 100 ekleseniz ya da hepsini 10 ile çarpsanız ne değişir?

**b)** Yığın boyutu $N = 2$ iken ($x_1 \neq x_2$, $\varepsilon = 0$) $\hat x$'in değerleri girdiden bağımsız olarak ne olur? Bu, $N = 2$'nin neden kötü olduğu hakkında ne söylüyor?

**c)** Koşu ortalaması $\hat\mu = 0$'dan başlıyor, PyTorch `momentum=0.1` ile her yığında gerçek ortalama $\mu = 5$ geliyor. Kaç yığın sonra $\hat\mu$ 4.9'u geçer? Keras `momentum=0.99` ile kaç yığın gerekir?

**d)** Bir $3\times 3$ evrişim katmanı 64 kanaldan 128 kanala çıkıyor ve ardından `BatchNorm2d(128)` geliyor. BN'nin **öğrenilen** parametre sayısı ve **koşu istatistiği** (öğrenilmeyen tampon) sayısı nedir? `bias=False` ile toplam kaç parametre tasarruf edilir?

**e)** Bölüm 3'teki $\partial L/\partial x_i$ formülünü türetin. İpucu: $\partial L/\partial \sigma_B^2 = \sum_j d_j (x_j-\mu_B)\cdot(-\tfrac12) s^{-3}$ ve $\partial L/\partial \mu_B = -\tfrac1s\sum_j d_j$ (varyans teriminin $\mu_B$ üzerinden katkısı $\sum_j (x_j-\mu_B) = 0$ olduğu için düşer).

<details>
<summary>Çözümler</summary>

**a)** $\mu_B = 5$, $\sigma_B^2 = (9+1+1+9)/4 = 5$, $\sqrt5 \approx 2.236$. $\hat x = [-3, -1, 1, 3]/2.236 = [-1.342, -0.447, 0.447, 1.342]$. 100 eklemek ortalamayı 105 yapar, farklar aynı kalır → $\hat x$ **aynı**. 10 ile çarpmak hem farkları hem standart sapmayı 10 katına çıkarır → $\hat x$ yine **aynı**. BN kaydırmaya ve (pozitif) ölçeklemeye karşı değişmezdir.

**b)** $\mu_B = (x_1+x_2)/2$, $x_1 - \mu_B = (x_1-x_2)/2$, $\sigma_B = |x_1-x_2|/2$. Dolayısıyla $\hat x = [\pm1, \mp1]$: büyük olan $+1$, küçük olan $-1$. Normalizasyondan sonra yalnızca **hangisinin büyük olduğu** bilgisi kalır, ne kadar büyük olduğu tamamen silinir. (Bölüm 7'deki $N=2$, ort$(\sigma_B) = 1.697 \approx 3/\sqrt\pi$ değeri de bu $|x_1-x_2|/2$ ifadesinin beklenen değeridir.)

**c)** $k$ yığın sonra $\hat\mu = 5\,(1-(1-m)^k)$. $4.9$ için $(1-m)^k < 0.02$. PyTorch ($1-m = 0.9$): $k > \ln 0.02/\ln 0.9 \approx 37.1$ → **38 yığın**. Keras ($1-m = 0.99$): $k > \ln 0.02/\ln 0.99 \approx 389.2$ → **390 yığın**. Keras'ta kısa bir eğitimden sonra koşu istatistikleri hâlâ başlangıç değerlerine yakın olabilir; "eğitimde iyi, `predict`'te kötü" şikâyetinin klasik nedenlerinden biri budur.

**d)** Öğrenilen: $\gamma$ ve $\beta$, kanal başına 2 → $2 \cdot 128 = 256$. Koşu istatistiği: ortalama ve varyans → $256$ (PyTorch ayrıca bir `num_batches_tracked` sayacı tutar). Evrişim sapması 128 parametredir; `bias=False` ile **128** parametre tasarruf edilir (evrişimin $3\cdot3\cdot64\cdot128 = 73\,728$ ağırlığının yanında küçük, ama tamamen gereksiz).

**e)** $\hat x_i = (x_i-\mu_B)/s$. Toplam türev:
$$\frac{\partial L}{\partial x_i} = \frac{d_i}{s} + \frac{\partial L}{\partial \sigma_B^2}\cdot\frac{2(x_i-\mu_B)}{N} + \frac{\partial L}{\partial \mu_B}\cdot\frac1N.$$
İpuçlarını yerine koyup $x_j - \mu_B = s\,\hat x_j$ yazınca: ikinci terim $-\tfrac12 s^{-3}\, s \sum_j d_j \hat x_j \cdot \tfrac{2 s \hat x_i}{N} = -\tfrac{\hat x_i}{N s}\sum_j d_j\hat x_j$, üçüncü terim $-\tfrac{1}{Ns}\sum_j d_j$. Ortak $\tfrac{1}{Ns}$ parantezine alınca
$$\frac{\partial L}{\partial x_i} = \frac{1}{Ns}\Big(N d_i - \sum_j d_j - \hat x_i\sum_j d_j\hat x_j\Big).$$
Toplamı: $\sum_i \hat x_i = 0$ olduğu için $\sum_i \partial L/\partial x_i = \tfrac{1}{Ns}(N\sum d - N\sum d - 0) = 0$.

</details>

## 11. Özet

- BN her özelliği yığın ortalaması ve standart sapmasıyla normalize eder, sonra öğrenilen $\gamma,\beta$ ile yeniden ölçekler. Önceki katmanın sapması gereksiz hâle gelir.
- Geri geçiş gelen gradyandan ortalamayı ve $\hat x$ yönündeki bileşeni çıkarır; gradyan kontrolüyle $10^{-9}$ düzeyinde doğrulandı.
- BN ağırlık ölçeğine duyarsızdır: $W \to aW$ çıktıyı değiştirmez, gradyanı $1/a$ ile küçültür. Bu yüzden ağırlık normu ve weight decay etkin öğrenme oranını belirler.
- 20 katmanlı ReLU ağında BN, std = 0.01 gibi başlatmayı (0.496 → 0.997) ve BN'siz ağın dağıldığı öğrenme oranlarını (lr = 0.1 ve 0.5) kurtardı. Ama iyi ayarlanmış BN'siz He ağı da 0.999'a ulaştı: BN'nin asıl kazancı **sağlamlıktır**.
- Çıkarımda koşu istatistikleri kullanılmalıdır. `eval()` unutulursa aynı ağ 0.994 yerine yığına göre 0.772 ya da 0.505 verir; yığın boyutu 1'de sabit tahmin üretir.
- Küçük yığınlarda ($N < 8$) istatistikler çok gürültülüdür; Layer Norm veya Group Norm tercih edin. PyTorch ve Keras'ın `momentum` tanımları birbirinin tersidir.
