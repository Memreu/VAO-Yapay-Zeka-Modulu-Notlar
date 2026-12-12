# Evrişim (Convolution) Katmanını Sıfırdan Yazmak: Dolgu, Adım, Çıktı Boyutu, Havuzlama ve Parametre Paylaşımı

> **Bağlantılı olduğu dersler:** Ders 3 – Derin Öğrenme Mimarileri · Ders 6 – Yapay Sinir Ağları · Ek not 2026-11-20 (Gradyan İnişi), Ek not 2026-11-27 (Geri Yayılım), Ek not 2026-11-28 (Dikkat Mekanizması)
> **Seviye:** Orta · **Gereksinim:** Sadece standart Python (ek kütüphane yok, Python 3.8+); doğrulama için isteğe bağlı NumPy

## 1. Neden Ayrı Bir Not?

Geri yayılım notunda (2026-11-27) **tam bağlı** (dense) bir ağı, dikkat notunda (2026-11-28) Transformer'ın çekirdeğini sıfırdan yazdık. Görüntü verisinde en çok kullanılan yapı taşı olan **evrişim katmanı** (CNN'lerin "C"si) ise hep hazır bir `Conv2d` kutusu olarak kaldı. Bu notta:

1. Evrişimi (aslında derin öğrenmedeki hâliyle **çapraz korelasyonu**) dört iç içe döngüyle yazıp küçük bir örneği elle hesaplayacağız.
2. Dolgu (*padding*) ve adım (*stride*) ile **çıktı boyutu formülünü** türetip kodla doğrulayacağız.
3. **Öteleme eş değişkenliğini** (*translation equivariance*) ve maks havuzlamanın (*max pooling*) bunu nasıl **yaklaşık değişmezliğe** çevirdiğini sayılarla göreceğiz.
4. **Parametre paylaşımının** tam bağlı katmana göre kaç kat tasarruf sağladığını hesaplayacağız.
5. Geri yayılım formüllerini türetip gradyan kontrolü yapacağız ve gizli bir Sobel çekirdeğini **veriden öğreneceğiz**.
6. Üst üste konan katmanların **alıcı alanını** (*receptive field*) hesaplayacağız.

## 2. Tanım: Kaydır, Çarp, Topla

Girdi $X$ ($n \times n$), çekirdek (filtre) $K$ ($k \times k$). Derin öğrenme kütüphanelerinin "conv" dediği işlem:

$$Y[i, j] = \sum_{a=0}^{k-1} \sum_{b=0}^{k-1} X[i\,s + a,\; j\,s + b]\; K[a, b]$$

Yani çekirdeği resmin üzerinde $s$ adımla kaydırır, her konumda üst üste gelen değerleri çarpıp toplarız. Matematikteki **evrişimde** ise çekirdek önce 180° çevrilir: $(X * K)[i,j] = \sum_{a,b} X[i+a, j+b]\,K[k-1-a,\, k-1-b]$. Çekirdekler zaten öğrenildiği için bu fark eğitimi etkilemez (ağ çevrilmiş çekirdeği öğrenir), ama elle tasarlanmış bir filtreyi (ör. Sobel) başka bir kütüphaneden taşırken işaretin ters çıkmasına yol açar (Bölüm 5.3).

Gerçek bir katmanda girdinin $C_{in}$ kanalı (RGB için 3) vardır ve her çıktı kanalı için ayrı bir $C_{in} \times k \times k$ çekirdek ile bir sapma (*bias*) bulunur:

$$Y_o[i,j] = b_o + \sum_{c=1}^{C_{in}} \sum_{a,b} X_c[i\,s+a,\, j\,s+b]\, K_{o,c}[a,b].$$

Bu not, fikirleri sade tutmak için tek kanallı hâli yazar; çok kanallı hâl, kanallar üzerinde bir toplam daha eklemekten ibarettir.

### 2.1 Çıktı boyutu

Her kenara $p$ sıfır eklenince genişlik $n + 2p$ olur. Çekirdeğin sol üst köşesi $0, s, 2s, \dots$ konumlarına gelebilir ve sağ kenarı taşmamalıdır: $i\,s + k \le n + 2p$. Buradan

$$\boxed{\,n_{\text{çıkış}} = \left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1\,}$$

- $p = 0, s = 1$ (**valid**): $n - k + 1$; her katmanda resim $k-1$ piksel küçülür.
- $p = (k-1)/2, s = 1$ (**same**, tek $k$ için): $n$; boyut korunur.
- $s = 2$: boyut yaklaşık yarıya iner (havuzlamaya alternatif).

Taban ($\lfloor\cdot\rfloor$) işareti önemlidir: $n = 7$ ve $n = 8$ için ($k = 3, p = 0, s = 2$) ikisi de 3 verir; 8'lik girdinin son sütunu **hiç okunmaz**.

### 2.2 Maks havuzlama

$k \times k$ pencerelerde (genelde $2\times2$, $s = 2$) en büyük değeri alır, öğrenilecek parametresi yoktur. Boyutu yarıya indirir ve küçük kaymalara karşı çıktıyı daha kararlı yapar (Bölüm 5.4).

## 3. Elle Bir Örnek: Dikey Kenarı Bulmak

Solu koyu (0), sağı açık (9) bir $4 \times 4$ resim ve yatay türev alan Sobel çekirdeği:

$$X = \begin{bmatrix} 0&0&9&9\\0&0&9&9\\0&0&9&9\\0&0&9&9 \end{bmatrix}, \qquad K = \begin{bmatrix} -1&0&1\\-2&0&2\\-1&0&1 \end{bmatrix}$$

**Dolgusuz ($p=0$):** çıktı $\lfloor(4 - 3)/1\rfloor + 1 = 2$, yani $2\times2$.

- $Y[0,0]$: pencere 0–2. sütunlar. Sol sütun (0'lar) $-1, -2, -1$ ile, sağ sütun (9'lar) $+1, +2, +1$ ile çarpılır: $0 + 9\cdot(1+2+1) = 36$.
- $Y[0,1]$: pencere 1–3. sütunlar. Sol sütun yine 0, sağ sütun yine 9: $36$.
- Satırlar aynı olduğundan alt satır da 36'dır: $Y = \begin{bmatrix} 36 & 36 \\ 36 & 36 \end{bmatrix}$.

**Dolgu $p = 1$** ile çıktı $4 \times 4$ olur. Köşe hücresi $Y[0,1]$ için pencerenin üst satırı dolgudur (0), bu yüzden yalnızca $9\cdot(2 + 1) = 27$ kalır. Son sütunda pencerenin solunda 9'lar (negatif ağırlıklar), sağında dolgu vardır: $-27$ ve $-36$. Bu **sahte kenar**, dolgunun resim dışını "siyah" varsaymasından doğar:

```
   0.0   27.0   27.0  -27.0
   0.0   36.0   36.0  -36.0
   0.0   36.0   36.0  -36.0
   0.0   27.0   27.0  -27.0
```

Kod çıktısı (Bölüm 5) bu iki matrisi birebir verir.

## 4. Geri Yayılım: Gradyanlar da Evrişimdir

Kayıp $L = \tfrac12 \sum_{i,j} (Y[i,j] - T[i,j])^2$ ve $G = \partial L / \partial Y = Y - T$ olsun ($s = 1, p = 0$).

**Çekirdeğe göre:** $K[a,b]$, her $Y[i,j]$'ye $X[i+a, j+b]$ katsayısıyla girer:

$$\frac{\partial L}{\partial K[a,b]} = \sum_{i,j} G[i,j]\; X[i+a,\, j+b] \quad\Longrightarrow\quad \frac{\partial L}{\partial K} = \operatorname{korelasyon}(X, G).$$

Yani çekirdeğin gradyanı, **girdinin çıkış gradyanıyla korelasyonudur** ($G$ çekirdek rolünde).

**Girdiye göre:** $X[u,v]$, $u = i + a$ olan tüm $(i, a)$ çiftlerinden etkilenir:

$$\frac{\partial L}{\partial X[u,v]} = \sum_{a,b} G[u-a,\, v-b]\; K[a,b] \quad\Longrightarrow\quad \frac{\partial L}{\partial X} = \operatorname{evrişim}_{\text{tam}}(G, K),$$

burada "tam" (*full*) evrişim, $G$'ye her kenardan $k-1$ dolgu ekleyip **çevrilmiş** çekirdekle korelasyon almaktır; sonuç tekrar $n \times n$ olur. İleri geçişte korelasyon, geri geçişte (girdiye göre) evrişim çıkması, Bölüm 2'deki çevirme farkının doğal sonucudur.

**Sapma:** $\partial L / \partial b = \sum_{i,j} G[i,j]$. Havuzlamada gradyan yalnızca penceredeki **en büyük** elemana geçer, diğerleri 0 alır.

## 5. Çalışan Örnek (Kütüphanesiz)

### 5.1 Kod

```python
import random, math

# ---------- Temel işlemler ----------
def pad(X, p):
    if p == 0:
        return [row[:] for row in X]
    w = len(X[0]) + 2 * p
    Z = [[0.0] * w for _ in range(p)]
    return Z + [[0.0] * p + row + [0.0] * p for row in X] + [[0.0] * w for _ in range(p)]

def cikti_boyutu(n, k, p, s):
    return (n + 2 * p - k) // s + 1

def korelasyon2d(X, K, p=0, s=1):
    """Derin öğrenmedeki 'conv': çekirdek ÇEVRİLMEDEN kaydırılır."""
    Xp = pad(X, p)
    k = len(K)
    H = cikti_boyutu(len(X), k, p, s)
    W = cikti_boyutu(len(X[0]), k, p, s)
    return [[sum(Xp[i * s + a][j * s + b] * K[a][b]
                 for a in range(k) for b in range(k))
             for j in range(W)] for i in range(H)]

def cevir(K):
    return [row[::-1] for row in K[::-1]]

def evrisim2d(X, K, p=0, s=1):
    """Matematikteki evrişim: çekirdek 180° çevrilir."""
    return korelasyon2d(X, cevir(K), p, s)

def maks_havuz(X, k=2, s=2):
    H = (len(X) - k) // s + 1
    W = (len(X[0]) - k) // s + 1
    return [[max(X[i * s + a][j * s + b] for a in range(k) for b in range(k))
             for j in range(W)] for i in range(H)]

def goster(M, f="{:6.1f}"):
    for r in M:
        print(" ".join(f.format(v) for v in r))

# ---------- 1) Elle örnek ----------
print("=== 1) Elle örnek: dikey kenar ===")
X = [[0, 0, 9, 9],
     [0, 0, 9, 9],
     [0, 0, 9, 9],
     [0, 0, 9, 9]]
SOBEL_X = [[-1, 0, 1],
           [-2, 0, 2],
           [-1, 0, 1]]
goster(korelasyon2d(X, SOBEL_X))
print("dolgu p=1:")
goster(korelasyon2d(X, SOBEL_X, p=1))
print("evrişim (çevrilmiş çekirdek):")
goster(evrisim2d(X, SOBEL_X))

# ---------- 2) Çıktı boyutu formülü ----------
print("\n=== 2) Çıktı boyutu formülü ===")
for n, k, p, s in [(28, 3, 0, 1), (28, 3, 1, 1), (28, 5, 2, 1), (28, 3, 1, 2), (7, 3, 0, 2), (8, 3, 0, 2)]:
    Xr = [[1.0] * n for _ in range(n)]
    Kr = [[1.0] * k for _ in range(k)]
    Y = korelasyon2d(Xr, Kr, p, s)
    print(f"n={n:2d} k={k} p={p} s={s} -> formül {cikti_boyutu(n,k,p,s):2d}, gerçek {len(Y)}x{len(Y[0])}")

# ---------- 3) Korelasyon vs evrişim ----------
print("\n=== 3) Asimetrik çekirdekte fark ===")
D = [[0.0] * 5 for _ in range(5)]; D[2][2] = 1.0   # tek nokta (delta)
K = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
print("korelasyon(delta, K):"); goster(korelasyon2d(D, K, p=1), "{:4.0f}")
print("evrişim(delta, K):");   goster(evrisim2d(D, K, p=1), "{:4.0f}")

# ---------- 4) Öteleme eş değişkenliği ve havuzlama ----------
print("\n=== 4) Öteleme ===")
random.seed(0)
def rastgele_resim(n):
    return [[random.random() for _ in range(n)] for _ in range(n)]
def otele(X, dy, dx):
    n, m = len(X), len(X[0])
    return [[X[i - dy][j - dx] if 0 <= i - dy < n and 0 <= j - dx < m else 0.0
             for j in range(m)] for i in range(n)]
Kr = [[random.gauss(0, 1) for _ in range(3)] for _ in range(3)]
A = [[0.0] * 16 for _ in range(16)]
for i in range(16):
    for j in range(16):
        if 4 <= i < 9 and 4 <= j < 9:
            A[i][j] = random.random()
B = otele(A, 1, 2)
YA = korelasyon2d(A, Kr, p=1); YB = korelasyon2d(B, Kr, p=1)
fark = max(abs(otele(YA, 1, 2)[i][j] - YB[i][j]) for i in range(16) for j in range(16))
print("max|otele(conv(A)) - conv(otele(A))| =", f"{fark:.2e}")
# havuzlama sonrası (yaklaşık) değişmezlik: göreli değişim
def relu(M): return [[max(0.0, v) for v in r] for r in M]
def goreli_fark(P, Q):
    pay = sum((P[i][j] - Q[i][j]) ** 2 for i in range(len(P)) for j in range(len(P[0])))
    payda = sum(P[i][j] ** 2 for i in range(len(P)) for j in range(len(P[0])))
    return math.sqrt(pay / payda)
random.seed(2)
for kaydir in (1, 2):
    t0 = t1 = t2 = 0.0
    for _ in range(200):
        A2 = [[0.0] * 16 for _ in range(16)]
        for i in range(4, 12):
            for j in range(4, 12):
                A2[i][j] = random.random()
        Y0 = relu(korelasyon2d(A2, Kr, p=1))
        Y1 = relu(korelasyon2d(otele(A2, 0, kaydir), Kr, p=1))
        t0 += goreli_fark(Y0, Y1)
        t1 += goreli_fark(maks_havuz(Y0), maks_havuz(Y1))
        t2 += goreli_fark(maks_havuz(maks_havuz(Y0)), maks_havuz(maks_havuz(Y1)))
    print(f"{kaydir} px öteleme -> göreli değişim: havuzsuz {t0/200:.3f}, 1 havuz {t1/200:.3f}, 2 havuz {t2/200:.3f}")

# ---------- 5) Parametre sayıları ----------
print("\n=== 5) Parametre sayısı ===")
def conv_param(cin, cout, k): return cout * (cin * k * k + 1)
def dense_param(nin, nout): return nout * (nin + 1)
print("28x28x1 -> 26x26x8 conv 3x3:", conv_param(1, 8, 3))
print("28x28x1 -> 26x26x8 aynı boyut tam bağlı:", dense_param(784, 26 * 26 * 8))
print("224x224x3 -> 64 kanal conv 3x3:", conv_param(3, 64, 3))
print("iki 3x3 (C=64->64) :", 2 * conv_param(64, 64, 3), " tek 5x5:", conv_param(64, 64, 5))
print("üç 3x3 (C=64->64) :", 3 * conv_param(64, 64, 3), " tek 7x7:", conv_param(64, 64, 7))

# ---------- 6) Geri yayılım ve gradyan kontrolü ----------
print("\n=== 6) Gradyan ===")
def kayip(X, K, T):
    Y = korelasyon2d(X, K)
    return 0.5 * sum((Y[i][j] - T[i][j]) ** 2 for i in range(len(Y)) for j in range(len(Y[0]))), Y

def grad_K(X, K, T):
    _, Y = kayip(X, K, T)
    G = [[Y[i][j] - T[i][j] for j in range(len(Y[0]))] for i in range(len(Y))]   # dL/dY
    return korelasyon2d(X, G)          # dL/dK = korelasyon(X, dL/dY)

def grad_X(X, K, T):
    _, Y = kayip(X, K, T)
    G = [[Y[i][j] - T[i][j] for j in range(len(Y[0]))] for i in range(len(Y))]
    k = len(K)
    return evrisim2d(G, K, p=k - 1)    # dL/dX = tam (full) evrişim(dL/dY, K)

X6 = rastgele_resim(6)
K6 = [[random.gauss(0, 1) for _ in range(3)] for _ in range(3)]
T6 = [[random.gauss(0, 1) for _ in range(4)] for _ in range(4)]
gK = grad_K(X6, K6, T6); gX = grad_X(X6, K6, T6)
h = 1e-6; hataK = hataX = 0.0
for a in range(3):
    for b in range(3):
        K6[a][b] += h; Lp, _ = kayip(X6, K6, T6)
        K6[a][b] -= 2 * h; Lm, _ = kayip(X6, K6, T6)
        K6[a][b] += h
        hataK = max(hataK, abs((Lp - Lm) / (2 * h) - gK[a][b]))
for a in range(6):
    for b in range(6):
        X6[a][b] += h; Lp, _ = kayip(X6, K6, T6)
        X6[a][b] -= 2 * h; Lm, _ = kayip(X6, K6, T6)
        X6[a][b] += h
        hataX = max(hataX, abs((Lp - Lm) / (2 * h) - gX[a][b]))
print(f"dL/dK max mutlak fark: {hataK:.2e}   dL/dX max mutlak fark: {hataX:.2e}")
print("dL/dX boyutu:", len(gX), "x", len(gX[0]))

# ---------- 7) Çekirdeği veriden öğrenmek ----------
print("\n=== 7) Gizli çekirdeği öğrenmek ===")
random.seed(1)
GIZLI = SOBEL_X
veri = []
for _ in range(20):
    Xi = rastgele_resim(8)
    Ti = [[v + random.gauss(0, 0.05) for v in r] for r in korelasyon2d(Xi, GIZLI)]
    veri.append((Xi, Ti))
Kw = [[0.0] * 3 for _ in range(3)]
eta = 0.01
for ep in range(1, 301):
    toplam = 0.0
    for Xi, Ti in veri:
        g = grad_K(Xi, Kw, Ti)
        for a in range(3):
            for b in range(3):
                Kw[a][b] -= eta * g[a][b] / 36
    if ep in (1, 10, 50, 300):
        L = sum(kayip(Xi, Kw, Ti)[0] for Xi, Ti in veri) / (20 * 36)
        print(f"epoch {ep:3d}: ortalama kayıp {L:.5f}")
print("öğrenilen çekirdek:"); goster(Kw, "{:6.3f}")

# ---------- 8) Alıcı alan ----------
print("\n=== 8) Alıcı alan ===")
def alici_alan(katmanlar):
    r, j = 1, 1
    for k, s in katmanlar:
        r += (k - 1) * j
        j *= s
    return r
print("3 x (3x3, s=1):", alici_alan([(3, 1)] * 3))
print("3x3 s1, havuz 2x2 s2, 3x3 s1, havuz 2x2 s2, 3x3 s1:", alici_alan([(3, 1), (2, 2), (3, 1), (2, 2), (3, 1)]))
# deneysel doğrulama: tek pikselin etkisi
n = 21
Dl = [[0.0] * n for _ in range(n)]; Dl[10][10] = 1.0
Y = Dl
ones = [[1.0] * 3 for _ in range(3)]
for _ in range(3):
    Y = korelasyon2d(Y, ones, p=1)
nz = [j for j in range(n) if Y[10][j] != 0]
print("3 katman sonra delta'nın yayıldığı genişlik:", len(nz))
```

Doğrulama: aynı fonksiyonlar NumPy'nin `sliding_window_view` + `einsum` ile hesaplanan korelasyonla 4 farklı ($p$, $s$) çifti için ve elle yazılmış "tam" evrişimle karşılaştırıldı; en büyük fark $8.9 \times 10^{-16}$ (makine hassasiyeti).

### 5.2 Çıktı

```
=== 1) Elle örnek: dikey kenar ===
  36.0   36.0
  36.0   36.0
dolgu p=1:
   0.0   27.0   27.0  -27.0
   0.0   36.0   36.0  -36.0
   0.0   36.0   36.0  -36.0
   0.0   27.0   27.0  -27.0
evrişim (çevrilmiş çekirdek):
 -36.0  -36.0
 -36.0  -36.0

=== 2) Çıktı boyutu formülü ===
n=28 k=3 p=0 s=1 -> formül 26, gerçek 26x26
n=28 k=3 p=1 s=1 -> formül 28, gerçek 28x28
n=28 k=5 p=2 s=1 -> formül 28, gerçek 28x28
n=28 k=3 p=1 s=2 -> formül 14, gerçek 14x14
n= 7 k=3 p=0 s=2 -> formül  3, gerçek 3x3
n= 8 k=3 p=0 s=2 -> formül  3, gerçek 3x3

=== 3) Asimetrik çekirdekte fark ===
korelasyon(delta, K):
   0    0    0    0    0
   0    9    8    7    0
   0    6    5    4    0
   0    3    2    1    0
   0    0    0    0    0
evrişim(delta, K):
   0    0    0    0    0
   0    1    2    3    0
   0    4    5    6    0
   0    7    8    9    0
   0    0    0    0    0

=== 4) Öteleme ===
max|otele(conv(A)) - conv(otele(A))| = 0.00e+00
1 px öteleme -> göreli değişim: havuzsuz 1.402, 1 havuz 0.196, 2 havuz 0.161
2 px öteleme -> göreli değişim: havuzsuz 1.410, 1 havuz 1.381, 2 havuz 0.211

=== 5) Parametre sayısı ===
28x28x1 -> 26x26x8 conv 3x3: 80
28x28x1 -> 26x26x8 aynı boyut tam bağlı: 4245280
224x224x3 -> 64 kanal conv 3x3: 1792
iki 3x3 (C=64->64) : 73856  tek 5x5: 102464
üç 3x3 (C=64->64) : 110784  tek 7x7: 200768

=== 6) Gradyan ===
dL/dK max mutlak fark: 6.75e-09   dL/dX max mutlak fark: 8.32e-09
dL/dX boyutu: 6 x 6

=== 7) Gizli çekirdeği öğrenmek ===
epoch   1: ortalama kayıp 0.52391
epoch  10: ortalama kayıp 0.37774
epoch  50: ortalama kayıp 0.08955
epoch 300: ortalama kayıp 0.00127
öğrenilen çekirdek:
-0.986 -0.002  0.997
-1.982 -0.007  1.993
-0.997 -0.010  0.994

=== 8) Alıcı alan ===
3 x (3x3, s=1): 7
3x3 s1, havuz 2x2 s2, 3x3 s1, havuz 2x2 s2, 3x3 s1: 18
3 katman sonra delta'nın yayıldığı genişlik: 7
```

### 5.3 Korelasyon mu evrişim mi?

Bölüm 3'teki resme çevrilmiş çekirdekle (gerçek evrişim) bakınca kenar $+36$ yerine $-36$ çıkar: aynı filtre, işareti ters. Daha açık bir test **delta** (tek bir 1, gerisi 0) girdisidir:

- korelasyon(δ, K) çekirdeği **ters çevrilmiş** olarak "basar" (9 8 7 / 6 5 4 / 3 2 1),
- evrişim(δ, K) çekirdeği **olduğu gibi** basar (1 2 3 / 4 5 6 / 7 8 9).

Bu yüzden sinyal işlemede "dürtü yanıtı (impulse response) = çekirdek" sözü evrişim için doğrudur. PyTorch, TensorFlow ve Keras'ın `Conv2d`/`Conv2D` katmanları korelasyon hesaplar; OpenCV `filter2D` de korelasyondur, `scipy.signal.convolve2d` ise gerçek evrişimdir.

### 5.4 Eş değişkenlik ve havuzlama

- **Eş değişkenlik tamdır:** resmi (1, 2) piksel kaydırıp evrişim almak ile evrişim alıp çıktıyı kaydırmak aynı sonucu verdi (fark tam 0). Nesne resmin neresinde olursa olsun **aynı çekirdek aynı deseni** bulur; bu, parametre paylaşımının doğrudan sonucudur. (Nesne kenara yaklaşıp dolguya taşarsa bu eşitlik bozulur; deneyde nesne ortadadır.)
- **Değişmezlik değildir:** 1 piksel kaydırınca evrişim çıktısının konum konum göreli değişimi 1.402'dir; rastgele dokuda kaydırılmış harita neredeyse ilişkisiz olduğu için $\sqrt 2 \approx 1.414$'e yakın.
- **Havuzlama yaklaşık değişmezlik getirir:** $2 \times 2$ maks havuzdan sonra aynı 1 piksellik kayma çıktıyı yalnızca **0.196** oranında değiştirir; çünkü bir pencerenin en büyük değeri kayma sonrası çoğunlukla hâlâ aynı penceredir.
- **Ama yalnızca havuz boyutundan küçük kaymalara:** 2 piksellik kayma tek havuzdan sonra, havuzlanmış ızgarada tam **1 hücrelik** kayma demektir; değişim yine 1.381'e çıkar (yeni ölçekte eş değişkenlik). İkinci bir havuz eklenince 0.211'e düşer. Derin CNN'lerin kaymaya dayanıklılığı, katman katman büyüyen bu "kaba ızgara" etkisinden gelir; tek bir katmanın sağladığı bir garanti değildir.

### 5.5 Parametre paylaşımı

| Katman | Parametre |
|---|---|
| $28\times28\times1 \to 26\times26\times8$, conv $3\times3$ | $8 \cdot (1\cdot 9 + 1) = \mathbf{80}$ |
| Aynı girdi/çıktı boyutlu tam bağlı katman | $5408 \cdot (784 + 1) = \mathbf{4\,245\,280}$ |
| $224\times224\times3 \to 64$ kanal, conv $3\times3$ | $64 \cdot (3 \cdot 9 + 1) = 1\,792$ |

Formül: $C_{out}\,(C_{in}\,k^2 + 1)$; **resim boyutundan bağımsızdır**. Tam bağlı katman her piksel–nöron çifti için ayrı ağırlık tutar ve aynı kenarı resmin her köşesinde yeniden öğrenmek zorundadır; evrişim 80 parametreyle 53 bin kat daha azını kullanır.

İki tane $3\times3$ katman bir $5\times5$ ile aynı alıcı alanı görür ama $64 \to 64$ kanalda 73 856'ya karşı 102 464 parametre kullanır (üç $3\times3$ vs. bir $7\times7$: 110 784'e karşı 200 768) ve araya iki ReLU daha girer. VGG ve sonrası mimarilerin küçük çekirdekleri üst üste koymasının nedeni budur.

### 5.6 Gradyan kontrolü ve çekirdeği öğrenmek

Bölüm 4'teki formüllerle hesaplanan gradyanlar, merkezi farklarla ($h = 10^{-6}$) bulunan sayısal gradyanlarla $\partial L/\partial K$ için $2.8 \times 10^{-9}$, $\partial L/\partial X$ için $3.9 \times 10^{-9}$ farkla örtüşür; $\partial L/\partial X$'in boyutu da girdiyle aynıdır ($6\times6$).

Ardından 20 tane rastgele $8\times8$ resmi **gizli** Sobel çekirdeğinden geçirip $\sigma = 0.05$ gürültü ekledik ve sıfırdan başlatılan bir $3\times3$ çekirdeği gradyan inişiyle ($\eta = 0.01$) eğittik. 300 epoch sonra öğrenilen çekirdek:

```
-0.986 -0.002  0.997
-1.982 -0.007  1.993
-0.997 -0.010  0.994
```

yani Sobel'in kendisi (en büyük sapma 0.018). Son kayıp 0.00127, gürültünün kendi katkısı olan $\tfrac12\sigma^2 = 0.00125$'e eşit: model gürültü tabanına inmiştir, daha fazla iniş anlamsızdır. CNN'lerin ilk katmanlarında kenar ve renk dedektörü benzeri filtrelerin kendiliğinden belirmesi aynı mekanizmayla olur: bu filtreler elle verilmez, kaybı küçülttükleri için öğrenilir.

### 5.7 Alıcı alan

Bir çıktı hücresinin girdide "gördüğü" bölge özyinelemeli hesaplanır: $r \leftarrow r + (k-1)\,j$, $\; j \leftarrow j \cdot s$ ($r_0 = 1$, $j_0 = 1$; $j$ o katmana kadarki toplam adım).

- Üç adet $3\times3$, $s=1$: $1 + 2 + 2 + 2 = 7$. Deney: tek bir piksel üç $3\times3$ katmandan sonra 7 genişliğe yayılır.
- conv3 → havuz2 → conv3 → havuz2 → conv3: $1 \to 3 \to 4 \to 8 \to 10 \to 18$. Adımlı katmanlardan sonra her çekirdek, girdide adım çarpımı kadar daha geniş bir alanı kapsar; derin katmanların "nesne" görebilmesi bu sayede olur.

## 6. NumPy / PyTorch / Keras Karşılığı

```python
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def korelasyon2d_np(X, K, p=0, s=1):
    Xp = np.pad(X, p)
    W = sliding_window_view(Xp, K.shape)[::s, ::s]   # (H, W, k, k) pencereler
    return np.einsum("ijab,ab->ij", W, K)
```

PyTorch (`torch.nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, padding=1, stride=1)`) ve Keras (`keras.layers.Conv2D(8, 3, padding="same", strides=1)`) aynı korelasyonu toplu (batch) ve çok kanallı olarak hesaplar. Veri düzenleri farklıdır: PyTorch `(N, C, H, W)`, Keras varsayılanı `(N, H, W, C)`. Keras'ta `padding="same"` ve $s > 1$ olduğunda çıktı $\lceil n/s \rceil$ olur ve dolgu gerektiğinde fazla sıfır sağ/alt kenara eklenir; PyTorch'ta `padding` sayısal verilir ve iki kenara simetrik eklenir. Maks havuzlama: `nn.MaxPool2d(2)` / `layers.MaxPooling2D(2)`.

## 7. Sık Yapılan Hatalar

1. **Çıktı boyutunu yanlış hesaplamak.** Özellikle evrişimden sonra `Flatten` + `Linear` bağlanırken $\lfloor (n+2p-k)/s \rfloor + 1$ formülünü her katman için uygulayın; çift $n$ ve $s = 2$ ile son satır/sütunun okunmadığını unutmayın.
2. **"Same" dolgusunu çift çekirdekle beklemek.** $k = 4$ için $(k-1)/2$ tam sayı değildir; simetrik dolgu boyutu koruyamaz. Tek çekirdek ($3, 5, 7$) kullanın.
3. **Elle tasarlanmış filtreyi farklı bir kütüphaneye taşırken işareti ters bulmak.** Korelasyon ↔ evrişim farkı (Bölüm 5.3); simetrik olmayan çekirdeği 180° çevirin.
4. **Dolgunun kenarda sahte yanıt ürettiğini gözden kaçırmak.** Sıfır dolgu, resim dışını siyah sayar (Bölüm 3'teki $-27/-36$ sütunu). Kenar önemliyse yansıtmalı (*reflect*) dolgu kullanın (`padding_mode="reflect"`).
5. **Havuzlamayı tam kaydırma değişmezliği sanmak.** Yalnızca havuz penceresinden küçük kaymalar sönümlenir (Bölüm 5.4: 2 piksel kayma tek havuzdan sonra 1.381 değişim). Veri artırma (*data augmentation*, Ders 3) ile kaydırma/kırpma örnekleri eklemek hâlâ gereklidir.
6. **Kanal sırasını karıştırmak.** `(N, H, W, C)` verisini `(N, C, H, W)` bekleyen bir katmana vermek hata vermeyebilir (ör. $3\times32\times32$ ile $32\times32\times3$ yanlış eksenlerde) ama anlamsız sonuç üretir.
7. **Girdiyi ölçeklememek.** Piksel değerleri 0–255 iken ilk katmanın aktivasyonları ve gradyanları çok büyür; $[0,1]$'e bölün veya standartlaştırın (gradyan inişi notu, 2026-11-20).

## 8. Alıştırma

**a)** $32\times32$ girdiye sırasıyla conv $5\times5$ ($p=0, s=1$), maks havuz $2\times2$ ($s=2$), conv $5\times5$ ($p=0, s=1$), maks havuz $2\times2$ uygulanıyor (LeNet benzeri). Her adımdaki boyutu yazın. İkinci evrişim 16 kanal üretiyorsa `Flatten` sonrası vektörün uzunluğu nedir?

**b)** $C_{in} = 6$, $C_{out} = 16$, $k = 5$ olan bir evrişim katmanının parametre sayısını bulun.

**c)** (a)'daki ağın son havuz çıktısındaki bir hücrenin alıcı alanı kaçtır?

**d)** Bölüm 5.6'daki deneyde gürültüyü $\sigma = 0.2$'ye çıkarsaydık eğitim sonundaki ortalama kayıp yaklaşık kaç olurdu? Öğrenilen çekirdek Sobel'den uzaklaşır mı?

<details>
<summary>Çözümler</summary>

**a)** $32 \to (32 - 5) + 1 = 28 \to 14 \to (14 - 5) + 1 = 10 \to 5$. `Flatten`: $16 \cdot 5 \cdot 5 = 400$.

**b)** $16 \cdot (6 \cdot 25 + 1) = 16 \cdot 151 = 2416$.

**c)** $r$: conv5 ($j=1$) → $1 + 4 = 5$; havuz2 ($j=1$) → $5 + 1 = 6$, $j = 2$; conv5 → $6 + 4\cdot2 = 14$; havuz2 → $14 + 1 \cdot 2 = 16$, $j = 4$. Alıcı alan $16 \times 16$: son katmandaki bir hücre, 32'lik resmin yarısını görür.

**d)** Gürültü tabanı $\tfrac12 \sigma^2 = 0.02$ olur. Çekirdek yine Sobel'e yakın çıkar: 20 resim × 36 çıktı = 720 denklem varken yalnızca 9 bilinmeyen vardır ve gürültü ortalandığı için tahmin yansızdır; sapma büyür ama (kabaca $\sigma$ ile orantılı, $1/\sqrt{720}$ ile küçülen ölçekte) 0.1 mertebesinin altında kalır. Kodda `random.gauss(0, 0.05)` yerine `0.2` yazınca 300 epoch sonunda kayıp 0.0201 çıkıyor ve öğrenilen çekirdeğin Sobel'den en büyük sapması 0.044 (σ = 0.05'te 0.018).

</details>

## 9. Özet

- Derin öğrenmedeki "evrişim" aslında **çapraz korelasyondur**: çekirdek çevrilmeden kaydırılır, çarpılır, toplanır. Öğrenilen çekirdeklerde fark önemsizdir; elle tasarlanmış filtrelerde işaret ters çıkar.
- Çıktı boyutu $\lfloor (n + 2p - k)/s \rfloor + 1$'dir; "same" dolgu tek $k$ için $p = (k-1)/2$'dir. Sıfır dolgu kenarda sahte yanıt üretir.
- Parametre paylaşımı katmanı resim boyutundan bağımsız yapar: aynı iş için 80 parametreye karşı 4.2 milyon. Küçük çekirdekleri üst üste koymak aynı alıcı alanı daha az parametreyle verir.
- Evrişim kaymaya **tam eş değişkendir**; maks havuzlama 1 piksellik kaymada değişimi 1.40'tan 0.20'ye indirir, ama yalnızca havuz penceresinden küçük kaymalar için.
- Gradyanlar da evrişimdir: $\partial L/\partial K = \operatorname{korelasyon}(X, G)$, $\partial L/\partial X = \operatorname{evrişim}_{\text{tam}}(G, K)$; gradyan kontrolü $10^{-9}$ mertebesinde örtüştü ve gizli Sobel çekirdeği gürültü tabanına kadar geri öğrenildi.
