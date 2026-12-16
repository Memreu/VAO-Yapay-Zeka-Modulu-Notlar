# Tekrarlayan Sinir Ağını (RNN) ve Zaman İçinde Geri Yayılımı (BPTT) Sıfırdan Yazmak: Sönen/Patlayan Gradyan, Gradyan Kırpma ve Kesik BPTT

> **Bağlantılı olduğu dersler:** Ders 3 – Derin Öğrenme Mimarileri · Ders 6 – Yapay Sinir Ağları · Ek not 2026-11-27 (Geri Yayılım), Ek not 2026-12-06 (Momentum/RMSProp/Adam), Ek not 2026-12-13 (Ağırlık Başlatma)
> **Seviye:** Orta · **Gereksinim:** Python 3.8+ ve NumPy (Bölüm 4'teki betik tek başına çalışır, 4 çekirdekte ~40 saniye sürer)

## 1. Neden Ayrı Bir Not?

2026-12-13 notunda derin bir ileri beslemeli ağda sinyalin katman katman nasıl söndüğünü ya da patladığını gördük. Tekrarlayan sinir ağı (RNN) aynı sorunu **zaman ekseninde** yaşar, üstelik daha keskin biçimde: $T$ adımlık bir dizi, **aynı** ağırlık matrisini $T$ kez üst üste kullanan $T$ katmanlı bir ağdır. Katmanlar farklı ağırlıklara sahip olsaydı biri küçültüp öteki büyüterek dengelenebilirdi; RNN'de hep aynı matris çarpıldığı için etki üsteldir.

Bu notta:

1. Basit (Elman) bir RNN'in ileri geçişini ve **zaman içinde geri yayılımı** (backpropagation through time, BPTT) elle yazacağız, gradyan kontrolüyle doğrulayacağız.
2. $\partial h_k/\partial h_0$ Jakobiyen çarpımının normunu ölçüp sönme/patlamanın $W_{hh}$'nin spektral yarıçapına nasıl bağlı olduğunu göreceğiz.
3. "İlk adımdaki işareti $T$ adım sonra hatırla" görevinde momentumlu SGD'nin $T = 20$'de neden çöktüğünü, Adam'ın nasıl dayandığını ölçeceğiz.
4. Normla **gradyan kırpmanın** (gradient clipping) patlayan gradyan sıçramalarını nasıl zararsız hâle getirdiğini göreceğiz.
5. **Kesik BPTT**'nin (truncated BPTT) ne kestiğini ve ne kesmediğini deneyeceğiz.

## 2. Model, İleri Geçiş ve BPTT

Girdi dizisi $x_1, \dots, x_T$, gizli durum $h_t \in \mathbb R^n$, $h_0 = 0$:

$$a_t = x_t W_{xh} + h_{t-1} W_{hh} + b_h, \qquad h_t = \tanh(a_t), \qquad z = h_T W_{hy} + b_y, \qquad L = \text{log-kayıp}(\sigma(z), y).$$

Bu notta kayıp yalnızca **son adımda** hesaplanıyor (dizi sınıflandırma). Her adımda çıktı olan modellerde (dil modeli gibi) her adımın kaybı toplanır ve aşağıdaki türetme her adım için bir giriş terimi ekler.

**Geri geçiş.** $\delta_t = \partial L/\partial h_t$ olsun. Son adımda $\delta_T = (p - y)\,W_{hy}^\top$ (2026-12-04 notundaki $(p-y)$ gradyanı). Sonra zincir kuralı geriye doğru:

$$\frac{\partial L}{\partial a_t} = \delta_t \odot (1 - h_t^2), \qquad \delta_{t-1} = \frac{\partial L}{\partial a_t}\,W_{hh}^\top.$$

Ağırlıklar **paylaşıldığı** için her adımın katkısı toplanır:

$$\frac{\partial L}{\partial W_{hh}} = \sum_{t=1}^{T} h_{t-1}^\top \frac{\partial L}{\partial a_t}, \qquad \frac{\partial L}{\partial W_{xh}} = \sum_{t=1}^{T} x_t^\top \frac{\partial L}{\partial a_t}.$$

BPTT'nin bütün "sırrı" budur: zamanı açarak (unrolling) $T$ katmanlı bir ağ elde et, olağan geri yayılımı uygula, aynı ağırlığın kopyalarına düşen gradyanları topla.

### 2.1 Sönme/patlamanın kaynağı

$\delta$'nın $k$ adım geriye taşınması bir Jakobiyen çarpımıdır:

$$\frac{\partial h_t}{\partial h_{t-k}} = \prod_{j=t-k+1}^{t} W_{hh}\,\operatorname{diag}(1 - h_j^2) \quad(\text{satır vektörü düzeninde, sıra korunarak}).$$

- **Doğrusal durumda** ($\tanh$ yok) bu $W_{hh}^k$'dir ve normu kabaca $\rho^k$ gibi davranır; $\rho$, $W_{hh}$'nin **spektral yarıçapı** (en büyük mutlak özdeğer). $\rho < 1$ ise üstel söner, $\rho > 1$ ise üstel patlar.
- **$\tanh$ ile** her adımda ek olarak $(1 - h_j^2) \le 1$ çarpanı gelir. Bu, sönmeyi **güçlendirir** ve patlamayı **frenler**: $\rho$ biraz 1'in üstünde olsa bile türevler doygunlukta küçüldüğü için gradyan yine sönebilir (Bölüm 5.2'de $\rho = 1.5$).

Sonuç: $t$ anındaki bir girdinin kayba etkisi $\partial L/\partial h_t$ ile ölçülür ve uzak geçmiş için bu sayı $\rho^{T-t}$ mertebesinde küçülür. Ağırlık güncellemesi, bütün adımların katkılarının toplamı olduğundan, **yakın geçmişin gradyanı uzak geçmişinkini boğar**: model uzun bağımlılıkları "duyamaz" (Bengio, Simard & Frasconi 1994; Pascanu, Mikolov & Bengio 2013).

### 2.2 Elle bir örnek

Skaler RNN: $h_t = \tanh(w\,h_{t-1} + u\,x_t)$, $w = 0.5$, $u = 1$, $x = [1, 0, 0]$, $h_0 = 0$.

- $h_1 = \tanh(1) = 0.7616$
- $h_2 = \tanh(0.5 \cdot 0.7616) = \tanh(0.3808) = 0.3634$
- $h_3 = \tanh(0.5 \cdot 0.3634) = \tanh(0.1817) = 0.1797$

$h_1$'deki küçük bir değişikliğin $h_3$'e etkisi:

$$\frac{\partial h_3}{\partial h_1} = w\,(1 - h_2^2)\cdot w\,(1 - h_3^2) = 0.5 \cdot 0.8679 \cdot 0.5 \cdot 0.9677 = 0.2100.$$

(Sayısal türev de $0.20998$ veriyor.) Yalnızca iki adımda etki beşte bire indi. $w = 0.5$ ile 20 adımda $0.5^{20} \approx 10^{-6}$'dan da küçük olur: ağ, ilk girdiyi çıktıyla ilişkilendiren bir gradyan neredeyse hiç almaz.

## 3. Neyi Ölçeceğiz?

- **Hatırlama görevi:** $x_1 \in \{-1, +1\}$ (eşit olasılıkla), $x_2, \dots, x_T \sim \mathcal N(0, 1)$ gürültü. Etiket $y = [x_1 > 0]$. Çözüm için gereken tek şey ilk işareti $T-1$ adım boyunca gürültüye rağmen gizli durumda tutmaktır. Rastgele tahmin 0.5 doğruluk verir; başarılı model ~1.0.
- **Model:** $n = 32$ gizli birimli $\tanh$ RNN. $W_{hh} \sim \mathcal N(0,1)$ çekilip spektral yarıçapı $\rho$ olacak şekilde ölçekleniyor (bu, "başlangıçta gradyan ne kadar söner?" sorusunu tek bir düğmeye bağlar). Yığın 64, 2000 adım, her adımda yeni veri; test 4000 örnek.
- **Kırpma (normla):** Bütün parametrelerin gradyanlarını tek bir vektör gibi düşünüp $\|g\| > c$ ise $g \leftarrow g \cdot c/\|g\|$. Yön korunur, yalnızca adım boyu sınırlanır.

## 4. Kod

```python
import numpy as np
from multiprocessing import Pool

def sigmoid(z): return 1 / (1 + np.exp(-z))

def init(d, n, rho, rng):
    """Whh'yi spektral yarıçapı (en büyük |özdeğer|) rho olacak şekilde ölçekle."""
    W = rng.normal(0, 1, (n, n))
    W *= rho / np.max(np.abs(np.linalg.eigvals(W)))
    return {'Wxh': rng.normal(0, 1/np.sqrt(d), (d, n)), 'Whh': W, 'bh': np.zeros(n),
            'Why': rng.normal(0, 1/np.sqrt(n), (n, 1)), 'by': np.zeros(1)}

def loss_grad(P, X, y, k_trunc=None):
    """İleri geçiş + BPTT. X: (T, N, d), y: (N,). Kayıp yalnızca son adımda.
    k_trunc verilirse gradyan yalnızca son k_trunc adım geriye taşınır (kesik BPTT)."""
    T, N, _ = X.shape
    H = np.zeros((T + 1, N, P['Whh'].shape[0]))          # H[0] = h_0 = 0
    for t in range(T):
        H[t+1] = np.tanh(X[t] @ P['Wxh'] + H[t] @ P['Whh'] + P['bh'])
    z = (H[T] @ P['Why'] + P['by'])[:, 0]
    p = sigmoid(z)
    L = np.mean(np.logaddexp(0, z) - y * z)               # kararlı log-kayıp
    dz = ((p - y) / N)[:, None]
    G = {k: np.zeros_like(v) for k, v in P.items()}
    G['Why'] = H[T].T @ dz; G['by'] = dz.sum(0)
    dh = dz @ P['Why'].T                                   # dL/dh_T
    dh_norm = np.zeros(T)
    t_stop = 0 if k_trunc is None else max(0, T - k_trunc)
    for t in reversed(range(t_stop, T)):
        dh_norm[t] = np.linalg.norm(dh)                    # ||dL/dh_{t+1}||
        da = dh * (1 - H[t+1]**2)                          # tanh türevi
        G['Wxh'] += X[t].T @ da
        G['Whh'] += H[t].T @ da                            # aynı W her adımdan pay alır
        G['bh']  += da.sum(0)
        dh = da @ P['Whh'].T                               # bir adım geriye
    return L, G, dh_norm, p

def data(T, N, rng):
    """Hatırlama görevi: ilk adımda ±1 işaret, sonraki T−1 adım N(0,1) gürültü.
    Etiket: ilk işaret pozitif mi?"""
    X = rng.normal(0, 1, (T, N, 1))
    s = rng.choice([-1.0, 1.0], N)
    X[0, :, 0] = s
    return X, (s > 0).astype(float)

def train(cfg):
    T, rho, opt, lr, clip, k_trunc, seed = cfg[:7]
    only = cfg[7] if len(cfg) > 7 else None              # yalnızca bu parametreleri eğit
    rng = np.random.default_rng(seed); P = init(1, 32, rho, rng)
    m = {k: np.zeros_like(v) for k, v in P.items()}; v = {k: np.zeros_like(w) for k, w in P.items()}
    gmax, spikes = 0.0, 0
    for s in range(1, 2001):
        X, y = data(T, 64, rng)
        _, G, _, _ = loss_grad(P, X, y, k_trunc)
        gn = np.sqrt(sum((g**2).sum() for g in G.values()))
        if not np.isfinite(gn): return 0.5, np.inf, spikes
        gmax = max(gmax, gn); spikes += gn > 5
        if clip is not None and gn > clip:                 # normla kırpma
            for k in G: G[k] *= clip / gn
        for k in (only or P):
            if opt == 'adam':
                m[k] = 0.9*m[k] + 0.1*G[k]; v[k] = 0.999*v[k] + 0.001*G[k]**2
                P[k] -= lr * (m[k]/(1-0.9**s)) / (np.sqrt(v[k]/(1-0.999**s)) + 1e-8)
            else:                                          # momentumlu SGD
                m[k] = 0.9*m[k] + G[k]; P[k] -= lr * m[k]
    Xt, yt = data(T, 4000, np.random.default_rng(999))
    _, _, _, pt = loss_grad(P, Xt, yt)
    return np.mean((pt > 0.5) == yt), gmax, spikes

if __name__ == '__main__':
    # --- 1) Gradyan kontrolü ---
    rng = np.random.default_rng(0); P = init(1, 8, 0.9, rng); X, y = data(6, 5, rng)
    _, G, _, _ = loss_grad(P, X, y); num = np.zeros_like(P['Whh']); eps = 1e-6
    for i in range(8):
        for j in range(8):
            P['Whh'][i, j] += eps;   Lp = loss_grad(P, X, y)[0]
            P['Whh'][i, j] -= 2*eps; Lm = loss_grad(P, X, y)[0]
            P['Whh'][i, j] += eps;   num[i, j] = (Lp - Lm) / (2*eps)
    print("1) Gradyan kontrolü (Whh) göreli hata: %.1e" % (np.linalg.norm(num-G['Whh'])/np.linalg.norm(num+G['Whh'])))

    # --- 2) Jakobiyen çarpımının normu ||dh_k/dh_0|| ---
    print("\n2) ||dh_k/dh_0||, n=32, girdi N(0,1):")
    for rho in [0.5, 0.9, 1.0, 1.5, 3.0]:
        rng = np.random.default_rng(1)
        W = rng.normal(0, 1, (32, 32)); W *= rho / np.max(np.abs(np.linalg.eigvals(W)))
        J = np.eye(32); h = rng.normal(0, 1, 32); out = []
        for k in range(1, 51):
            h = np.tanh(h @ W + rng.normal(0, 1, 32))
            J = J @ W @ np.diag(1 - h**2)                  # bir adımın Jakobiyeni: W·diag(1−h²)
            if k in (1, 10, 20, 50): out.append(np.linalg.norm(J, 2))
        print("   rho=%.1f   k=1: %.1e   k=10: %.1e   k=20: %.1e   k=50: %.1e" % (rho, *out))
    print("   Doğrusal RNN (tanh yok) ||W^k||:")
    for rho in [0.9, 1.1]:
        rng = np.random.default_rng(1)
        W = rng.normal(0, 1, (32, 32)); W *= rho / np.max(np.abs(np.linalg.eigvals(W)))
        print("   rho=%.1f   k=50: %.1e   k=100: %.1e" % (rho, np.linalg.norm(np.linalg.matrix_power(W, 50), 2),
              np.linalg.norm(np.linalg.matrix_power(W, 100), 2)))

    # --- 3) Başlangıçta gradyanın zamana göre profili ---
    rng = np.random.default_rng(0); P = init(1, 32, 0.9, rng); X, y = data(40, 512, rng)
    _, _, dhn, _ = loss_grad(P, X, y)
    print("\n3) Başlangıçta ||dL/dh_t||, T=40, rho=0.9:")
    print("   " + "   ".join("t=%d: %.1e" % (t, dhn[t-1]) for t in (1, 10, 20, 30, 40)))

    jobs = {}
    for T in [5, 10, 20, 40]:  jobs[('sgd', T)]  = [(T, 0.9, 'sgd', 0.05, None, None, s) for s in range(3)]
    for T in [20, 40, 80]:     jobs[('adam', T)] = [(T, 0.9, 'adam', 0.01, None, None, s) for s in range(3)]
    for c in [None, 1.0]:      jobs[('clip', c)] = [(40, 1.0, 'sgd', 1.0, c, None, s) for s in range(4)]
    for k in [5, 15, 19, 20]:  jobs[('trunc', k)] = [(20, 0.9, 'adam', 0.01, None, k, s) for s in range(3)]
    jobs[('readout',)] = [(20, 0.9, 'adam', 0.01, None, None, s, ('Why', 'by')) for s in range(3)]
    flat = [c for v in jobs.values() for c in v]
    with Pool() as pool: res = dict(zip(flat, pool.map(train, flat)))
    R = lambda key: [res[c] for c in jobs[key]]
    fmt = lambda rs: " ".join("%.3f" % r[0] for r in rs)

    print("\n4) Hatırlama görevi, test doğruluğu (3 tohum), rho=0.9, 2000 adım:")
    for T in [5, 10, 20, 40]: print("   SGD+momentum lr=0.05  T=%2d : %s" % (T, fmt(R(('sgd', T)))))
    for T in [20, 40, 80]:    print("   Adam lr=0.01          T=%2d : %s" % (T, fmt(R(('adam', T)))))

    print("\n5) Patlayan gradyan: T=40, rho=1.0, SGD+momentum lr=1.0 (4 tohum):")
    for c in [None, 1.0]:
        rs = R(('clip', c))
        print("   kırpma=%-4s doğruluk: %s | maks ||g||: %s | ||g||>5 adım: %s" % (c, fmt(rs),
              " ".join("%.0f" % r[1] for r in rs), " ".join("%d" % r[2] for r in rs)))

    print("\n6) Kesik BPTT, T=20, Adam (3 tohum):")
    for k in [5, 15, 19, 20]: print("   k=%2d : %s" % (k, fmt(R(('trunc', k)))))
    print("   Yalnızca çıkış katmanı (Why, by) eğitilirse, T=20: %s" % fmt(R(('readout',))))
```

Çıktı:

```text
1) Gradyan kontrolü (Whh) göreli hata: 4.7e-10

2) ||dh_k/dh_0||, n=32, girdi N(0,1):
   rho=0.5   k=1: 7.5e-01   k=10: 4.3e-05   k=20: 2.9e-10   k=50: 5.8e-25
   rho=0.9   k=1: 1.3e+00   k=10: 1.6e-02   k=20: 2.8e-05   k=50: 1.0e-12
   rho=1.0   k=1: 1.4e+00   k=10: 4.5e-02   k=20: 2.0e-04   k=50: 1.2e-10
   rho=1.5   k=1: 2.1e+00   k=10: 1.2e+00   k=20: 1.0e-01   k=50: 1.1e-04
   rho=3.0   k=1: 3.4e+00   k=10: 3.9e+01   k=20: 1.3e+02   k=50: 4.4e+04
   Doğrusal RNN (tanh yok) ||W^k||:
   rho=0.9   k=50: 1.1e-02   k=100: 5.2e-05
   rho=1.1   k=50: 2.5e+02   k=100: 2.7e+04

3) Başlangıçta ||dL/dh_t||, T=40, rho=0.9:
   t=1: 1.9e-10   t=10: 1.3e-08   t=20: 1.5e-06   t=30: 2.1e-04   t=40: 2.6e-02

4) Hatırlama görevi, test doğruluğu (3 tohum), rho=0.9, 2000 adım:
   SGD+momentum lr=0.05  T= 5 : 1.000 1.000 1.000
   SGD+momentum lr=0.05  T=10 : 1.000 1.000 1.000
   SGD+momentum lr=0.05  T=20 : 0.497 0.508 0.485
   SGD+momentum lr=0.05  T=40 : 0.493 0.502 0.500
   Adam lr=0.01          T=20 : 1.000 0.997 0.996
   Adam lr=0.01          T=40 : 0.992 1.000 0.998
   Adam lr=0.01          T=80 : 1.000 1.000 1.000

5) Patlayan gradyan: T=40, rho=1.0, SGD+momentum lr=1.0 (4 tohum):
   kırpma=None doğruluk: 1.000 0.489 1.000 0.506 | maks ||g||: 1 4 42 36544 | ||g||>5 adım: 0 0 3 9
   kırpma=1.0  doğruluk: 1.000 1.000 1.000 0.997 | maks ||g||: 1 1024 60 1 | ||g||>5 adım: 0 4 8 0

6) Kesik BPTT, T=20, Adam (3 tohum):
   k= 5 : 0.508 0.989 0.990
   k=15 : 0.492 0.989 1.000
   k=19 : 1.000 0.999 0.979
   k=20 : 1.000 0.997 0.996
   Yalnızca çıkış katmanı (Why, by) eğitilirse, T=20: 0.500 0.507 0.503
```

## 5. Sonuçları Okumak

### 5.1 Gradyan kontrolü

$W_{hh}$ için analitik ve sayısal gradyan arasındaki göreli hata $4.7 \times 10^{-10}$: BPTT doğru yazılmış. RNN'de en sık hata, $\partial L/\partial W_{hh}$ hesaplanırken $h_t$ yerine $h_{t-1}$'in kullanılması gerektiğini unutmaktır (kodda `H[t]`, çünkü `H[0] = h_0`). Bu kayma gradyan kontrolünde hemen yakalanır.

### 5.2 Jakobiyen çarpımı: üstel davranış

| $\rho$ | $k = 1$ | $k = 10$ | $k = 20$ | $k = 50$ |
|---|---|---|---|---|
| 0.5 | 0.75 | $4 \times 10^{-5}$ | $3 \times 10^{-10}$ | $6 \times 10^{-25}$ |
| 0.9 | 1.3 | 0.016 | $3 \times 10^{-5}$ | $10^{-12}$ |
| 1.0 | 1.4 | 0.045 | $2 \times 10^{-4}$ | $10^{-10}$ |
| 1.5 | 2.1 | 1.2 | 0.10 | $10^{-4}$ |
| 3.0 | 3.4 | 39 | 130 | $4 \times 10^{4}$ |

- $\rho \le 1$'de norm her adımda sabit bir oranda küçülüyor: log-ölçekte düz bir çizgi, yani üstel sönme.
- $\rho = 1.5$ doğrusal bir sistemde patlardı, ama $\tanh$ doygunluğu ($1 - h^2$ çarpanları) onu sönmeye çeviriyor. $\tanh$ RNN'lerinde **sönme, patlamadan daha yaygındır**.
- $\rho = 3$'te bile patlama doğrusal durumdaki kadar hızlı değil, ama 50 adımda $4 \times 10^4$ kat büyüme tek bir güncelleme adımını yıkıcı yapmaya yeter.
- Doğrusal karşılaştırma: $\rho = 0.9$ ile $\|W^{100}\| = 5 \times 10^{-5}$, $\rho = 1.1$ ile $2.7 \times 10^4$. 1'in hemen altı ile hemen üstü arasında 9 mertebe fark var. RNN'lerin başlatmaya bu kadar duyarlı olması bundandır.

Bölüm 3'teki profil aynı olguyu kayıp üzerinden gösteriyor: $T = 40$, $\rho = 0.9$ ile başlangıçta $\|\partial L/\partial h_{40}\| = 2.6 \times 10^{-2}$ iken $\|\partial L/\partial h_1\| = 1.9 \times 10^{-10}$. Görevi çözmek için gereken bilgi tam olarak $h_1$'de, ama ona ulaşan gradyan son adımınkinin **yüz milyonda biri**.

### 5.3 Hatırlama görevi: SGD çöküyor, Adam dayanıyor

| Optimizasyon | $T = 5$ | $T = 10$ | $T = 20$ | $T = 40$ | $T = 80$ |
|---|---|---|---|---|---|
| SGD + momentum, lr = 0.05 | 1.000 | 1.000 | ~0.50 | ~0.50 | – |
| Adam, lr = 0.01 | – | – | ~1.00 | ~1.00 | 1.000 |

- **SGD:** $T = 10$'dan $T = 20$'ye geçince doğruluk 1.0'dan yazı-turaya düşüyor. Model "bir şey öğrenip unutmuyor"; ilk girdiye giden gradyan hiçbir zaman güncellemeyi yönlendirecek kadar büyük olmuyor.
- **Adam:** Aynı görev $T = 80$'de bile çözülüyor. Adam her parametrenin gradyanını kendi geçmiş büyüklüğüyle böler (2026-12-06 notu): küçük ama **tutarlı** bir gradyan bileşeni (ilk girdiden gelen sinyal) büyütülürken, son adımlardan gelen ve gürültülü girdiler yüzünden yönü sürekli değişen bileşenler momentumda birbirini götürür. Bu, bu kolay görevde yetiyor. Ama bir **garanti değildir**: uzak sinyal gürültü tabanının altına indiğinde hiçbir optimizasyon yöntemi onu kurtaramaz. Uzun bağımlılıklar için kalıcı çözüm mimaridir: LSTM/GRU'nun toplamsal hücre durumu, $\partial c_t/\partial c_{t-1} = f_t$ (unutma kapısı) ile gradyana $W$ ile çarpılmayan bir yol açar.

Pratik ders: "RNN'im uzun dizide öğrenmiyor" gözleminin ilk şüphelisi sönen gradyandır. Bölüm 3'teki gibi $\|\partial L/\partial h_t\|$'yi $t$'ye göre basmak tanıyı birkaç satırla koyar.

### 5.4 Gradyan kırpma

$T = 40$, $\rho = 1.0$, bilerek büyük seçilmiş lr = 1.0 ile momentumlu SGD:

| | tohum 0 | tohum 1 | tohum 2 | tohum 3 |
|---|---|---|---|---|
| Kırpmasız doğruluk | 1.000 | **0.489** | 1.000 | **0.506** |
| Kırpmasız maks $\|g\|$ | 1 | 4 | 42 | **36 544** |
| Kırpmalı ($c = 1$) doğruluk | 1.000 | 1.000 | 1.000 | 0.997 |

- Gradyan normu çoğu adımda 1'in altında; patlama **nadir, ani sıçramalar** biçiminde geliyor (tohum 3'te 2000 adımın yalnızca 9'unda $\|g\| > 5$). Ama tek bir $36\,544$ normlu adım × lr = 1 parametreleri $\tanh$'nin tamamen doygun olduğu bir bölgeye fırlatır; orada bütün türevler sıfırdır ve model bir daha toparlanamaz.
- Kırpma bu sıçramaları $\|g\| = 1$ ile sınırlıyor: yön doğru kalıyor, sadece adım boyu güvenli. 4 tohumun 4'ü de görevi çözüyor. Tohum 1'de kırpmalı koşuda 1024'lük bir sıçrama da yaşandı ve zararsız geçti.
- Kırpma **sönen** gradyana hiçbir şey yapmaz; yalnızca büyüklüğü üstten sınırlar. Bölüm 5.3'teki SGD başarısızlığını kırpma düzeltemez.
- Neden sıçrama? Pascanu vd. (2013) bunu kayıp yüzeyindeki **uçurumlarla** (cliffs) açıklar: $\rho \approx 1$ civarında dinamik bir rejimden ötekine geçilen dar bölgelerde kayıp çok dik değişir. Uçurumun kenarına gelen tek bir adım, gradyanı yüzlerce kat büyütür.

**Normla kırpma vs. değerle kırpma.** Değerle kırpma (`clip_value`) her bileşeni ayrı ayrı $[-c, c]$'ye sıkıştırır ve gradyanın **yönünü değiştirir**: $g = [3, 4]$, $c = 1$ → $[1, 1]$. Normla kırpma aynı vektörü $[0.6, 0.8]$ yapar, yönü korur. RNN'lerde varsayılan tercih normla kırpmadır.

### 5.5 Kesik BPTT

Uzun dizilerde (binlerce adım) BPTT'nin bellek maliyeti $O(T \cdot n)$'dir. **Kesik BPTT** gradyanı yalnızca son $k$ adım boyunca geri taşır (ileri geçiş ve gizli durum tam kalır). $T = 20$, Adam:

| $k$ | 5 | 15 | 19 | 20 (tam) |
|---|---|---|---|---|
| doğruluk (3 tohum) | 0.508 / 0.989 / 0.990 | 0.492 / 0.989 / 1.000 | 1.000 / 0.999 / 0.979 | 1.000 / 0.997 / 0.996 |

Beklenmedik görünen sonuç: $k = 5$ ile bile 3 tohumun 2'si çözüyor, oysa gradyan hiçbir zaman $x_1$'e ulaşmıyor. Neden?

- "Rastgele $W_{hh}$ bilgiyi zaten taşıyor, çıkış katmanı okuyor" açıklaması (yankı durumu ağı / reservoir computing) burada **yetmiyor**: yalnızca $W_{hy}, b_y$ eğitildiğinde doğruluk 0.50 / 0.51 / 0.50 kalıyor.
- Asıl mekanizma **ağırlık paylaşımı**: $h_{15}$'te $x_1$'in zayıf bir izi vardır. Son 5 adımın gradyanı, $W_{hh}$'yi bu izi koruyan/büyüten yönde günceller. $W_{hh}$ her adımda aynı olduğu için bu güncelleme ilk 15 adımda da etkili olur, iz güçlenir, sonraki gradyan daha da büyük olur. Bu bir pozitif geri beslemedir ve başlaması şansa bağlıdır (tohum 0 hem $k = 5$ hem $k = 15$'te başaramadı).

Ders: kesik BPTT, $k$'dan uzun bağımlılıkları **öğrenmeyi garanti etmez**, sadece imkânsız da kılmaz. Bağımlılık uzunluğu biliniyorsa $k$ ondan büyük seçilmelidir. Bu notun $T = 20$ ölçeğinde bellek sorun değil, tam BPTT kullanın.

## 6. Kütüphanelerdeki Karşılığı

```python
# PyTorch
import torch, torch.nn as nn
rnn = nn.RNN(input_size=1, hidden_size=32, nonlinearity='tanh', batch_first=False)
head = nn.Linear(32, 1)
out, h_T = rnn(x)                         # x: (T, N, 1); h_T: (1, N, 32)
loss = nn.functional.binary_cross_entropy_with_logits(head(h_T[0]).squeeze(1), y)
loss.backward()                           # BPTT otomatik: zaman açılımı autograd grafiğinde
torch.nn.utils.clip_grad_norm_(list(rnn.parameters()) + list(head.parameters()), max_norm=1.0)
opt.step()

# Kesik BPTT (uzun akış, parça parça): gizli durumu taşı ama grafiği kopar
h = None
for chunk in chunks:                      # her parça k adım
    out, h = rnn(chunk, h)
    loss = ...; loss.backward(); opt.step(); opt.zero_grad()
    h = h.detach()                        # gradyan bu noktadan geriye akmaz

# Keras
# tf.keras.layers.SimpleRNN(32)  +  optimizer = tf.keras.optimizers.Adam(clipnorm=1.0)
# Dikkat: clipnorm her ağırlık tensörünü AYRI kırpar; global_clipnorm hepsini tek vektör sayar
# (bu nottaki ve PyTorch clip_grad_norm_'daki tanım global olanıdır).
```

- `nn.RNN` iki sapma terimi kullanır (`b_ih` ve `b_hh`); toplamları bu nottaki tek $b_h$'ye eşdeğerdir.
- PyTorch `nn.RNN` varsayılan olarak bütün ağırlıkları $\mathcal U(-1/\sqrt n,\ 1/\sqrt n)$ ile başlatır. Varyans $1/(3n)$ olduğundan dairesel yasa $\rho \approx \sqrt{n \cdot \tfrac{1}{3n}} = 1/\sqrt 3 \approx 0.58$ verir ($n = 32$'de 200 çekilişin ortalaması 0.61). Yani varsayılan başlatma Bölüm 5.2 tablosunda $\rho = 0.5$ ile $0.9$ arasındadır: uzun dizilerde gradyan baştan söner. Kendi modelinizde doğrudan ölçün: `torch.linalg.eigvals(rnn.weight_hh_l0).abs().max()`.
- `clip_grad_norm_` kırpmadan **önceki** toplam normu döndürür; onu loglamak Bölüm 5.4'teki sıçramaları görmenin en ucuz yoludur.

## 7. Sık Yapılan Hatalar

1. **$\partial L/\partial W_{hh}$'de yanlış gizli durum.** Terim $h_{t-1}^\top\,\partial L/\partial a_t$'dir, $h_t^\top$ değil. İndeks kayması kodun çalışmasını engellemez, sadece yanlış öğrenir; gradyan kontrolü şarttır.
2. **Kırpmayı yanlış yere koymak.** Kırpma `backward()`'dan **sonra**, `opt.step()`'ten **önce** yapılır. `step`'ten sonra kırpmak hiçbir şey yapmaz.
3. **Kırpmanın sönen gradyanı çözeceğini sanmak.** Kırpma yalnızca üst sınırdır. Uzun bağımlılık öğrenilmiyorsa çözüm LSTM/GRU, daha iyi başlatma (ör. ortogonal $W_{hh}$) ya da dikkat mekanizmasıdır (2026-11-28 notu).
4. **Kesik BPTT'de `detach` unutmak.** Gizli durum parçalar arasında taşınırken koparılmazsa grafik sürekli uzar: bellek artar ve ikinci `backward()` "graph already freed" hatası verir.
5. **Dolgulu (padding) yığınlarda son adımı yanlış almak.** Farklı uzunluklu diziler sona sıfır eklenerek hizalanmışsa `h_T` dolgu adımlarından sonraki durumdur. `pack_padded_sequence` ya da her dizinin gerçek son indeksi kullanılmalıdır.
6. **Kayıp normunu izlemeden lr artırmak.** RNN'de lr'yi büyütünce eğitim "çoğu zaman" iyi gider, ta ki tek bir sıçrama modeli doygun bölgeye fırlatana kadar (Bölüm 5.4, tohum 1 ve 3). Kırpmasız RNN eğitimi şans oyunudur.

## 8. Alıştırma

**a)** Skaler doğrusal RNN $h_t = w\,h_{t-1} + x_t$ için $\partial h_{50}/\partial h_0$'ı $w = 0.9$ ve $w = 1.1$ için hesaplayın.

**b)** Gradyan $g = [6, -8, 0]$, eşik $c = 5$. Normla kırpma ve değerle kırpma ($[-5, 5]$) sonuçlarını bulun. Hangisi yönü korur?

**c)** Bölüm 2.2'deki örnekte $u$ yerine $w$'yi 0.5'ten 0.9'a çıkarırsak $\partial h_3/\partial h_1$ artar mı, azalır mı? (İpucu: $h_2, h_3$ de değişir; hesaplayın.)

**d)** Bir ekip arkadaşınız $T = 200$'lük dizilerde basit RNN eğitiyor, kayıp hiç düşmüyor ve "gradyan kırpmayı $c = 0.1$'e indirdim, düzelmedi" diyor. Ona hangi ölçümü yapmasını, hangi iki değişikliği denemesini önerirsiniz?

<details>
<summary>Çözümler</summary>

**a)** $\partial h_{50}/\partial h_0 = w^{50}$. $0.9^{50} = 0.0052$, $1.1^{50} = 117.4$. Ağırlıkta yalnızca $\pm 0.1$ fark, gradyanda $\approx 23\,000$ kat fark.

**b)** $\|g\| = \sqrt{36 + 64} = 10 > 5$ → normla: $g \cdot 5/10 = [3, -4, 0]$ (yön aynı, norm 5). Değerle: $[5, -5, 0]$, normu $7.07$, yönü değişti ($-8$'lik bileşenin göreli payı azaldı). Normla kırpma yönü korur.

**c)** $w = 0.9$: $h_1 = \tanh(1) = 0.7616$, $h_2 = \tanh(0.6854) = 0.5950$, $h_3 = \tanh(0.5355) = 0.4895$. $\partial h_3/\partial h_1 = 0.9\,(1 - 0.3540)\cdot 0.9\,(1 - 0.2396) = 0.9 \cdot 0.6460 \cdot 0.9 \cdot 0.7604 \approx 0.398$. **Artar** (0.210 → 0.398), çünkü $w$ çarpanı büyüdü. Ama $h$'ler de büyüdüğü için $(1 - h^2)$ çarpanları küçüldü: kazanç $(0.9/0.5)^2 = 3.24$ kat değil, yalnızca ~1.9 kat. Doygunluğun patlamayı frenlemesinin küçük bir örneği.

**d)** Ölçüm: başlangıçta ve eğitim sırasında $\|\partial L/\partial h_t\|$'yi $t$'ye göre basmak (Bölüm 3). Büyük olasılıkla $t = 1$ civarında $10^{-20}$ gibi değerler görecek: sorun **sönme**, kırpma üst sınır olduğu için ona hiç dokunmaz (ve $c = 0.1$ öğrenmeyi gereksiz yavaşlatır). Değişiklikler: (1) `nn.RNN` yerine `nn.LSTM`/`nn.GRU`, (2) Adam ve makul bir $c$ (ör. 1.0) ile, gerekirse $W_{hh}$'yi ortogonal ya da birim matrise yakın başlatmak. Bağımlılıklar gerçekten 200 adım uzunsa dikkat tabanlı bir model de düşünülmelidir.

</details>

## 9. Özet

- RNN, aynı ağırlıkları her adımda kullanan derin bir ağdır; BPTT, zamanı açıp olağan geri yayılımı uygulamak ve paylaşılan ağırlıkların gradyanlarını toplamaktır. Gradyan kontrolü $5 \times 10^{-10}$ ile geçti.
- $k$ adımlık gradyan $W_{hh}\,\operatorname{diag}(1-h^2)$ çarpımlarının $k$ katıdır; normu spektral yarıçap $\rho$ ile üstel söner ya da patlar. $\tanh$ doygunluğu sönmeyi güçlendirir, patlamayı frenler.
- Hatırlama görevinde momentumlu SGD $T = 10$'da başarılı, $T = 20$'de 0.50'ye çöktü; başlangıçta ilk adıma ulaşan gradyan son adımınkinin $10^{-8}$'i kadardı. Adam bu kolay görevi $T = 80$'de bile çözdü, ama bu bir garanti değil; kalıcı çözüm LSTM/GRU gibi mimarilerdir.
- Patlama nadir ama yıkıcı sıçramalar biçiminde gelir (2000 adımda 9 sıçrama, maks $\|g\| = 36\,544$). Normla kırpma ($c = 1$) başarılı tohum sayısını 2/4'ten 4/4'e çıkardı. Kırpma sönen gradyana bir şey yapmaz.
- Kesik BPTT ($k < T$) uzun bağımlılığı öğrenmeyi garanti etmez; ağırlık paylaşımı sayesinde bazen yine de öğrenilir (3 tohumun 2'si), ama buna güvenilmemelidir.
