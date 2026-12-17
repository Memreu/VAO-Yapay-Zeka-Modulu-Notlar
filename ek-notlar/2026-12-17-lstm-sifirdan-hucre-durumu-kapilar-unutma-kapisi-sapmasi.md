# LSTM'i Sıfırdan Yazmak: Hücre Durumu, Kapılar, Sönmeyen Gradyan Yolu ve Unutma Kapısı Sapması

> **Bağlantılı olduğu dersler:** Ders 3 – Derin Öğrenme Mimarileri · Ders 6 – Yapay Sinir Ağları · Ek not 2026-12-16 (RNN ve BPTT), Ek not 2026-11-27 (Geri Yayılım), Ek not 2026-12-06 (Adam)
> **Seviye:** Orta–İleri · **Gereksinim:** Python 3.8+ ve NumPy (Bölüm 4'teki betik tek başına çalışır, 4 çekirdekte ~6 dakika sürer)

## 1. Neden Ayrı Bir Not?

2026-12-16 notunda basit RNN'de gradyanın $W_{hh}\,\operatorname{diag}(1-h^2)$ çarpımlarıyla üstel olarak söndüğünü gördük ve "kalıcı çözüm mimaridir: LSTM" diyerek bitirdik. Bu not o cümlenin altını dolduruyor:

1. LSTM'in (Hochreiter & Schmidhuber 1997; unutma kapısı: Gers, Schmidhuber & Cummins 2000) ileri geçişini ve BPTT'sini elle yazıp gradyan kontrolüyle doğrulayacağız.
2. **Hücre durumu** $c_t$ üzerinden geriye giden gradyanın neden $W$ ile çarpılmadığını, yalnızca unutma kapısıyla ($f_t$) çarpıldığını göreceğiz.
3. Ve notun asıl dersi: LSTM sihirli değildir. **Unutma kapısı sapması** $b_f$ kötü seçilirse LSTM, basit RNN kadar çabuk unutur. Aynı görevde $b_f = 0$ ile hiçbir şey öğrenmeyen LSTM, $b_f = 5$ ile $T = 100$'ü çözüyor.

## 2. Model

$x_t \in \mathbb R^d$, $h_t, c_t \in \mathbb R^n$, $h_0 = c_0 = 0$, $z_t = [x_t, h_{t-1}]$ (yan yana birleştirme):

$$
\begin{aligned}
i_t &= \sigma(z_t W_i + b_i) &&\text{(girdi kapısı: ne kadar yazılsın?)}\\
f_t &= \sigma(z_t W_f + b_f) &&\text{(unutma kapısı: eski hücrenin ne kadarı kalsın?)}\\
g_t &= \tanh(z_t W_g + b_g) &&\text{(aday içerik)}\\
o_t &= \sigma(z_t W_o + b_o) &&\text{(çıkış kapısı: hücrenin ne kadarı görünsün?)}\\
c_t &= f_t \odot c_{t-1} + i_t \odot g_t &&\text{(hücre durumu: toplamsal güncelleme)}\\
h_t &= o_t \odot \tanh(c_t)
\end{aligned}
$$

Kodda dört ağırlık matrisi tek bir $(d+n) \times 4n$ matriste, sütun blokları $[i \mid f \mid g \mid o]$ sırasıyla tutulur. Parametre sayısı $4\,(n(d+n) + n)$: $d = 2$, $n = 32$ için **4480**, aynı boyuttaki basit RNN'in (1120) tam 4 katı.

### 2.1 Neden sönmüyor? Toplamsal yol

RNN'de $h_t = \tanh(h_{t-1}W + \dots)$ olduğu için $\partial h_t/\partial h_{t-1} = W\,\operatorname{diag}(1-h_t^2)$ idi. LSTM'de hücre durumu için **doğrudan** yol:

$$\frac{\partial c_t}{\partial c_{t-1}}\bigg|_{\text{doğrudan}} = \operatorname{diag}(f_t) \quad\Longrightarrow\quad \frac{\partial c_t}{\partial c_{t-k}}\bigg|_{\text{doğrudan}} = \operatorname{diag}\Big(\prod_{j=t-k+1}^{t} f_j\Big).$$

- Ne ağırlık matrisi var ne $\tanh'$. Yalnızca $[0, 1]$ aralığındaki kapı değerlerinin **eleman eleman** çarpımı.
- $f \approx 1$ ise gradyan $k$ adım boyunca neredeyse hiç küçülmez (orijinal makalede buna "sabit hata karuseli", *constant error carousel* denir). Üstelik $f_t$ girdiye bağlıdır: ağ, **ne zaman** hatırlayıp ne zaman sileceğini öğrenebilir.
- "Doğrudan" dedik, çünkü $c_{t-1} \to h_{t-1} \to$ kapılar $\to c_t$ yolları da vardır; onlar RNN'deki gibi $W$ ile çarpılır ve sönebilir ya da büyüyebilir. LSTM'in garantisi, bunların yanında $W$'siz bir yolun da **var olmasıdır**.

**Hafıza ufku.** Kapı sabit $f$ civarındaysa hücredeki bilginin (ve geriye giden gradyanın) yarıya inmesi $k_{1/2} = \ln 0.5 / \ln f$ adım sürer. Başlangıçta ağırlıklar küçük olduğundan $f \approx \sigma(b_f)$:

| $b_f$ | $\sigma(b_f)$ | yarılanma $k_{1/2}$ | $\sigma(b_f)^{99}$ |
|---|---|---|---|
| 0 | 0.500 | 1.0 adım | $2 \times 10^{-30}$ |
| 1 | 0.731 | 2.2 adım | $3 \times 10^{-14}$ |
| 3 | 0.953 | 14.3 adım | $8 \times 10^{-3}$ |
| 5 | 0.9933 | 103 adım | 0.51 |

Bu tablo notun geri kalanının özeti: $b_f = 0$ ile başlatılan bir LSTM, başlangıçta bilgiyi her adımda yarıya indirir; 100 adımlık bir bağımlılık için basit RNN'den farksızdır.

### 2.2 Elle bir adım

Skaler hücre, ön-aktivasyonlar $a_i = 0$, $a_f = 1$, $a_g = 1$, $a_o = 0$, önceki hücre $c_{t-1} = 2$:

- $i = \sigma(0) = 0.5$, $f = \sigma(1) = 0.7311$, $g = \tanh(1) = 0.7616$, $o = 0.5$
- $c_t = 0.7311 \cdot 2 + 0.5 \cdot 0.7616 = 1.4621 + 0.3808 = 1.8429$
- $h_t = 0.5 \cdot \tanh(1.8429) = 0.5 \cdot 0.9511 = 0.4755$

Gradyanlar (ön-aktivasyonlar sabit tutulduğunda):

- $\partial c_t/\partial c_{t-1} = f = 0.7311$: hücre yolu, yalnızca kapı.
- $\partial h_t/\partial c_{t-1} = o\,(1 - \tanh^2 c_t)\,f = 0.5 \cdot 0.0954 \cdot 0.7311 = 0.0349$: $h$ üzerinden okumak $\tanh$ doygunluğu yüzünden 20 kat daha zayıf.

Bu ikinci sayı, BPTT'yi neden $\partial L/\partial c$ üzerinden yürüttüğümüzü gösterir: $h$ bir "okuma"dır, uzun mesafeli taşıma $c$ üzerinden olur.

### 2.3 Geri geçiş

$\delta^h_t = \partial L/\partial h_t$ ve $\delta^c_t = \partial L/\partial c_t$ olsun. Her adımda geriye doğru:

$$
\begin{aligned}
\delta^c_t &\mathrel{+}= \delta^h_t \odot o_t \odot (1 - \tanh^2 c_t) &&(\text{$h_t$ üzerinden gelen pay})\\
\partial L/\partial a_i &= \delta^c_t \odot g_t \odot i_t(1-i_t), \qquad \partial L/\partial a_f = \delta^c_t \odot c_{t-1} \odot f_t(1-f_t)\\
\partial L/\partial a_g &= \delta^c_t \odot i_t \odot (1-g_t^2), \qquad\ \partial L/\partial a_o = \delta^h_t \odot \tanh(c_t) \odot o_t(1-o_t)\\
\partial L/\partial z_t &= [\partial L/\partial a_i, \dots, \partial L/\partial a_o]\,W^\top \;\Rightarrow\; \delta^h_{t-1} = \text{son $n$ sütun}\\
\delta^c_{t-1} &= \delta^c_t \odot f_t
\end{aligned}
$$

Son satır, Bölüm 2.1'deki doğrudan yolun koddaki karşılığıdır. Ağırlık gradyanı yine her adımın katkılarının toplamıdır: $\partial L/\partial W = \sum_t z_t^\top\,[\partial L/\partial a_t]$.

## 3. Neyi Ölçeceğiz?

Dünkü görev (ilk adımdaki işareti hatırla) LSTM için adil değildi: girdide "şu adım önemli" diyen hiçbir şey yoktu ve LSTM'in girdi kapısının kullanabileceği bir ipucu bulunmuyordu (denedik: orada $T = 100$'de LSTM $b_f \in \{0, 1\}$ 3 tohumun 3'ünde başarısız, RNN ise Adam + kırpmayla 3 tohumun 2'sinde başarılı). Uzun kısa süreli bellek literatüründeki standart görevler bu yüzden **işaret kanalı** kullanır:

- **İşaretli hatırlama görevi:** $d = 2$. Kanal 0: her adımda $\mathcal N(0,1)$ gürültü; ilk 10 adımdan rastgele birinde ise $\pm 1$ değer. Kanal 1: o adımda 1, diğer bütün adımlarda 0. Etiket: işaretli değer pozitif mi? Model işaretli değeri yazıp, sonraki 40–190 gürültülü adımda **üstüne yazmadan** tutmalıdır.
- **Modeller:** $n = 32$. RNN: dünkü model, $\rho = 0.9$. LSTM: $W \sim \mathcal N(0, 1/(d+n))$, $b_f \in \{0, 1, 3, 5\}$, diğer sapmalar 0.
- **Eğitim:** Adam lr = 0.01, normla kırpma $c = 1$, yığın 64, 1500 adım, her adımda yeni veri; test 2000 örnek, 3 tohum.
- **Teşhis:** Başlangıçta $\|\partial L/\partial c_t\|$ (LSTM) ve $\|\partial L/\partial h_t\|$ (RNN) profili; eğitimden sonra çıkışa en çok bağlı hücrede ($|W_{hy}|$ en büyük) girdi kapısının işaretli adımda ve gürültü adımlarında ortalaması.

## 4. Kod

```python
import numpy as np
from multiprocessing import Pool

def sigmoid(z): return 1 / (1 + np.exp(-z))

def init_lstm(d, n, bf, rng):
    """Dört kapı tek matriste: sütun blokları [i | f | g | o]."""
    W = rng.normal(0, 1/np.sqrt(d + n), (d + n, 4*n))
    b = np.zeros(4*n); b[n:2*n] = bf                     # unutma kapısı sapması
    return {'W': W, 'b': b, 'Why': rng.normal(0, 1/np.sqrt(n), (n, 1)), 'by': np.zeros(1)}

def lstm_loss_grad(P, X, y):
    T, N, d = X.shape; n = P['Why'].shape[0]
    H = np.zeros((T+1, N, n)); C = np.zeros((T+1, N, n)); cache = []
    for t in range(T):
        Z = np.concatenate([X[t], H[t]], 1)              # [x_t, h_{t-1}]
        A = Z @ P['W'] + P['b']
        i, f, o = sigmoid(A[:, :n]), sigmoid(A[:, n:2*n]), sigmoid(A[:, 3*n:])
        g = np.tanh(A[:, 2*n:3*n])
        C[t+1] = f * C[t] + i * g                        # toplamsal hücre güncellemesi
        H[t+1] = o * np.tanh(C[t+1])
        cache.append((Z, i, f, g, o))
    z = (H[T] @ P['Why'] + P['by'])[:, 0]; p = sigmoid(z)
    L = np.mean(np.logaddexp(0, z) - y * z)
    dz = ((p - y) / N)[:, None]
    G = {k: np.zeros_like(v) for k, v in P.items()}
    G['Why'] = H[T].T @ dz; G['by'] = dz.sum(0)
    dh = dz @ P['Why'].T; dc = np.zeros((N, n)); dc_norm = np.zeros(T)
    for t in reversed(range(T)):
        Z, i, f, g, o = cache[t]
        tc = np.tanh(C[t+1])
        dc = dc + dh * o * (1 - tc**2)                    # h_t = o·tanh(c_t) üzerinden gelen pay
        dc_norm[t] = np.linalg.norm(dc)                   # ||dL/dc_{t+1}||
        dA = np.concatenate([dc * g * i * (1 - i),        # i
                             dc * C[t] * f * (1 - f),     # f
                             dc * i * (1 - g**2),         # g
                             dh * tc * o * (1 - o)], 1)   # o
        G['W'] += Z.T @ dA; G['b'] += dA.sum(0)
        dZ = dA @ P['W'].T
        dh = dZ[:, d:]                                    # dL/dh_{t-1}
        dc = dc * f                                       # dL/dc_{t-1}: sadece f ile çarpım!
    lstm_loss_grad.gates = cache
    return L, G, dc_norm, p

# --- Karşılaştırma için dünkü (2026-12-16) tanh RNN ---
def init_rnn(d, n, rho, rng):
    W = rng.normal(0, 1, (n, n)); W *= rho / np.max(np.abs(np.linalg.eigvals(W)))
    return {'Wxh': rng.normal(0, 1/np.sqrt(d), (d, n)), 'Whh': W, 'bh': np.zeros(n),
            'Why': rng.normal(0, 1/np.sqrt(n), (n, 1)), 'by': np.zeros(1)}

def rnn_loss_grad(P, X, y):
    T, N, _ = X.shape
    H = np.zeros((T+1, N, P['Whh'].shape[0]))
    for t in range(T): H[t+1] = np.tanh(X[t] @ P['Wxh'] + H[t] @ P['Whh'] + P['bh'])
    z = (H[T] @ P['Why'] + P['by'])[:, 0]; p = sigmoid(z)
    L = np.mean(np.logaddexp(0, z) - y * z); dz = ((p - y) / N)[:, None]
    G = {k: np.zeros_like(v) for k, v in P.items()}
    G['Why'] = H[T].T @ dz; G['by'] = dz.sum(0); dh = dz @ P['Why'].T; dh_norm = np.zeros(T)
    for t in reversed(range(T)):
        dh_norm[t] = np.linalg.norm(dh); da = dh * (1 - H[t+1]**2)
        G['Wxh'] += X[t].T @ da; G['Whh'] += H[t].T @ da; G['bh'] += da.sum(0); dh = da @ P['Whh'].T
    return L, G, dh_norm, p

def data(T, N, rng):
    """Kanal 0: N(0,1) gürültü; ilk 10 adımdan rastgele birinde ±1 değer.
    Kanal 1: işaret (o adımda 1, diğerlerinde 0). Etiket: işaretli değer pozitif mi?"""
    X = np.zeros((T, N, 2)); X[:, :, 0] = rng.normal(0, 1, (T, N))
    s = rng.choice([-1.0, 1.0], N); pos = rng.integers(0, 10, N)
    X[pos, np.arange(N), 0] = s; X[pos, np.arange(N), 1] = 1.0
    return X, (s > 0).astype(float)

def train(cfg):
    model, T, hp, seed, steps = cfg
    rng = np.random.default_rng(seed)
    if model == 'rnn': P = init_rnn(2, 32, hp, rng); fn = rnn_loss_grad
    else:              P = init_lstm(2, 32, hp, rng); fn = lstm_loss_grad
    m = {k: np.zeros_like(v) for k, v in P.items()}; v = {k: np.zeros_like(w) for k, w in P.items()}
    solved = None
    for s in range(1, steps+1):
        X, y = data(T, 64, rng)
        L, G, _, p = fn(P, X, y)
        gn = np.sqrt(sum((g**2).sum() for g in G.values()))
        if gn > 1.0:
            for k in G: G[k] *= 1.0 / gn                  # normla kırpma, c = 1
        for k in P:
            m[k] = 0.9*m[k] + 0.1*G[k]; v[k] = 0.999*v[k] + 0.001*G[k]**2
            P[k] -= 0.01 * (m[k]/(1-0.9**s)) / (np.sqrt(v[k]/(1-0.999**s)) + 1e-8)
        if solved is None and s % 50 == 0 and np.mean((p > 0.5) == y) == 1 and L < 0.05: solved = s
    Xt, yt = data(T, 2000, np.random.default_rng(999))
    _, _, _, pt = fn(P, Xt, yt)
    acc = np.mean((pt > 0.5) == yt)
    if model == 'rnn': return acc, solved, None
    u = np.argmax(np.abs(P['Why'][:, 0]))                  # çıkışa en çok bağlı hücre
    I = np.array([c[1][:, u] for c in fn.gates]); F = np.array([c[2][:, u] for c in fn.gates])
    mark = Xt[:, :, 1] == 1; after = np.cumsum(mark, 0) > 0
    return acc, solved, (I[mark].mean(), I[~mark].mean(), F[after & ~mark].mean())

if __name__ == '__main__':
    rng = np.random.default_rng(0); P = init_lstm(2, 5, 1.0, rng)
    X = rng.normal(0, 1, (6, 4, 2)); y = (rng.random(4) > 0.5).astype(float)
    _, G, _, _ = lstm_loss_grad(P, X, y); eps = 1e-6; errs = []
    for k in ['W', 'b']:
        num = np.zeros_like(P[k])
        for idx in np.ndindex(P[k].shape):
            P[k][idx] += eps; Lp = lstm_loss_grad(P, X, y)[0]
            P[k][idx] -= 2*eps; Lm = lstm_loss_grad(P, X, y)[0]
            P[k][idx] += eps; num[idx] = (Lp - Lm) / (2*eps)
        errs.append(np.linalg.norm(num - G[k]) / np.linalg.norm(num + G[k]))
    print("1) Gradyan kontrolü göreli hata: W %.1e, b %.1e" % tuple(errs))

    print("\n2) Başlangıçta gradyanın zamana göre profili, T=100 (512 örnek):")
    rng = np.random.default_rng(0); X, y = data(100, 512, rng)
    _, _, g_rnn, _ = rnn_loss_grad(init_rnn(2, 32, 0.9, np.random.default_rng(1)), X, y)
    ts = (1, 25, 50, 75, 100)
    print("   RNN  rho=0.9  ||dL/dh_t||: " + "  ".join("t=%d: %.0e" % (t, g_rnn[t-1]) for t in ts))
    for bf in [0.0, 1.0, 3.0, 5.0]:
        _, _, g, _ = lstm_loss_grad(init_lstm(2, 32, bf, np.random.default_rng(1)), X, y)
        print("   LSTM b_f=%.0f   ||dL/dc_t||: " % bf + "  ".join("t=%d: %.0e" % (t, g[t-1]) for t in ts)
              + "   | sigma(b_f)^99 = %.0e" % sigmoid(bf)**99)

    models = [('rnn', 0.9), ('lstm', 0.0), ('lstm', 1.0), ('lstm', 3.0), ('lstm', 5.0)]
    jobs = [(m, T, hp, s, 1500) for T in [50, 100] for m, hp in models for s in range(3)]
    jobs += [(m, 200, hp, s, 1500) for m, hp in [('rnn', 0.9), ('lstm', 5.0)] for s in range(3)]
    with Pool() as pool: res = dict(zip(jobs, pool.map(train, jobs)))
    print("\n3) İşaretli hatırlama, Adam lr=0.01 + kırpma c=1, 1500 adım (3 tohum)")
    print("   [doğruluk | ilk 'çözüldü' adımı (yığında %100 ve kayıp<0.05) | çıkış hücresinde i@işaret, i@gürültü, f]")
    for T in [50, 100, 200]:
        for m, hp in models:
            if (m, T, hp, 0, 1500) not in res: continue
            rs = [res[(m, T, hp, s, 1500)] for s in range(3)]
            lab = 'RNN rho=0.9' if m == 'rnn' else 'LSTM b_f=%.0f' % hp
            line = "   T=%3d %-11s: %s | %s" % (T, lab, " ".join("%.3f" % r[0] for r in rs),
                   " ".join("%4s" % (r[1] or '-') for r in rs))
            if m == 'lstm':
                line += " | " + "  ".join("%.2f/%.2f/%.3f" % r[2] for r in rs)
            print(line)
```

Çıktı:

```text
1) Gradyan kontrolü göreli hata: W 4.3e-09, b 1.2e-09

2) Başlangıçta gradyanın zamana göre profili, T=100 (512 örnek):
   RNN  rho=0.9  ||dL/dh_t||: t=1: 1e-17  t=25: 6e-14  t=50: 3e-10  t=75: 2e-06  t=100: 2e-02
   LSTM b_f=0   ||dL/dc_t||: t=1: 2e-17  t=25: 6e-14  t=50: 4e-10  t=75: 2e-06  t=100: 1e-02   | sigma(b_f)^99 = 2e-30
   LSTM b_f=1   ||dL/dc_t||: t=1: 3e-05  t=25: 1e-04  t=50: 4e-04  t=75: 2e-03  t=100: 1e-02   | sigma(b_f)^99 = 3e-14
   LSTM b_f=3   ||dL/dc_t||: t=1: 7e-01  t=25: 3e-02  t=50: 1e-02  t=75: 6e-03  t=100: 6e-03   | sigma(b_f)^99 = 8e-03
   LSTM b_f=5   ||dL/dc_t||: t=1: 3e+00  t=25: 5e-02  t=50: 9e-03  t=75: 4e-03  t=100: 3e-03   | sigma(b_f)^99 = 5e-01

3) İşaretli hatırlama, Adam lr=0.01 + kırpma c=1, 1500 adım (3 tohum)
   [doğruluk | ilk 'çözüldü' adımı (yığında %100 ve kayıp<0.05) | çıkış hücresinde i@işaret, i@gürültü, f]
   T= 50 RNN rho=0.9: 0.510 0.525 0.529 |    -    -    -
   T= 50 LSTM b_f=0 : 0.511 0.489 0.509 |    -    -    - | 0.23/0.24/0.381  0.34/0.37/0.403  0.46/0.39/0.445
   T= 50 LSTM b_f=1 : 1.000 1.000 0.511 |  100  250    - | 0.66/0.65/0.808  0.20/0.67/0.835  0.44/0.40/0.657
   T= 50 LSTM b_f=3 : 1.000 1.000 1.000 |  150  250  350 | 0.68/0.26/0.974  0.12/0.26/0.984  0.86/0.04/0.999
   T= 50 LSTM b_f=5 : 1.000 1.000 1.000 |  200  200  200 | 0.34/0.29/0.995  0.78/0.06/0.999  0.54/0.50/0.994
   T=100 RNN rho=0.9: 0.537 0.544 0.535 |    -    -    -
   T=100 LSTM b_f=0 : 0.491 0.491 0.508 |    -    -    - | 0.44/0.42/0.382  0.38/0.39/0.418  0.33/0.37/0.412
   T=100 LSTM b_f=1 : 0.491 0.491 0.508 |    -    -    - | 0.46/0.41/0.662  0.32/0.36/0.583  0.35/0.40/0.638
   T=100 LSTM b_f=3 : 0.588 0.598 0.508 |    -    -    - | 0.48/0.48/0.977  0.42/0.39/0.953  0.48/0.50/0.963
   T=100 LSTM b_f=5 : 1.000 1.000 0.508 |  450  700    - | 0.35/0.30/0.999  0.49/0.16/0.986  0.47/0.46/0.990
   T=200 RNN rho=0.9: 0.541 0.507 0.493 |    -    -    -
   T=200 LSTM b_f=5 : 0.516 0.593 0.484 |    -    -    - | 0.49/0.47/0.995  0.53/0.60/0.987  0.47/0.58/0.993
```

## 5. Sonuçları Okumak

### 5.1 Gradyan kontrolü

$W$ için göreli hata $4.3 \times 10^{-9}$, $b$ için $1.2 \times 10^{-9}$: dört kapının türevleri ve iki ayrı geri taşınan büyüklük ($\delta^h$, $\delta^c$) doğru yazılmış. LSTM geri geçişinde en sık hata, $\partial L/\partial a_f$'de $c_t$ yerine $c_{t-1}$ kullanılması gerektiğini unutmak ve $\delta^c$'ye $h_t$ üzerinden gelen payı ($\delta^h \odot o \odot (1-\tanh^2 c)$) eklemeyi atlamaktır. İkisi de gradyan kontrolünde hemen yakalanır.

### 5.2 Başlangıçta gradyan profili: hepsi $b_f$'de

$T = 100$, rastgele başlatılmış modeller, ilk adımdaki hücreye ulaşan gradyan:

| Model | $t = 1$ | $t = 50$ | $t = 100$ |
|---|---|---|---|
| RNN, $\rho = 0.9$ ($\|\partial L/\partial h_t\|$) | $10^{-17}$ | $3 \times 10^{-10}$ | $2 \times 10^{-2}$ |
| LSTM, $b_f = 0$ | $2 \times 10^{-17}$ | $4 \times 10^{-10}$ | $10^{-2}$ |
| LSTM, $b_f = 1$ | $3 \times 10^{-5}$ | $4 \times 10^{-4}$ | $10^{-2}$ |
| LSTM, $b_f = 3$ | 0.7 | $10^{-2}$ | $6 \times 10^{-3}$ |
| LSTM, $b_f = 5$ | 3 | $9 \times 10^{-3}$ | $3 \times 10^{-3}$ |

- **$b_f = 0$'lı LSTM, RNN ile aynı mertebede sönüyor** ($10^{-17}$). $f \approx 0.5$ ise "sönmeyen yol" her adımda yarıya inen bir yoldur. LSTM'in mimari avantajı, $f$ 1'e yakın olmadıkça kâğıt üzerinde kalır.
- $b_f = 1$ ile durum 12 mertebe iyileşiyor ama $t = 1$'e ulaşan gradyan hâlâ son adımdakinin ~$1/300$'ü.
- $b_f = 3$ ve $5$'te profil **tersine dönüyor**: $\|\partial L/\partial c_1\|$ son adımdakinden büyük. Sebep: $f \approx 1$ iken $\delta^c_t$, sonraki bütün adımlardan $h$ üzerinden gelen payların neredeyse sönümsüz bir **toplamıdır** (Bölüm 2.3'teki "$\mathrel{+}=$" satırı) ve $h \to$ kapılar $\to h$ döngüsü bu toplamı ayrıca büyütebilir. Sönme bitti, artık birikme var; normla kırpma ($c = 1$) bu yüzden LSTM'de de açık tutuluyor.

### 5.3 İşaretli hatırlama görevi

Test doğruluğu, 3 tohum (1500 adım):

| Model | $T = 50$ | $T = 100$ | $T = 200$ |
|---|---|---|---|
| RNN, $\rho = 0.9$ | 0.51 / 0.53 / 0.53 | 0.54 / 0.54 / 0.54 | 0.54 / 0.51 / 0.49 |
| LSTM, $b_f = 0$ | 0.51 / 0.49 / 0.51 | 0.49 / 0.49 / 0.51 | – |
| LSTM, $b_f = 1$ | **1.00 / 1.00** / 0.51 | 0.49 / 0.49 / 0.51 | – |
| LSTM, $b_f = 3$ | **1.00 / 1.00 / 1.00** | 0.59 / 0.60 / 0.51 | – |
| LSTM, $b_f = 5$ | **1.00 / 1.00 / 1.00** | **1.00 / 1.00** / 0.51 | 0.52 / 0.59 / 0.48 |

- **Basit RNN** bu görevde $T = 50$'de bile başarısız. Dünkü işaretsiz görevden farkı: değer ilk 10 adımın herhangi birinde gelebiliyor ve sonrasında 40+ adım boyunca her adım $h$'yi gürültüyle yeniden yazıyor. RNN'in "bu adımı yaz, ötekileri yok say" diyebileceği çarpımsal bir kapısı yok.
- **LSTM $b_f = 0$** her uzunlukta yazı-tura. Bölüm 5.2'deki profil bunu baştan söylüyordu.
- **$b_f$ arttıkça çözülebilen uzunluk artıyor**: $T = 50$'de $b_f \ge 3$ her tohumda, $T = 100$'de yalnızca $b_f = 5$ (3 tohumun 2'si). Bu, Bölüm 2.1'deki yarılanma tablosuyla tutarlı: $b_f = 3$ ile 14 adımlık yarılanma işaretten sona kalan 40–50 adımı (~3.5 yarılanma) taşıyabiliyor ama 90–100 adımı (~7 yarılanma) zor taşıyor.
- Çözüm hızı da $b_f$ ile tutarlı: $T = 50$'de $b_f = 5$ üç tohumda da 200. adımda çözdü; $b_f = 1$ ise çözdüğü iki tohumda 100–250 adım arası, üçüncüde hiç.
- Öğrenilen unutma kapısı (son sütun): başarılı koşularda çıkış hücresinde $f = 0.97$–$0.999$. $b_f = 1$ ile başlayıp $T = 50$'yi çözen tohumlar $f$'yi 0.73'ten 0.81–0.84'e **kendisi** büyütmüş; $T = 100$'de bunu başaracak gradyanı hiç alamamış.

**Girdi kapısı yorumlanabilir mi?** Bazı başarılı koşularda çıkış hücresi tam beklenen davranışı öğrenmiş: işaretli adımda $i = 0.86$, gürültü adımlarında $i = 0.04$ ($T = 50$, $b_f = 3$, tohum 2) ya da $0.78$ / $0.06$ ($b_f = 5$, tohum 1). Diğer başarılı koşularda fark küçük (0.34 / 0.29). Bu bir çelişki değil: bilgi tek bir hücrede değil birkaç hücreye dağılmış olabilir, ya da yazma $g_t$'nin işaret kanalına verdiği büyük yanıtla yapılıyor olabilir. Tek bir birimin kapısına bakarak "LSTM şunu öğrendi" demek kırılgan bir yorumdur.

### 5.4 $T = 200$: $b_f$ tek başına yetmiyor

$b_f = 5$ ile $\sigma(5)^{199} = 0.26$: başlangıçta gradyan 200 adımı rahatça taşıyor. Yine de 1500 adımda (0.52 / 0.59 / 0.48) ve ayrıca denediğimiz **4000 adımda** (0.48 / 0.59 / 0.48) çözülmedi. Ölçülen kapılar olası açıklamayı gösteriyor: gürültü adımlarında girdi kapısı hâlâ 0.53–0.65 civarında açık. $f \approx 0.995$ olan bir hücre, son ~$1/(1-f) = 200$ adımın gürültüsünü de **biriktirir**; tek bir $\pm 1$ yazımı bu birikimin altında kalır. Yani uzun ufuk iki şey ister: (1) gradyanın geriye ulaşması ($b_f$ büyük) ve (2) gürültünün yazılmaması (girdi kapısının kapanmayı öğrenmesi). İkincisi için gelen gradyan, sınıflandırıcı sinyali henüz göremediği sürece zayıftır: tavuk-yumurta sorunu.

Pratikte bu uzunluklarda başvurulan seçenekler: girdi kapısı sapmasını negatif başlatmak, $b_f$'yi birimler arasında farklı ufuklara yayan **chrono başlatma** ($b_f \sim \ln\mathcal U(1, T_{\max}-1)$, $b_i = -b_f$; Tallec & Ollivier 2018), daha büyük model ve daha uzun eğitim, ya da doğrudan dikkat mekanizması (2026-11-28 notu), çünkü dikkat 200 adım öncesine tek adımda bakar. Bu notta bunları ölçmedik; Bölüm 8(d) birini deneme olarak bırakıyor.

## 6. Kütüphanelerdeki Karşılığı

```python
# PyTorch
import torch, torch.nn as nn
lstm = nn.LSTM(input_size=2, hidden_size=32)          # kapı sırası: [i | f | g | o]
n = lstm.hidden_size
with torch.no_grad():                                 # unutma kapısı sapmasını elle büyüt
    lstm.bias_ih_l0[n:2*n].fill_(1.0)                 # PyTorch İKİ sapma kullanır: b_ih + b_hh
    lstm.bias_hh_l0[n:2*n].fill_(0.0)                 # toplam etkin b_f = 1.0 olsun
out, (h_T, c_T) = lstm(x)                             # x: (T, N, 2); h_T, c_T: (1, N, 32)

# Keras
# tf.keras.layers.LSTM(32, unit_forget_bias=True)    # varsayılan True: b_f = 1 ile başlar
```

- **Keras varsayılanı $b_f = 1$**'dir (`unit_forget_bias=True`, Jozefowicz vd. 2015 önerisi). **PyTorch'ta böyle bir ayar yoktur**: bütün sapmalar $\mathcal U(-1/\sqrt n, 1/\sqrt n)$ ile başlatılır, yani etkin $b_f \approx 0$. Bu notun Bölüm 5.3'teki $b_f = 0$ satırı, PyTorch varsayılanına en yakın satırdır. Uzun bağımlılık bekliyorsanız sapmayı elle ayarlayın.
- PyTorch'ta $b_{ih}$ ve $b_{hh}$ **toplanır**; ikisine de 1 yazarsanız etkin $b_f = 2$ olur.
- Kapı sırası kütüphaneye göre değişir: PyTorch ve Keras $[i, f, g, o]$ (Keras'ta $g$'ye `c` denir); başka çerçevelerden ağırlık taşırken sırayı kontrol edin.
- **GRU** (Cho vd. 2014) aynı fikrin 3 kapılı sadeleştirmesidir: $h_t = (1 - u_t)\odot h_{t-1} + u_t \odot \tilde h_t$. Ayrı bir hücre durumu yoktur, güncelleme kapısı $u_t$ hem "unut" hem "yaz" görevini görür ($1-u_t$ ve $u_t$), parametre sayısı LSTM'in $3/4$'üdür. Aynı uyarı geçerlidir: $1 - u_t$ başlangıçta 1'e yakın değilse sönme geri gelir.

## 7. Sık Yapılan Hatalar

1. **"LSTM kullandım, sönen gradyan çözüldü" varsaymak.** Mimari yalnızca bir yol açar; yol $f \approx 1$ değilse kapalıdır. Bölüm 5.2'deki profil ölçümü iki satırdır, yapın.
2. **PyTorch'ta varsayılan sapmayla uzun dizi eğitmek.** Etkin $b_f \approx 0$ ile başlar (Bölüm 6). Keras'tan PyTorch'a geçen kodda sonuçların kötüleşmesinin sık bir nedenidir.
3. **İki sapmaya birden 1 yazmak.** PyTorch'ta etkin $b_f$ iki sapmanın toplamıdır.
4. **Kırpmayı LSTM'de kapatmak.** LSTM sönmeyi hafifletir ama patlamayı engellemez; $f \approx 1$ iken gradyan birikebilir (Bölüm 5.2'de $\|\partial L/\partial c_1\| = 3$, son adımın 1000 katı).
5. **Geri geçişte $c_{t-1}$/$c_t$ karıştırmak.** $\partial L/\partial a_f$ $c_{t-1}$ ile, $h_t$ üzerinden gelen pay $\tanh(c_t)$ ile hesaplanır. Gradyan kontrolü olmadan bu hata yalnızca "biraz kötü öğrenme" olarak görünür.
6. **Görevin kapıya ipucu verip vermediğini düşünmemek.** Kapılar girdiye bağlıdır; neyin önemli olduğunu gösteren hiçbir özellik yoksa (Bölüm 3'teki işaretsiz görev) LSTM'in avantajı azalır, hatta basit RNN'den kötü olabilir.

## 8. Alıştırma

**a)** $b_f = 2$ ve ağırlıklar küçükken $f \approx \sigma(2)$. Hafızanın yarılanma süresi kaç adım? 30 adım sonra başlangıçtaki gradyanın ne kadarı kalır?

**b)** Skaler hücrede $f = 0.9$, $i = 1$ sabit ve $g_t$ ilk adımda $+1$, sonraki 49 adımda bağımsız $\pm 0.5$ (eşit olasılıkla) olsun. $c_{50}$ içinde ilk yazımın katkısı nedir, gürültünün standart sapması yaklaşık nedir? $f = 0.99$ için tekrarlayın. Bölüm 5.4 ile ilişkilendirin.

**c)** Bölüm 2.2'deki hücrede $a_f$'yi 1'den 3'e çıkarın. $c_t$, $h_t$, $\partial c_t/\partial c_{t-1}$ ve $\partial h_t/\partial c_{t-1}$'i hesaplayın. Hangisi arttı, hangisi azaldı, neden?

**d)** (Kodla) `init_lstm`'de girdi kapısı sapmasını $b_i = -3$ yapıp $T = 200$, $b_f = 5$ ile 3 tohum çalıştırın. Gürültü adımlarında $i$ değerini ve doğruluğu Bölüm 5.4 ile karşılaştırın. (Sonucu önceden bilmiyoruz; ölçün.)

<details>
<summary>Çözümler</summary>

**a)** $\sigma(2) = 0.8808$. $k_{1/2} = \ln 0.5/\ln 0.8808 = 5.5$ adım. $0.8808^{30} = 0.022$: gradyanın ~%2'si kalır.

**b)** $c_{50} = f^{49}\cdot 1 + \sum_{k=0}^{48} f^k\,g_{50-k}$. İlk yazımın katkısı $0.9^{49} = 0.0057$. Gürültü varyansı $0.25\sum_{k=0}^{48} 0.81^k \approx 0.25/(1-0.81) = 1.32$, std $\approx 1.15$: sinyal gürültünün 200'de biri, bilgi kaybolmuş. $f = 0.99$: katkı $0.99^{49} = 0.61$, varyans $0.25\,(1 - 0.99^{98})/(1-0.9801) \approx 0.25 \cdot 0.627/0.0199 = 7.9$, std $\approx 2.8$. Sinyal artık kaybolmuyor ama gürültü de büyüdü (sinyal/gürültü ≈ 0.22). Bölüm 5.4'ün dersi: büyük $f$ hem sinyali hem gürültüyü korur; sinyal/gürültüyü düzelten, girdi kapısının gürültüde kapanmasıdır.

**c)** $f = \sigma(3) = 0.9526$. $c_t = 0.9526 \cdot 2 + 0.3808 = 2.2859$, $\tanh(2.2859) = 0.9795$, $h_t = 0.4898$. $\partial c_t/\partial c_{t-1} = 0.9526$ (**arttı**, 0.731'den). $\partial h_t/\partial c_{t-1} = 0.5\,(1 - 0.9595)\cdot 0.9526 = 0.5 \cdot 0.0405 \cdot 0.9526 = 0.0193$ (**azaldı**, 0.0349'dan): hücre büyüdükçe $\tanh$ doygunlaştı. Hücre yolu güçlenirken $h$ üzerinden okuma zayıfladı; bu, çıkış kapısının ve $\tanh(c)$'nin büyük hücrelerde okumayı zorlaştırabileceğini gösterir (bazı varyantlar bu yüzden hücreyi doğrudan "gözetleme" bağlantılarıyla kapılara verir).

**d)** Açık uçlu. Beklenen yön: gürültüde $i$ küçülür, gürültü birikimi azalır; ama işaretli adımda da $i$ küçük başlar ve yazmayı öğrenmek için gradyan gerekir. Sonuç tohuma bağlı olabilir; Bölüm 5.3'ün yöntemini (3 tohum, $i$@işaret / $i$@gürültü) kullanarak raporlayın.

</details>

## 9. Özet

- LSTM, hücre durumunu $c_t = f_t \odot c_{t-1} + i_t \odot g_t$ ile **toplamsal** günceller; geriye giden gradyanın doğrudan yolu $\operatorname{diag}(f_t)$'dir, $W$ ve $\tanh'$ içermez. Geri geçiş gradyan kontrolünden $4 \times 10^{-9}$ ile geçti.
- Bu yol yalnızca $f \approx 1$ iken açıktır. Başlangıçta $f \approx \sigma(b_f)$, yarılanma süresi $\ln 0.5/\ln\sigma(b_f)$: $b_f = 0$ → 1 adım, $b_f = 1$ → 2.2, $b_f = 3$ → 14, $b_f = 5$ → 103.
- $T = 100$'de ilk hücreye ulaşan gradyan: RNN $10^{-17}$, LSTM $b_f = 0$ $2 \times 10^{-17}$ (fark yok!), $b_f = 1$ $3 \times 10^{-5}$, $b_f = 5$ $\approx 3$ (sönme yerine birikme, kırpma hâlâ gerekli).
- İşaretli hatırlama görevinde basit RNN $T = 50$'de bile başarısız; LSTM $b_f = 0$ her uzunlukta başarısız; $b_f = 3$ $T = 50$'yi 3/3, $b_f = 5$ $T = 100$'ü 2/3 çözdü.
- $T = 200$'de $b_f = 5$, 4000 adımda bile yetmedi: gürültü adımlarında girdi kapısı açık kaldı (~0.6) ve $f \approx 1$ olan hücre gürültüyü de biriktirdi. Uzun ufuk hem geriye ulaşan gradyan hem de seçici yazma ister.
- Pratik: Keras $b_f = 1$ ile, PyTorch etkin $b_f \approx 0$ ile başlar; PyTorch'ta iki sapma toplanır. Uzun bağımlılıklarda unutma kapısı sapmasını bilinçli seçin ve gradyan profilini ölçün.
