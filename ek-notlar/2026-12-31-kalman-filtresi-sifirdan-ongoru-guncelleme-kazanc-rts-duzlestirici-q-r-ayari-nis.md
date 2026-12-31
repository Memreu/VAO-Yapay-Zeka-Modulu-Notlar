# Kalman Filtresini Sıfırdan Yazmak: Öngörü–Güncelleme, Kalman Kazancı, RTS Düzleştirici, Q/R Ayarı ve NIS ile Tutarlılık Testi

> **Bağlantılı olduğu dersler:** Ders 2 – Denetimli öğrenme (curve fitting) · Ek not 2026-12-26 (Gizli Markov Modeli), Ek not 2026-12-30 (Gauss süreci regresyonu), Ek not 2026-12-10 (Olasılık kalibrasyonu), Ek not 2026-12-21 (Yanlılık–varyans)
> **Seviye:** Orta · **Gereksinim:** Python 3.8+ ve NumPy (Bölüm 4'teki betik tek başına çalışır, ~2 saniye sürer; son bölüm için isteğe bağlı statsmodels)

## 1. Neden Ayrı Bir Not?

HMM notunda **ayrık** gizli durumlar için ileri algoritmayı yazmıştık: her adımda "öngör, sonra gözlemle düzelt". Gauss süreci notunda da sürekli bir fonksiyon üzerinde **Gauss koşullaması** yapmıştık. Kalman filtresi bu iki fikrin kesiştiği yerdir: gizli durum **sürekli** (konum, hız, sıcaklık, stok seviyesi…), geçiş ve gözlem **doğrusal**, gürültüler **Gauss**. Bu varsayımlar altında ileri algoritmadaki toplamlar integrale, integraller de iki satırlık matris formülüne dönüşür.

GPS'ten uçak navigasyonuna, sensör füzyonundan zaman serisi tahminine (ARIMA'nın durum-uzay hâli) kadar her yerde aynı birkaç satır çalışır. Bu notta:

1. 3 adımlık elle bir örnekte $P$, $K$ ve $\hat x$'i hesaplayacağız ($K$: 0.600 → 0.524 → 0.506),
2. Kalman filtresinin ve RTS düzleştiricisinin **toplu (batch) Bayesçi koşullamayla** $5 \cdot 10^{-15}$ farkla aynı olduğunu göreceğiz,
3. Durağan kazancın kapalı formunu türetip **üstel düzleştirmenin (EMA) bir Kalman filtresi** olduğunu göstereceğiz,
4. Sabit hız modelinde hiç ölçülmeyen hızı tahmin edeceğiz (hız RMSE: ardışık fark 2.80, Kalman 0.24, RTS 0.13),
5. $Q$'yu yanlış ayarlamanın bedelini ve bunu **NIS** ile nasıl teşhis edeceğimizi göreceğiz ($q_a$ 100 kat küçükken NIS 3.5, kapsama 0.35),
6. Eksik ölçüm, aykırı ölçüm (yenilik kapısı) ve optimal olmayan kazançta **Joseph biçiminin** neden gerekli olduğunu ölçeceğiz.

## 2. Teori

### 2.1 Doğrusal-Gauss durum-uzay modeli

$$
x_t = F x_{t-1} + w_t,\quad w_t \sim \mathcal N(0, Q) \qquad\qquad z_t = H x_t + v_t,\quad v_t \sim \mathcal N(0, R)
$$

- $x_t$: gizli durum (ör. $[\text{konum}, \text{hız}]$), $z_t$: ölçüm (ör. yalnızca konum).
- $F$: geçiş matrisi (fizik/dinamik), $H$: gözlem matrisi (neyi ölçüyoruz).
- $Q$: **süreç gürültüsü**, "modelim ne kadar yanlış olabilir"; $R$: **ölçüm gürültüsü**, "sensörüm ne kadar gürültülü".

Başlangıç $x_0 \sim \mathcal N(\hat x_0, P_0)$ ise her şey Gauss kalır; dolayısıyla sonsal dağılımı yalnızca bir ortalama $\hat x_t$ ve bir kovaryans $P_t$ ile taşımak yeter.

### 2.2 İki adım: öngörü ve güncelleme

**Öngörü** (Gauss'un doğrusal dönüşümü):

$$
\hat x_{t|t-1} = F \hat x_{t-1}, \qquad P_{t|t-1} = F P_{t-1} F^\top + Q.
$$

**Güncelleme** (Gauss koşullaması, GP notundaki formülün aynısı):

$$
\begin{aligned}
y_t &= z_t - H \hat x_{t|t-1} && \text{(yenilik / innovation)}\\
S_t &= H P_{t|t-1} H^\top + R && \text{(yeniliğin kovaryansı)}\\
K_t &= P_{t|t-1} H^\top S_t^{-1} && \text{(Kalman kazancı)}\\
\hat x_t &= \hat x_{t|t-1} + K_t y_t, \qquad P_t = (I - K_t H) P_{t|t-1}.
\end{aligned}
$$

Kazancın sezgisi en iyi tek boyutta görülür ($F = H = 1$): $K = \dfrac{P_{t|t-1}}{P_{t|t-1} + R}$.
- Öngörüme az güveniyorsam ($P$ büyük) $K \to 1$: ölçümü al.
- Sensörüme az güveniyorsam ($R$ büyük) $K \to 0$: öngörümde kal.

Tahmin, öngörü ile ölçümün **varyansların tersiyle ağırlıklandırılmış ortalamasıdır**.

### 2.3 Durağan kazanç ve üstel düzleştirme

$F$, $H$, $Q$, $R$ sabitse $P_{t|t-1}$ hızla bir sabite yakınsar. Tek boyutlu yerel düzey modelinde ($x_t = x_{t-1} + w_t$, $Q = q$, $R = r$) öngörü varyansı $p$ için sabit nokta denklemi:

$$
p = \underbrace{\frac{p\,r}{p + r}}_{\text{güncelleme sonrası}} + q \;\Longrightarrow\; p^2 - q p - q r = 0 \;\Longrightarrow\; p_\infty = \frac{q + \sqrt{q^2 + 4qr}}{2}, \qquad K_\infty = \frac{p_\infty}{p_\infty + r}.
$$

Durağan hâlde güncelleme $\hat x_t = \hat x_{t-1} + K_\infty (z_t - \hat x_{t-1})$ olur: bu, **$\alpha = K_\infty$ ile üstel düzleştirmenin (EMA) ta kendisidir.** EMA'nın $\alpha$'sını "elle" seçmek, aslında sinyal/gürültü oranı $q/r$'yi örtük olarak seçmektir. Kazanç yalnızca $q/r$ oranına bağlıdır.

### 2.4 Geriye doğru geçiş: RTS düzleştirici

Filtre $t$ anında yalnızca $z_1, \dots, z_t$'yi kullanır (gerçek zamanlı). Tüm seri elimizdeyse (ör. geçmiş veriyi temizlemek) gelecek ölçümler de geçmişi düzeltir. Rauch–Tung–Striebel düzleştiricisi, HMM'deki ileri–geri algoritmanın Gauss karşılığıdır:

$$
C_t = P_t F^\top P_{t+1|t}^{-1}, \qquad \hat x_{t|T} = \hat x_t + C_t(\hat x_{t+1|T} - \hat x_{t+1|t}), \qquad P_{t|T} = P_t + C_t (P_{t+1|T} - P_{t+1|t}) C_t^\top.
$$

### 2.5 Tutarlılık testi: NIS

Model doğruysa yenilik $y_t \sim \mathcal N(0, S_t)$ olmalıdır. Bu yüzden **normalleştirilmiş yenilik karesi**

$$
\text{NIS}_t = y_t^\top S_t^{-1} y_t \sim \chi^2_{m} \qquad (m = \dim z)
$$

ortalaması $m$'ye yakın olmalıdır. NIS ≫ $m$: filtre kendine fazla güveniyor ($Q$ veya $R$ küçük). NIS ≪ $m$: fazla temkinli ($Q$ veya $R$ büyük). Gerçek durumu bilmediğimiz uygulamada elimizdeki **tek** kalibrasyon testi budur. Aynı istatistik tek tek ölçümler için **yenilik kapısı** (gating) olarak da kullanılır: NIS $> \chi^2_{m,\,0.99}$ olan ölçüm aykırı sayılıp reddedilir.

## 3. Elle Bir Örnek

Yerel düzey modeli: $F = H = 1$, $q = 0.5$, $r = 1$, $\hat x_0 = 0$, $P_0 = 1$. Ölçümler $z = (1.0,\ 2.0,\ 1.5)$.

**t = 1.** Öngörü: $\hat x = 0$, $P_{1|0} = 1 + 0.5 = 1.5$. Kazanç: $K = 1.5 / 2.5 = \mathbf{0.600}$. Güncelleme: $\hat x_1 = 0 + 0.6 \cdot (1 - 0) = \mathbf{0.600}$, $P_1 = (1 - 0.6) \cdot 1.5 = 0.600$.

**t = 2.** $P_{2|1} = 0.6 + 0.5 = 1.1$, $K = 1.1 / 2.1 = \mathbf{0.5238}$, $\hat x_2 = 0.6 + 0.5238 \cdot (2 - 0.6) = \mathbf{1.3333}$, $P_2 = 0.5238$.

**t = 3.** $P_{3|2} = 1.0238$, $K = \mathbf{0.5059}$, $\hat x_3 = 1.3333 + 0.5059 \cdot (1.5 - 1.3333) = \mathbf{1.4176}$, $P_3 = 0.5059$.

| $t$ | $z_t$ | $P_{t\mid t-1}$ | $K_t$ | $\hat x_t$ | $P_t$ |
|---|---|---|---|---|---|
| 1 | 1.0 | 1.5000 | 0.6000 | 0.6000 | 0.6000 |
| 2 | 2.0 | 1.1000 | 0.5238 | 1.3333 | 0.5238 |
| 3 | 1.5 | 1.0238 | 0.5059 | 1.4176 | 0.5059 |

İki gözlem: (i) $P$ ve $K$ **ölçümlere hiç bakmadan** hesaplanır; önceden hesaplanıp saklanabilir. (ii) $K$ hızla durağan değere iniyor: Bölüm 2.3'teki formülle $p_\infty = (0.5 + \sqrt{0.25 + 2})/2 = 1.0$, $K_\infty = 1/2 = \mathbf{0.5}$. Bu ayarda filtre birkaç adım sonra $\alpha = 0.5$'lik bir EMA'dır.

## 4. Kod

```python
import numpy as np, time
t0 = time.time()

def kalman(zs, F, H, Q, R, x0, P0, gate=None):
    """Doğrusal Kalman filtresi. zs içinde np.nan = eksik ölçüm.
    Döndürür: süzülmüş ortalama/kovaryans, öngörü ortalama/kovaryans, NIS."""
    n = len(x0)
    x, P = x0.copy(), P0.copy()
    xs, Ps, xp_l, Pp_l, nis = [], [], [], [], []
    for z in zs:
        # 1) Öngörü (predict)
        x = F @ x
        P = F @ P @ F.T + Q
        xp_l.append(x.copy()); Pp_l.append(P.copy())
        z = np.atleast_1d(z)
        if not np.any(np.isnan(z)):
            # 2) Güncelleme (update)
            y = z - H @ x                       # yenilik (innovation)
            S = H @ P @ H.T + R                 # yenilik kovaryansı
            d2 = float(y @ np.linalg.solve(S, y))
            nis.append(d2)
            if gate is None or d2 <= gate:
                K = P @ H.T @ np.linalg.inv(S)  # Kalman kazancı
                x = x + K @ y
                I_KH = np.eye(n) - K @ H
                P = I_KH @ P @ I_KH.T + K @ R @ K.T   # Joseph biçimi
        xs.append(x.copy()); Ps.append(P.copy())
    return (np.array(xs), np.array(Ps), np.array(xp_l), np.array(Pp_l),
            np.array(nis))

def rts(xs, Ps, xp, Pp, F):
    """Rauch–Tung–Striebel düzleştiricisi (geriye doğru geçiş)."""
    xsm, Psm = xs.copy(), Ps.copy()
    for t in range(len(xs) - 2, -1, -1):
        C = Ps[t] @ F.T @ np.linalg.inv(Pp[t + 1])
        xsm[t] = xs[t] + C @ (xsm[t + 1] - xp[t + 1])
        Psm[t] = Ps[t] + C @ (Psm[t + 1] - Pp[t + 1]) @ C.T
    return xsm, Psm

M1 = lambda a: np.array([[a]])
rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))

print("=== 1) Elle örnek: 1B yerel düzey (rastgele yürüyüş) ===")
zs = np.array([1.0, 2.0, 1.5])
xs, Ps, xp, Pp, _ = kalman(zs, M1(1), M1(1), M1(0.5), M1(1.0),
                           np.array([0.0]), M1(1.0))
for t in range(3):
    K = Pp[t, 0, 0] / (Pp[t, 0, 0] + 1.0)
    print(f"t={t+1}: P_öngörü={Pp[t,0,0]:.4f} K={K:.4f} x={xs[t,0]:.4f} P={Ps[t,0,0]:.4f}")

print("\n=== 2) Doğrulama: Kalman = toplu (batch) Bayesçi koşullama ===")
rng = np.random.default_rng(0)
T, q, r = 30, 0.5, 1.0
z = np.cumsum(rng.normal(0, np.sqrt(q), T)) + rng.normal(0, np.sqrt(r), T)
p0 = 1.0
# x_t = x_0 + w_1 + ... + w_t ; Cov(x_s, x_t) = p0 + q*min(s,t)
idx = np.arange(1, T + 1)
Cx = p0 + q * np.minimum.outer(idx, idx)
A = np.linalg.solve(Cx + r * np.eye(T), np.eye(T))
post_mean = Cx @ A @ z
post_cov = Cx - Cx @ A @ Cx
xs, Ps, xp, Pp, _ = kalman(z, M1(1), M1(1), M1(q), M1(r), np.array([0.0]), M1(p0))
xsm, Psm = rts(xs, Ps, xp, Pp, M1(1))
# süzme: t anındaki sonsal yalnızca z_1..z_t ile
filt_batch = []
for t in range(T):
    Ct = Cx[:t + 1, :t + 1]
    filt_batch.append(Cx[t, :t + 1] @ np.linalg.solve(Ct + r * np.eye(t + 1), z[:t + 1]))
print("süzme (filtre) vs toplu: max fark =", f"{np.max(np.abs(xs[:,0]-np.array(filt_batch))):.1e}")
print("RTS düzleştirici vs toplu ortalama: max fark =", f"{np.max(np.abs(xsm[:,0]-post_mean)):.1e}")
print("RTS varyansı vs toplu: max fark =", f"{np.max(np.abs(Psm[:,0,0]-np.diag(post_cov))):.1e}")

print("\n=== 3) Durağan kazanç ve üstel düzleştirme (EMA) ===")
for q_, r_ in [(0.5, 1.0), (0.01, 1.0), (1.0, 0.01)]:
    p_inf = (q_ + np.sqrt(q_**2 + 4 * q_ * r_)) / 2
    K_inf = p_inf / (p_inf + r_)
    _, _, _, Ppp, _ = kalman(np.zeros(60), M1(1), M1(1), M1(q_), M1(r_), np.array([0.0]), M1(1.0))
    Ks = Ppp[:, 0, 0] / (Ppp[:, 0, 0] + r_)
    nconv = int(np.argmax(np.abs(Ks - K_inf) < 1e-4)) + 1
    print(f"q/r={q_/r_:7.2f}: K_inf formül={K_inf:.4f} yineleme={Ks[-1]:.4f}  1e-4'e {nconv} adımda")
q_, r_ = 0.5, 1.0
K_inf = ((q_ + np.sqrt(q_**2 + 4*q_*r_))/2) / ((q_ + np.sqrt(q_**2 + 4*q_*r_))/2 + r_)
ema = np.zeros(T); e = 0.0
for t in range(T):
    e = e + K_inf * (z[t] - e); ema[t] = e
xs, *_ = kalman(z, M1(1), M1(1), M1(q_), M1(r_), np.array([0.0]), M1(1.0))
print(f"EMA(alpha={K_inf:.4f}) vs Kalman: t=1 fark={abs(ema[0]-xs[0,0]):.3f}, t>=15 max fark={np.max(np.abs(ema[14:]-xs[14:,0])):.1e}")

print("\n=== 4) Sabit hız modeli: konum ölçülür, hız gizli ===")
dt, T = 1.0, 200
F = np.array([[1, dt], [0, 1]])
H = np.array([[1.0, 0.0]])
qa = 0.01                                  # ivme gürültüsü yoğunluğu
Q = qa * np.array([[dt**3/3, dt**2/2], [dt**2/2, dt]])
R = M1(4.0)                                # ölçüm std = 2
def simulate(seed, T=200, Qs=Q):
    g = np.random.default_rng(seed)
    x = np.array([0.0, 1.0]); X, Z = [], []
    Lq = np.linalg.cholesky(Qs)
    for _ in range(T):
        x = F @ x + Lq @ g.normal(size=2)
        X.append(x.copy()); Z.append(x[0] + g.normal(0, 2.0))
    return np.array(X), np.array(Z)
res = {k: [] for k in ["ölçüm", "HO-5", "EMA", "Kalman", "RTS", "hız_fark", "hız_KF", "hız_RTS", "kapsama", "nis"]}
for seed in range(50):
    X, Z = simulate(seed)
    xs, Ps, xp, Pp, nis = kalman(Z, F, H, Q, R, np.array([0.0, 0.0]), np.diag([10.0, 10.0]))
    xsm, Psm = rts(xs, Ps, xp, Pp, F)
    ma = np.array([Z[max(0, t-4):t+1].mean() for t in range(T)])
    em = np.zeros(T); e = Z[0]
    for t in range(T):
        e = e + 0.3 * (Z[t] - e); em[t] = e
    sl = slice(20, None)
    res["ölçüm"].append(rmse(Z[sl], X[sl, 0])); res["HO-5"].append(rmse(ma[sl], X[sl, 0]))
    res["EMA"].append(rmse(em[sl], X[sl, 0]))
    res["Kalman"].append(rmse(xs[sl, 0], X[sl, 0])); res["RTS"].append(rmse(xsm[sl, 0], X[sl, 0]))
    res["hız_fark"].append(rmse(np.diff(Z)[19:], X[sl, 1]))
    res["hız_KF"].append(rmse(xs[sl, 1], X[sl, 1])); res["hız_RTS"].append(rmse(xsm[sl, 1], X[sl, 1]))
    sd = np.sqrt(Ps[sl, 0, 0])
    res["kapsama"].append(np.mean(np.abs(xs[sl, 0] - X[sl, 0]) < 1.96 * sd))
    res["nis"].append(nis[20:].mean())
for k in ["ölçüm", "HO-5", "EMA", "Kalman", "RTS"]:
    print(f"konum RMSE {k:7s}: {np.mean(res[k]):.3f}")
print(f"hız RMSE: ardışık fark={np.mean(res['hız_fark']):.3f}  Kalman={np.mean(res['hız_KF']):.3f}  RTS={np.mean(res['hız_RTS']):.3f}")
print(f"Kalman %95 bant kapsaması={np.mean(res['kapsama']):.3f}  ortalama NIS={np.mean(res['nis']):.3f} (beklenen 1)")
print(f"durağan sd(konum)={np.sqrt(Ps[-1,0,0]):.3f}  sd(hız)={np.sqrt(Ps[-1,1,1]):.3f}  K_inf={(Ps[-1] @ H.T / 4.0).ravel().round(4)}")

print("\n=== 5) Q'yu yanlış ayarlamak (gerçek qa=0.01) ===")
for qa_f in [1e-6, 1e-4, 1e-2, 1, 100]:
    Qf = qa_f * np.array([[dt**3/3, dt**2/2], [dt**2/2, dt]])
    r1, cov, nn = [], [], []
    for seed in range(50):
        X, Z = simulate(seed)
        xs, Ps, xp, Pp, nis = kalman(Z, F, H, Qf, R, np.array([0.0, 0.0]), np.diag([10.0, 10.0]))
        sl = slice(20, None)
        r1.append(rmse(xs[sl, 0], X[sl, 0]))
        cov.append(np.mean(np.abs(xs[sl, 0] - X[sl, 0]) < 1.96 * np.sqrt(Ps[sl, 0, 0])))
        nn.append(nis[20:].mean())
    print(f"qa={qa_f:7.0e}: RMSE={np.mean(r1):.3f}  kapsama95={np.mean(cov):.3f}  NIS={np.mean(nn):.3f}")

print("\n=== 6) Manevra: t=100'de hız 1 -> -2 (model bunu bilmiyor) ===")
X, Z = simulate(3)
g = np.random.default_rng(99)
x = X[99].copy(); x[1] = -2.0
for t in range(100, 200):
    x = F @ x; X[t] = x; Z[t] = x[0] + g.normal(0, 2.0)
for qa_f in [1e-4, 1e-2, 1.0]:
    Qf = qa_f * np.array([[dt**3/3, dt**2/2], [dt**2/2, dt]])
    xs, Ps, xp, Pp, nis = kalman(Z, F, H, Qf, R, np.array([0.0, 0.0]), np.diag([10.0, 10.0]))
    err = np.abs(xs[:, 0] - X[:, 0])
    print(f"qa={qa_f:7.0e}: t=80-99 RMSE={rmse(xs[80:100,0],X[80:100,0]):.2f}  t=100-119 maks hata={err[100:120].max():.1f}  t=180-199 RMSE={rmse(xs[180:,0],X[180:,0]):.2f}  NIS(100-119)={nis[100:120].mean():.1f}")

print("\n=== 7) Eksik ölçümler: t=60..79 arası ölçüm yok ===")
X, Z = simulate(5)
Zm = Z.copy(); Zm[60:80] = np.nan
xs, Ps, xp, Pp, _ = kalman(Zm, F, H, Q, R, np.array([0.0, 0.0]), np.diag([10.0, 10.0]))
xsm, Psm = rts(xs, Ps, xp, Pp, F)
for t in [59, 64, 69, 79, 80, 85]:
    print(f"t={t}: sd_filtre={np.sqrt(Ps[t,0,0]):.2f}  sd_RTS={np.sqrt(Psm[t,0,0]):.2f}  hata_filtre={xs[t,0]-X[t,0]:+.2f}  hata_RTS={xsm[t,0]-X[t,0]:+.2f}")
print(f"boşluk RMSE: filtre={rmse(xs[60:80,0],X[60:80,0]):.2f}  RTS={rmse(xsm[60:80,0],X[60:80,0]):.2f}  doğrusal ara değerleme={rmse(np.interp(np.arange(60,80),[59,80],[Z[59],Z[80]]),X[60:80,0]):.2f}")
print(f"boşlukta %95 kapsama: filtre={np.mean(np.abs(xs[60:80,0]-X[60:80,0])<1.96*np.sqrt(Ps[60:80,0,0])):.2f}  RTS={np.mean(np.abs(xsm[60:80,0]-X[60:80,0])<1.96*np.sqrt(Psm[60:80,0,0])):.2f}")

print("\n=== 8) Aykırı ölçüm ve yenilik kapısı (gating) ===")
X, Z = simulate(7)
Zo = Z.copy(); Zo[100] += 60.0
for gate, ad in [(None, "kapısız"), (6.63, "kapı χ²(0.99)=6.63")]:
    xs, Ps, *_ , nis = kalman(Zo, F, H, Q, R, np.array([0.0, 0.0]), np.diag([10.0, 10.0]), gate=gate)
    err = xs[:, 0] - X[:, 0]
    print(f"{ad:20s}: t=100 hata={err[100]:+.2f}  t=100-129 maks|hata|={np.abs(err[100:130]).max():.2f}  hız hatası t=100: {xs[100,1]-X[100,1]:+.3f}")
print(f"t=100'de NIS={nis[100]:.1f}  (χ²(1) için %99 eşiği 6.63)")
Zo2 = Z.copy(); Zo2[100:] += 15.0          # kalıcı sıçrama: kapı tuzağı
xs, Ps, *_ , nis = kalman(Zo2, F, H, Q, R, np.array([0.0, 0.0]), np.diag([10.0, 10.0]), gate=6.63)
rej = np.where(nis[100:] > 6.63)[0]
print(f"kalıcı +15 kayma, kapılı: reddedilen ölçüm={len(rej)}/100 (t=100..{100+rej.max()}), t=199'da filtre-(gerçek+15)={xs[199,0]-(X[199,0]+15):+.1f}")

print("\n=== 9) Optimal olmayan kazanç: basit P=(1-K)P vs Joseph biçimi ===")
q_, r_, Kfix = 0.5, 1.0, 0.8              # optimal durağan kazanç 0.5, biz 0.8 kullanıyoruz
Pb = Pj = 1.0
for _ in range(200):
    Pp_ = Pb + q_; Pb = (1 - Kfix) * Pp_
    Pp_ = Pj + q_; Pj = (1 - Kfix)**2 * Pp_ + Kfix**2 * r_
g = np.random.default_rng(1); N, Tm = 20000, 200
xt = np.zeros(N); xh = np.zeros(N)
for _ in range(Tm):
    xt = xt + g.normal(0, np.sqrt(q_), N)
    zz = xt + g.normal(0, np.sqrt(r_), N)
    xh = xh + Kfix * (zz - xh)
print(f"K=0.8: basit formül P={Pb:.4f}  Joseph P={Pj:.4f}  Monte Carlo gerçek hata varyansı={np.var(xh-xt):.4f}")
print(f"optimal K=0.5 ile P={0.5:.4f} (yanlış kazanç hatayı {Pj/0.5:.2f} kat büyütür)")

print("\n=== 10) statsmodels ile karşılaştırma (yerel düzey modeli) ===")
try:
    import statsmodels.api as sm
    rng = np.random.default_rng(0)
    T, q, r = 30, 0.5, 1.0
    z = np.cumsum(rng.normal(0, np.sqrt(q), T)) + rng.normal(0, np.sqrt(r), T)
    mod = sm.tsa.UnobservedComponents(z, level="local level")
    mod.ssm.initialize_known(np.array([0.0]), np.array([[1.0 + q]]))   # a_1, P_1 (öngörü)
    out = mod.smooth([r, q])            # parametre sırası: sigma2.irregular, sigma2.level
    xs, Ps, xp, Pp, _ = kalman(z, M1(1), M1(1), M1(q), M1(r), np.array([0.0]), M1(1.0))
    xsm, _ = rts(xs, Ps, xp, Pp, M1(1))
    print("filtre farkı =", f"{np.max(np.abs(out.filtered_state[0]-xs[:,0])):.1e}",
          " düzleştirici farkı =", f"{np.max(np.abs(out.smoothed_state[0]-xsm[:,0])):.1e}")
    g = np.random.default_rng(2); T2 = 1000
    z2 = np.cumsum(g.normal(0, np.sqrt(q), T2)) + g.normal(0, np.sqrt(r), T2)
    fit = sm.tsa.UnobservedComponents(z2, level="local level").fit(disp=False)
    print(f"T={T2} seride MLE (gerçek r={r}, q={q}):")
    print("MLE ile tahmin: sigma2.irregular (r) =", f"{fit.params[0]:.3f}", " sigma2.level (q) =", f"{fit.params[1]:.3f}")
except ImportError:
    print("statsmodels yüklü değil, atlandı")

print(f"\nsüre: {time.time()-t0:.1f} s")
```

Çıktı:

```
=== 1) Elle örnek: 1B yerel düzey (rastgele yürüyüş) ===
t=1: P_öngörü=1.5000 K=0.6000 x=0.6000 P=0.6000
t=2: P_öngörü=1.1000 K=0.5238 x=1.3333 P=0.5238
t=3: P_öngörü=1.0238 K=0.5059 x=1.4176 P=0.5059

=== 2) Doğrulama: Kalman = toplu (batch) Bayesçi koşullama ===
süzme (filtre) vs toplu: max fark = 5.1e-15
RTS düzleştirici vs toplu ortalama: max fark = 5.5e-15
RTS varyansı vs toplu: max fark = 2.7e-14

=== 3) Durağan kazanç ve üstel düzleştirme (EMA) ===
q/r=   0.50: K_inf formül=0.5000 yineleme=0.5000  1e-4'e 6 adımda
q/r=   0.01: K_inf formül=0.0951 yineleme=0.0951  1e-4'e 38 adımda
q/r= 100.00: K_inf formül=0.9902 yineleme=0.9902  1e-4'e 2 adımda
EMA(alpha=0.5000) vs Kalman: t=1 fark=0.092, t>=15 max fark=2.8e-06

=== 4) Sabit hız modeli: konum ölçülür, hız gizli ===
konum RMSE ölçüm  : 1.981
konum RMSE HO-5   : 2.788
konum RMSE EMA    : 3.157
konum RMSE Kalman : 1.038
konum RMSE RTS    : 0.552
hız RMSE: ardışık fark=2.802  Kalman=0.242  RTS=0.126
Kalman %95 bant kapsaması=0.949  ortalama NIS=0.991 (beklenen 1)
durağan sd(konum)=1.041  sd(hız)=0.242  K_inf=[0.2711 0.0427]

=== 5) Q'yu yanlış ayarlamak (gerçek qa=0.01) ===
qa=  1e-06: RMSE=10.384  kapsama95=0.155  NIS=37.536
qa=  1e-04: RMSE=2.902  kapsama95=0.353  NIS=3.472
qa=  1e-02: RMSE=1.038  kapsama95=0.949  NIS=0.991
qa=  1e+00: RMSE=1.461  kapsama95=0.966  NIS=0.740
qa=  1e+02: RMSE=1.903  kapsama95=0.957  NIS=0.261

=== 6) Manevra: t=100'de hız 1 -> -2 (model bunu bilmiyor) ===
qa=  1e-04: t=80-99 RMSE=1.03  t=100-119 maks hata=20.4  t=180-199 RMSE=0.80  NIS(100-119)=71.8
qa=  1e-02: t=80-99 RMSE=0.77  t=100-119 maks hata=5.9  t=180-199 RMSE=0.54  NIS(100-119)=4.7
qa=  1e+00: t=80-99 RMSE=1.26  t=100-119 maks hata=2.3  t=180-199 RMSE=0.93  NIS(100-119)=0.7

=== 7) Eksik ölçümler: t=60..79 arası ölçüm yok ===
t=59: sd_filtre=1.04  sd_RTS=0.85  hata_filtre=+0.64  hata_RTS=+0.30
t=64: sd_filtre=2.16  sd_RTS=1.24  hata_filtre=+2.07  hata_RTS=+1.28
t=69: sd_filtre=3.70  sd_RTS=1.42  hata_filtre=+3.45  hata_RTS=+2.21
t=79: sd_filtre=7.61  sd_RTS=0.93  hata_filtre=+2.08  hata_RTS=+0.95
t=80: sd_filtre=1.94  sd_RTS=0.85  hata_filtre=+0.76  hata_RTS=+0.83
t=85: sd_filtre=1.07  sd_RTS=0.60  hata_filtre=-0.24  hata_RTS=+0.59
boşluk RMSE: filtre=2.79  RTS=1.67  doğrusal ara değerleme=1.76
boşlukta %95 kapsama: filtre=1.00  RTS=1.00

=== 8) Aykırı ölçüm ve yenilik kapısı (gating) ===
kapısız             : t=100 hata=+16.41  t=100-129 maks|hata|=16.41  hız hatası t=100: +2.268
kapı χ²(0.99)=6.63  : t=100 hata=+0.23  t=100-129 maks|hata|=1.07  hız hatası t=100: -0.278
t=100'de NIS=648.4  (χ²(1) için %99 eşiği 6.63)
kalıcı +15 kayma, kapılı: reddedilen ölçüm=15/100 (t=100..123), t=199'da filtre-(gerçek+15)=+1.1

=== 9) Optimal olmayan kazanç: basit P=(1-K)P vs Joseph biçimi ===
K=0.8: basit formül P=0.1250  Joseph P=0.6875  Monte Carlo gerçek hata varyansı=0.6904
optimal K=0.5 ile P=0.5000 (yanlış kazanç hatayı 1.38 kat büyütür)

=== 10) statsmodels ile karşılaştırma (yerel düzey modeli) ===
filtre farkı = 2.0e-10  düzleştirici farkı = 1.5e-10
T=1000 seride MLE (gerçek r=1.0, q=0.5):
MLE ile tahmin: sigma2.irregular (r) = 1.045  sigma2.level (q) = 0.466

süre: 2.7 s
```

(Süreler makineye göre değişir; tohumlar sabit olduğu için sayılar değişmez.)

## 5. Sonuçları Okumak

### 5.1 Doğrulamalar

- Yerel düzey modelinde $x_t = x_0 + w_1 + \dots + w_t$ olduğundan $\text{Cov}(x_s, x_t) = P_0 + q \min(s, t)$'dir (bir Brown hareketi çekirdeği!). Bu kovaryansla GP notundaki toplu formülü uygulamak $O(T^3)$ sürer; Kalman aynı sonucu $O(T)$'de verir. Filtre ortalaması, düzleştirici ortalaması ve düzleştirici varyansı toplu hesapla **$5 \cdot 10^{-15}$ – $3 \cdot 10^{-14}$** farkla aynı. Kalman filtresi bir yaklaşıklık değil, **tam Bayesçi sonsalın** özyinelemeli hesabıdır (doğrusal-Gauss varsayımı altında).
- statsmodels `UnobservedComponents` ile filtre ve düzleştirici farkı $2 \cdot 10^{-10}$ (Bölüm 6).

### 5.2 Durağan kazanç = EMA

- Formülle bulunan $K_\infty$ yinelemenin vardığı değerle her üç oranda da aynı. $q/r$ küçüldükçe kazanç düşüyor (0.095) ve yakınsama **yavaşlıyor** (38 adım); $q/r$ büyükken $K \approx 1$ ve filtre neredeyse ölçümü kopyalıyor.
- $\alpha = 0.5$'lik EMA ile Kalman filtresi ilk adımda 0.092 farklı (Kalman ilk adımda $K = 0.6$ kullanıyor, çünkü başlangıçtaki belirsizliği biliyor), 15. adımdan sonra fark $3 \cdot 10^{-6}$. Kalman, EMA'nın başlangıç belirsizliğini ve değişken kazancı doğru işleyen genellemesidir.

### 5.3 Sabit hız modeli: ölçülmeyeni tahmin etmek

Durum $[\text{konum}, \text{hız}]$, $F = \begin{bmatrix}1 & 1\\ 0 & 1\end{bmatrix}$, yalnızca konum ölçülüyor ($\sigma_v = 2$). İvme gürültüsü $q_a = 0.01$ için sürekli-zaman beyaz ivme modelinden gelen $Q = q_a \begin{bmatrix}\Delta t^3/3 & \Delta t^2/2\\ \Delta t^2/2 & \Delta t\end{bmatrix}$. 50 tohum, ilk 20 adım ısınma olarak atılmış:

| Yöntem | Konum RMSE | Hız RMSE |
|---|---|---|
| Ham ölçüm | 1.981 | — |
| Ardışık fark $z_t - z_{t-1}$ | — | 2.802 |
| Hareketli ortalama (5) | 2.788 | — |
| EMA ($\alpha = 0.3$) | 3.157 | — |
| **Kalman** | **1.038** | **0.242** |
| **RTS düzleştirici** | **0.552** | **0.126** |

- **Hareketli ortalama ve EMA ham ölçümden bile kötü.** Nesne hareket ettiği için 5'li ortalama ~2 adım geride kalır; bu gecikmenin yanlılığı (hız ≈ 1 → ~2 birim) gürültü azaltmanın kazancını yiyor. Kalman ise hızı durumun içinde taşıdığı için öngörüsü nesneyle birlikte ilerler: gürültüyü yarıya indirip **gecikme yapmaz**. Bu, Bölüm 2.3'teki eşitliğin sınırıdır: EMA yalnızca "sabit düzey + rastgele yürüyüş" modelinin optimal filtresidir.
- Hız hiç ölçülmediği hâlde, Kalman onu ardışık farktan **11.6 kat** daha doğru tahmin ediyor.
- Düzleştirici gelecek ölçümleri de kullandığı için konum hatasını bir kez daha yarıya indiriyor; ama gerçek zamanlı kullanılamaz.
- **Kalibrasyon:** filtrenin $\pm 1.96\sqrt{P}$ bandı gerçek konumu 0.949 oranında kapsıyor, ortalama NIS 0.991 ($\chi^2_1$ beklentisi 1). Durağan $\sqrt{P_{\text{konum}}} = 1.041$, ölçülen RMSE 1.038: filtre kendi hatasını doğru biliyor.

### 5.4 $Q$'yu yanlış ayarlamak ve NIS ile teşhis

Gerçek $q_a = 0.01$; filtreye farklı $q_a$ veriyoruz:

| Filtredeki $q_a$ | RMSE | %95 kapsama | Ortalama NIS |
|---|---|---|---|
| $10^{-6}$ | 10.384 | 0.155 | 37.5 |
| $10^{-4}$ | 2.902 | 0.353 | 3.47 |
| **$10^{-2}$ (doğru)** | **1.038** | **0.949** | **0.99** |
| $1$ | 1.461 | 0.966 | 0.74 |
| $10^{2}$ | 1.903 | 0.957 | 0.26 |

- $Q$ çok küçükse filtre "modelim kusursuz" der, kazanç sıfıra iner ve yeni ölçümleri **dinlemeyi bırakır** (filter divergence/smug filter): RMSE 10'u geçiyor, bant gerçeği %15 kapsıyor. Bu, sık görülen bir hatadır, çünkü küçük $Q$ grafikte "pürüzsüz" görünür.
- $Q$ çok büyükse filtre ölçümü kopyalar: RMSE ham ölçüme (1.98) yaklaşır, ama bantlar geniş olduğundan kapsama bozulmaz. Büyük $Q$ **güvenli ama verimsiz**, küçük $Q$ **tehlikelidir.**
- Gerçek durumu hiç bilmeden NIS her iki yönü de gösteriyor: 37.5 ve 3.47 "fazla emin", 0.26 "fazla temkinli". Uygulamada $Q$ ve $R$ ya NIS ≈ $m$ olacak şekilde ayarlanır ya da yenilik olabilirliği $\prod_t \mathcal N(y_t; 0, S_t)$ maksimize edilerek tahmin edilir (Bölüm 6'daki MLE).

### 5.5 Manevra: model yanlış olduğunda

$t = 100$'de hız aniden $1 \to -2$ değişiyor (filtre bunu bilmiyor):

| $q_a$ | RMSE (80–99, sakin) | Maks. hata (100–119) | NIS (100–119) |
|---|---|---|---|
| $10^{-4}$ | 1.03 | **20.4** | 71.8 |
| $10^{-2}$ | 0.77 | 5.9 | 4.7 |
| $1$ | 1.26 | 2.3 | 0.7 |

Sakin dönemde en iyi olan ayar manevrada en kötüsü. Bu klasik **yanıt hızı – gürültü bastırma** ödünleşimidir (yanlılık–varyans notunun zaman serisi hâli). NIS'in manevra sırasında fırlaması (4.7, 71.8) bir **manevra dedektörü** olarak kullanılır: pratik izleyiciler NIS bir eşiği geçince $Q$'yu geçici olarak büyütür ya da birden çok modeli paralel çalıştırır (IMM).

### 5.6 Eksik ölçümler

$t = 60..79$ arasında ölçüm yok. Filtre güncelleme adımını atlayıp yalnızca öngörüyle devam ediyor:

- Belirsizlik doğal olarak büyüyor: $\sqrt{P}$ 1.04 → 3.70 → **7.61**; ilk ölçüm gelince ($t = 80$) tek adımda 1.94'e düşüyor. Ayrı bir "eksik veri" kuralı gerekmiyor; `NaN` gelince güncellemeyi atlamak yeterli.
- Düzleştirici boşluğu iki uçtan dolduruyor: boşluk ortasında $\sqrt{P}$ 1.42 (filtre 3.70), boşluk RMSE'si 2.79 → 1.67; doğrusal ara değerlemeden (1.76) biraz iyi ve üstelik bir **belirsizlik** de veriyor.

### 5.7 Aykırı ölçüm ve yenilik kapısı

$t = 100$'deki ölçüme +60 ekleniyor (ölçüm std'si 2; yani 30σ):

- **Kapısız:** konum tahmini 16.4 birim sapıyor ve hız tahmini +2.27 bozuluyor; bozuk hız, sonraki adımlarda konumu da yanlış yöne taşıyor.
- **Kapılı** (NIS $> 6.63$ ise ölçümü reddet): bu ölçümün NIS'i 648, reddediliyor ve 30 adım boyunca maksimum hata 1.07'de kalıyor.

**Kapı tuzağı.** Sensör $t = 100$'den itibaren **kalıcı** olarak +15 kaysa (ya da nesne gerçekten sıçrasa), kapı her yeni ölçümü aykırı sayar. Reddedilen her adımda $P$ büyüdüğü için kapı genişler ve ölçümler sonunda kabul edilir; ama bu örnekte 15 ölçüm reddedilip ancak $t = 123$'te tamamen yakalanıyor. Kapıyı sabit tutup $P$'yi de büyütmeyen bir uygulama (ör. elle "atla ve devam et") kalıcı değişime **hiç** uyum sağlayamaz. Ardışık red sayısını izleyip belirli bir sayıdan sonra filtreyi sıfırlamak yaygın bir çözümdür.

### 5.8 Joseph biçimi: kazanç optimal değilse

$P = (I - KH) P_{t|t-1}$ formülü yalnızca $K$ **optimal Kalman kazancıyken** doğrudur. Sabit bir kazanç ($K = 0.8$, optimal 0.5) kullanan bir filtrede:

| Formül | $P$ | Monte Carlo gerçek hata varyansı |
|---|---|---|
| Basit $(1 - K)P$ | **0.125** | 0.690 |
| Joseph $(1 - K)^2 P + K^2 R$ | **0.688** | 0.690 |

Basit formül hatayı 5.5 kat küçük raporluyor. Joseph biçimi $(I - KH) P (I - KH)^\top + K R K^\top$ **her** $K$ için doğrudur, simetriyi ve pozitif tanımlılığı korur; yuvarlama hatası yüzünden $K$ tam optimal olmadığında da (float32, çok küçük $R$, gömülü sistemler) güvenlidir. Betikteki `kalman` fonksiyonu bu yüzden Joseph biçimini kullanıyor. Optimal kazancın değeri de görülüyor: $K = 0.8$ gerçek hata varyansını 0.5'ten 0.69'a (1.38 kat) çıkarıyor.

## 6. Kütüphanelerde Karşılığı

```python
import statsmodels.api as sm

# Yerel düzey (rastgele yürüyüş + gürültü) modeli; q ve r'yi en çok olabilirlikle tahmin eder
mod = sm.tsa.UnobservedComponents(z, level="local level")
fit = mod.fit(disp=False)
print(fit.params)                 # sigma2.irregular (= r), sigma2.level (= q)
filtre = fit.filtered_state[0]    # Kalman filtresi
duz    = fit.smoothed_state[0]    # RTS düzleştirici
tahmin = fit.get_forecast(10).summary_frame()   # ortalama ve güven aralığı
```

- Betikteki 10. bölümde, başlangıç koşulu `mod.ssm.initialize_known(...)` ile bizimkine eşitlenince statsmodels'ın filtre ve düzleştiricisi bizimkiyle $2 \cdot 10^{-10}$ farkla aynı. **Dikkat:** statsmodels'ta bilinen başlangıç $(a_1, P_1)$ birinci ölçümden **önceki öngörüdür**; bizim $(\hat x_0, P_0)$'ımızdan bir öngörü adımı sonrası, yani $P_1 = P_0 + q$. `UnobservedComponents(..., initial_state=...)` gibi anahtar kelimeler denediğimiz sürümde (statsmodels 0.15) yok sayılıyor ve varsayılan "yaklaşık yaygın" (approximate diffuse, $P_1 = 10^6$) başlangıç kullanılıyor; ilk denememizde fark 0.37 çıkmıştı.
- Gerçek değerleri $r = 1$, $q = 0.5$ olan 1000 adımlık seride MLE $r = 1.045$, $q = 0.466$ buluyor: $Q$ ve $R$'yi elle ayarlamak yerine veriden öğrenmek mümkün.
- `sm.tsa.SARIMAX` ARIMA modellerini de aynı durum-uzay/Kalman altyapısıyla tahmin eder; eksik değerleri (`NaN`) bu yüzden doğal olarak işler.
- Python'da genel amaçlı uygulamalar: `filterpy` (`KalmanFilter`, `ExtendedKalmanFilter`, `UnscentedKalmanFilter`), `pykalman` (EM ile $Q$/$R$ öğrenme). OpenCV'de `cv2.KalmanFilter`. Doğrusal olmayan modeller için genişletilmiş (EKF, Jakobiyen ile doğrusallaştırma), kokusuz (UKF, sigma noktaları) Kalman filtresi ve parçacık filtresi kullanılır.

## 7. Sık Yapılan Hatalar

1. **$Q$'yu "pürüzsüz görünsün" diye çok küçük seçmek.** Filtre ölçümleri dinlemeyi bırakır ve sapar (RMSE 1.04 → 10.4, kapsama 0.155). Şüphedeyseniz $Q$'yu büyük tarafta tutun ve NIS'e bakın.
2. **Hareketli ortalama/EMA'yı trendi olan bir sinyale uygulamak.** Gecikmenin yanlılığı gürültü kazancını yer (RMSE ham ölçümden kötü: 2.79 ve 3.16 vs 1.98). Dinamiği modele koyun (sabit hız, sabit ivme).
3. **$P = (I - KH)P$'yi optimal olmayan ya da sayısal olarak bozulmuş kazançla kullanmak.** Kovaryans hatayı 5.5 kat küçük raporlayabilir ve zamanla simetrisini/pozitif tanımlılığını kaybeder. Joseph biçimini kullanın.
4. **$\Delta t$ değiştiğinde $F$ ve $Q$'yu güncellememek.** Düzensiz örneklenen veride her adımda $F(\Delta t)$ ve $Q(\Delta t)$ yeniden hesaplanmalıdır; $Q$ $\Delta t^3$ ile ölçeklenir.
5. **Eksik ölçümü 0 ya da son değerle doldurmak.** Güncellemeyi atlamak yeter; $P$ büyüyerek belirsizliği doğru yansıtır.
6. **Aykırı değer kapısını kalıcı değişime karşı korumasız bırakmak.** Ardışık reddedilen ölçüm sayısını izleyin; kapıyı geçemeyen kalıcı bir sıçrama filtrenin kopmasına yol açabilir.
7. **Filtreyi doğrulamak için yalnızca RMSE'ye bakmak.** Gerçek durum çoğu zaman bilinmez. NIS ortalaması (≈ ölçüm boyutu) ve yeniliklerin otokorelasyonu (beyaz olmalı) kalibrasyonun asıl testleridir.
8. **Gerçek zamanlı kullanımda düzleştirici sonuçlarını raporlamak.** RTS gelecek ölçümleri kullanır; geriye dönük analizde iki kat iyi görünmesi, canlı sistemde ulaşılabilir bir performans değildir (veri sızıntısı notundaki "geleceği görmek" hatasının zaman serisi hâli).

## 8. Alıştırma

**Soru.** Yerel düzey modeli, $q = r = 1$, $\hat x_0 = 0$, $P_0 = 1$.

(a) İlk ölçüm $z_1 = 2$. $P_{1|0}$, $K_1$, $\hat x_1$ ve $P_1$ nedir?
(b) Sonraki 3 adımda ölçüm gelmezse $P$ ne olur? Tahmin $\hat x$ nasıl değişir?
(c) Durağan kazanç $K_\infty$ ve durağan sonsal varyans $P_\infty$ nedir? (İpucu: Bölüm 2.3; ilginç bir sayı çıkacak.)
(d) Bir uygulamada 500 adımlık ortalama NIS'in 4.2 çıktığını görüyorsunuz (ölçüm 1 boyutlu). Bu ne anlama gelir, ne yaparsınız?

**Çözüm.**

(a) $P_{1|0} = 1 + 1 = 2$, $K_1 = 2/(2 + 1) = \mathbf{2/3}$, $\hat x_1 = 0 + \tfrac23 \cdot 2 = \mathbf{1.333}$, $P_1 = (1 - \tfrac23) \cdot 2 = \mathbf{2/3}$.

(b) Güncelleme yok, yalnızca öngörü: $P$ her adımda $q = 1$ artar: $\tfrac23 \to 1.667 \to 2.667 \to \mathbf{3.667}$. $F = 1$ olduğu için $\hat x$ 1.333'te sabit kalır (rastgele yürüyüşün en iyi öngörüsü son tahmindir); sadece güven aralığı genişler.

(c) $p_\infty = \dfrac{1 + \sqrt{1 + 4}}{2} = \dfrac{1 + \sqrt5}{2} = 1.618$ (**altın oran** $\varphi$). $K_\infty = \dfrac{\varphi}{\varphi + 1} = \dfrac{1}{\varphi} = \mathbf{0.618}$, $P_\infty = (1 - K_\infty)\, p_\infty = \mathbf{0.618}$ (ayrıca $P_\infty = K_\infty r$). Yani $q = r$ iken optimal EMA katsayısı $\alpha \approx 0.618$'dir.

(d) Ortalama NIS'in $\chi^2_1$ beklentisi 1'dir; 4.2, yeniliklerin filtrenin sandığından ~2 kat ($\sqrt{4.2}$) büyük olduğunu gösterir: filtre **kendine fazla güveniyor**. $Q$ (dinamik modeli yetersiz) veya $R$ (sensör gürültüsü) küçük seçilmiştir. Önce $R$'yi sensörün durağan bir dönemdeki ölçüm varyansından kontrol edin, sonra $Q$'yu NIS ≈ 1 olana kadar büyütün ya da $Q$/$R$'yi en çok olabilirlikle tahmin edin. Yeniliklerde otokorelasyon da varsa (ardışık yenilikler aynı işaretli), model bir dinamiği (hız, mevsimsellik) kaçırıyordur: durumu genişletin.

**Ek deneme:** Betiğin 4. bölümünde ölçüm std'sini 2'den 0.5'e indirin (`R = M1(0.25)` ve simülasyonda `g.normal(0, 0.5)`). (i) Kalman ile ham ölçüm arasındaki RMSE farkı küçülüyor mu? (ii) Durağan kazancın konum bileşeni 0.27'den nereye çıkıyor? (iii) 5. bölümü yeni $R$ ile tekrarlayıp en iyi $q_a$'nın değişip değişmediğine bakın.
