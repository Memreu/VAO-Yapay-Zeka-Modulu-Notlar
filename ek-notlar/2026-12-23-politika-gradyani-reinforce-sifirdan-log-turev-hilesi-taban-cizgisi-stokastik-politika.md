# Politika Gradyanını (REINFORCE) Sıfırdan Yazmak: Log-Türev Hilesi, Taban Çizgisi ve Deterministik Politikanın Yetmediği Koridor

> **Bağlantılı olduğu dersler:** Ders 2 – Grid World ve Keşif–Sömürü · Ders 9 – Pekiştirmeli Öğrenme, Getiri · Ek not 2026-11-19 (Q-Learning), Ek not 2026-11-30 (Çok Kollu Haydut), Ek not 2026-12-20 (Değer ve Politika Yinelemesi), Ek not 2026-12-18 (Softmax)
> **Seviye:** Orta · **Gereksinim:** Python 3.8+ ve NumPy (Bölüm 4'teki betik tek başına çalışır, ~70 saniye sürer)

## 1. Neden Ayrı Bir Not?

Şimdiye kadarki pekiştirmeli öğrenme notlarının hepsi **değer tabanlıydı**: Q-Learning $Q(s,a)$'yı, değer yinelemesi $V(s)$'yi öğreniyor, politika da en sonda $\arg\max$ ile değerden **türetiliyordu**. Bunun iki kör noktası vardır:

1. $\arg\max$ ile türetilen politika **deterministiktir** (ε-greedy de yalnızca sabit bir gürültü ekler). Bazı problemlerde en iyi politika ise gerçekten **rastgeledir**.
2. Değerdeki küçük bir değişiklik $\arg\max$'ı aniden başka eyleme atlatabilir; politika sürekli değil, sıçramalı değişir.

**Politika gradyanı** yöntemleri politikayı doğrudan parametreler, $\pi_\theta(a \mid s)$, ve beklenen getiriyi $J(\theta)$ gradyan **çıkışıyla** büyütür. Bu notta:

1. **Log-türev hilesini** ($\nabla \mathbb{E}[R] = \mathbb{E}[R\,\nabla \log \pi]$) türetip 3 kollu haydutta tam gradyanla karşılaştıracağız,
2. **Taban çizgisinin** (baseline) gradyanı neden değiştirmediğini ama varyansı 6380'den 0.86'ya indirebildiğini göreceğiz,
3. Gradyan haydut algoritmasında taban çizgisinin en iyi kolu bulma oranını 0.46'dan 0.81'e çıkardığını ölçeceğiz,
4. Eylemlerin bir durumda ters çevrildiği **kısa koridorda** en iyi politikanın $P(\text{sağ}) = 2 - \sqrt 2 \approx 0.586$ olduğunu, hiçbir deterministik veya ε-greedy politikanın buna yaklaşamadığını ve REINFORCE'un bunu bulduğunu göreceğiz,
5. Taban çizgisinin aynı problemde kullanılabilir öğrenme oranını 4 kat büyüttüğünü göstereceğiz.

## 2. Teori

### 2.1 Log-türev (skor fonksiyonu) hilesi

Tek adımlık bir problemde amaç $J(\theta) = \mathbb{E}_{A \sim \pi_\theta}[q(A)] = \sum_a \pi_\theta(a)\, q(a)$'dır. Türev alalım ve $\nabla \pi = \pi \nabla \log \pi$ eşitliğini kullanalım:

$$
\nabla_\theta J = \sum_a q(a)\, \nabla_\theta \pi_\theta(a) = \sum_a \pi_\theta(a)\, q(a)\, \nabla_\theta \log \pi_\theta(a) = \mathbb{E}_{A\sim\pi_\theta}\big[\, R \;\nabla_\theta \log \pi_\theta(A) \,\big].
$$

Son ifade bir **beklentidir**: $q$'yu ya da ortamın modelini bilmeden, yalnızca örnek alıp ödülü gözleyerek **yansız** bir gradyan tahmini yapabiliriz. Ortamın türevlenebilir olması da gerekmez; türevi alınan tek şey kendi politikamızdır.

**Softmax politika** $\pi_\theta(a) = e^{\theta_a} / \sum_b e^{\theta_b}$ için (ek not 2026-12-18):

$$
\nabla_\theta \log \pi_\theta(a) = \mathbf{e}_a - \boldsymbol{\pi}, \qquad
\frac{\partial J}{\partial \theta_b} = \pi_b\,\big(q_b - J\big).
$$

Yani ortalamadan iyi kolun tercihi artar, kötünün azalır; artış miktarı o kolun şu anki olasılığıyla orantılıdır.

### 2.2 Taban çizgisi neden yansızlığı bozmaz?

Ödülden eylemden bağımsız herhangi bir $b$ sabiti çıkaralım:

$$
\mathbb{E}\big[b\,\nabla \log \pi_\theta(A)\big] = b \sum_a \pi_\theta(a) \frac{\nabla \pi_\theta(a)}{\pi_\theta(a)} = b\, \nabla \sum_a \pi_\theta(a) = b\, \nabla 1 = 0 .
$$

Beklenti değişmez, ama **varyans** değişir. Tahminci $g = (R - b)\,\nabla\log\pi$'nin ikinci momenti $b$'nin ikinci dereceden bir fonksiyonudur; en küçük toplam varyansı veren sabit

$$
b^* = \frac{\mathbb{E}\big[R\,\lVert\nabla\log\pi\rVert^2\big]}{\mathbb{E}\big[\lVert\nabla\log\pi\rVert^2\big]}
$$

olur. Pratikte $b \approx J$ (ortalama ödül) ya da durum değeri $b(s) = \hat v(s)$ kullanılır; $R - b$'ye **avantaj** denir.

### 2.3 Çok adımlı problemler: REINFORCE

Bir bölüm $S_0, A_0, R_1, \dots, S_{T-1}, A_{T-1}, R_T$ ve $t$ anından sonraki getiri $G_t = \sum_{k=t+1}^{T} \gamma^{k-t-1} R_k$ olsun. **Politika gradyanı teoremi**:

$$
\nabla_\theta J(\theta) = \mathbb{E}_\pi\Big[\sum_{t=0}^{T-1} \gamma^t\, \big(G_t - b(S_t)\big)\, \nabla_\theta \log \pi_\theta(A_t \mid S_t)\Big].
$$

$A_t$'den **önceki** ödüller $A_t$'nin seçiminden etkilenmediği için yalnızca $G_t$ ("kalan getiri") kullanılır; bu da varyansı düşüren bedava bir iyileştirmedir. REINFORCE (Williams, 1992) bu ifadeyi her bölümden bir örnekle tahmin eder:

```
her bölüm için:
    π_θ ile bir bölüm üret: S0, A0, R1, ..., R_T
    her t için:
        G ← kalan getiri
        δ ← G − v̂(S_t)              (taban yoksa δ ← G)
        w ← w + α_w · δ · ∇v̂        (taban çizgisini güncelle)
        θ ← θ + α · γ^t · δ · ∇ log π(A_t | S_t)
```

Q-Learning'den farkları: (i) güncelleme bölüm **bittikten sonra** yapılır (Monte Carlo), (ii) $\max$ yok, politika her zaman olasılıklıdır, (iii) politika üzerinde hareket eder (on-policy): eski bölümler yeniden kullanılamaz.

## 3. Elle Örnek: Ters Çevrilmiş Kısa Koridor

Dört hücreli bir koridor: başlangıç 0, hedef 3 (terminal). Her adımın ödülü $-1$, $\gamma = 1$. Eylemler "sol" ve "sağ"; sol duvara çarpınca yerinde kalınır. **Tuzak:** 1 numaralı hücrede eylemler **ters** çalışır (sağ sola, sol sağa götürür). Ajan durumları **ayırt edemiyor** (tek öznitelik: "koridordayım"); bu yüzden her yerde aynı $p = P(\text{sağ})$ ile davranmak zorunda.

Durum değerleri için Bellman denklemleri (ek not 2026-12-20):

$$
v_0 = -1 + p\,v_1 + (1-p)\,v_0, \qquad
v_1 = -1 + p\,v_0 + (1-p)\,v_2, \qquad
v_2 = -1 + (1-p)\,v_1 .
$$

İlkinden $v_0 = v_1 - 1/p$. Üçüncüyü ve bunu ikinciye koyarsak $v_1\,p(1-p) = p - 3$, yani

$$
J(p) = v_0 = \frac{2p - 4}{p\,(1-p)} .
$$

- $p = 1$ (hep sağ): $0 \to 1 \to 0 \to 1 \dots$ sonsuz döngü, $J = -\infty$.
- $p = 0$ (hep sol): 0'da duvara çarpıp sonsuza kadar kalır, $J = -\infty$.
- ε-greedy ($\varepsilon = 0.1$, iki eylem): en fazla $p = 0.95$ veya $p = 0.05$ yapabilir. $J(0.95) = \dfrac{-2.1}{0.0475} = -44.2$, $J(0.05) = \dfrac{-3.9}{0.0475} = -82.1$.
- Türevi sıfırlarsak: $\dfrac{d}{dp}\dfrac{2p-4}{p-p^2} = 0 \Rightarrow p^2 - 4p + 2 = 0 \Rightarrow p^* = 2 - \sqrt 2 \approx 0.586$ ve $J(p^*) = -11.66$.

Yani **rastgele** politika ($p^* \approx 0.59$) en iyi ε-greedy politikadan neredeyse 4 kat kısa bölümler üretir. Değer tabanlı bir yöntem $\arg\max$ yüzünden buraya hiç ulaşamaz; politika gradyanı ise $p$'yi doğrudan sürekli bir parametre olarak ($p = \sigma(\theta)$) ayarlar. $\sigma$ için $\frac{d}{d\theta}\log\sigma(\theta) = 1 - p$ ve $\frac{d}{d\theta}\log(1-\sigma(\theta)) = -p$'dir; betikteki `dlog` budur.

## 4. Betik

```python
import numpy as np, time
t0 = time.time()

def softmax(h):
    z = np.exp(h - h.max()); return z / z.sum()

def sigmoid(x):
    return 0.5 * (1 + np.tanh(0.5 * x))      # taşmasız σ(x)

# ---------- 1. Log-türev hilesi: 3 kollu haydut ----------
print("== 1. Log-türev hilesi: 3 kollu haydut ==")
q = np.array([1.0, 2.0, 3.0])                # kolların ortalama ödülü
theta = np.array([0.5, 0.0, -0.5])           # en kötü kolu tercih eden başlangıç
pi = softmax(theta); J = pi @ q
exact = pi * (q - J)                         # ∂J/∂θ_b = π_b (q_b − J)
print("pi =", pi.round(4), " J =", round(J, 4))
print("tam gradyan      =", exact.round(4))
rng = np.random.default_rng(0)
N = 200_000
A = rng.choice(3, size=N, p=pi)
R = q[A] + rng.standard_normal(N)            # gürültülü ödül, σ = 1
score = np.eye(3)[A] - pi                    # ∇θ log π(A) = e_A − π
for name, off, b in [("b=0", 0, 0.0), ("b=J", 0, J),
                     ("R+100, b=0", 100, 0.0), ("R+100, b=J+100", 100, J + 100)]:
    g = (R + off - b)[:, None] * score
    print(f"{name:16s} ort = {g.mean(0).round(4)}  toplam varyans = {g.var(0).sum():9.3f}")
s2 = (score ** 2).sum(1)
bstar = (R * s2).mean() / s2.mean()          # varyansı en aza indiren sabit b
g = (R - bstar)[:, None] * score
print(f"b* = {bstar:.4f} (J = {J:.4f})  toplam varyans = {g.var(0).sum():.3f}")

# ---------- 2. Gradyan haydut algoritması ----------
print("\n== 2. Gradyan haydut (10 kol, q ~ N(4,1), 300 tekrar) ==")
def grad_bandit(alpha, baseline, runs=300, steps=1000, seed=1):
    rng = np.random.default_rng(seed)
    opt = np.zeros(steps)
    for _ in range(runs):
        qs = rng.normal(4, 1, 10); best = qs.argmax()
        H = np.zeros(10); Rbar = 0.0
        for t in range(steps):
            p = softmax(H); a = rng.choice(10, p=p)
            Rt = qs[a] + rng.standard_normal()
            if baseline: Rbar += (Rt - Rbar) / (t + 1)
            adv = Rt - (Rbar if baseline else 0.0)
            H -= alpha * adv * p; H[a] += alpha * adv     # H += α·adv·(e_a − π)
            opt[t] += (a == best)
    return opt / runs
for alpha in [0.1, 0.4]:
    for bl in [True, False]:
        f = grad_bandit(alpha, bl)
        print(f"α={alpha} taban={'var' if bl else 'yok'}:  en iyi kol oranı ilk 100 adım {f[:100].mean():.3f}, "
              f"son 100 adım {f[-100:].mean():.3f}")

# ---------- 3. Ters çevrilmiş kısa koridor ----------
print("\n== 3. Ters çevrilmiş kısa koridor ==")
def step(s, a):                     # a = 1 sağ, 0 sol; durum 3 terminal
    if s == 1: a = 1 - a            # durum 1'de eylemler ters
    return s + 1 if a == 1 else max(s - 1, 0)

def value(p):                       # tüm durumlarda P(sağ) = p iken v(0), γ = 1, her adım −1
    M = np.array([[p, -p, 0], [-p, 1, -(1 - p)], [0, -(1 - p), 1]], float)
    return np.linalg.solve(M, -np.ones(3))[0]

ps = np.linspace(0.01, 0.99, 9801)
vs = np.array([value(p) for p in ps]); i = vs.argmax()
print(f"en iyi p(sağ) = {ps[i]:.4f}, v = {vs[i]:.4f}   (2 − √2 = {2 - np.sqrt(2):.4f})")
for p in [0.05, 0.3, 0.5, 0.95]:
    print(f"  p = {p}: v = {value(p):.2f}")

def reinforce(alpha, baseline, alpha_w=0.1, episodes=1000, seed=0, theta0=-1.47, maxlen=500):
    rng = np.random.default_rng(seed)
    th = theta0; w = 0.0
    lens = np.zeros(episodes); ptr = np.zeros(episodes)
    for e in range(episodes):
        s = 0; acts = []
        while s != 3 and len(acts) < maxlen:
            a = int(rng.random() < sigmoid(th)); acts.append(a); s = step(s, a)
        T = len(acts)
        for t, a in enumerate(acts):
            G = -(T - t)                                  # kalan getiri
            p = sigmoid(th)
            dlog = (1 - p) if a == 1 else -p              # d log π(a) / dθ
            if baseline:
                d = G - w; w += alpha_w * d; th += alpha * d * dlog
            else:
                th += alpha * G * dlog
        lens[e] = T; ptr[e] = sigmoid(th)
    return lens, ptr

print("REINFORCE (30 tohum, 1000 bölüm, başlangıç p = 0.187):")
for bl in [False, True]:
    for k in [-12, -10, -8, -6]:
        L, P = zip(*[reinforce(2.0 ** k, bl, seed=s) for s in range(30)])
        L = np.array(L); P = np.array(P)[:, -1]
        stuck = np.sum((P < 0.05) | (P > 0.95))
        print(f"  taban={'var' if bl else 'yok'} α=2^{k:<3d}: ort bölüm uzunluğu {L.mean():6.1f}, son 100 {L[:, -100:].mean():6.1f}, "
              f"son p {np.median(P):.3f} (medyan), takılan {stuck}/30")

# ---------- 4. Tek bölümlük gradyan tahmininin varyansı ----------
print("\n== 4. Koridorda gradyan tahmini (p = 0.3, 20 000 bölüm) ==")
rng = np.random.default_rng(5); th = np.log(0.3 / 0.7); p = sigmoid(th); b = value(p)
G0, G1 = [], []
for _ in range(20000):
    s = 0; acts = []
    while s != 3:
        a = int(rng.random() < p); acts.append(a); s = step(s, a)
    T = len(acts); g0 = g1 = 0.0
    for t, a in enumerate(acts):
        G = -(T - t); dlog = (1 - p) if a == 1 else -p
        g0 += G * dlog; g1 += (G - b) * dlog
    G0.append(g0); G1.append(g1)
G0, G1 = np.array(G0), np.array(G1)
h = 1e-4
num = (value(sigmoid(th + h)) - value(sigmoid(th - h))) / (2 * h)
print(f"sayısal dv/dθ = {num:.3f}")
print(f"taban yok  : ort {G0.mean():.3f} ± {G0.std() / np.sqrt(len(G0)):.3f}, std {G0.std():.1f}")
print(f"b = v(0)   : ort {G1.mean():.3f} ± {G1.std() / np.sqrt(len(G1)):.3f}, std {G1.std():.1f}")
print(f"süre {time.time() - t0:.1f} sn")
```

## 5. Sonuçlar ve Yorum

Çıktı (NumPy 2.5, tohumlar sabit):

```
== 1. Log-türev hilesi: 3 kollu haydut ==
pi = [0.5065 0.3072 0.1863]  J = 1.6798
tam gradyan      = [-0.3443  0.0984  0.246 ]
b=0              ort = [-0.3406  0.1003  0.2403]  toplam varyans =     3.248
b=J              ort = [-0.3436  0.0998  0.2437]  toplam varyans =     0.864
R+100, b=0       ort = [-0.1631  0.1302  0.0329]  toplam varyans =  6379.948
R+100, b=J+100   ort = [-0.3436  0.0998  0.2437]  toplam varyans =     0.864
b* = 1.9956 (J = 1.6798)  toplam varyans = 0.802

== 2. Gradyan haydut (10 kol, q ~ N(4,1), 300 tekrar) ==
α=0.1 taban=var:  en iyi kol oranı ilk 100 adım 0.256, son 100 adım 0.812
α=0.1 taban=yok:  en iyi kol oranı ilk 100 adım 0.223, son 100 adım 0.459
α=0.4 taban=var:  en iyi kol oranı ilk 100 adım 0.467, son 100 adım 0.725
α=0.4 taban=yok:  en iyi kol oranı ilk 100 adım 0.215, son 100 adım 0.282

== 3. Ters çevrilmiş kısa koridor ==
en iyi p(sağ) = 0.5858, v = -11.6569   (2 − √2 = 0.5858)
  p = 0.05: v = -82.11
  p = 0.3: v = -16.19
  p = 0.5: v = -12.00
  p = 0.95: v = -44.21
REINFORCE (30 tohum, 1000 bölüm, başlangıç p = 0.187):
  taban=yok α=2^-12: ort bölüm uzunluğu   14.6, son 100   12.3, son p 0.502 (medyan), takılan 0/30
  taban=yok α=2^-10: ort bölüm uzunluğu   12.5, son 100   12.0, son p 0.588 (medyan), takılan 0/30
  taban=yok α=2^-8 : ort bölüm uzunluğu  253.6, son 100  383.9, son p 0.691 (medyan), takılan 24/30
  taban=yok α=2^-6 : ort bölüm uzunluğu  494.8, son 100  500.0, son p 0.000 (medyan), takılan 30/30
  taban=var α=2^-12: ort bölüm uzunluğu   17.6, son 100   14.7, son p 0.371 (medyan), takılan 0/30
  taban=var α=2^-10: ort bölüm uzunluğu   13.7, son 100   11.8, son p 0.541 (medyan), takılan 0/30
  taban=var α=2^-8 : ort bölüm uzunluğu   12.5, son 100   12.2, son p 0.582 (medyan), takılan 0/30
  taban=var α=2^-6 : ort bölüm uzunluğu   42.8, son 100   45.4, son p 0.512 (medyan), takılan 2/30

== 4. Koridorda gradyan tahmini (p = 0.3, 20 000 bölüm) ==
sayısal dv/dθ = 8.476
taban yok  : ort 8.628 ± 0.280, std 39.6
b = v(0)   : ort 8.523 ± 0.174, std 24.6
süre ~70 sn
```

### 5.1 Log-türev hilesi gerçekten yansız

Başlangıç politikası en kötü kolu (ortalama 1) en çok seçiyor: $\boldsymbol\pi = (0.507, 0.307, 0.186)$, $J = 1.680$. Tam gradyan $\pi_b(q_b - J) = (-0.344,\ 0.098,\ 0.246)$. 200 000 örnekten REINFORCE tahmini $(-0.341,\ 0.100,\ 0.240)$: model bilgisi olmadan, yalnızca örnek ve ödülden aynı yön. Örnek sayısı arttıkça fark $1/\sqrt N$ hızında küçülür.

### 5.2 Taban çizgisi: aynı ortalama, bambaşka varyans

| Ödül | Taban $b$ | Toplam varyans |
|---|---|---|
| $R$ | 0 | 3.248 |
| $R$ | $J = 1.680$ | **0.864** |
| $R$ | $b^* = 1.996$ | **0.802** |
| $R + 100$ | 0 | **6379.9** |
| $R + 100$ | $J + 100$ | 0.864 |

Üç ders:

1. $b = J$ varyansı ~4 kat düşürüyor, ortalama değişmiyor (Bölüm 2.2). Optimal $b^*$ bundan yalnızca %7 daha iyi; $J$'nin bir kestirimi pratikte yeter.
2. **Ödüle sabit eklemek** taban çizgisi olmadan felakettir: $+100$ öteleme varyansı ~2000 kat büyütüyor. Bu satırın ortalaması $(-0.16,\ 0.13,\ 0.03)$ tam gradyandan uzak görünüyor; tahmin hâlâ yansızdır, ama $\sqrt{6380/3/200\,000} \approx 0.1$'lik standart hata yüzünden 200 000 örnek bile yetmiyor. Sebep: her eylem büyük **pozitif** bir sayıyla çarpılıyor, seçilen eylem hangisi olursa olsun tercihi büyük adımla artırılıyor ve "hangisi daha iyi" bilgisi bu dev sinyalin içindeki küçük bir fark olarak kalıyor.
3. Taban çizgisiyle ($J + 100$) öteleme **tamamen yok oluyor**: varyans yine 0.864. Avantaj $R - b$ ödülün ölçeğinden değil, ortalamaya göre farkından etkilenir.

### 5.3 Gradyan haydut algoritması

10 kollu, kol ortalamaları $\mathcal{N}(4, 1)$'den çekilen haydutta (Sutton & Barto'nun 10 kollu test ortamının ortalaması 4'e kaydırılmış hâli), 300 tekrar ortalaması:

| $\alpha$ | Taban | En iyi kol oranı, ilk 100 adım | Son 100 adım |
|---|---|---|---|
| 0.1 | var | 0.256 | **0.812** |
| 0.1 | yok | 0.223 | 0.459 |
| 0.4 | var | 0.467 | 0.725 |
| 0.4 | yok | 0.215 | 0.282 |

Ödüllerin hepsi ~4 civarında pozitif. Tabansız sürümde seçilen kol **her seferinde** güçlendirilir; ilk birkaç adımda şans eseri seçilen kol tercihi kapar ve bırakmaz ($\alpha = 0.4$'te en iyi kol oranı 1000 adım sonunda yalnızca 0.28). Taban çizgisi (ortalama ödülün koşan ortalaması) yalnızca **ortalamadan iyi** sonuçları ödüllendirir. $\alpha = 0.4$'ün taban çizgisiyle bile 0.1'den kötü bitmesi de beklenen bir şey: büyük adım erken kararlılığa (erken sömürüye) iter.

### 5.4 Koridor: rastgele politika en iyisi ve REINFORCE onu buluyor

Tarama $p^* = 0.5858$ ve $J^* = -11.657$ veriyor; Bölüm 3'teki $2 - \sqrt 2$ ve $-11.66$ ile birebir aynı. $p = 0.5$ ($J = -12.00$) bile $p = 0.95$'ten ($-44.2$) çok daha iyi.

REINFORCE, sol ağırlıklı kötü bir başlangıçtan ($p_0 = 0.187$, $J = -23.9$) başlayarak:

| Taban | $\alpha$ | Ort. bölüm uzunluğu (1000 bölüm) | Son 100 bölüm | Son $p$ (medyan) | Takılan (30'da) |
|---|---|---|---|---|---|
| yok | $2^{-12}$ | 14.6 | 12.3 | 0.502 | 0 |
| yok | $2^{-10}$ | 12.5 | 12.0 | 0.588 | 0 |
| yok | $2^{-8}$ | 253.6 | 383.9 | – | **24** |
| yok | $2^{-6}$ | 494.8 | 500.0 | – | **30** |
| var | $2^{-12}$ | 17.6 | 14.7 | 0.371 | 0 |
| var | $2^{-10}$ | 13.7 | 11.8 | 0.541 | 0 |
| var | $2^{-8}$ | 12.5 | 12.2 | **0.582** | 0 |
| var | $2^{-6}$ | 42.8 | 45.4 | 0.512 | 2 |

("Takılan": son $p < 0.05$ veya $p > 0.95$; bu politikalar neredeyse deterministik olduğu için bölümler 500 adımlık kesme sınırına dayanır. Öğrenilebilecek en kısa ortalama bölüm $-J^* = 11.66$ adımdır.)

- Uygun $\alpha$ ile her iki sürüm de $p^*$'e yaklaşıyor ve bölüm uzunluğu ~12'ye iniyor: ε-greedy'nin ulaşabileceği en iyi değer olan 44 adımın çok altı.
- **Tabansız sürüm $\alpha = 2^{-8}$'de çöküyor** (30 tohumdan 24'ü $p \to 0$ veya $p \to 1$'e kilitleniyor). Başlangıçta ortalama getiri $-24$, uzun bölümlerde $-100$'ün de altında; $G \cdot \nabla \log \pi$ her adımda devasa bir itme yaratıyor ve tek bir uzun bölüm $\theta$'yı doygunluk bölgesine fırlatıyor. Orada $\nabla\log\pi \approx 0$ olduğundan ve bölümler uzadıkça $|G|$ daha da büyüdüğünden ajan bir daha çıkamıyor. Taban çizgisiyle aynı $\alpha$'da **sıfır** çöküş ve en iyi sonuç (son 100 bölüm 12.2, medyan $p = 0.582$). Yani taban çizgisi güvenle kullanılabilecek öğrenme oranını ~4 kat ($2^{-10} \to 2^{-8}$) büyütüyor.
- Dürüst bir not: **küçük** $\alpha$'da ($2^{-12}$) tabansız sürüm daha hızlı ilerliyor. Bu bir avantaj değil, tesadüf: burada bütün getiriler negatif ve büyük olduğu için tabansız gradyanın ortalama büyüklüğü de daha büyük; etkin adım daha uzun. Aynı yanlılık $\alpha$ büyüdüğünde çöküşe dönüşüyor. Karşılaştırmayı **her yöntemin kendi en iyi $\alpha$'sında** yapmak gerekir.

### 5.5 Tek bölümlük tahminin varyansı

$p = 0.3$'te sayısal türev $dJ/d\theta = 8.476$. 20 000 bölümün ortalaması tabansız $8.63 \pm 0.28$, $b = v(0)$ ile $8.52 \pm 0.17$: ikisi de yansız. Ama tek bölümlük tahminin standart sapması **39.6 → 24.6**'ya iniyor; aynı hassasiyet için ~2.6 kat ($(39.6/24.6)^2$) daha az bölüm yeter. Bu, haydut örneğindeki 4 kattan düşük, çünkü burada tek bir sabit taban çizgisi bölümün **her** adımındaki $G_t$'ye uymuyor (bölümün sonuna doğru $G_t$ küçülüyor). Durum ve zamana bağlı bir $\hat v(S_t)$ (aktör–kritik yöntemlerinin "kritik"i) daha fazla kazandırır.

## 6. Kütüphane Karşılığı

PyTorch'ta REINFORCE birkaç satırdır; `log_prob` $\log \pi_\theta(a \mid s)$'yi, otomatik türev de $\nabla\log\pi$'yi verir:

```python
import torch, torch.nn as nn
policy = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(), nn.Linear(64, n_actions))
value  = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(), nn.Linear(64, 1))
opt = torch.optim.Adam([*policy.parameters(), *value.parameters()], lr=1e-3)

logps, values, rewards = [], [], []
obs, _ = env.reset()
done = False
while not done:
    s = torch.as_tensor(obs, dtype=torch.float32)
    dist = torch.distributions.Categorical(logits=policy(s))
    a = dist.sample()
    logps.append(dist.log_prob(a)); values.append(value(s).squeeze())
    obs, r, term, trunc, _ = env.step(a.item()); rewards.append(r); done = term or trunc

G, returns = 0.0, []
for r in reversed(rewards):                 # kalan getiri G_t
    G = r + gamma * G; returns.insert(0, G)
returns = torch.tensor(returns); values = torch.stack(values); logps = torch.stack(logps)
adv = returns - values.detach()             # taban çizgisi gradyanı politikaya sızmasın
loss = -(adv * logps).sum() + ((returns - values) ** 2).sum()
opt.zero_grad(); loss.backward(); opt.step()
```

`stable-baselines3` gibi kütüphanelerdeki A2C/PPO bu fikrin üzerine kuruludur: kritik bir $\hat v(s)$ öğrenir, avantajı (çoğu zaman GAE ile) kullanır ve PPO ayrıca güncellemeyi kırparak Bölüm 5.4'teki gibi çöküşleri önler.

## 7. Sık Yapılan Hatalar

- **Kayıptaki eksi işaretini unutmak.** Optimizasyon kütüphaneleri **en küçükler**; $J$'yi büyütmek için kayıp $-\sum (G_t - b)\log\pi$ olmalı. İşaret ters olursa ajan sistemli olarak en kötü politikayı öğrenir.
- **Taban çizgisini geri yayılıma sokmak.** `adv = returns - values` yazıp `.detach()` etmezseniz politika kaybının gradyanı kritiğe akar ve $\mathbb{E}[b\nabla\log\pi] = 0$ argümanı bozulur. Taban çizgisi politika açısından **sabit** olmalı.
- **Taban çizgisini eyleme bağlı yapmak.** $b$ eylemden bağımsız olmalı (duruma bağlı olabilir). $b(s, a)$ kullanırsanız Bölüm 2.2'deki türetme çöker ve gradyan yanlı olur.
- **Bölümün toplam getirisini her adımda kullanmak.** $G_0$'ı tüm $t$'ler için kullanmak yansızdır ama $A_t$'den önceki ilgisiz ödülleri de gürültü olarak taşır; kalan getiri $G_t$ bedava bir varyans azaltımıdır.
- **Eski bölümleri yeniden kullanmak.** REINFORCE on-policy'dir; $\theta$ değiştikten sonra eski bölümlerdeki eylemler yeni politikadan gelmez. Deneyim tekrarı (replay buffer) için önem örneklemesi (importance sampling) gerekir.
- **Getiri ölçeğini önemsememek.** Bölüm 5.2 ve 5.4: ödüllere sabit eklemek veya büyük negatif getiriler, taban çizgisi yoksa adımları büyütür ve politikayı doygunluğa iter. Taban çizgisi veya getiri normalizasyonu ($G_t$'yi yığın içinde standartlaştırmak) kullanın.
- **Politikayı çok erken deterministikleştirmek.** $\pi \to 0$/$1$ olduğunda $\nabla\log\pi \to 0$; ajan keşfi kaybeder ve geri dönemez. Pratikte kayba küçük bir **entropi bonusu** ($-\beta H(\pi)$) eklenir.

## 8. Alıştırma

**a)** Bölüm 5.1'deki $\boldsymbol\pi = (0.5065, 0.3072, 0.1863)$ ve $q = (1, 2, 3)$ ile tam gradyanın bileşenlerinin toplamını hesaplayın. Neden her zaman bu değeri alır?

**b)** Koridorda $J(p) = \dfrac{2p-4}{p(1-p)}$ formülünü kullanarak $p = 0.3$ için $dJ/d\theta$'yı ($p = \sigma(\theta)$) analitik olarak bulun ve Bölüm 5.5'teki 8.476 ile karşılaştırın.

**c)** Koridorda 1 numaralı hücredeki ters çevirme kaldırılsaydı (normal koridor), en iyi $p$ ve $J$ ne olurdu? Politika gradyanı yine de rastgele bir politikada mı kalırdı?

**d)** Betikteki koridor taban çizgisi $w$ tek bir sayıdır. Onu duruma bağlı yapmak ($w[s]$) ajanın **politikasını** durum ayırt edebilir hâle getirir mi? Gradyan ne olur?

<details>
<summary>Çözümler</summary>

**a)** $\sum_b \pi_b(q_b - J) = \sum_b \pi_b q_b - J\sum_b \pi_b = J - J = 0$. Sayılarla: $-0.3443 + 0.0984 + 0.2460 = 0.0001 \approx 0$ (yuvarlama). Softmax tüm $\theta_b$'lere aynı sabit eklenince değişmez (ek not 2026-12-18'deki kaydırma değişmezliği), bu yüzden gradyan o yönde sıfırdır. Her örnek tahmin de bu özelliği taşır: $\mathbf{e}_A - \boldsymbol\pi$'nin bileşenlerinin toplamı her zaman 0'dır.

**b)** $J = (2p - 4)/(p - p^2)$. Bölüm kuralı: $J'(p) = \dfrac{2(p - p^2) - (2p-4)(1-2p)}{(p-p^2)^2} = \dfrac{2p^2 - 8p + 4}{(p-p^2)^2}$. $p = 0.3$: pay $0.18 - 2.4 + 4 = 1.78$, payda $0.21^2 = 0.0441$, $J'(p) = 40.36$. Zincir kuralı $dp/d\theta = p(1-p) = 0.21$: $dJ/d\theta = 40.36 \times 0.21 = 8.476$. Sayısal türevle aynı, REINFORCE ortalamaları da ($8.63 \pm 0.28$, $8.52 \pm 0.17$) bu değeri standart hata içinde tutturuyor.

**c)** Ters çevirme olmadan her hücrede sağ ilerletir; $p = 1$ ile 3 adımda biter, $J = -3$ en iyisidir ve **deterministiktir**. $p < 1$ her zaman bölümü uzatır, dolayısıyla $dJ/dp > 0$ her yerde ve politika gradyanı $\theta \to +\infty$'a doğru itmeye devam eder; $p$ 1'e asimptotik olarak yaklaşır (sonlu $\theta$'da asla tam 1 olmaz). Rastgele politika yalnızca durum bilgisinin eksik olduğu (kısmi gözlenebilir) problemlerde optimumdur; tam gözlenebilir bir MDP'de her zaman deterministik bir optimal politika vardır.

**d)** Hayır. Taban çizgisi yalnızca $\delta = G_t - w[S_t]$'nin **varyansını** değiştirir; politika $\pi_\theta$ hâlâ tek bir $\theta$'ya bağlı olduğu için durumları ayırt edemez ve en iyi değer yine $p^* = 2 - \sqrt 2$'dir. Gradyanın beklentisi değişmez (taban çizgisi duruma bağlı olabilir, eyleme değil); yalnızca tahmin daha az gürültülü olur. Bu, Bölüm 5.5'teki 24.6'lık standart sapmayı daha da azaltır. Politikanın durumları ayırt etmesi için **politikanın** girdisine durum özniteliği vermek gerekir; o zaman 1 numaralı hücrede "sol" öğrenilir ve problem $J = -3$'lük deterministik çözüme iner.

</details>

## 9. Özet

- Politika gradyanı politikayı doğrudan parametreler: $\nabla J = \mathbb{E}[(G_t - b)\,\nabla\log\pi(A_t\mid S_t)]$. Ortam modeli ve türevi gerekmez.
- Softmax politikada $\nabla\log\pi = \mathbf{e}_a - \boldsymbol\pi$; REINFORCE tahmini tam gradyanı yansız tutturuyor ($-0.341$ vs $-0.344$).
- Taban çizgisi gradyanın ortalamasını değiştirmez, varyansını düşürür: 3.25 → 0.86; ödüller 100 ötelenince tabansız varyans 6380'e çıkarken tabanlı 0.86'da kalıyor.
- Gradyan haydutta taban çizgisi en iyi kol oranını 0.46'dan 0.81'e çıkarıyor.
- Kısmi gözlenebilir koridorda en iyi politika **rastgeledir** ($p^* = 2 - \sqrt 2$, $J^* = -11.66$; en iyi ε-greedy $-44.2$). REINFORCE bunu buluyor; değer tabanlı $\arg\max$ bulamaz.
- Taban çizgisi kullanılabilir öğrenme oranını ~4 kat büyütüyor: $\alpha = 2^{-8}$'de tabansız 24/30 çöküş, tabanlı 0/30.
