# Değer Yinelemesi ve Politika Yinelemesini Sıfırdan Yazmak: Kaygan Izgara, Bellman Güncellemesi, Büzülme ve Adım Ödülünün Politikayı Değiştirmesi

> **Bağlantılı olduğu dersler:** Ders 2 – Grid World Etkileşimli Örnek · Ders 9 – Pekiştirmeli Öğrenme (MDP, Bellman denklemleri) · Ek not 2026-11-19 (Q-Learning Adım Adım), Ek not 2026-11-30 (Çok Kollu Haydut)
> **Seviye:** Başlangıç / Orta · **Gereksinim:** Python 3.8+ ve NumPy (Bölüm 4'teki betik tek başına çalışır, ~1 saniye sürer)

## 1. Neden Ayrı Bir Not?

Q-Learning notunda (2026-11-19) ortamın modelini **bilmeden**, deneyerek öğrendik; sonucu doğrulamak için de birkaç satırlık bir değer yinelemesi kullandık. O ızgara **deterministikti**: "↑" dersen kesin yukarı gidiyordun. Bu not madalyonun öbür yüzü, yani model **bilindiğinde** ne yapılacağı (dinamik programlama):

1. Markov karar sürecini (MDP) ve iki Bellman denklemini (beklenti ve optimallik),
2. **Kaygan** zeminli (%80 istenen yön, %10 sağa, %10 sola kayma) bir ızgarada geçiş tensörü $P[a, s, s']$'i kurmayı,
3. Değer yinelemesini, politika değerlendirmeyi (doğrusal sistem ile birebir aynı sonuç) ve politika yinelemesini (4 adımda biter),
4. Hatanın neden $\gamma$'dan çok daha hızlı küçüldüğünü (ölçülen oran ~0.5, $\gamma = 0.99$ iken),
5. Kaymanın ve adım ödülünün **politikayı** nasıl değiştirdiğini (tuzaktan uzak durmak, intihar etmek, hiç bitirmemek),
6. 20 000 bölümlük bir Monte Carlo benzetimiyle $V^*$'ın gerçekten beklenen getiri olduğunu

gösteriyor.

## 2. Tanımlar

### 2.1 MDP

Bir Markov karar süreci $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ beşlisidir:

- $P(s' \mid s, a)$: $s$'de $a$ yapılınca $s'$'ye gitme olasılığı (**model**),
- $R(s, a) = \sum_{s'} P(s' \mid s, a)\, r(s, a, s')$: beklenen anlık ödül,
- $\gamma \in [0, 1)$: iskonto oranı.

"Markov" demek, geleceğin yalnızca şimdiki duruma ve eyleme bağlı olması demektir; nasıl gelindiği önemsizdir. Bir politika $\pi(s)$, her duruma bir eylem atar. Değeri, o durumdan başlayıp $\pi$'yi izleyince beklenen iskontolu getiridir:

$$
V^\pi(s) = \mathbb{E}\Big[\sum_{t=0}^{\infty} \gamma^t r_{t+1} \;\Big|\; s_0 = s,\ \pi\Big].
$$

### 2.2 İki Bellman denklemi

**Beklenti denklemi** (belirli bir $\pi$ için; doğrusal):

$$
V^\pi(s) = R(s, \pi(s)) + \gamma \sum_{s'} P(s' \mid s, \pi(s))\, V^\pi(s')
\quad\Longleftrightarrow\quad
V^\pi = r_\pi + \gamma P_\pi V^\pi
\quad\Longrightarrow\quad
V^\pi = (I - \gamma P_\pi)^{-1} r_\pi .
$$

**Optimallik denklemi** (en iyi politika için; $\max$ yüzünden doğrusal değil):

$$
V^*(s) = \max_a \Big[ R(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^*(s') \Big] = \max_a Q^*(s, a).
$$

$V^*$ bilinince optimal politika tek bir **açgözlü** adımdır: $\pi^*(s) = \arg\max_a Q^*(s, a)$.

### 2.3 Üç algoritma

| Algoritma | Bir adımı | Ne zaman biter? |
|---|---|---|
| **Politika değerlendirme** | $V \leftarrow r_\pi + \gamma P_\pi V$ (veya doğrudan doğrusal sistemi çöz) | $V^\pi$'ye yakınsayınca |
| **Değer yinelemesi (VI)** | $V \leftarrow \max_a [R + \gamma P V]$ | $\lVert V_{k+1} - V_k \rVert_\infty$ küçülünce |
| **Politika yinelemesi (PI)** | $V^\pi$'yi tam hesapla, sonra $\pi \leftarrow \arg\max_a Q^\pi$ | politika değişmeyince (sonlu adımda) |

### 2.4 Neden yakınsar? Büzülme

Bellman optimallik operatörü $T$ için her $V, W$ çiftinde $\lVert TV - TW \rVert_\infty \le \gamma \lVert V - W \rVert_\infty$ olur ($\max$'lar arasındaki fark, farkların maksimumunu aşamaz; $P$'nin satırları 1'e toplanır). Yani $T$ bir **büzülmedir** (contraction): tek bir sabit noktası vardır ($V^*$) ve hangi $V_0$'dan başlanırsa başlansın hata her adımda en az $\gamma$ katına iner:

$$
\lVert V_k - V^* \rVert_\infty \le \gamma^k \lVert V_0 - V^* \rVert_\infty .
$$

Bundan pratik bir **durdurma kuralı** çıkar: $\lVert V_{k+1} - V_k \rVert_\infty < \varepsilon (1 - \gamma) / \gamma$ ise $\lVert V_{k+1} - V^* \rVert_\infty < \varepsilon$ olur. $\gamma$, 1'e yaklaştıkça eşik küçülür; bu kötü durum sınırıdır (Bölüm 5.2'de gerçek oranın çok daha iyi olduğunu göreceğiz).

## 3. Ortam: Kaygan 3×4 Izgara

Q-Learning notundaki haritanın aynısı, tek fark zeminin kaygan olması:

```
. . . H      H : hedef  (+1, bölüm biter)
. # . T      T : tuzak  (−1, bölüm biter)
S . . .      # : duvar,  S : başlangıç (satır 2, sütun 0)
```

- Seçilen yöne **0.8**, seçilen yönün sağına **0.1**, soluna **0.1** olasılıkla gidilir ("↑" seçilince 0.1 → ve 0.1 ←). Hiçbir zaman geri gidilmez.
- Duvara veya ızgara dışına çarpan yerinde kalır.
- Terminal olmayan bir hücreye her girişin ödülü **adım ödülü** $= -0.04$; H'ye girmek $+1$, T'ye girmek $-1$. Terminaller yutucudur (ödül 0, kendine döner).
- $\gamma = 0.99$.

### 3.1 Elle bir Bellman adımı

$V_0 = 0$ iken H'nin solundaki (0,2) hücresi için $Q_1(s, a) = R(s, a)$:

- **→**: 0.8 olasılıkla H (+1); 0.1 ↑ (dışarı, yerinde kalır, −0.04); 0.1 ↓ (1,2)'ye (−0.04). $Q_1 = 0.8 - 0.004 - 0.004 = \mathbf{0.792}$.
- **↑**: 0.8 yerinde kalır (−0.04), 0.1 → H (+1), 0.1 ← (0,1) (−0.04). $Q_1 = -0.032 + 0.1 - 0.004 = 0.064$.
- **↓**: simetrik olarak 0.064. **←**: hep terminal olmayan hücre, $-0.04$.

Tuzağın solundaki (1,2) hücresinde ise: **→** $= 0.8(-1) + 0.2(-0.04) = -0.808$; **↑** $= 0.8(-0.04) + 0.1(-1) + 0.1(-0.04) = -0.136$; **←** (duvara çarpar) $= -0.04$. İlk adımda en iyi eylem "duvara yaslanmak"tır; değerler yayıldıkça bu değişir (Bölüm 5.1'de ↑ olur).

Betiğin ilk satırı bu sayıları doğrular: `↑: +0.064  →: +0.792  ↓: +0.064  ←: -0.040`.

## 4. Kod

```python
import numpy as np

HARITA = ["...H",
          ".#.T",
          "S..."]
R_, C_ = len(HARITA), len(HARITA[0])
EYL = ["↑", "→", "↓", "←"]
YON = {"↑": (-1, 0), "→": (0, 1), "↓": (1, 0), "←": (0, -1)}
HUCRE = [(r, c) for r in range(R_) for c in range(C_) if HARITA[r][c] != "#"]
IDX = {h: i for i, h in enumerate(HUCRE)}
N, A = len(HUCRE), 4
TERM = {IDX[(r, c)]: (1.0 if HARITA[r][c] == "H" else -1.0)
        for (r, c) in HUCRE if HARITA[r][c] in "HT"}
S0 = IDX[(2, 0)]

def hareket(h, e):
    r, c = h[0] + YON[e][0], h[1] + YON[e][1]
    if not (0 <= r < R_ and 0 <= c < C_) or HARITA[r][c] == "#":
        return h
    return (r, c)

def model(kayma=0.2, adim_odulu=-0.04):
    """P[a, s, s'] ve beklenen anlık ödül R[s, a] (girişte alınan ödül)."""
    P = np.zeros((A, N, N)); R = np.zeros((N, A))
    for s, h in enumerate(HUCRE):
        if s in TERM:          # terminal: yutucu, ödül 0
            P[:, s, s] = 1.0; continue
        for a, e in enumerate(EYL):
            sag, sol = EYL[(a + 1) % 4], EYL[(a - 1) % 4]
            for e2, p in ((e, 1 - kayma), (sag, kayma / 2), (sol, kayma / 2)):
                if p == 0: continue
                s2 = IDX[hareket(h, e2)]
                P[a, s, s2] += p
                R[s, a] += p * TERM.get(s2, adim_odulu)
    return P, R

def Q_hesapla(V, P, R, g):
    return R + g * np.einsum("asn,n->sa", P, V)

def deger_yinelemesi(P, R, g, tol=1e-10, kayit=False, maks=100000):
    V = np.zeros(N); gecmis = []
    for k in range(1, maks + 1):
        Vy = Q_hesapla(V, P, R, g).max(1)
        fark = np.abs(Vy - V).max(); V = Vy
        if kayit: gecmis.append(V.copy())
        if fark < tol: break
    return V, k, gecmis

def politika_degerlendir_tam(pi, P, R, g):
    Ppi = P[pi, np.arange(N), :]; rpi = R[np.arange(N), pi]
    return np.linalg.solve(np.eye(N) - g * Ppi, rpi)

def politika_degerlendir_yineli(pi, P, R, g, tol=1e-10):
    V = np.zeros(N); Ppi = P[pi, np.arange(N), :]; rpi = R[np.arange(N), pi]
    for k in range(1, 100000):
        Vy = rpi + g * Ppi @ V
        if np.abs(Vy - V).max() < tol: return Vy, k
        V = Vy

def politika_yinelemesi(P, R, g, pi0=None):
    pi = np.zeros(N, int) if pi0 is None else pi0.copy()
    for k in range(1, 100):
        V = politika_degerlendir_tam(pi, P, R, g)
        Q = Q_hesapla(V, P, R, g)
        yeni = pi.copy()
        iyi = Q.max(1)
        for s in range(N):          # beraberlikte eskiyi koru -> sonsuz döngü olmaz
            if Q[s, pi[s]] < iyi[s] - 1e-12: yeni[s] = Q[s].argmax()
        degisen = int((yeni != pi).sum())
        print(f"  PI adım {k}: V(S)={V[S0]:+.4f}, değişen durum sayısı={degisen}")
        if degisen == 0: return pi, V, k
        pi = yeni

def ciz(pi, V=None):
    satirlar = []
    for r in range(R_):
        s = ""
        for c in range(C_):
            ch = HARITA[r][c]
            if ch == "#": s += "  #   " if V is not None else " #"
            elif ch in "HT": s += f"  {ch}   " if V is not None else f" {ch}"
            else:
                i = IDX[(r, c)]
                s += (f"{EYL[pi[i]]}{V[i]:+.3f}" if V is not None else f" {EYL[pi[i]]}")
            s += " "
        satirlar.append(s)
    print("\n".join(satirlar))

g = 0.99
P, R = model(0.2, -0.04)

print("== 1. Elle kontrol: V=0'dan bir Bellman adımı, (0,2) hücresi ==")
Q1 = Q_hesapla(np.zeros(N), P, R, g)[IDX[(0, 2)]]
print("  Q1(0,2,·) =", "  ".join(f"{e}: {q:+.3f}" for e, q in zip(EYL, Q1)))

print("\n== 2. Değer yinelemesi (kayma 0.2, adım ödülü -0.04, γ=0.99) ==")
Vs, k, gecmis = deger_yinelemesi(P, R, g, kayit=True)
pis = Q_hesapla(Vs, P, R, g).argmax(1)
print(f"  {k} yinelemede tol=1e-10'a yakınsadı, V*(S)={Vs[S0]:.4f}")
ciz(pis, Vs)
hatalar = [np.abs(v - Vs).max() for v in gecmis]
for kk in (10, 20, 50, 100, 200, 500):
    if kk < len(hatalar):
        print(f"  k={kk:4d}: ||V_k − V*||∞ = {hatalar[kk-1]:.3e}, oran e_k/e_(k-1) = {hatalar[kk-1]/hatalar[kk-2]:.4f}")
# açgözlü politika ne zaman optimal oldu?
ilk = None
for i, v in enumerate(gecmis):
    p = Q_hesapla(v, P, R, g).argmax(1)
    if all(p[s] == pis[s] for s in range(N) if s not in TERM):
        if ilk is None: ilk = i + 1
    else: ilk = None
print(f"  açgözlü politika {ilk}. yinelemeden itibaren hep optimal (V ise {k}. yinelemede yakınsadı)")
print(f"  o an (k={ilk}) ||V_k − V*||∞ = {hatalar[ilk-1]:.3f}")

print("\n== 3. Politika değerlendirme: doğrusal sistem vs yineleme ==")
Vt = politika_degerlendir_tam(pis, P, R, g)
Vi, ki = politika_degerlendir_yineli(pis, P, R, g)
print(f"  tam çözüm ile V* farkı: {np.abs(Vt - Vs).max():.2e}; yinelemeli: {ki} adım, fark {np.abs(Vi - Vt).max():.2e}")

print("\n== 4. Politika yinelemesi (başlangıç: hep ↑) ==")
pip, Vp, kp = politika_yinelemesi(P, R, g)
print(f"  {kp} adımda durdu; VI politikasıyla aynı mı: {bool((pip == pis).all())}, |V farkı| {np.abs(Vp - Vs).max():.2e}")

print("\n== 5. Monte Carlo doğrulama: optimal politikayla 20 000 bölüm ==")
rng = np.random.default_rng(0)
def simule(pi, P, R, g, n=100000, maks=1000):
    G = np.zeros(n); uz = np.zeros(n)
    for b in range(n):
        s, gg, top = S0, 1.0, 0.0
        for t in range(maks):
            a = pi[s]
            s2 = rng.choice(N, p=P[a, s])
            top += gg * TERM.get(s2, -0.04); gg *= g
            s = s2
            if s in TERM: break
        G[b] = top; uz[b] = t + 1
    return G, uz
G, uz = simule(pis, P, R, g, n=20000)
print(f"  ort. iskontolu getiri {G.mean():.4f} ± {1.96*G.std()/np.sqrt(len(G)):.4f} (V*(S)={Vs[S0]:.4f}), ort. bölüm uzunluğu {uz.mean():.2f}")
print(f"  hedefe varma oranı {(G > 0).mean():.3f}")

print("\n== 6. Deterministik vs kaygan zemin ==")
for kay in (0.0, 0.2, 0.4):
    Pk, Rk = model(kay, -0.04)
    V, k, _ = deger_yinelemesi(Pk, Rk, g)
    pi = Q_hesapla(V, Pk, Rk, g).argmax(1)
    print(f"  kayma={kay}: V*(S)={V[S0]:+.4f}, {k} yineleme"); ciz(pi)

print("\n== 7. Adım ödülü taraması (kayma 0.2, γ=0.99) ==")
for r in (0.05, -0.01, -0.04, -0.2, -0.5, -2.0):
    Pk, Rk = model(0.2, r)
    V, k, _ = deger_yinelemesi(Pk, Rk, g)
    pi = Q_hesapla(V, Pk, Rk, g).argmax(1)
    print(f"  adım ödülü {r:+.2f}: V*(S)={V[S0]:+.3f}, {k} yineleme"); ciz(pi)

print("\n== 8. γ ve yineleme sayısı (tol 1e-10) ve durdurma sınırı ==")
for gg in (0.5, 0.9, 0.99, 0.999):
    V, k, gec = deger_yinelemesi(P, R, gg, kayit=True)
    # ||V_{k+1}-V_k|| < eps(1-γ)/γ  => ||V_{k+1}-V*|| < eps   (eps = 1e-3)
    eps = 1e-3
    for i in range(1, len(gec)):
        if np.abs(gec[i] - gec[i-1]).max() < eps * (1 - gg) / gg:
            gercek = np.abs(gec[i] - V).max(); break
    print(f"  γ={gg}: {k} yineleme; ε=1e-3 sınırıyla {i+1}. adımda dur, gerçek hata {gercek:.1e}")

print("\n== 9. Yerinde (Gauss-Seidel) güncelleme ==")
V = np.zeros(N)
for k in range(1, 100000):
    eski = V.copy()
    for s in range(N):
        V[s] = (R[s] + g * P[:, s, :] @ V).max()
    if np.abs(V - eski).max() < 1e-10: break
print(f"  yerinde: {k} yineleme, V*(S)={V[S0]:.4f}, fark {np.abs(V - Vs).max():.1e}")
```

## 5. Sonuçlar ve Yorum

Betik çıktısı (NumPy 2.x, ~1 s):

```
== 1. Elle kontrol: V=0'dan bir Bellman adımı, (0,2) hücresi ==
  Q1(0,2,·) = ↑: +0.064  →: +0.792  ↓: +0.064  ←: -0.040

== 2. Değer yinelemesi (kayma 0.2, adım ödülü -0.04, γ=0.99) ==
  38 yinelemede tol=1e-10'a yakınsadı, V*(S)=0.6976
→+0.824 →+0.893 →+0.955   H    
↑+0.764   #    ↑+0.688   T    
↑+0.698 ←+0.639 ↑+0.606 ←+0.382 
  k=  10: ||V_k − V*||∞ = 5.798e-02, oran e_k/e_(k-1) = 0.5997
  k=  20: ||V_k − V*||∞ = 6.419e-05, oran e_k/e_(k-1) = 0.4751
  açgözlü politika 8. yinelemeden itibaren hep optimal (V ise 38. yinelemede yakınsadı)
  o an (k=8) ||V_k − V*||∞ = 0.131

== 3. Politika değerlendirme: doğrusal sistem vs yineleme ==
  tam çözüm ile V* farkı: 4.97e-11; yinelemeli: 38 adım, fark 5.34e-11

== 4. Politika yinelemesi (başlangıç: hep ↑) ==
  PI adım 1: V(S)=-1.0077, değişen durum sayısı=6
  PI adım 2: V(S)=+0.5124, değişen durum sayısı=1
  PI adım 3: V(S)=+0.6865, değişen durum sayısı=1
  PI adım 4: V(S)=+0.6976, değişen durum sayısı=0
  4 adımda durdu; VI politikasıyla aynı mı: True, |V farkı| 4.97e-11

== 5. Monte Carlo doğrulama: optimal politikayla 20 000 bölüm ==
  ort. iskontolu getiri 0.6981 ± 0.0033 (V*(S)=0.6976), ort. bölüm uzunluğu 6.68
  hedefe varma oranı 0.986

== 6. Deterministik vs kaygan zemin ==
  kayma=0.0: V*(S)=+0.8030, 6 yineleme
 →  →  →  H 
 ↑  #  ↑  T 
 ↑  →  ↑  ← 
  kayma=0.2: V*(S)=+0.6976, 38 yineleme
 →  →  →  H 
 ↑  #  ↑  T 
 ↑  ←  ↑  ← 
  kayma=0.4: V*(S)=+0.4902, 169 yineleme
 →  →  →  H 
 ↑  #  ←  T 
 ↑  ←  ←  ↓ 

== 7. Adım ödülü taraması (kayma 0.2, γ=0.99) ==
  adım ödülü +0.05: V*(S)=+5.000, 1977 yineleme
 ↑  ↑  ←  H 
 ↑  #  ←  T 
 ↑  ↑  ↓  ↓ 
  adım ödülü -0.01: V*(S)=+0.872, 179 yineleme
 →  →  →  H 
 ↑  #  ←  T 
 ↑  ←  ←  ↓ 
  adım ödülü -0.04: V*(S)=+0.698, 38 yineleme
 →  →  →  H 
 ↑  #  ↑  T 
 ↑  ←  ↑  ← 
  adım ödülü -0.20: V*(S)=-0.151, 35 yineleme
 →  →  →  H 
 ↑  #  ↑  T 
 ↑  →  ↑  ← 
  adım ödülü -0.50: V*(S)=-1.721, 33 yineleme
 →  →  →  H 
 ↑  #  ↑  T 
 ↑  →  ↑  ↑ 
  adım ödülü -2.00: V*(S)=-8.650, 33 yineleme
 →  →  →  H 
 ↑  #  →  T 
 →  →  →  ↑ 

== 8. γ ve yineleme sayısı (tol 1e-10) ve durdurma sınırı ==
  γ=0.5: 26 yineleme; ε=1e-3 sınırıyla 8. adımda dur, gerçek hata 2.1e-04
  γ=0.9: 32 yineleme; ε=1e-3 sınırıyla 16. adımda dur, gerçek hata 3.4e-05
  γ=0.99: 38 yineleme; ε=1e-3 sınırıyla 23. adımda dur, gerçek hata 6.6e-06
  γ=0.999: 40 yineleme; ε=1e-3 sınırıyla 28. adımda dur, gerçek hata 8.7e-07

== 9. Yerinde (Gauss-Seidel) güncelleme ==
  yerinde: 27 yineleme, V*(S)=0.6976, fark 4.5e-11
```

### 5.1 Optimal politika ve değerler

$V^*(S) = 0.6976$. Politika beklenen yolu izler (S'den yukarı, üst sıradan sağa) ama iki ilginç hücre var:

- **(2,1) ←**: S'nin sağındaki hücre, hedefe "daha yakın" olan sağ yolu değil, **geri** dönüp sol yolu seçiyor. Sağ yol (2,2) → (1,2) üzerinden tuzağın hemen yanından geçer; her adımda %10 kayıp T'ye düşme riski, iki adım fazla yürümekten pahalıdır.
- **(2,3) ←**: Tuzağın altındaki köşe hücre ↑ ile T'nin yanına değil, uzaklaşmaya gidiyor. (1,2)'de de → yerine **↑**: hedefe direkt gitmek yerine üst sıraya çıkıp oradan H'ye yaklaşıyor; ↑ seçince T'ye kayma olasılığı yalnızca 0.1.

Deterministik ızgarada (kayma 0) (2,1) yeniden → olur ve $V^*(S) = 0.8030$ (5 adım: $\sum_{t=0}^{3} 0.99^t (-0.04) + 0.99^4 \cdot 1$). Kayma 0.4'te tuzak o kadar tehlikelidir ki (1,2) duvara yaslanır (←), (2,3) aşağı (dışarı) basar: ↓ seçince 0.8 olasılıkla yerinde kalır (0.6 dışarı + 0.2 sağ kaymada duvar), 0.2 olasılıkla (2,2)'ye geçer; T'ye **hiç** gitmez. Adım cezasını ödeyip beklemek, T'nin yanından geçmekten iyidir.

### 5.2 Hız: hata oranı neden $\gamma$ değil?

Büzülme sınırı hatanın her adımda en kötü 0.99 katına ineceğini söyler; bu oranla $10^{-10}$'a inmek ~2 300 adım sürerdi. Gerçekte 38 adım yetti ve ölçülen oran $e_k / e_{k-1} \approx 0.5$–$0.6$. Nedeni: $\gamma$ sınırı **hiç bitmeyen** bölümler içindir. Burada optimal politikada her adım belirli bir olasılıkla terminale ulaşır ve terminalden sonra değer sabittir; etkin iskonto "$\gamma \times$ bölümün sürme olasılığı"dır. Hiç bitmeyen durumda (adım ödülü +0.05, Bölüm 5.4) yineleme sayısı 1 977'ye fırlar, yani sınır gerçekten ancak orada bağlayıcıdır. $\gamma = 0.5$'ten 0.999'a çıkınca yineleme sayısının yalnızca 26 → 40 olması da bu yüzdendir.

Durdurma kuralı ($\varepsilon = 10^{-3}$) her $\gamma$'da güvenlidir (gerçek hata $2 \times 10^{-4}$'ten $9 \times 10^{-7}$'ye) ama tutucudur: $\gamma$ büyüdükçe eşik küçülür, gerçek hata ise hedefin çok altında kalır.

### 5.3 Politika, değerden çok önce yakınsar

Açgözlü politika **8.** yinelemeden itibaren hep optimal; o anda değerlerin hatası hâlâ 0.131 (yaklaşık %19). Değerin $10^{-10}$'a inmesi için 38 adım gerekiyor. Kontrol amaçlı politika istiyorsanız erken durmak çoğu zaman yeter; bu, politika yinelemesinin neden az adımda bittiğinin de sezgisidir.

**Politika yinelemesi** (başlangıç: her yerde ↑, $V(S) = -1.008$: ajan üst sırada sürekli dışarıya basıp adım cezası öder, ancak yana kaymalarla ilerler; (2,3)'te ↑ ise doğrudan T'ye yürür) yalnızca **4** iyileştirme adımında VI ile aynı politikayı buluyor ve her adımda $V(S)$ monoton artıyor (−1.008 → 0.512 → 0.687 → 0.698). 1 000 rastgele başlangıç politikasıyla adım sayısı en az 2, ortalama 4.5, en çok 8. Her adımın maliyeti bir doğrusal sistem çözümü ($O(|\mathcal{S}|^3)$) olduğu için büyük durum uzaylarında bu sayı tek başına karar vermez; pratikte değerlendirme birkaç yinelemeyle yaklaşık yapılır (**değiştirilmiş politika yinelemesi**).

### 5.4 Adım ödülü politikayı değiştirir

Adım ödülü, "oyalanmanın" bedelidir ve politikayı köklü biçimde değiştirir:

| Adım ödülü | $V^*(S)$ | Davranış |
|---|---|---|
| +0.05 | +5.000 | Hiç bitirme: H'den de T'den de uzak dur. $0.05 / (1 - 0.99) = 5$. (1,2)'de ←, H'nin solunda ← |
| −0.01 | +0.872 | Çok temkinli: (1,2) duvara yaslanır, köşe (2,3) ↓ ile dışarı basar |
| −0.04 | +0.698 | Bölüm 5.1'deki dengeli politika |
| −0.20 | −0.151 | Acele: (2,1) artık → (kısa ama riskli yol) |
| −0.50 | −1.721 | (2,3) ↑: T'nin hemen yanından geçmeyi göze al |
| −2.00 | −8.650 | **İntihar**: (1,2) → T'ye atlar; her adım −2 iken −1 ile bitirmek daha ucuz |

(1,2)'deki eylemin ↑'dan →'ya (T'ye atlama) döndüğü eşik −1.64 ile −1.65 arasında. Ödül tasarımının (reward shaping) önemi buradan görülür: ajan **ödülü** en iyiler, sizin kafanızdaki amacı değil.

### 5.5 Doğrulamalar

- **Doğrusal sistem:** Optimal politikanın değeri $(I - \gamma P_\pi)^{-1} r_\pi$ ile hesaplanınca VI'nın $V^*$'ıyla farkı $5 \times 10^{-11}$.
- **Monte Carlo:** Optimal politikayla 20 000 bölüm: ortalama iskontolu getiri $0.6981 \pm 0.0033$ (%95 aralık), $V^*(S) = 0.6976$ aralığın içinde. Ortalama bölüm 6.68 adım (deterministikte 5), hedefe varma oranı %98.6: kalan %1.4 tuzağa düşüyor; risk sıfırlanmıyor, yalnızca küçültülüyor.
- **Yerinde (Gauss–Seidel) güncelleme:** $V$'yi aynı tarama içinde hemen güncellemek aynı $V^*$'a (fark $4.5 \times 10^{-11}$) 38 yerine 27 yinelemede ulaşıyor; yeni bilgi aynı taramada komşulara yayılıyor.

## 6. Q-Learning ile İlişki

| | Değer / politika yinelemesi | Q-Learning |
|---|---|---|
| Model ($P$, $R$) | **Bilinmeli** | Gerekmez, deneyimle öğrenilir |
| Güncelleme | Tüm $s'$ üzerinde beklenti: $\sum_{s'} P(s' \mid s,a)[\dots]$ | Tek gözlenen $s'$ ile örnek: $r + \gamma \max_{a'} Q(s', a')$ |
| Keşif | Gerekmez (tüm durumlar taranır) | Şart (ε-greedy) |
| Durum uzayı | Küçük/orta (her adımda hepsi gezilir) | Büyük olabilir (yalnızca ziyaret edilenler) |

Q-Learning'in TD hedefi, Bellman optimallik denklemindeki beklentinin **tek örnekli** tahminidir. Öğrenme oranı $\alpha$ bu tek örneklerin ortalamasını alır; kaygan zeminde $\alpha$ sabit kalırsa Q değerleri $V^*$ etrafında salınır, bu yüzden azalan $\alpha$ gerekir. Bu notun $V^*$'ı, kaygan ızgara için yazacağınız bir Q-Learning'i doğrulamakta kullanılabilir (Alıştırma d).

## 7. Sık Yapılan Hatalar

1. **Terminal durumlara değer biriktirmek.** Terminalin ödülü ya **girişte** verilmeli (burada olduğu gibi) ya terminal değeri sabit tutulmalı; hem girişte ödül verip hem de $V(H) = 1$ alırsanız ödül iki kez sayılır.
2. **$\gamma = 1$ ile bitmeyen bölümler.** Adım ödülü pozitifse ve terminale zorlayan bir yapı yoksa $V$ sonsuza gider; büzülme garantisi $\gamma < 1$ içindir.
3. **Değer yakınsadı diye politikanın doğru olduğunu sanmamak** veya tersine, politikayı kontrol etmeden $V$'nin $10^{-10}$'a inmesini beklemek (Bölüm 5.3: 8'e karşı 38 adım).
4. **Kayma olasılıklarını yanlış toplamak.** Aynı $s'$'ye birden çok yoldan gidilebilir (duvara çarpan da, yerinde kalan da aynı hücre); `P[a, s, s2] += p` yazılmalı, `= p` değil. Her satırın toplamının 1 olduğunu `assert np.allclose(P.sum(-1), 1)` ile kontrol edin.
5. **Politika yinelemesinde beraberlikleri eski eylemden yana çözmemek.** Eşit Q değerli iki eylem arasında `argmax` her seferinde farklı seçerse PI hiç durmayabilir; betikte "yalnızca kesin daha iyiyse değiştir" kuralı kullanılıyor.
6. **Ödülü $r(s)$, $r(s, a)$ ve $r(s, a, s')$ biçimleri arasında karıştırmak.** Kitaplar farklı biçimler kullanır; sonuçlar ancak aynı ödül zamanlamasıyla karşılaştırılabilir (örneğin "hücrede bulunma" ödülü ile "hücreye girme" ödülü bir $\gamma$ kaymasıyla farklı $V$ verir).
7. **Durdurma eşiğini $\gamma$'dan bağımsız seçmek.** $\lVert V_{k+1} - V_k \rVert < 10^{-3}$ demek, $\gamma = 0.999$'da $V^*$'a $\sim 1$ uzaklık anlamına gelebilir; $\varepsilon (1-\gamma)/\gamma$ kuralını kullanın.

## 8. Alıştırma

**a)** $V_0 = 0$ ile bir VI adımı sonra (0,1) hücresinin $V_1$ değeri nedir? İkinci adımda (0,1)'de $Q_2(\rightarrow)$'yi elle hesaplayın (gerekli $V_1$ değerlerini Bölüm 3.1'den alın).

**b)** Deterministik ızgarada $V^*(S) = 0.8030$'u kapalı formda doğrulayın. (1,0) hücresinin $V^*$'ı nedir?

**c)** Adım ödülü −2 iken (1,2) neden T'ye atlar? Kayma 0.2, $\gamma = 0.99$ için "↑ ile hedefe gitmeye çalışmak" ile "→ ile T'ye atlamak" arasındaki farkı kabaca karşılaştırın.

**d)** (Kodla) Q-Learning notundaki ajanı bu notun kaygan modeliyle (`P`, `R`) çalıştırın: `s2 = rng.choice(N, p=P[a, s])`. Sabit $\alpha = 0.1$ ve azalan $\alpha_n = 1/n(s, a)$ ile 20 000 bölüm sonra $\max_s |V(s) - V^*(s)|$ ve politika uyumu ne olur?

<details>
<summary>Çözümler</summary>

**a)** (0,1)'in hiçbir eylemi tek adımda terminale ulaştıramaz, tüm eylemler $-0.04$ verir: $V_1(0,1) = -0.04$. İkinci adım, → için: 0.8 olasılıkla (0,2) ($-0.04 + 0.99 \cdot V_1(0,2)$, $V_1(0,2) = 0.792$), 0.1 ↑ yerinde kalır ($-0.04 + 0.99 \cdot (-0.04)$), 0.1 ↓ duvara çarpar, yine yerinde kalır. $Q_2 = 0.8(-0.04 + 0.784) + 0.2(-0.04 - 0.0396) = 0.595 - 0.016 = 0.579$. Hedefin değeri bir adımda bir hücre geriye yayılır; değer yinelemesi aslında "geriye doğru genişleyen bir dalga"dır.

**b)** S'den H'ye en kısa yol 5 adım (↑ ↑ → → →); ilk 4 adım −0.04, beşincisi +1: $V^*(S) = -0.04(1 + 0.99 + 0.99^2 + 0.99^3) + 0.99^4 = -0.1576 + 0.9606 = 0.8030$. (1,0) 4 adım uzakta: $-0.04(1 + 0.99 + 0.99^2) + 0.99^3 = -0.1188 + 0.9703 = 0.8515$.

**c)** Önce deterministik düşünün: (1,2)'den H'ye en kısa yol 2 adım (↑ sonra →), değeri $r + 0.99 \cdot 1$. $r = -2$ için bu $-1.01$, yani **en iyi ihtimalle bile** T'ye atlamanın $-1$'inden kötü. Deterministik ızgarada eşik $r + 0.99 = -1 \Rightarrow r = -1.99$ (betikle ölçüm: −1.99 ile −1.995 arası). Kaygan zeminde ↑ yolu ortalamada daha uzun ve T riski taşıdığı için eşik −1.65'e yükselir; ama → da artık kesin değildir: $r = -2$'de ölçülen $Q(1,2,\rightarrow) = -1.563$ (0.2 olasılıkla kayıp bir $-2$ daha ödenir), $Q(1,2,\uparrow) = -1.839$.

**d)** Ölçüm (ε = 0.2, bölüm başına en fazla 200 adım, tohum 0; terminal olmayan 9 hücre):

| $\alpha$ | $\max_s \lvert V(s) - V^*(s) \rvert$ | politika uyumu | yanlış hücre |
|---|---|---|---|
| sabit 0.1 | 0.159 | 8/9 | (2,2): ↑ yerine ← |
| $1/n(s,a)$ | 0.066 | 9/9 | — |

Sabit $\alpha$ ile Q değerleri son birkaç gözlemin ağırlıklı ortalamasıdır; kaygan zeminde her TD hedefi gürültülüdür ve değerler $V^*$ etrafında salınır. (2,2)'de $Q^*(\uparrow) = 0.606$ ile $Q^*(\leftarrow) = 0.594$ yalnızca 0.012 farklı olduğu için salınım argmax'ı kolayca çevirir. $1/n$ ile her (s, a) için hedeflerin gerçek ortalaması alınır (Robbins–Monro koşulları: $\sum \alpha = \infty$, $\sum \alpha^2 < \infty$), salınım söner. Ama hata yine 0 değildir: nadir ziyaret edilen hücreler (köşe (2,3) toplam 425 kez) ve ilk bölümlerdeki yanlış $\max_{a'} Q$ tahminleri kalıcı bir sapma bırakır. Sonuç tohuma bağlıdır; birkaç tohumla deneyin. Model biliniyorsa, bu notun VI'sı aynı sonucu 1 saniyede ve tam olarak verir.

</details>

## 9. Özet

- Model biliniyorsa Bellman denklemleri doğrudan çözülür: politika değerlendirme bir doğrusal sistemdir, değer yinelemesi bir büzülmenin sabit noktasıdır, politika yinelemesi sonlu adımda biter.
- Kaygan 3×4 ızgarada: $V^*(S) = 0.6976$, VI 38 yineleme, PI 4 adım, doğrusal sistemle fark $5 \times 10^{-11}$, Monte Carlo $0.6981 \pm 0.0033$.
- Hata oranı $\gamma = 0.99$ değil ~0.5: terminaller etkin iskontoyu küçültür. Bitmeyen dünyada (pozitif adım ödülü) yineleme 1 977'ye çıkar.
- Politika 8. yinelemede doğru, değer 38.'de; kontrol için değerin tam yakınsamasını beklemek gerekmez.
- Kayma riski politikayı değiştirir (tuzaktan uzak yol, duvara yaslanma); adım ödülü ise davranışı "hiç bitirme"den "tuzağa atla"ya kadar götürür. Ajan, verilen ödülü en iyiler.
