# Gizli Markov Modelini (HMM) Sıfırdan Yazmak: İleri Algoritma, Viterbi, İleri–Geri ile Sonsal Olasılıklar, Alt Taşma ve Baum–Welch

> **Bağlantılı olduğu dersler:** Ders 2 – Grid World ve durum/geçiş kavramı · Ek not 2026-12-05 (GMM ve EM), Ek not 2026-11-23 (Naive Bayes ve log-olasılık), Ek not 2026-12-20 (Değer ve politika yinelemesi, dinamik programlama), Ek not 2026-12-16 (RNN)
> **Seviye:** Orta · **Gereksinim:** Python 3.8+ ve NumPy (Bölüm 4'teki betik tek başına çalışır, ~25 saniye sürer, sürenin çoğu Baum–Welch'tir)

## 1. Neden Ayrı Bir Not?

Değer yinelemesi notunda ajan durumunu **görebiliyordu**. Gerçek hayattaki pek çok dizi probleminde ise durum gizlidir. Konuşmadaki fonem, cümledeki sözcük türü, bir kumarhanede hangi zarın kullanıldığı ya da bir müşterinin "kaybolmak üzere" olup olmadığı doğrudan görünmez. Görünen yalnızca bu gizli durumun ürettiği **gözlemlerdir**.

Gizli Markov Modeli (HMM) bu durumu en sade biçimde modeller. Üç temel soruya üç dinamik programlama algoritmasıyla cevap verir. Bu notta:

1. Bir gözlem dizisinin olasılığını $P(O)$, $N^T$ yolu tek tek toplamak yerine **ileri algoritmayla** $O(N^2T)$'de hesaplayıp 2187 yollu kaba kuvvetle $10^{-15}$ farkla doğrulayacağız,
2. En olası gizli durum dizisini **Viterbi** ile bulacağız ve her adımda en iyiyi seçen açgözlü yolun neden yanlış olduğunu elle göreceğiz (0.00864 vs **0.01344**),
3. **Hileli kumarhane** örneğinde 300 atıştan hileli zarı %83 doğrulukla yakalayacağız ("6 geldiyse hileli" kuralı %71),
4. Ölçeklemesiz ileri algoritmanın T = 500'de $P(O) = 0$ verdiğini, ölçekli sürümün ise $\log P(O) = -875.31$'i sorunsuz hesapladığını göreceğiz,
5. Her adımda en olası durumu seçen **sonsal-argmax** yolunun olasılığı **sıfır** olan, yani imkânsız bir yol üretebileceğini göstereceğiz,
6. Parametreleri bilmeden yalnızca gözlemlerden **Baum–Welch** (HMM için EM) ile öğreneceğiz ve yerel optimumları göreceğiz.

## 2. Teori

### 2.1 Model

$N$ gizli durum ve $M$ gözlem sembolü olsun. Bir HMM üç parçayla tanımlanır:

- **Başlangıç dağılımı** $\pi_i = P(s_1 = i)$,
- **Geçiş matrisi** $A_{ij} = P(s_{t+1} = j \mid s_t = i)$ (her satırın toplamı 1),
- **Yayım (emisyon) matrisi** $B_{ik} = P(o_t = k \mid s_t = i)$.

İki varsayım vardır: (i) **Markov**: $s_{t+1}$ yalnızca $s_t$'ye bağlıdır, (ii) **çıktı bağımsızlığı**: $o_t$ yalnızca $s_t$'ye bağlıdır. Böylece bir yolun ve gözlemlerin ortak olasılığı çarpıma ayrılır:

$$
P(O, S) = \pi_{s_1} B_{s_1 o_1} \prod_{t=2}^{T} A_{s_{t-1} s_t} B_{s_t o_t}.
$$

### 2.2 Üç problem

| Soru | Formül | Algoritma |
|---|---|---|
| Değerlendirme: bu dizi ne kadar olası? | $P(O) = \sum_S P(O, S)$ | İleri algoritma |
| Kod çözme: en olası gizli yol hangisi? | $\arg\max_S P(O, S)$ | Viterbi |
| Öğrenme: $\pi, A, B$ nedir? | $\arg\max_\theta P(O \mid \theta)$ | Baum–Welch (EM) |

Toplam $N^T$ yol vardır ($N = 2$, $T = 100$ için $10^{30}$). Kaba kuvvet imkânsızdır, ama Markov varsayımı ortak alt problemleri paylaşmamıza izin verir.

### 2.3 İleri algoritma

$\alpha_t(j) = P(o_1, \dots, o_t,\ s_t = j)$ tanımlayalım. $t$ anında $j$'de olmanın tüm yolları, $t-1$'de bir $i$'den gelir:

$$
\alpha_1(j) = \pi_j B_{j o_1}, \qquad \alpha_t(j) = \Big(\sum_i \alpha_{t-1}(i) A_{ij}\Big) B_{j o_t}, \qquad P(O) = \sum_j \alpha_T(j).
$$

Matris biçiminde tek satır yeter: `alpha = (alpha @ A) * B[:, o_t]`. Maliyet $O(N^2 T)$'dir.

### 2.4 Viterbi

İleri algoritmadaki **toplamı maksimumla** değiştirirsek $\delta_t(j)$ = $t$'de $j$'de biten en iyi yolun olasılığı elde edilir:

$$
\delta_t(j) = \max_i \big(\delta_{t-1}(i) A_{ij}\big) B_{j o_t}, \qquad \psi_t(j) = \arg\max_i \delta_{t-1}(i) A_{ij}.
$$

Sonda $\arg\max_j \delta_T(j)$'den başlayıp $\psi$ işaretçileriyle **geriye doğru** yürüyerek yolu kurarız. Bu, değer yinelemesindeki Bellman optimallik denkleminin "en iyi yol" versiyonudur. Pratikte çarpımlar yerine log-olasılıkların **toplamıyla** çalışılır.

### 2.5 Geri algoritma ve sonsal olasılıklar

$\beta_t(i) = P(o_{t+1}, \dots, o_T \mid s_t = i)$ sondan geriye hesaplanır:

$$
\beta_T(i) = 1, \qquad \beta_t(i) = \sum_j A_{ij} B_{j o_{t+1}} \beta_{t+1}(j).
$$

Geçmiş ($\alpha$) ve gelecek ($\beta$) birleşince her adımın **sonsal** (posterior) durum olasılığı çıkar:

$$
\gamma_t(i) = P(s_t = i \mid O) = \frac{\alpha_t(i)\,\beta_t(i)}{P(O)}.
$$

Dikkat: $\gamma$'nın her adımda argmax'ını almak "adım adım en çok doğru durum" sayısını maksimize eder, Viterbi ise "**bütün yolun** doğru olma" olasılığını. İkisi farklı yollar verebilir (Bölüm 5.5).

### 2.6 Alt taşma ve ölçekleme

$\alpha_t$ her adımda $1$'den küçük sayılarla çarpılır ve üstel hızla küçülür. `float64` yaklaşık $10^{-308}$'in altını (denormal sayılarla $10^{-324}$'e kadar) temsil edemez. Çözüm: her adımda $\alpha_t$'yi toplamı $c_t$'ye bölmek ($\hat\alpha_t = \alpha_t / c_t$). O zaman

$$
P(O) = \prod_t c_t \quad\Longrightarrow\quad \log P(O) = \sum_t \log c_t.
$$

Aynı $c_t$'lerle $\beta$'yı da ölçeklersek $\gamma_t = \hat\alpha_t \hat\beta_t$ olur ve ayrıca $P(O)$'ya bölmeye gerek kalmaz. Viterbi'de ise toplam olmadığı için doğrudan log uzayında çalışmak yeterlidir.

### 2.7 Baum–Welch (EM)

Gizli durumlar bilinseydi parametreleri sayarak bulurduk: "$i$'den $j$'ye kaç geçiş oldu / $i$'de kaç kez bulunuldu". Bilmediğimiz için **beklenen sayımları** kullanırız. GMM notundaki EM'in aynısıdır:

- **E adımı:** $\gamma_t(i)$ ve ardışık iki durumun sonsal olasılığı
  $\xi_t(i, j) = P(s_t = i, s_{t+1} = j \mid O) = \dfrac{\alpha_t(i) A_{ij} B_{j o_{t+1}} \beta_{t+1}(j)}{P(O)}$.
- **M adımı:**
  $\pi_i = \gamma_1(i)$, $\quad A_{ij} = \dfrac{\sum_t \xi_t(i,j)}{\sum_t \gamma_t(i)}$, $\quad B_{ik} = \dfrac{\sum_{t:\,o_t = k} \gamma_t(i)}{\sum_t \gamma_t(i)}$.

Her yineleme log-olabilirliği **azaltmaz**, ama yalnızca yerel bir maksimuma yakınsar. Durumların etiketleri de keyfidir ("durum 0" hileli de çıkabilir, adil de).

## 3. Elle Bir Örnek

İki gizli hava durumu: **Y**ağmurlu ve **G**üneşli. Arkadaşımızın her gün yaptığı tek etkinliği görüyoruz: Yürüyüş, Alışveriş, Temizlik.

$$
\pi = (0.6,\ 0.4), \qquad
A = \begin{pmatrix} 0.7 & 0.3 \\ 0.4 & 0.6 \end{pmatrix}, \qquad
B = \begin{pmatrix} 0.1 & 0.4 & 0.5 \\ 0.6 & 0.3 & 0.1 \end{pmatrix}
$$

(satırlar Y, G; $B$'nin sütunları Yürüyüş, Alışveriş, Temizlik). Gözlem: **Yürüyüş, Alışveriş, Temizlik**.

**İleri algoritma.**

| $t$ | $\alpha_t(Y)$ | $\alpha_t(G)$ |
|---|---|---|
| 1 | $0.6 \cdot 0.1 = 0.06$ | $0.4 \cdot 0.6 = 0.24$ |
| 2 | $(0.06\cdot0.7 + 0.24\cdot0.4)\cdot 0.4 = 0.138 \cdot 0.4 = 0.0552$ | $(0.06\cdot0.3 + 0.24\cdot0.6)\cdot 0.3 = 0.162\cdot0.3 = 0.0486$ |
| 3 | $(0.0552\cdot0.7 + 0.0486\cdot0.4)\cdot0.5 = 0.02904$ | $(0.0552\cdot0.3 + 0.0486\cdot0.6)\cdot0.1 = 0.004572$ |

$P(O) = 0.02904 + 0.004572 = \mathbf{0.033612}$. 8 yolun tamamını toplayan kaba kuvvet de aynı sayıyı verir.

**Viterbi.** Toplamların yerine maksimum alıyoruz (parantez içinde nereden gelindiği):

| $t$ | $\delta_t(Y)$ | $\delta_t(G)$ |
|---|---|---|
| 1 | 0.06 | 0.24 |
| 2 | $\max(0.042,\ \mathbf{0.096})\cdot0.4 = 0.0384$ (G'den) | $\max(0.018,\ \mathbf{0.144})\cdot0.3 = 0.0432$ (G'den) |
| 3 | $\max(\mathbf{0.02688},\ 0.01728)\cdot0.5 = \mathbf{0.01344}$ (Y'den) | $\max(0.01152,\ \mathbf{0.02592})\cdot0.1 = 0.002592$ (G'den) |

En büyük son değer $\delta_3(Y) = 0.01344$. Geriye yürürsek: $t=3$ Y ← $t=2$ Y ← $t=1$ G, yani yol **G, Y, Y**.

**Açgözlü tuzak.** $t = 2$'de $\delta_2(G) = 0.0432 > \delta_2(Y) = 0.0384$. Her adımda o anki en iyi durumu seçen biri **G, G, Y** yoluna gider: $0.24 \cdot 0.6 \cdot 0.3 \cdot 0.4 \cdot 0.5 = 0.00864$. Bu, Viterbi yolundan %36 daha az olasıdır. Viterbi $t = 2$'de **her iki** duruma giden en iyi yolu sakladığı için, Temizlik gözlemi gelince Y'den devam eden yolun daha iyi olduğunu fark edebildi.

**Sonsal olasılıklar** (kodla): $P(s_t = Y \mid O) = 0.232,\ 0.624,\ 0.864$. Bu örnekte sonsal-argmax da G, Y, Y verir.

## 4. Kod

```python
import numpy as np
from itertools import product
import time
t0 = time.time()
np.set_printoptions(precision=4, suppress=True)

# ---------- Temel algoritmalar ----------
def ileri(pi, A, B, obs):
    """Ölçeklenmiş ileri algoritma: alpha_hat ve log P(O)."""
    T, N = len(obs), len(pi)
    al = np.zeros((T, N)); c = np.zeros(T)
    a = pi * B[:, obs[0]]
    c[0] = a.sum(); al[0] = a / c[0]
    for t in range(1, T):
        a = (al[t-1] @ A) * B[:, obs[t]]
        c[t] = a.sum(); al[t] = a / c[t]
    return al, c, np.log(c).sum()

def geri(A, B, obs, c):
    T, N = len(obs), A.shape[0]
    be = np.zeros((T, N)); be[-1] = 1.0
    for t in range(T-2, -1, -1):
        be[t] = (A @ (B[:, obs[t+1]] * be[t+1])) / c[t+1]
    return be

def viterbi(pi, A, B, obs):
    T, N = len(obs), len(pi)
    with np.errstate(divide="ignore"):
        lA, lB, lpi = np.log(A), np.log(B), np.log(pi)
    d = lpi + lB[:, obs[0]]; geri_ok = np.zeros((T, N), int)
    for t in range(1, T):
        s = d[:, None] + lA            # s[i,j]: i'den j'ye
        geri_ok[t] = s.argmax(0)
        d = s.max(0) + lB[:, obs[t]]
    yol = [int(d.argmax())]
    for t in range(T-1, 0, -1):
        yol.append(int(geri_ok[t, yol[-1]]))
    return yol[::-1], d.max()

def kaba_kuvvet(pi, A, B, obs):
    N = len(pi); top = 0.0; en = (None, -1)
    for yol in product(range(N), repeat=len(obs)):
        p = pi[yol[0]] * B[yol[0], obs[0]]
        for t in range(1, len(obs)):
            p *= A[yol[t-1], yol[t]] * B[yol[t], obs[t]]
        top += p
        if p > en[1]: en = (yol, p)
    return top, en

# ---------- 1) Elle örnek: hava durumu ----------
print("=== 1) Elle örnek: Yağmurlu(0)/Güneşli(1), gözlem: Yürüyüş(0) Alışveriş(1) Temizlik(2) ===")
pi = np.array([0.6, 0.4])
A  = np.array([[0.7, 0.3], [0.4, 0.6]])
B  = np.array([[0.1, 0.4, 0.5], [0.6, 0.3, 0.1]])
obs = [0, 1, 2]
# ölçeksiz ileri tablosu
a = pi * B[:, obs[0]]; print("alpha_1 =", a)
for t in range(1, 3):
    a = (a @ A) * B[:, obs[t]]; print(f"alpha_{t+1} =", a)
print("P(O) ileri =", a.sum())
top, (yol, p) = kaba_kuvvet(pi, A, B, obs)
print("P(O) kaba kuvvet (8 yol) =", top, " en olası yol:", yol, "p =", p)
vy, vlp = viterbi(pi, A, B, obs)
print("Viterbi yolu:", vy, "p =", np.exp(vlp))
al, c, lp = ileri(pi, A, B, obs); be = geri(A, B, obs, c)
gamma = al * be; print("sonsal P(durum|O):\n", gamma, "\nsatır toplamları:", gamma.sum(1))

# ---------- 2) Rastgele küçük HMM'lerde kaba kuvvet kontrolü ----------
rng = np.random.default_rng(0)
mx1 = mx2 = 0.0; esit = 0
for _ in range(50):
    N, M, T = 3, 4, 7
    pi_ = rng.dirichlet(np.ones(N)); A_ = rng.dirichlet(np.ones(N), N); B_ = rng.dirichlet(np.ones(M), N)
    o = list(rng.integers(0, M, T))
    top, (yol, p) = kaba_kuvvet(pi_, A_, B_, o)
    _, _, lp = ileri(pi_, A_, B_, o); vy, vlp = viterbi(pi_, A_, B_, o)
    mx1 = max(mx1, abs(np.exp(lp) - top) / top); mx2 = max(mx2, abs(np.exp(vlp) - p) / p)
    esit += (tuple(vy) == yol)
print(f"\n=== 2) 50 rastgele HMM (N=3, T=7, 3^7=2187 yol): ileri göreli fark maks {mx1:.1e}, Viterbi olasılık farkı maks {mx2:.1e}, yol eşleşmesi {esit}/50")

# ---------- 3) Hileli kumarhane ----------
print("\n=== 3) Hileli kumarhane: Adil(0) / Hileli(1) zar ===")
piC = np.array([0.5, 0.5])
AC = np.array([[0.95, 0.05], [0.10, 0.90]])
BC = np.array([np.ones(6)/6, [0.1]*5 + [0.5]])
def uret(T, rng):
    s = np.zeros(T, int); o = np.zeros(T, int)
    s[0] = rng.choice(2, p=piC)
    for t in range(T):
        if t: s[t] = rng.choice(2, p=AC[s[t-1]])
        o[t] = rng.choice(6, p=BC[s[t]])
    return s, o
rng = np.random.default_rng(1)
S, O = uret(300, rng)
print("hileli zarda geçen adım oranı:", S.mean())
print("ilk 60 atış :", "".join(str(x+1) for x in O[:60]))
print("gerçek      :", "".join("H" if x else "." for x in S[:60]))
vy, _ = viterbi(piC, AC, BC, O); vy = np.array(vy)
al, c, lp = ileri(piC, AC, BC, O); be = geri(AC, BC, O, c); g = al * be
post = g.argmax(1)
print("Viterbi     :", "".join("H" if x else "." for x in vy[:60]))
print(f"doğruluk  Viterbi {np.mean(vy==S):.3f}  sonsal-argmax {np.mean(post==S):.3f}  hep 'adil' {np.mean(S==0):.3f}")
# saf frekans tabanlı: 6 ise hileli de
naive = (O == 5).astype(int)
print(f"saf kural ('6 geldiyse hileli') {np.mean(naive==S):.3f}")
print("log P(O) =", lp)

# ---------- 4) Taşma (underflow) ----------
print("\n=== 4) Ölçeksiz ileri algoritmada alt taşma ===")
def ileri_olceksiz(pi, A, B, obs):
    a = pi * B[:, obs[0]]
    for t in range(1, len(obs)): a = (a @ A) * B[:, obs[t]]
    return a.sum()
for T in [100, 300, 400, 500, 1000]:
    S2, O2 = uret(T, np.random.default_rng(T))
    print(f"T={T:5d}: ölçeksiz P(O)={ileri_olceksiz(piC, AC, BC, O2):.3e}  ölçekli log P(O)={ileri(piC, AC, BC, O2)[2]:.2f}")

# ---------- 5) Viterbi vs sonsal-argmax: geçersiz yol ----------
print("\n=== 5) Sonsal-argmax yolunun geçersiz olabilmesi ===")
# durumlar: 0=a, 1=d (t=1'de), 2=b, 3=c, 4=e (t=2'de). İzinli geçişler: a->b, d->c, d->e
piZ = np.array([0.4, 0.6, 0, 0, 0])
AZ = np.array([[0, 0, 1.0, 0, 0], [0, 0, 0, 0.5, 0.5],
               [0, 0, 1.0, 0, 0], [0, 0, 0, 1.0, 0], [0, 0, 0, 0, 1.0]])
BZ = np.ones((5, 1))           # bilgi taşımayan tek sembol
OZ = [0, 0]
ad = "adbce"
vy, vlp = viterbi(piZ, AZ, BZ, OZ)
al, c, _ = ileri(piZ, AZ, BZ, OZ); be = geri(AZ, BZ, OZ, c); g = al * be
pa = [int(i) for i in g.argmax(1)]
def yol_olas(yol):
    p = piZ[yol[0]] * BZ[yol[0], OZ[0]]
    for t in range(1, len(yol)): p *= AZ[yol[t-1], yol[t]] * BZ[yol[t], OZ[t]]
    return p
print("P(durum|O) (sütunlar a d b c e):\n", g)
print("Viterbi yolu      :", [ad[i] for i in vy], " P =", yol_olas(vy))
print("sonsal-argmax yolu:", [ad[i] for i in pa], " P =", yol_olas(pa))
print("beklenen doğru durum sayısı: Viterbi", g[np.arange(2), vy].sum().round(3), " sonsal", g.max(1).sum().round(3))

# ---------- 6) Baum-Welch ----------
print("\n=== 6) Baum–Welch (EM) ile parametre öğrenme ===")
def baum_welch(obs_list, N, M, it, rng):
    pi = rng.dirichlet(np.ones(N)); A = rng.dirichlet(np.ones(N)*5, N); B = rng.dirichlet(np.ones(M)*5, N)
    gecmis = []
    for _ in range(it):
        pi_n = np.zeros(N); A_n = np.zeros((N, N)); B_n = np.zeros((N, M)); LL = 0
        for obs in obs_list:
            al, c, lp = ileri(pi, A, B, obs); be = geri(A, B, obs, c); LL += lp
            g = al * be
            xi = al[:-1, :, None] * A[None] * (B[:, obs[1:]].T * be[1:])[:, None, :] / c[1:, None, None]
            pi_n += g[0]; A_n += xi.sum(0)
            for k in range(M): B_n[:, k] += g[np.array(obs) == k].sum(0)
        gecmis.append(LL)
        pi = pi_n / pi_n.sum(); A = A_n / A_n.sum(1, keepdims=True); B = B_n / B_n.sum(1, keepdims=True)
    return pi, A, B, gecmis
rng = np.random.default_rng(2)
veri = [uret(500, rng)[1] for _ in range(20)]
gercek_LL = sum(ileri(piC, AC, BC, o)[2] for o in veri)
en = None
for tohum in range(5):
    p_, A_, B_, h = baum_welch(veri, 2, 6, 150, np.random.default_rng(100 + tohum))
    azalan = any(h[i+1] < h[i] - 1e-6 for i in range(len(h)-1))
    print(f"tohum {tohum}: LL {h[0]:.1f} -> {h[-1]:.1f}  (azalma var mı: {azalan})")
    if en is None or h[-1] > en[3][-1]: en = (p_, A_, B_, h)
p_, A_, B_, h = en
k = np.argsort(B_[:, 5])  # 6 olasılığı küçük olan = adil
print("gerçek parametrelerde LL:", round(gercek_LL, 1))
print("öğrenilen A:\n", A_[np.ix_(k, k)])
print("öğrenilen B (satır: adil, hileli):\n", B_[k])

print(f"\nsüre: {time.time()-t0:.1f} s")
```

## 5. Sonuçlar

### 5.1 İleri algoritma ve Viterbi = kaba kuvvet

50 rastgele HMM'de ($N = 3$, $M = 4$, $T = 7$, her birinde $3^7 = 2187$ yol):

- ileri algoritma ile kaba kuvvet toplamı arasındaki en büyük göreli fark **5.7e-15**,
- Viterbi olasılığı ile kaba kuvvet maksimumu arasındaki en büyük fark **3.3e-15**,
- Viterbi yolu 50/50 durumda kaba kuvvetin bulduğu yolla aynı.

İleri algoritma $3^2 \cdot 7 = 63$ işlemle, kaba kuvvet ise $2187 \cdot 7 \approx 15\,000$ işlemle aynı sonuca ulaşıyor. $T = 100$'de oran $10^{45}$'e çıkar.

### 5.2 Hileli kumarhane (300 atış)

Kumarhane adil zar (her yüz 1/6) ile hileli zar (6 gelme olasılığı 0.5, diğerleri 0.1) arasında gizlice geçiş yapıyor: adilden hileliye 0.05, hileliden adile 0.10. Yani ortalama 20 atış adil, 10 atış hileli zarla oynanıyor. Sıralı üretilen 300 atışın %35.3'ü hileli zarla:

```
ilk 60 atış : 665516655336636266416245555163152463316622112213453432316255
gerçek      : HHHHHHHHHHHHHHHHHH....................................HHHHHH
Viterbi     : HHHHHHHHHHHHHHHHHH..........................................
```

| Yöntem | Doğruluk |
|---|---|
| Hep "adil" de | 0.647 |
| "6 geldiyse hileli" kuralı | 0.713 |
| Viterbi | **0.830** |
| Sonsal-argmax ($\gamma$) | **0.840** |

Saf kural her atışa ayrı ayrı bakar ve hileli dönemdeki 1–5'leri kaçırır, adil dönemdeki 6'larda da yanlış alarm verir. HMM ise **komşu atışlardan güç toplar**: tek bir 6 bir şey söylemez, ama art arda gelen 6'lar dönemi ele verir. Başlangıçtaki 18 atışlık hileli blok kusursuz yakalanıyor. 55. atıştan sonraki 6 atışlık blok ise Viterbi'nin "geçiş pahalıdır" eğilimi yüzünden kaçıyor: kısa bir dönem için iki geçişin bedeli ($0.05 \cdot 0.10$), birkaç 6'nın kanıtından ağır basıyor. Beklendiği gibi adım adım doğrulukta sonsal-argmax (0.840) Viterbi'yi (0.830) az farkla geçiyor, çünkü tam olarak bu ölçütü maksimize ediyor.

### 5.3 Alt taşma

| T | Ölçeksiz $P(O)$ | Ölçekli $\log P(O)$ |
|---|---|---|
| 100 | 6.220e-73 | −166.26 |
| 300 | 7.711e-235 | −539.06 |
| 400 | 8.614e-310 (denormal, hassasiyet kaybı) | −711.65 |
| 500 | **0.000e+00** | −875.31 |
| 1000 | **0.000e+00** | −1758.17 |

Her atış log-olasılığı yaklaşık 1.75 nat azaltıyor. Ölçeksiz sürüm 400 atışta `float64`'ün normal aralığından çıkıyor, 500'de tam sıfıra düşüyor. Sıfır olasılıkla iki modeli karşılaştıramaz, Baum–Welch'te bölme yapamazsınız (`0/0 = nan`). Ölçekli sürüm $T$'den bağımsız olarak çalışıyor. Bu, Naive Bayes notundaki log-olasılık hilesinin dizi versiyonudur.

### 5.4 Elle örneğin kodla kontrolü

Betik Bölüm 3'teki tabloları aynen üretiyor: $\alpha_3 = (0.029, 0.0046)$, $P(O) = 0.033612$, Viterbi yolu `[1, 0, 0]` = G, Y, Y ve olasılığı 0.01344. Sonsal matrisin her satırı 1'e toplanıyor.

### 5.5 Sonsal-argmax imkânsız bir yol verebilir

Beş durumlu küçük bir model: $t = 1$'de $a$ (0.4) ya da $d$ (0.6). İzinli geçişler yalnızca $a \to b$, $d \to c$ ve $d \to e$ (son ikisi 0.5'er). Gözlem bilgi taşımıyor. Yolların olasılığı: $(a, b) = 0.4$, $(d, c) = 0.3$, $(d, e) = 0.3$.

| | $a$ | $d$ | $b$ | $c$ | $e$ |
|---|---|---|---|---|---|
| $t = 1$ | 0.4 | **0.6** | | | |
| $t = 2$ | | | **0.4** | 0.3 | 0.3 |

- **Sonsal-argmax:** $t=1$'de $d$, $t=2$'de $b$, yani $(d, b)$. Ama $d \to b$ geçişi **yok**: $P = 0.0$.
- **Viterbi:** $(a, b)$, $P = 0.4$.

Beklenen doğru durum sayısında sonsal-argmax kazanıyor (1.0 vs 0.8), ama ortaya çıkan dizi modelin kendi kurallarına göre imkânsız. Konuşma tanımada bu, var olmayan bir sözcüğün harflerini birleştirmek demektir. **Tutarlı bir dizi** gerekiyorsa (sözcük türü etiketleme, gen bulma, konuşma tanıma) Viterbi, **her adım için ayrı bir güven** gerekiyorsa (örneğin "şu an hileli zar olasılığı %80") $\gamma$ kullanılır.

### 5.6 Baum–Welch: parametreleri gözlemden öğrenmek

Her biri 500 atışlık 20 dizi (toplam 10 000 atış) üretip parametreleri hiç vermeden, 5 farklı rastgele başlangıçla 150'şer EM yinelemesi çalıştırdık:

| Tohum | Başlangıç LL | Son LL |
|---|---|---|
| 0 | −18794.2 | **−17438.5** |
| 1 | −18387.8 | −17441.8 |
| 2 | −18308.0 | −17556.9 |
| 3 | −18502.2 | −17556.7 |
| 4 | −18160.0 | −17475.2 |

Gerçek parametrelerdeki LL: **−17444.7**.

- Hiçbir çalıştırmada log-olabilirlik bir yinelemede bile **azalmadı** (EM'in garantisi).
- Tohum 2 ve 3, en iyiden ~118 nat geride bir **yerel optimumda** takıldı. Tek başlangıçla yetinmek tehlikelidir.
- En iyi çözümün LL'si gerçek parametrelerinkinden biraz **yüksek** (−17438.5 > −17444.7). Bu bir hata değil: EM bu belirli veriye en uygun parametreleri buluyor, gerçek parametreler ise ortalamada en iyidir. Fark küçük olduğu için aşırı öğrenme önemsiz.

En iyi çalıştırmanın öğrendiği parametreler (durumlar 6 olasılığına göre sıralandı, çünkü EM etiketleri keyfi verir):

$$
\hat A = \begin{pmatrix} 0.955 & 0.045 \\ 0.083 & 0.917 \end{pmatrix} \ \text{(gerçek: } 0.95/0.05,\ 0.10/0.90),
$$

$$
\hat B_{\text{hileli}} = (0.089,\ 0.109,\ 0.108,\ 0.120,\ 0.105,\ \mathbf{0.468}) \ \text{(gerçek: } 0.1 \times 5,\ 0.5).
$$

Adil zarın yayımları 0.156–0.177 arasında (gerçek 0.167). Hiçbir etiket görmeden, yalnızca 10 000 zar atışından kumarhanenin hilesini neredeyse tam olarak geri çıkardık.

## 6. Kütüphanelerde Karşılığı

```python
# pip install hmmlearn
import numpy as np
from hmmlearn import hmm

model = hmm.CategoricalHMM(n_components=2, n_iter=150, random_state=0)
X = np.concatenate(veri).reshape(-1, 1)          # tüm dizileri alt alta koy
lengths = [len(o) for o in veri]                 # her dizinin uzunluğu
model.fit(X, lengths)                            # Baum–Welch
model.startprob_, model.transmat_, model.emissionprob_
logp = model.score(X, lengths)                   # ileri algoritma, log P(O)
logp_yol, yol = model.decode(O.reshape(-1, 1), algorithm="viterbi")
gamma = model.predict_proba(O.reshape(-1, 1))    # ileri–geri, P(s_t | O)
```

- `hmmlearn`'de ayrık gözlemler için sınıf `CategoricalHMM`'dir. Eski sürümlerdeki `MultinomialHMM` 0.3'ten itibaren başka bir şey (çok terimli sayım) anlamına geliyor.
- Sürekli gözlemler için `GaussianHMM` (her durumda bir Gauss) ve `GMMHMM` (her durumda bir GMM) vardır. Bu, GMM notundaki modelin zamana yayılmış hâlidir.
- Birden çok dizi `lengths` ile verilmezse kütüphane hepsini tek uzun dizi sanar ve dizilerin sınırında sahte geçişler sayar.
- `n_init` yoktur. Yerel optimum için farklı `random_state` değerleriyle birkaç kez fit edip en yüksek `score`'u seçin.
- Sözcük türü etiketleme gibi işlerde modern yöntemler **CRF** ve sinir ağlarıdır (BiLSTM-CRF, Transformer). Bunların çözümleme katmanı da Viterbi'nin ta kendisidir.

## 7. Sık Yapılan Hatalar

1. **Olasılıkları log'a almadan çarpmak.** Bölüm 5.3: 500 atışta $P(O) = 0$. İleri/geri algoritmada ölçekleme, Viterbi'de log toplamı kullanın.
2. **Log uzayında ileri algoritmayı `max` ile yazmak.** İleri algoritmada toplam gerekir: $\log\sum e^{x}$ (`scipy.special.logsumexp`). `max` yazarsanız farkında olmadan Viterbi skorunu hesaplarsınız.
3. **Sıfır olasılıkların log'unu sorun sanmak.** $\log 0 = -\infty$ Viterbi'de yasak geçişleri doğru biçimde dışlar. NumPy uyarısını `np.errstate` ile susturun, ama $-\infty - (-\infty) = \text{nan}$ üreten çıkarmalara dikkat edin.
4. **Her adımın argmax'ını Viterbi yolu sanmak.** Bölüm 5.5: imkânsız bir yol çıkabilir. Hangi ölçütü istediğinize göre seçin.
5. **Açgözlü kod çözme.** Bölüm 3: o anki en iyi durumu seçmek 0.00864'lük yolu, Viterbi ise 0.01344'lük yolu bulur.
6. **Baum–Welch'i tek başlangıçla çalıştırmak** ve **simetrik başlatmak.** Tüm durumlar aynı başlatılırsa EM onları asla ayıramaz (ağırlık başlatma notundaki simetri sorununun aynısı). Rastgele ve birden çok başlangıç kullanın.
7. **Öğrenilen durumlara anlam yüklerken etiket değişimini unutmak.** "Durum 0" bir çalıştırmada adil, diğerinde hileli olabilir. Yayım olasılıklarına bakarak eşleştirin.
8. **Gerçek veride Markov varsayımını sorgulamamak.** HMM'de bir durumda kalma süresi zorunlu olarak geometrik dağılır ($P(\text{süre} = d) = A_{ii}^{d-1}(1 - A_{ii})$). Süreler çok düzenliyse (her zaman tam 10 atış gibi) model bunu yakalayamaz.

## 8. Alıştırma

**Soru.** Bölüm 3'teki hava durumu modelini kullanın. Gözlem dizisi **Temizlik, Temizlik** olsun.
(a) İleri algoritmayla $P(O)$'yu hesaplayın.
(b) Viterbi ile en olası gizli yolu ve olasılığını bulun.
(c) Geri algoritmayla $P(s_1 = Y \mid O)$'yu hesaplayın.
(d) Hileli kumarhanede adil zarda ortalama kaç atış kalınır? Bu ortalamayı 40'a çıkarmak için $A$'nın hangi elemanını kaç yapmalısınız?

**Çözüm.**

(a) $\alpha_1 = (0.6 \cdot 0.5,\ 0.4 \cdot 0.1) = (0.3,\ 0.04)$.
$\alpha_2(Y) = (0.3 \cdot 0.7 + 0.04 \cdot 0.4) \cdot 0.5 = 0.226 \cdot 0.5 = 0.113$,
$\alpha_2(G) = (0.3 \cdot 0.3 + 0.04 \cdot 0.6) \cdot 0.1 = 0.114 \cdot 0.1 = 0.0114$.
$P(O) = 0.113 + 0.0114 = \mathbf{0.1244}$.

(b) $\delta_2(Y) = \max(0.21,\ 0.016) \cdot 0.5 = 0.105$ (Y'den), $\delta_2(G) = \max(0.09,\ 0.024) \cdot 0.1 = 0.009$ (Y'den). En iyi yol **Y, Y**, olasılığı **0.105**. Bu tek yol $P(O)$'nun %84'ünü oluşturuyor.

(c) $\beta_2 = (1, 1)$, $\beta_1(Y) = 0.7 \cdot 0.5 + 0.3 \cdot 0.1 = 0.38$, $\beta_1(G) = 0.4 \cdot 0.5 + 0.6 \cdot 0.1 = 0.26$.
$P(s_1 = Y \mid O) = \dfrac{0.3 \cdot 0.38}{0.1244} = \dfrac{0.114}{0.1244} = \mathbf{0.916}$. (Kontrol: $\gamma_1(G) = 0.04 \cdot 0.26 / 0.1244 = 0.084$, toplam 1.) Betikteki `ileri` ve `geri` fonksiyonları `[[0.9164, 0.0836], [0.9084, 0.0916]]` verir.

(d) Bir durumda kalma süresi geometrik dağılır: ortalama $1 / (1 - A_{ii})$. Adil zarda $1 / 0.05 = 20$ atış. 40 için $1 - A_{00} = 1/40$, yani $A_{00} = 0.975$ ve $A_{01} = 0.025$ olmalı.

**Ek deneme:** Betikte `AC`'yi `[[0.99, 0.01], [0.02, 0.98]]` yapıp (dönemler uzar) Viterbi ve "6 geldiyse hileli" kuralının doğruluklarını yeniden karşılaştırın. Sonra hileli zarın 6 olasılığını 0.5'ten 0.25'e indirin. Hangi durumda HMM'in saf kurala üstünlüğü artıyor, neden?
