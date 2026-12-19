# Word2Vec'i Sıfırdan Yazmak: Skip-Gram, Negatif Örnekleme, Kaydırılmış PMI ve Vektör Analojileri

> **Bağlantılı olduğu dersler:** Ders 3 – Derin Öğrenme Mimarileri (Transformer'daki gömme katmanı) · Ders 6 – Yapay Sinir Ağları · Ek not 2026-11-28 (Dikkat Mekanizması), Ek not 2026-12-18 (Softmax ve Çapraz Entropi), Ek not 2026-12-04 (Lojistik Regresyon)
> **Seviye:** Orta · **Gereksinim:** Python 3.8+ ve NumPy (Bölüm 4'teki betik tek başına çalışır, ~20 saniye sürer)

## 1. Neden Ayrı Bir Not?

Dikkat mekanizması (2026-11-28), RNN (2026-12-16) ve LSTM (2026-12-17) notlarında girdileri hep hazır vektörler olarak aldık. Gerçek metinde ise girdi bir **kelime kimliğidir** (sözlükteki sıra numarası). Bu kimliği anlamlı bir vektöre çevirmenin en sade ve en çok öğretici yolu Word2Vec'tir. Bu not:

1. Skip-gram modelini ve tam softmax'ın neden pahalı olduğunu,
2. **Negatif örneklemeli skip-gram (SGNS)** kaybını, gradyanlarını ve elle bir adımı,
3. Kütüphanesiz, vektörleştirilmiş bir SGNS eğitimini (gradyan kontrolü $4.4 \times 10^{-10}$),
4. Yapısı bilinen yapay bir derlemde "kral − adam + kadın ≈ kraliçe" analojisinin **neden** çalıştığını (72/72 doğru),
5. SGNS'nin aslında **kaydırılmış PMI matrisini** çarpanlarına ayırdığını (ölçülen korelasyon 0.97),
6. Negatif örnek olmadan tüm vektörlerin tek bir yöne çöktüğünü (ortalama kosinüs 0.999)

gösteriyor.

## 2. Tanımlar

### 2.1 Dağılımsal hipotez ve iki gömme matrisi

"Bir kelimeyi, yanında bulunduğu kelimelerden tanırsın." Tek-sıcak (one-hot) gösterimde her kelime çifti birbirine eşit uzaklıktadır; "kral" ile "kraliçe" arasında "kral" ile "ödev" arasındakinden fazla benzerlik yoktur. Word2Vec her kelimeye $d$ boyutlu **iki** vektör atar:

- $v_w$: kelime **merkez** (girdi) olduğunda kullanılan vektör (matris `Vin`, $V \times d$),
- $u_w$: kelime **bağlam** (çıktı) olduğunda kullanılan vektör (matris `Uout`, $V \times d$).

Bir gömme katmanı (`nn.Embedding`), tek-sıcak vektörle `Vin` çarpımının, yani satır seçmenin verimli yazımıdır.

### 2.2 Skip-gram ve tam softmax

Metindeki her merkez kelime $c$ ve ona en fazla $m$ uzaklıktaki her bağlam kelimesi $o$ için bir $(c, o)$ çifti oluşur. Skip-gram, merkezden bağlamı tahmin eder:

$$
p(o \mid c) = \frac{\exp(u_o^\top v_c)}{\sum_{w=1}^{V} \exp(u_w^\top v_c)}, \qquad L = -\log p(o \mid c).
$$

Bu, 2026-12-18 notundaki softmax + çapraz entropinin ta kendisidir (logit'ler $z_w = u_w^\top v_c$). Sorun paydadadır: her çift için **tüm sözlük** üzerinde toplam gerekir. $V = 10^5$ ve milyarlarca çift için bu çok pahalıdır.

### 2.3 Negatif örnekleme (SGNS)

"Hangi kelime?" sorusu yerine "bu çift gerçek mi, uydurma mı?" ikili sorusu sorulur. Her gerçek çift için gürültü dağılımı $P_n$'den $k$ tane **negatif** kelime $n_1, \dots, n_k$ çekilir:

$$
L = -\log \sigma(u_o^\top v_c) \;-\; \sum_{i=1}^{k} \log \sigma(-u_{n_i}^\top v_c).
$$

Bu, $k+1$ örnekli bir lojistik regresyondur (2026-12-04 notu): gerçek çiftin etiketi 1, uydurmaların 0. Gürültü dağılımı $P_n(w) \propto \#(w)^{\alpha}$, word2vec'te $\alpha = 0.75$: sık kelimeleri biraz bastırır, nadir kelimelere biraz daha şans verir.

$\sigma'(x) = \sigma(x)(1-\sigma(x))$ ve $1 - \sigma(x) = \sigma(-x)$ kullanılarak:

$$
\frac{\partial L}{\partial v_c} = (\sigma(u_o^\top v_c) - 1)\,u_o + \sum_i \sigma(u_{n_i}^\top v_c)\,u_{n_i},
\qquad
\frac{\partial L}{\partial u_o} = (\sigma(u_o^\top v_c) - 1)\,v_c,
\qquad
\frac{\partial L}{\partial u_{n_i}} = \sigma(u_{n_i}^\top v_c)\,v_c.
$$

Yine "tahmin − hedef" kalıbı: pozitif için $\sigma - 1$, negatif için $\sigma - 0$. Bir adımın maliyeti $V$'ye değil $k$'ye bağlıdır.

### 2.4 Elle bir adım

$d = 2$, $v_c = (1, 0)$, $u_o = (0.5, 0.5)$, tek negatif $u_n = (1, -1)$:

- $u_o^\top v_c = 0.5 \Rightarrow \sigma = 0.6225$, $-\log 0.6225 = 0.474$
- $u_n^\top v_c = 1 \Rightarrow \sigma = 0.7311$, $-\log(1 - 0.7311) = 1.313$
- $L = 1.787$
- $\partial L/\partial v_c = (0.6225 - 1)(0.5, 0.5) + 0.7311\,(1, -1) = (0.542,\ -0.920)$
- $\partial L/\partial u_o = (-0.378,\ 0)$, $\partial L/\partial u_n = (0.731,\ 0)$

Gradyan inişi $v_c$'yi $u_o$'ya yaklaştırıp $u_n$'den uzaklaştırır. Betiğin ilk çıktısı bu sayıları doğruluyor.

### 2.5 Optimumda ne öğreniliyor? Kaydırılmış PMI

Belirli bir $(w, c)$ çiftinin skoruna $x = u_c^\top v_w$ diyelim. Tüm derlem üzerinden bu çifte düşen beklenen kayıp şöyledir: çift $\#(w,c)$ kez pozitif, $k \cdot \#(w) \cdot P_n(c)$ kez negatif olarak görülür:

$$
\ell(x) = -\#(w,c)\log\sigma(x) - k\,\#(w)\,P_n(c)\,\log\sigma(-x).
$$

$\ell'(x) = 0 \Rightarrow \#(w,c)\,(1 - \sigma(x)) = k\,\#(w)\,P_n(c)\,\sigma(x)$, yani

$$
x^* = u_c^\top v_w = \log\frac{\#(w,c)}{\#(w)\,P_n(c)} - \log k.
$$

$\alpha = 1$ için bu tam olarak $\mathrm{PMI}(w, c) - \log k$'dır (Levy & Goldberg, 2014). Yani SGNS, kaydırılmış PMI matrisini $V_{\text{in}} U_{\text{out}}^\top$ biçiminde düşük ranklı çarpanlara ayırır. İki sonuç:

- Hiç birlikte görülmeyen çiftler için $\#(w,c) = 0 \Rightarrow x^* = -\infty$; pratikte skor çok negatif olur.
- $k$ büyüdükçe tüm skorlar $\log k$ kadar aşağı kayar; sıralama değil seviye değişir.

### 2.6 Analoji neden çalışır?

Benzer bağlamlarda geçen iki kelimenin PMI satırları benzerdir, dolayısıyla $v$ vektörleri de benzer olur (paradigmatik benzerlik). Kelimeler birkaç bağımsız "özelliğin" toplamı gibi bağlam alıyorsa (kraliyet, cinsiyet, yaş), $\log$ olasılıklar toplamsal olur ve vektör farkları özellik farklarını kodlar:

$$
v_{\text{kral}} - v_{\text{adam}} \approx v_{\text{kraliçe}} - v_{\text{kadın}} \approx \text{"kraliyet" yönü}.
$$

Gerçek dilde bu ancak kabaca doğrudur; aşağıdaki yapay derlemde ise tasarım gereği doğrudur ve bu yüzden mekanizmayı temiz biçimde görmek için iyi bir test ortamıdır.

### 2.7 Sık kelimeleri seyreltme (subsampling)

"ve", "bir" gibi kelimeler her bağlamda görülür, az bilgi taşır ve hesaplamanın büyük kısmını yer. Word2vec eğitimden önce her $w$ jetonunu $f(w)$ göreli frekansına göre $1 - \sqrt{t / f(w)}$ olasılıkla atar ($t \approx 10^{-3}$–$10^{-5}$). Bu nottaki derlemde "ve"nin frekansı $1.2/7 = 0.171$; $t = 10^{-3}$ ile her "ve" jetonu yalnızca $\sqrt{0.001/0.171} = 0.076$ olasılıkla tutulur. Bölüm 4'teki betik kısalık için seyreltme uygulamaz; alıştırma (d) bunu ekliyor.

## 3. Neyi Ölçeceğiz?

**Yapay derlem.** 8 "varlık" kelimesi, 3 ikili özellik (kraliyet, kadın, genç):

| | yetişkin erkek | yetişkin kadın | genç erkek | genç kadın |
|---|---|---|---|---|
| **kraliyet** | kral | kraliçe | prens | prenses |
| **sıradan** | adam | kadın | oğlan | kız |

Her cümle: bir varlık + her özellik için o özelliğin değerine ait 3 kelimelik havuzdan bir kelime (kraliyet → taç/saray/taht, sıradan → ev/pazar/sokak; erkek → sakal/bıyık/kravat, kadın → etek/küpe/ruj; yetişkin → maaş/vergi/kira, genç → okul/oyun/ödev) + Zipf benzeri dağılımdan 3 dolgu kelimesi (ve/bir/bu/çok). Cümle karıştırılır, pencere tüm cümleyi kapsar. $V = 30$, 3000 cümle, 126 000 $(c, o)$ çifti.

Önemli ayrıntı: **iki varlık kelimesi hiçbir zaman aynı cümlede geçmez.** "kral" ile "kraliçe"nin benzer çıkması, yalnızca ortak bağlamlardan (taç, saray, vergi…) gelmek zorundadır.

**Ölçümler:**

1. Elle örnek ve gradyan kontrolü.
2. En yakın komşular ve 72 analoji sorusunun doğruluğu (tek özelliği değiştiren her $a \to b$ çifti ve uygun her $c$ için $\arg\max_d \cos(v_d,\ v_b - v_a + v_c)$, $a, b, c$ hariç).
3. Öğrenilen $u_c^\top v_w$ ile Bölüm 2.5'teki $x^*$ arasındaki korelasyon, $k = 1, 5, 15$.
4. $k = 0$ (negatif yok) ile çöküş.
5. Tek matris ($u = v$) kullanmanın komşulukları nasıl değiştirdiği.

## 4. Kod

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True)
sig = lambda x: 1 / (1 + np.exp(-x))

# ---------- 1. Yapay derlem: 8 varlık, 3 ikili özellik ----------
varlik = {  # (kraliyet, kadın, genç)
    "kral": (1, 0, 0), "kraliçe": (1, 1, 0), "prens": (1, 0, 1), "prenses": (1, 1, 1),
    "adam": (0, 0, 0), "kadın": (0, 1, 0), "oğlan": (0, 0, 1), "kız": (0, 1, 1)}
havuz = [[["ev", "pazar", "sokak"], ["taç", "saray", "taht"]],
         [["sakal", "bıyık", "kravat"], ["etek", "küpe", "ruj"]],
         [["maaş", "vergi", "kira"], ["okul", "oyun", "ödev"]]]
dolgu = ["ve", "bir", "bu", "çok"]; dolgu_p = np.array([.4, .3, .2, .1])
vocab = list(varlik) + [w for h in havuz for g in h for w in g] + dolgu
idx = {w: i for i, w in enumerate(vocab)}; V = len(vocab)

def derlem(n_cumle, rng):
    cumleler = []
    for _ in range(n_cumle):
        v = rng.choice(list(varlik)); s = [v]
        for a, deger in enumerate(varlik[v]):
            s.append(rng.choice(havuz[a][deger]))
        s += list(rng.choice(dolgu, size=3, p=dolgu_p))
        rng.shuffle(s); cumleler.append([idx[w] for w in s])
    return cumleler

def ciftler(cumleler, pencere):
    P = []
    for s in cumleler:
        for i, c in enumerate(s):
            for j in range(max(0, i - pencere), min(len(s), i + pencere + 1)):
                if j != i: P.append((c, s[j]))
    return np.array(P)

rng = np.random.default_rng(0)
C = derlem(3000, rng)
P = ciftler(C, pencere=6)          # cümle uzunluğu 7: pencere = tüm cümle
sayim = np.bincount(np.concatenate(C), minlength=V)
print(f"V={V}, cümle={len(C)}, (merkez, bağlam) çifti={len(P)}")

# ---------- 2. SGNS kaybı ve gradyanı ----------
def sgns_kayip_grad(v_c, u_o, U_neg):
    """v_c: (d,), u_o: (d,), U_neg: (k,d)"""
    s_pos = sig(u_o @ v_c); s_neg = sig(U_neg @ v_c)
    L = -np.log(s_pos) - np.log(1 - s_neg).sum()
    g_v = (s_pos - 1) * u_o + s_neg @ U_neg
    g_uo = (s_pos - 1) * v_c
    g_un = s_neg[:, None] * v_c[None, :]
    return L, g_v, g_uo, g_un

print("== Elle örnek ==")
v = np.array([1., 0.]); u = np.array([0.5, 0.5]); un = np.array([[1., -1.]])
L, gv, guo, gun = sgns_kayip_grad(v, u, un)
print(f"L={L:.4f} g_v={gv} g_uo={guo} g_un={gun}")

print("== Gradyan kontrolü ==")
r = np.random.default_rng(1); d = 6
v, u, un = r.normal(size=d), r.normal(size=d), r.normal(size=(5, d))
L, gv, guo, gun = sgns_kayip_grad(v, u, un)
h = 1e-6; hata = 0
for arr, g in [(v, gv), (u, guo), (un, gun)]:
    num = np.zeros_like(arr)
    for ix in np.ndindex(arr.shape):
        a0 = arr[ix]; arr[ix] = a0 + h; Lp = sgns_kayip_grad(v, u, un)[0]
        arr[ix] = a0 - h; Lm = sgns_kayip_grad(v, u, un)[0]; arr[ix] = a0
        num[ix] = (Lp - Lm) / (2 * h)
    hata = max(hata, np.abs(num - g).max() / np.abs(g).max())
print(f"maks göreli hata: {hata:.1e}")

# ---------- 3. Eğitim (mini-yığın SGD, vektörleştirilmiş) ----------
def egit(P, d=16, k=5, alfa=0.75, lr=0.025, donem=10, yigin=32, tohum=0, ayni_matris=False):
    r = np.random.default_rng(tohum)
    Vin = (r.random((V, d)) - 0.5) / d          # word2vec tarzı başlatma
    Uout = Vin if ayni_matris else np.zeros((V, d))
    pn = sayim ** alfa; pn = pn / pn.sum()
    kayiplar = []; adim = 0; toplam_adim = donem * int(np.ceil(len(P) / yigin))
    lr0 = lr
    for ep in range(donem):
        perm = r.permutation(len(P)); top = 0
        for b in range(0, len(P), yigin):
            lr = lr0 * max(1e-4, 1 - adim / toplam_adim); adim += 1   # doğrusal azalma
            c, o = P[perm[b:b + yigin]].T; B = len(c)
            vc = Vin[c]; uo = Uout[o]
            s_pos = sig((vc * uo).sum(1))
            top += -np.log(s_pos + 1e-12).sum()
            gv = (s_pos - 1)[:, None] * uo
            guo = (s_pos - 1)[:, None] * vc
            if k > 0:
                neg = r.choice(V, size=(B, k), p=pn)
                un = Uout[neg]                                   # (B,k,d)
                s_neg = sig(np.einsum("bkd,bd->bk", un, vc))
                top += -np.log(1 - s_neg + 1e-12).sum()
                gv += np.einsum("bk,bkd->bd", s_neg, un)
                gun = s_neg[:, :, None] * vc[:, None, :]
            # güncellemeler (np.add.at: aynı kelime yığında birden çok kez olabilir)
            np.add.at(Vin, c, -lr * gv)
            np.add.at(Uout, o, -lr * guo)
            if k > 0: np.add.at(Uout, neg.ravel(), -lr * gun.reshape(-1, Vin.shape[1]))
        kayiplar.append(top / len(P))
    return Vin, Uout, kayiplar

def kos(a, b): return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
def norml(E): return E / np.linalg.norm(E, axis=1, keepdims=True)

def en_yakin(E, w, n=3, haric=()):
    En = norml(E); s = En @ En[idx[w]]
    sira = [vocab[i] for i in np.argsort(-s) if vocab[i] != w and vocab[i] not in haric]
    return sira[:n]

def analoji_dogrulugu(E):
    En = norml(E); dogru = top = 0
    isimler = list(varlik)
    for a in isimler:
        for b in isimler:
            fark = np.array(varlik[b]) - np.array(varlik[a])
            if np.abs(fark).sum() != 1: continue        # a→b tek özelliği değiştirsin
            for c in isimler:
                if c in (a, b): continue
                hedef = np.array(varlik[c]) + fark
                if hedef.min() < 0 or hedef.max() > 1: continue
                d_ = [w for w in isimler if varlik[w] == tuple(hedef)][0]
                q = En[idx[b]] - En[idx[a]] + En[idx[c]]
                s = En @ q
                for w in (a, b, c): s[idx[w]] = -np.inf
                tahmin = vocab[int(np.argmax(s))]
                dogru += tahmin == d_; top += 1
    return dogru / top, top

print("== Eğitim ==")
Vin, Uout, kay = egit(P)
print("dönem kaybı:", np.round(kay, 3))
for w in ["kral", "kız", "taç", "okul"]:
    print(f"{w:8s} en yakın: {en_yakin(Vin, w)}")
acc, n = analoji_dogrulugu(Vin)
print(f"analoji doğruluğu: {acc:.3f} ({n} soru)")
En = norml(Vin)
q = En[idx['kral']] - En[idx['adam']] + En[idx['kadın']]; q /= np.linalg.norm(q)
s = En @ q; s[[idx['kral'], idx['adam'], idx['kadın']]] = -np.inf
print("kral − adam + kadın →", [vocab[i] for i in np.argsort(-s)[:3]],
      f"kos={np.sort(s)[-1]:.3f}")
print("kral·kraliçe kos:", round(kos(Vin[idx['kral']], Vin[idx['kraliçe']]), 3),
      " kral·kız kos:", round(kos(Vin[idx['kral']], Vin[idx['kız']]), 3))

# ---------- 4. SGNS = kaydırılmış PMI ----------
print("== PMI bağlantısı ==")
def pmi_karsilastir(Vin, Uout, k, alfa):
    N = np.zeros((V, V)); np.add.at(N, (P[:, 0], P[:, 1]), 1)
    pn = sayim ** alfa; pn = pn / pn.sum()
    nw = N.sum(1)
    mask = N >= 50
    with np.errstate(divide='ignore'): hedef = np.log(N / (k * nw[:, None] * pn[None, :]))   # optimum u·v
    skor = Vin @ Uout.T
    return np.corrcoef(skor[mask], hedef[mask])[0, 1], np.abs(skor[mask] - hedef[mask]).mean(), mask.sum(), skor, hedef, N
for k in [1, 5, 15]:
    Vk, Uk, _ = egit(P, k=k, donem=8)
    r_, mae, m, skor, hedef, N = pmi_karsilastir(Vk, Uk, k, 0.75)
    # gözlenmeyen çiftler
    yok = N == 0
    print(f"k={k:2d}: corr(u·v, PMI−log k)={r_:.3f}  ort|fark|={mae:.3f} ({m} çift)  "
          f"ortalama u·v gözlenen={skor[~yok].mean():.2f} gözlenmeyen={skor[yok].mean():.2f}")
i, j = idx["kral"], idx["taç"]
r_, mae, m, skor, hedef, N = pmi_karsilastir(Vin, Uout, 5, 0.75)
print(f"kral–taç: sayım={int(N[i,j])}, hedef log(#(w,c)/(k·#w·Pn(c)))={hedef[i,j]:.3f}, öğrenilen u·v={skor[i,j]:.3f}")

# ---------- 5. Negatif örnek yoksa: çöküş ----------
print("== k=0 (negatif yok) ==")
V0, U0, kay0 = egit(P, k=0, donem=3)
En0 = norml(V0); S = En0 @ En0.T; iu = np.triu_indices(V, 1)
EnN = norml(Vin); SN = EnN @ EnN.T
print(f"kayıp={kay0[-1]:.4f}  ortalama çift kosinüs k=0: {S[iu].mean():.3f}  k=5: {SN[iu].mean():.3f}")
print(f"k=0 analoji: {analoji_dogrulugu(V0)[0]:.3f}", " kral en yakın:", en_yakin(V0, "kral"))

# ---------- 6. Tek matris (u = v) ----------
print("== tek matris ==")
Vs, _, _ = egit(P, ayni_matris=True)
print("analoji:", round(analoji_dogrulugu(Vs)[0], 3), " kral en yakın:", en_yakin(Vs, "kral"))
print("V+U toplamı analoji:", round(analoji_dogrulugu(Vin + Uout)[0], 3))
```

Çıktı (NumPy 2.x, aynı tohumlar):

```
V=30, cümle=3000, (merkez, bağlam) çifti=126000
== Elle örnek ==
L=1.7873 g_v=[ 0.542 -0.92 ] g_uo=[-0.378 -0.   ] g_un=[[0.731 0.   ]]
== Gradyan kontrolü ==
maks göreli hata: 4.4e-10
== Eğitim ==
dönem kaybı: [2.643 2.549 2.543 2.542 2.537 2.533 2.528 2.523 2.519 2.515]
kral     en yakın: ['adam', 'kraliçe', 'prens']
kız      en yakın: ['prenses', 'kadın', 'oğlan']
taç      en yakın: ['taht', 'saray', 'ev']
okul     en yakın: ['ödev', 'oyun', 'vergi']
analoji doğruluğu: 1.000 (72 soru)
kral − adam + kadın → ['kraliçe', 'prenses', 'oyun'] kos=0.990
kral·kraliçe kos: 0.569  kral·kız kos: -0.316
== PMI bağlantısı ==
k= 1: corr(u·v, PMI−log k)=0.952  ort|fark|=0.070 (584 çift)  ortalama u·v gözlenen=0.23 gözlenmeyen=-4.52
k= 5: corr(u·v, PMI−log k)=0.973  ort|fark|=0.053 (584 çift)  ortalama u·v gözlenen=-1.38 gözlenmeyen=-5.79
k=15: corr(u·v, PMI−log k)=0.980  ort|fark|=0.045 (584 çift)  ortalama u·v gözlenen=-2.48 gözlenmeyen=-6.80
kral–taç: sayım=126, hedef log(#(w,c)/(k·#w·Pn(c)))=-0.901, öğrenilen u·v=-1.002
== k=0 (negatif yok) ==
kayıp=0.0006  ortalama çift kosinüs k=0: 0.999  k=5: 0.193
k=0 analoji: 0.083  kral en yakın: ['oyun', 'kira', 'ödev']
== tek matris ==
analoji: 1.0  kral en yakın: ['vergi', 'sakal', 'taht']
V+U toplamı analoji: 1.0
```

## 5. Sonuçları Okumak

### 5.1 Gradyanlar doğru

Elle hesaplanan $L = 1.787$, $\partial L/\partial v_c = (0.542, -0.920)$ betikle aynı. Rastgele $d = 6$, $k = 5$ örnekte merkezi farkla gradyan kontrolü maksimum göreli hatası $4.4 \times 10^{-10}$.

### 5.2 Hiç birlikte görülmeyen kelimeler benzer çıkıyor

"kral"ın en yakın üç komşusu adam, kraliçe, prens: tam olarak tek özelliği farklı olan üç varlık. "kız" → prenses, kadın, oğlan; "taç" → taht, saray (aynı havuz). $\cos(\text{kral}, \text{kraliçe}) = 0.569$ iken üç özelliği de farklı olan $\cos(\text{kral}, \text{kız}) = -0.316$. Bu kelimeler hiç yan yana gelmedi; benzerlik **ikinci dereceden** (ortak bağlamlar üzerinden) öğrenildi.

### 5.3 Analoji: 72/72

$v_{\text{kral}} - v_{\text{adam}} + v_{\text{kadın}}$ vektörüne en yakın kelime kraliçe (kosinüs 0.990), ikinci sırada prenses. Tek özelliği değiştiren 72 analoji sorusunun hepsi doğru. Bunun nedeni Bölüm 2.6: derlemde bağlam olasılıkları özelliklere göre çarpımsal, $\log$'da toplamsal; PMI satırları ve dolayısıyla vektörler özellik yönlerinin toplamı gibi davranıyor.

### 5.4 SGNS gerçekten kaydırılmış PMI öğreniyor

En az 50 kez görülen 584 çift için öğrenilen $u_c^\top v_w$ ile $x^* = \log\frac{\#(w,c)}{k\,\#(w)\,P_n(c)}$ karşılaştırıldı:

| $k$ | korelasyon | ort. mutlak fark | ort. skor, gözlenen çiftler | ort. skor, hiç görülmeyen çiftler |
|---|---|---|---|---|
| 1 | 0.952 | 0.070 | 0.23 | −4.52 |
| 5 | 0.973 | 0.053 | −1.38 | −5.79 |
| 15 | 0.980 | 0.045 | −2.48 | −6.80 |

- Gözlenen çiftlerin ortalama skoru $k = 1 \to 5$ arasında $1.61$, $5 \to 15$ arasında $1.10$ düşüyor; teorik kaymalar $\log 5 = 1.61$ ve $\log 3 = 1.10$. **Birebir.**
- Hiç görülmeyen çiftler (ör. kral–kraliçe, ikisi de merkez/bağlam olarak) çok negatif skor alıyor; teorideki $-\infty$'un sonlu sürede ulaşılan karşılığı.
- Tek bir çift: kral–taç 126 kez görülmüş, $x^* = -0.901$, öğrenilen $-1.002$.

**Öğrenme oranı azaltmanın etkisi.** Aynı ayarlarla öğrenme oranını sabit $0.025$ tuttuğumuzda ($k = 5$) korelasyon yalnızca **0.584**, ortalama mutlak fark 0.278 çıktı; analoji ve komşular yine doğruydu ama skorlar SGD gürültüsüyle optimum etrafında sallanıyordu. Word2vec'in öğrenme oranını eğitim boyunca doğrusal olarak sıfıra indirmesi (betikteki `lr0 * (1 - adim/toplam_adim)`) bu yüzden önemli. (Not: büyük yığında `np.add.at` ile toplanan güncellemeler sık kelimeler için yüzlerce katına çıkar; ilk denemede 256'lık yığın ve $\eta = 0.05$ ile eğitim `nan`'a ıraksadı. Yığını 32'ye, $\eta$'yı 0.025'e indirmek yetti.)

### 5.5 Negatif örnek olmadan: çöküş

$k = 0$ ile kayıp yalnızca $-\log\sigma(u_o^\top v_c)$'dir ve en kolay çözümü **tüm skorları büyütmektir**: bütün $v$ ve $u$ vektörleri aynı yöne dönüp büyür. Ölçüm: kayıp 0.0006'ya iniyor (mükemmel görünüyor!) ama tüm kelime çiftlerinin ortalama kosinüsü **0.999** ($k = 5$'te 0.193), analoji doğruluğu 0.083 (rastgele düzeyde), "kral"ın komşuları oyun, kira, ödev. Negatif örnekler, kontrastif öğrenmedeki "negatifler" gibi, temsillerin ayrışmasını sağlayan terimdir.

### 5.6 Tek matris: başka bir "benzerlik"

$u = v$ (tek matris) kullanınca analoji yine 72/72 ama "kral"ın komşuları vergi, sakal, taht: yani kralın **bağlamları**. Tek matriste $v_w^\top v_c$'nin büyük olması gerektiğinden kelime, yanında geçtiği kelimelere yaklaşır (sentagmatik/ilişkisel benzerlik). İki ayrı matris kullanıp $V_{\text{in}}$'e bakmak ise "aynı yerde kullanılabilir mi?" (paradigmatik) benzerliğini verir. İkisinin toplamı $V_{\text{in}} + U_{\text{out}}$ de bu derlemde 72/72 analoji veriyor; GloVe bu toplamı varsayılan çıktı olarak önerir.

## 6. Kütüphanelerdeki Karşılığı

| Bu not | gensim `Word2Vec` | PyTorch |
|---|---|---|
| skip-gram | `sg=1` (`sg=0` CBOW) | iki `nn.Embedding(V, d)` |
| $d$ | `vector_size=100` | `embedding_dim` |
| pencere $m$ | `window=5` (her çiftte $1..m$ arası rastgele küçültülür) | elle |
| $k$ | `negative=5` (`hs=1` ile hiyerarşik softmax) | `torch.multinomial(pn, k)` |
| $\alpha$ | `ns_exponent=0.75` | elle |
| seyreltme $t$ | `sample=1e-3` | elle |
| $\eta$ doğrusal azalma | `alpha=0.025` → `min_alpha=0.0001` | `LambdaLR` |
| `Vin` | `model.wv.vectors` | `emb_in.weight` |
| `Uout` | `model.syn1neg` | `emb_out.weight` |
| kayıp | — | `F.logsigmoid(pos).neg() - F.logsigmoid(-neg).sum(-1)` |

```python
# gensim ile aynı deney (pip install gensim)
from gensim.models import Word2Vec
cumleler = [[vocab[i] for i in s] for s in C]
m = Word2Vec(cumleler, sg=1, vector_size=16, window=6, negative=5,
             ns_exponent=0.75, sample=0, min_count=1, epochs=10, seed=0, workers=1)
print(m.wv.most_similar(positive=["kral", "kadın"], negative=["adam"], topn=3))
# gensim 4.4 çıktısı: [('kraliçe', 0.992), ('prenses', 0.548), ('ev', 0.238)]
```

Transformer'larda (Ders 3) gömme katmanı ayrı bir ön eğitimle değil, modelin geri kalanıyla birlikte uçtan uca öğrenilir; çıkış katmanı çoğu zaman girdi gömmesiyle **ağırlık paylaşır** (weight tying), bu da Bölüm 5.6'daki tek matris durumunun bir benzeridir.

## 7. Sık Yapılan Hatalar

1. **Kaybın düşmesini başarı sanmak.** $k = 0$'da kayıp 0.0006 ama gömmeler işe yaramaz. Gömmeleri benzerlik/analoji gibi bir aşağı akış ölçütüyle değerlendirin.
2. **Gürültüyü düzgün dağılımdan çekmek veya `sayim` yerine sözlük sırası kullanmak.** $P_n$ PMI'ın paydasına girer (Bölüm 2.5); değiştirmek öğrenilen skorların anlamını değiştirir.
3. **Büyük yığınla `np.add.at`/`index_add_` kullanıp öğrenme oranını küçültmemek.** Sık kelimelerin güncellemeleri toplanır; ıraksama (`nan`) görürsünüz.
4. **Sabit öğrenme oranı.** Komşular doğru görünse de skorlar gürültülü kalır (korelasyon 0.97 yerine 0.58).
5. **Öklid uzaklığı kullanmak.** Sık kelimelerin vektör normu büyüktür; benzerlik için kosinüs (önce normalize) kullanın.
6. **Analojide $a, b, c$'yi aday listesinden çıkarmamak.** $v_b - v_a + v_c$'ye en yakın kelime çoğu zaman $b$ veya $c$'nin kendisidir.
7. **`Vin` ile `Uout`'u karıştırmak.** Benzerlik için genellikle `Vin` (veya toplam) kullanılır; bir `Vin` ile bir `Uout` vektörünün kosinüsü "birlikte geçme" ölçer, benzerlik değil.
8. **Yeni kelime (OOV).** Word2Vec sözlükte olmayan kelimeye vektör veremez; Türkçe gibi eklemeli dillerde "kitaplarımızdan" sözlükte yoksa sorun büyüktür. Alt-kelime (fastText, BPE) yöntemleri bunun için vardır.

## 8. Alıştırma

**a)** $v_c = (0, 1)$, $u_o = (1, 1)$, negatifler $u_{n_1} = (-1, 0)$, $u_{n_2} = (0, -1)$ için $L$ ve üç gradyanı elle hesaplayın.

**b)** Bölüm 2.5'teki $x^*$'ı türetin ve $\ell''(x) > 0$ olduğunu göstererek bunun bir minimum olduğunu doğrulayın.

**c)** `Uout` sıfırla başlatıldığında ilk adımdaki çift başına kayıp nedir? $k = 5$ için sayı verin. Betikteki ilk dönem kaybı (2.643) neden bundan küçüktür?

**d)** (Kodla) `derlem`'den sonra seyreltme ekleyin: her jetonu $\min(1, \sqrt{t / f(w)})$ olasılıkla tutun. $t = 10^{-3}$ ve $t = 10^{-2}$ için ortalama cümle uzunluğu, çift sayısı ve analoji doğruluğu ne olur?

**e)** (Kodla) `d=16` yerine `d=2` ile eğitin. Analoji doğruluğu neden düşer? 3 ikili özellik için en az kaç boyut gerekir?

<details>
<summary>Çözümler</summary>

**a)** $u_o^\top v_c = 1$, $\sigma = 0.731$; $u_{n_1}^\top v_c = 0$, $\sigma = 0.5$; $u_{n_2}^\top v_c = -1$, $\sigma = 0.269$. $L = -\log 0.731 - \log 0.5 - \log 0.731 = 0.313 + 0.693 + 0.313 = 1.320$. $\partial L/\partial v_c = -0.269\,(1, 1) + 0.5\,(-1, 0) + 0.269\,(0, -1) = (-0.769,\ -0.538)$; $\partial L/\partial u_o = -0.269\,(0, 1) = (0,\ -0.269)$; $\partial L/\partial u_{n_1} = (0,\ 0.5)$; $\partial L/\partial u_{n_2} = (0,\ 0.269)$.

**b)** $A = \#(w,c)$, $B = k\,\#(w)\,P_n(c)$. $\ell'(x) = -A(1-\sigma(x)) + B\,\sigma(x) = 0 \Rightarrow \sigma(x)/(1 - \sigma(x)) = e^x = A/B$, yani $x^* = \log(A/B)$. $\ell''(x) = (A + B)\,\sigma(x)(1 - \sigma(x)) > 0$; kayıp $x$'te kesin dışbükey, tek minimum. (Ama $u$ ve $v$'ye göre birlikte dışbükey değildir; bu yüzden düşük ranklı çözüm SGD ile bulunur ve tek değildir: herhangi bir dönme $Q$ için $V Q$, $U Q$ aynı skoru verir.)

**c)** $u = 0 \Rightarrow$ tüm skorlar 0, $\sigma = 0.5$; kayıp $(1 + k)\log 2 = 6 \times 0.693 = 4.159$. İlk dönem kaybı tüm dönem boyunca ortalamadır; model ilk birkaç yüz adımda hızla öğrendiği için ortalama 2.643'e iner. İlk yığının kaybı 4.159 civarında değilse kayıp hesabında hata vardır (2026-12-18 notundaki $\log K$ kontrolünün karşılığı).

**d)** Ölçüm (seyreltme tohumu 5, eğitim ayarları aynı; seyreltmesiz: 7 jeton, 126 000 çift, ~3.7 s):

| $t$ | ort. jeton/cümle | çift | süre | analoji | "kral" komşuları |
|---|---|---|---|---|---|
| $10^{-3}$ | 1.16 | 3 534 | 0.1 s | 0.500 | adam, okul, vergi |
| $10^{-2}$ | 3.58 | 32 398 | 1.0 s | 1.000 | kraliçe, prens, adam |

$t = 10^{-3}$ bu küçük derlemde felakettir: sözlük yalnızca 30 kelime olduğu için **her** kelime "sık"tır ($f \geq 0.018$, tutma olasılığı "ve" için 0.076, varlıklar için 0.24, özellik kelimeleri için 0.20); cümleler ~1 jetona iner ve çiftlerin %97'si kaybolur. $t = 10^{-2}$ ise dolguyu ("ve" tutma olasılığı 0.24) varlık/özellik kelimelerinden (0.65–0.75) çok daha fazla seyreltir: çift sayısı 4'te 1'e, süre ~4 kat düşer, analojiler 72/72 kalır. $t$, derlemdeki "sık" eşiğidir; gerçek derlemlerde ($V \sim 10^5$, çoğu kelimede $f \ll 10^{-3}$) yalnızca gerçekten sık kelimeleri etkiler.

**e)** Ölçüm: $d$ = 2 / 3 / 4 / 6 / 16 için analoji doğruluğu 0.486 / 0.667 / 0.722 / 1.000 / 1.000. $u_c^\top v_w$ skor matrisi $d$ ranklıdır; $d$ küçükken bu matris kaydırılmış PMI'ı yaklaşık temsil edebilmek için önce en büyük yapıyı (dolgu kelimelerinin her yerde geçmesi, varlık/özellik kelimesi ayrımı) yerleştirir ve üç özellik yönünden bazılarını kaybeder ($d = 2$'de "kral"ın komşuları adam, oğlan, prens: cinsiyet ve yaş karışmış). Üç bağımsız ikili özelliği ayırmak için en az 3 yön gerekir, ama aynı uzayda bağlam kelimelerinin ve dolgunun yapısı da yer kaplar; bu derlemde tam analoji $d = 6$'da başlıyor. Gerçek gömmelerde $d = 100$–$300$ kullanılmasının nedeni, özellik sayısının çok daha fazla olmasıdır.

</details>

## 9. Özet

- Skip-gram = merkezden bağlamı tahmin eden softmax; paydası sözlük boyutunda olduğu için pahalı. Negatif örnekleme bunu $k + 1$ örnekli bir lojistik regresyona çevirir; gradyanlar yine "tahmin − hedef" kalıbında.
- Kütüphanesiz SGNS: gradyan kontrolü $4.4 \times 10^{-10}$; hiç yan yana gelmemiş "kral" ve "kraliçe" kosinüs 0.569 ile komşu, 72/72 analoji doğru.
- SGNS'nin optimumu $u_c^\top v_w = \log\frac{\#(w,c)}{\#(w)P_n(c)} - \log k$ (kaydırılmış PMI). Ölçülen korelasyon 0.95–0.98; $k$ değiştikçe skorlar tam $\log k$ kadar kayıyor (1.61 ve 1.10).
- Doğrusal azalan öğrenme oranı önemli: sabit $\eta$ ile aynı korelasyon 0.58.
- Negatif örnek yoksa kayıp 0.0006'ya iner ama tüm vektörler tek yöne çöker (ortalama kosinüs 0.999, analoji 0.083).
- Tek matris kullanmak benzerliğin anlamını "yerine geçebilir"den "yanında geçer"e kaydırır (kral → vergi, sakal, taht).
