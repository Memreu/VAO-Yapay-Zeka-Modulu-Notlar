# Perceptron'u Sıfırdan Yazmak: Güncelleme Kuralı, Novikoff Yakınsama Sınırı (R/γ)², XOR Döngüsü, Ortalama Perceptron ve Çekirdek Perceptron

> **Bağlantılı olduğu dersler:** Ders 1 – Yapay hücrenin karar mekanizması · Ek not 2026-11-27 (Geri yayılım ve XOR), Ek not 2026-11-29 (Doğrusal SVM), Ek not 2026-12-04 (Lojistik regresyon), Ek not 2026-12-25 (Çekirdek hilesi)
> **Seviye:** Başlangıç–Orta · **Gereksinim:** Python 3.8+ ve NumPy (Bölüm 4'teki betik tek başına çalışır, ~2 saniye sürer; 7. ve 9. bölümler için scikit-learn)

## 1. Neden Ayrı Bir Not?

Ders 1'de yapay hücrenin kararını "girdileri ağırlıklarla çarp, topla, eşiği geçerse ateşle" diye görmüştük. Ağırlıkların **nereden geldiği** ise açık kalmıştı. Rosenblatt'ın 1958 perceptron'u bu soruya verilen ilk öğrenme kuralıdır ve bugün hâlâ üç şey için değerlidir: (i) "hata yapınca düzelt" fikrinin en sade hâlidir, (ii) makine öğrenmesinde **kanıtlanmış ilk yakınsama garantisi** (Novikoff, 1962) ona aittir, (iii) XOR'u çözememesi çok katmanlı ağların ve çekirdek yöntemlerinin çıkış noktasıdır.

Bu notta:

1. AND kapısında güncellemeleri adım adım izleyeceğiz (18 hata, 9 epoch, $w = (3, 2, -4)$; scikit-learn ile birebir aynı),
2. Başlangıç sıfırsa öğrenme oranının **hiçbir şeyi değiştirmediğini** göreceğiz,
3. Hata sayısının $(R/\gamma)^2$ ile sınırlı olduğunu kanıtlayıp beş farklı marjla ölçeceğiz,
4. XOR'da ağırlıkların her epoch sonunda **tam olarak sıfıra döndüğünü** göreceğiz,
5. Gürültülü veride son ağırlığın test doğruluğunun 0.46 ile 0.89 arasında zıpladığını, **ortalama perceptron** ve **pocket** ile bunun nasıl düzeldiğini ölçeceğiz,
6. Perceptron'un bulduğu ayırıcının marjını SVM ile karşılaştıracak ve **çekirdek perceptron** ile iç içe halkaları 0.998 doğrulukla ayıracağız.

## 2. Teori

### 2.1 Model ve öğrenme kuralı

Etiketler $y \in \{-1, +1\}$, girdiye sabit 1 ekleyerek sapmayı (bias) ağırlığın içine alalım: $x = (x_1, \dots, x_d, 1)$. Karar kuralı

$$
\hat y = \operatorname{sign}(w^\top x).
$$

Perceptron örnekleri sırayla dolaşır ve yalnızca **hata yaptığında** günceller:

$$
y_i\, w^\top x_i \le 0 \;\Longrightarrow\; w \leftarrow w + \eta\, y_i\, x_i .
$$

Sezgi: $y_i = +1$ olan bir örneği kaçırdıysak $w$'yu $x_i$'ye doğru çekeriz, böylece $w^\top x_i$ büyür ($\|x_i\|^2$ kadar). Koşuldaki "$\le$" önemlidir: $w = 0$ ile başlandığında ilk örneğin de hata sayılmasını sağlar.

Bu kural aslında **perceptron kaybı** $L(w) = \sum_i \max(0, -y_i w^\top x_i)$ üzerinde tek örnekli stokastik alt-gradyan inişidir. Hinge kaybından ($\max(0, 1 - y w^\top x)$, SVM notu) tek farkı "1" marj teriminin olmamasıdır: perceptron için doğru tarafta olmak yeterlidir, **ne kadar** doğru tarafta olduğu önemsizdir. Bölüm 5.7'de bunun bedelini göreceğiz.

### 2.2 Öğrenme oranı neden önemsiz?

$w_0 = 0$ ise her $w$, $\eta \sum (\pm x_i)$ biçimindedir; yani $\eta$ tüm ağırlıkları aynı sabitle çarpar. $\operatorname{sign}(\eta\, v^\top x) = \operatorname{sign}(v^\top x)$ olduğundan hangi örneklerde hata yapılacağı, dolayısıyla tüm güncelleme dizisi $\eta$'dan bağımsızdır. $\eta$ yalnızca $w_0 \ne 0$ iken devreye girer: o zaman küçük $\eta$, başlangıç ağırlığını "silmek" için çok sayıda güncelleme gerektirir.

### 2.3 Novikoff'un yakınsama teoremi

Varsayım: veri **doğrusal ayrılabilir**, yani $\|u\| = 1$ olan bir $u$ ve $\gamma > 0$ için her örnekte $y_i u^\top x_i \ge \gamma$; ayrıca $\|x_i\| \le R$. O zaman perceptron ($w_0 = 0$, örnek sırası ne olursa olsun) en fazla

$$
k \le \left(\frac{R}{\gamma}\right)^2
$$

hata yapar. Kanıt iki satırdır. $k$. güncellemeden sonra:

- **Hizalanma büyür:** $u^\top w_{k} = u^\top w_{k-1} + y_i u^\top x_i \ge u^\top w_{k-1} + \gamma \Rightarrow u^\top w_k \ge k\gamma$.
- **Norm yavaş büyür:** $\|w_k\|^2 = \|w_{k-1}\|^2 + 2 y_i w_{k-1}^\top x_i + \|x_i\|^2 \le \|w_{k-1}\|^2 + R^2$ (ortadaki terim hata olduğu için $\le 0$) $\Rightarrow \|w_k\| \le \sqrt{k} R$.

Cauchy–Schwarz ile $k\gamma \le u^\top w_k \le \|w_k\| \le \sqrt k R$, buradan $k \le R^2/\gamma^2$. Dikkat: sınır **boyuttan ve örnek sayısından bağımsızdır**; yalnızca verinin geometrisine (marj / yarıçap) bağlıdır.

Veri ayrılabilir değilse hiçbir garanti yoktur: perceptron sonsuza kadar güncellemeye devam eder, ağırlıklar sınırlı bir bölgede dolaşır (**perceptron döngü teoremi**) ve son ağırlık keyfi derecede kötü olabilir.

### 2.4 Ortalama perceptron ve pocket

- **Ortalama (averaged) perceptron:** Her örnekten sonra $w$'yu toplayıp sonunda $\bar w = \frac1T\sum_t w_t$ döndürür. Döngü yapan ağırlıkların ortalaması kararlı bir ayırıcıdır; Freund & Schapire'nin "oylu perceptron"unun pratik yaklaşımıdır ve NLP'de (etiketleme, ayrıştırma) uzun süre standart oldu.
- **Pocket algoritması:** Güncellemeler sırasında eğitim hatası en düşük $w$'yu "cepte" tutar. Daha pahalıdır (her güncellemede tüm eğitim seti üzerinde hata hesaplanır) ama ayrılamayan veride eğitim hatasını doğrudan küçültmeye çalışır.

### 2.5 Dual biçim ve çekirdek perceptron

$w = \sum_i \alpha_i y_i x_i$ yazarsak ($\alpha_i$: $i$. örnekte yapılan hata sayısı), karar $\operatorname{sign}\big(\sum_i \alpha_i y_i\, x_i^\top x\big)$ olur ve güncelleme $\alpha_i \leftarrow \alpha_i + 1$'e indirgenir. İç çarpım yerine $k(x_i, x)$ koyunca **çekirdek perceptron** elde edilir: çekirdek hilesi notundaki gibi, özellik uzayını hiç açık yazmadan doğrusal olmayan sınırlar öğrenir. Sınırda yalnızca $\alpha_i > 0$ olan örnekler rol oynar (SVM'deki destek vektörlerinin akrabası).

## 3. Elle Bir Örnek

AND kapısı: $x \in \{(0,0), (0,1), (1,0), (1,1)\}$, yalnızca $(1,1)$ pozitif. Bias'lı girdiler $(0,0,1), (0,1,1), (1,0,1), (1,1,1)$, $w_0 = (0,0,0)$, $\eta = 1$, sıra sabit.

| Epoch | Örnek | $y$ | $w^\top x$ (önce) | Hata? | Yeni $w$ |
|---|---|---|---|---|---|
| 1 | (0,0) | −1 | 0 | evet ($\le 0$) | (0, 0, −1) |
| 1 | (0,1) | −1 | −1 | hayır | — |
| 1 | (1,0) | −1 | −1 | hayır | — |
| 1 | (1,1) | +1 | −1 | evet | (1, 1, 0) |
| 2 | (0,0) | −1 | 0 | evet | (1, 1, −1) |
| 2 | (0,1) | −1 | 0 | evet | (1, 0, −2) |
| 2 | (1,0) | −1 | −1 | hayır | — |
| 2 | (1,1) | +1 | −1 | evet | (2, 1, −1) |

Böyle devam edince epoch başına hata sayıları $2, 3, 3, 2, 2, 3, 2, 1, 0$ olur; toplam **18 hata**, 9. epoch'ta hiç hata yok ve son ağırlık $w = (3, 2, -4)$: $3x_1 + 2x_2 > 4$ yalnızca $(1,1)$ için doğrudur. Sınıfların arası dar (marj küçük) olduğu için 4 örneklik bir problem bile 18 güncelleme istiyor. Novikoff sınırıyla karşılaştıralım: bias'lı girdilerde $R = \|(1,1,1)\| = \sqrt3$; en iyi yön $u \propto (2, 2, -3)$ ve marj $\gamma^* = 1/\sqrt{17} = 0.2425$ (üç örnek $y\,w^\top x = 1$ ile sınıra eşit uzaklıkta). Sınır $R^2/\gamma^{*2} = 3 \cdot 17 = 51$, ölçülen 18.

## 4. Kod

Aşağıdaki betik tek başına çalışır (NumPy; 7. bölümde karşılaştırma için `SVC`, 9. bölümde `Perceptron` amacıyla scikit-learn).

```python
import numpy as np

def perceptron(X, y, epochs=100, eta=1.0, shuffle=False, seed=0, w0=None, log=False):
    """y in {-1,+1}. X bias sütununu içermeli. Döner: w, toplam hata, epoch başına hata listesi"""
    rng = np.random.default_rng(seed)
    w = np.zeros(X.shape[1]) if w0 is None else w0.astype(float).copy()
    per_epoch, total = [], 0
    for ep in range(epochs):
        idx = rng.permutation(len(X)) if shuffle else np.arange(len(X))
        m = 0
        for i in idx:
            if y[i] * (w @ X[i]) <= 0:
                w += eta * y[i] * X[i]
                m += 1
                if log:
                    print(f"  epoch {ep+1} örnek {i}: hata -> w = {w}")
        per_epoch.append(m); total += m
        if m == 0:
            break
    return w, total, per_epoch

def averaged_perceptron(X, y, epochs=20, seed=0):
    rng = np.random.default_rng(seed)
    w = np.zeros(X.shape[1]); wsum = np.zeros_like(w); c = 0
    hist_last, hist_avg = [], []
    for ep in range(epochs):
        for i in rng.permutation(len(X)):
            if y[i] * (w @ X[i]) <= 0:
                w += y[i] * X[i]
            wsum += w; c += 1
        hist_last.append(w.copy()); hist_avg.append(wsum / c)
    return hist_last, hist_avg

def addb(X):
    return np.hstack([X, np.ones((len(X), 1))])

print("=== 1. Elle örnek (AND kapısı, y∈{-1,+1}) ===")
Xand = addb(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float))
yand = np.array([-1, -1, -1, 1])
w, tot, pe = perceptron(Xand, yand, log=True)
print("w =", w, "toplam hata =", tot, "epoch başına:", pe)
print("tahminler:", np.sign(Xand @ w))

print("\n=== 2. eta'nın (w0=0 iken) önemsizliği ===")
g = np.random.default_rng(1)
Xs = g.normal(size=(200, 2)); ys = np.where(Xs @ [2, -1] + 0.3 > 0, 1, -1)
Xsb = addb(Xs)
w1, t1, _ = perceptron(Xsb, ys, eta=1.0, shuffle=True, seed=3)
w2, t2, _ = perceptron(Xsb, ys, eta=0.001, shuffle=True, seed=3)
print("eta=1 hata", t1, "eta=0.001 hata", t2, "w1/w2 =", w1 / w2)
w3, t3, _ = perceptron(Xsb, ys, eta=0.001, shuffle=True, seed=3, w0=np.array([1.0, 1.0, 1.0]))
print("w0=(1,1,1), eta=0.001: hata", t3)

print("\n=== 3. Novikoff sınırı (R/gamma)^2 ===")
def margin_data(gam, n=500, d=5, seed=0):
    g = np.random.default_rng(seed)
    u = np.ones(d) / np.sqrt(d)
    X = []
    while len(X) < n:
        x = g.uniform(-1, 1, size=d)
        if abs(x @ u) >= gam:
            X.append(x)
    X = np.array(X); y = np.sign(X @ u)
    return X, y, u
print(f"{'gamma':>6} {'R':>6} {'sınır':>8} {'ort.hata':>9} {'maks.hata':>9} {'epoch':>6}")
for gam in [0.5, 0.2, 0.1, 0.05, 0.02]:
    X, y, u = margin_data(gam)
    R = np.max(np.linalg.norm(X, axis=1))
    gm = np.min(y * (X @ u))   # gerçek marj (>= gam)
    errs, eps = [], []
    for s in range(20):
        w, tot, pe = perceptron(X, y, epochs=10000, shuffle=True, seed=s)
        assert pe[-1] == 0
        errs.append(tot); eps.append(len(pe))
    print(f"{gam:6.2f} {R:6.3f} {(R/gm)**2:8.0f} {np.mean(errs):9.1f} {max(errs):9d} {np.mean(eps):6.1f}")

print("\n=== 4. Bias'sız perceptron ===")
g = np.random.default_rng(2)
Xo = g.normal(size=(200, 2)) + [3, 3]
yo = np.where(Xo[:, 0] > 3, 1, -1)
w, tot, pe = perceptron(Xo, yo, epochs=200, shuffle=True)
acc_nb = np.mean(np.sign(Xo @ w) == yo)
w, tot, pe = perceptron(addb(Xo), yo, epochs=200, shuffle=True)
acc_b = np.mean(np.sign(addb(Xo) @ w) == yo)
print(f"bias'sız doğruluk {acc_nb:.3f} | bias'lı doğruluk {acc_b:.3f}, epoch {len(pe)}")

print("\n=== 5. XOR: döngü ===")
Xx = addb(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float))
yx = np.array([-1, 1, 1, -1])
w, tot, pe = perceptron(Xx, yx, epochs=12)
print("epoch başına hata:", pe)
seen = {}
w = np.zeros(3); states = []
for ep in range(12):
    for i in range(4):
        if yx[i] * (w @ Xx[i]) <= 0:
            w = w + yx[i] * Xx[i]
    states.append(w.tolist())
print("epoch sonu ağırlıklar (ilk 3):", states[:3])
# özellik eklemek: x1*x2
Xx2 = np.hstack([Xx[:, :2], (Xx[:, 0] * Xx[:, 1])[:, None], Xx[:, 2:]])
w, tot, pe = perceptron(Xx2, yx, epochs=100)
print("x1*x2 eklenince: w =", w, "epoch", len(pe), "toplam hata", tot, "tahmin", np.sign(Xx2 @ w))

print("\n=== 6. Gürültülü veri: son ağırlık vs ortalama perceptron vs pocket ===")
g = np.random.default_rng(5)
def noisy(n):
    X = g.normal(size=(n, 2))
    y = np.where(X @ [1, 1] > 0, 1, -1)
    flip = g.random(n) < 0.10
    y[flip] *= -1
    return addb(X), y
Xtr, ytr = noisy(300); Xte, yte = noisy(5000)
hl, ha = averaged_perceptron(Xtr, ytr, epochs=30, seed=0)
acc = lambda w, X, y: np.mean(np.sign(X @ w) == y)
al = np.array([acc(w, Xte, yte) for w in hl]); aa = np.array([acc(w, Xte, yte) for w in ha])
print("son-ağırlık test doğr. epoch 1..10:", np.round(al[:10], 3))
print("ortalama    test doğr. epoch 1..10:", np.round(aa[:10], 3))
print(f"epoch 11-30: son-ağırlık ort {al[10:].mean():.3f} std {al[10:].std():.3f} min {al[10:].min():.3f} | ortalama ort {aa[10:].mean():.3f} std {aa[10:].std():.3f} min {aa[10:].min():.3f}")
print("Bayes optimum ~ 0.900")
# pocket: eğitim hatası en düşük w'yu tut
rng = np.random.default_rng(0); w = np.zeros(3); best = w.copy(); besterr = 1.0
for ep in range(30):
    for i in rng.permutation(len(Xtr)):
        if ytr[i] * (w @ Xtr[i]) <= 0:
            w = w + ytr[i] * Xtr[i]
            e = 1 - acc(w, Xtr, ytr)
            if e < besterr:
                besterr, best = e, w.copy()
print(f"pocket: eğitim hatası {besterr:.3f}, test doğr. {acc(best, Xte, yte):.3f}")
# son ağırlığın eğitim seti üzerinde hatası
print("son ağırlık eğitim doğr. son 5 epoch:", [round(float(acc(w, Xtr, ytr)), 3) for w in hl[-5:]])

print("\n=== 7. Marj: perceptron çözümü vs maksimum marj ===")
X, y, u = margin_data(0.1, n=200, d=2, seed=1)
Xb = addb(X)
margins = []
for s in range(20):
    w, _, _ = perceptron(Xb, y, epochs=10000, shuffle=True, seed=s)
    margins.append(np.min(y * (Xb @ w)) / np.linalg.norm(w[:2]))
from sklearn.svm import SVC
svm = SVC(kernel="linear", C=1e6).fit(X, y)
svm_m = 1 / np.linalg.norm(svm.coef_)
print(f"perceptron geometrik marj: ort {np.mean(margins):.4f} min {np.min(margins):.4f} maks {np.max(margins):.4f}; SVM marjı {svm_m:.4f}")
# test: marjın genellemeye etkisi
g2 = np.random.default_rng(9)
Xt = g2.uniform(-1, 1, size=(20000, 2)); yt = np.sign(Xt @ u)
accs = []
for s in range(20):
    w, _, _ = perceptron(Xb, y, epochs=10000, shuffle=True, seed=s)
    accs.append(np.mean(np.sign(addb(Xt) @ w) == yt))
print(f"perceptron test doğr. ort {np.mean(accs):.4f} min {np.min(accs):.4f}; SVM {np.mean(svm.predict(Xt) == yt):.4f}")

print("\n=== 8. Çekirdek (dual) perceptron: iç içe halkalar ===")
g = np.random.default_rng(4)
def rings(n):
    r = np.where(g.random(n) < 0.5, 1.0, 2.0); th = g.uniform(0, 2*np.pi, n)
    X = np.c_[r*np.cos(th), r*np.sin(th)] + g.normal(0, 0.15, (n, 2))
    return X, np.where(r > 1.5, 1, -1)
Xr, yr = rings(300); Xrt, yrt = rings(2000)
w, tot, pe = perceptron(addb(Xr), yr, epochs=50, shuffle=True)
print(f"doğrusal perceptron: son epoch eğitim hatası {pe[-1]}, test doğr. {np.mean(np.sign(addb(Xrt) @ w) == yrt):.3f}")
def kern(A, B, gamma=1.0):
    return np.exp(-gamma * ((A[:, None, :] - B[None, :, :])**2).sum(-1))
K = kern(Xr, Xr)
alpha = np.zeros(len(Xr)); rng = np.random.default_rng(0)
for ep in range(100):
    m = 0
    for i in rng.permutation(len(Xr)):
        if yr[i] * ((alpha * yr) @ K[:, i]) <= 0:
            alpha[i] += 1; m += 1
    if m == 0: break
pred = np.sign((alpha * yr) @ kern(Xr, Xrt))
print(f"RBF çekirdek perceptron: epoch {ep+1}, destek (alpha>0) {np.sum(alpha>0)}/{len(Xr)}, test doğr. {np.mean(pred == yrt):.3f}")

print("\n=== 9. sklearn karşılığı ===")
from sklearn.linear_model import Perceptron
clf = Perceptron(max_iter=1000, tol=None, shuffle=False, eta0=1.0).fit(Xand[:, :2], yand)
print("sklearn AND: coef", clf.coef_, "intercept", clf.intercept_, "tahmin", clf.predict(Xand[:, :2]))
clf = Perceptron(max_iter=1000, tol=None, shuffle=False).fit(Xtr[:, :2], ytr)
print(f"sklearn gürültülü veri (shuffle=False, tol=None) test doğr. {clf.score(Xte[:, :2], yte):.3f}")
```

Beklenen çıktı (özet; NumPy 2.5, scikit-learn 1.10):

```text
=== 1. Elle örnek (AND kapısı, y∈{-1,+1}) ===
w = [ 3.  2. -4.] toplam hata = 18 epoch başına: [2, 3, 3, 2, 2, 3, 2, 1, 0]
=== 2. eta'nın (w0=0 iken) önemsizliği ===
eta=1 hata 59 eta=0.001 hata 59 w1/w2 = [1000. 1000. 1000.]
w0=(1,1,1), eta=0.001: hata 1663
=== 3. Novikoff sınırı (R/gamma)^2 ===
 gamma      R    sınır  ort.hata maks.hata  epoch
  0.50  2.066       17       4.0         6    2.0
  0.20  2.001       99       9.5        14    2.2
  0.10  2.001      395      23.7        37    3.3
  0.05  2.001     1526      50.9        78    6.0
  0.02  2.001     8757     159.3       216   15.3
=== 4. Bias'sız perceptron ===
bias'sız doğruluk 0.495 | bias'lı doğruluk 1.000, epoch 11
=== 5. XOR: döngü ===
epoch başına hata: [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4]
epoch sonu ağırlıklar (ilk 3): [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
x1*x2 eklenince: w = [ 2.  2. -5. -1.] epoch 12 toplam hata 29 tahmin [-1.  1.  1. -1.]
=== 6. Gürültülü veri: son ağırlık vs ortalama perceptron vs pocket ===
son-ağırlık test doğr. epoch 1..10: [0.871 0.876 0.745 0.801 0.667 0.814 0.811 0.604 0.814 0.491]
ortalama    test doğr. epoch 1..10: [0.894 0.888 0.896 0.894 0.885 0.883 0.886 0.887 0.887 0.888]
epoch 11-30: son-ağırlık ort 0.784 std 0.121 min 0.463 | ortalama ort 0.885 std 0.002 min 0.883
pocket: eğitim hatası 0.110, test doğr. 0.901
=== 7. Marj: perceptron çözümü vs maksimum marj ===
perceptron geometrik marj: ort 0.0442 min 0.0013 maks 0.0979; SVM marjı 0.1021
perceptron test doğr. ort 0.9697 min 0.9474; SVM 0.9994
=== 8. Çekirdek (dual) perceptron: iç içe halkalar ===
doğrusal perceptron: son epoch eğitim hatası 137, test doğr. 0.488
RBF çekirdek perceptron: epoch 4, destek (alpha>0) 18/300, test doğr. 0.998
=== 9. sklearn karşılığı ===
sklearn AND: coef [[3. 2.]] intercept [-4.] tahmin [-1 -1 -1  1]
sklearn gürültülü veri (shuffle=False, tol=None) test doğr. 0.817
```

## 5. Sonuçları Okumak

### 5.1 Elle örneğin doğrulanması

Betiğin güncelleme günlüğü Bölüm 3'teki tabloyla satır satır aynıdır ve scikit-learn'ün `Perceptron(shuffle=False, eta0=1.0)` sınıfı da aynı katsayıları ($3, 2$, sapma $-4$) buluyor: scikit-learn'ün perceptron'u tam olarak bu kuraldır (`SGDClassifier(loss="perceptron", learning_rate="constant", eta0=1, penalty=None)` ile eşdeğerdir).

### 5.2 Öğrenme oranı

$w_0 = 0$ iken $\eta = 1$ ve $\eta = 0.001$ aynı 59 hatayı yapıyor ve son ağırlıklar tam 1000 kat farklı: karar sınırı aynı. Başlangıç $(1,1,1)$ olunca $\eta = 0.001$ ile 1663 hata gerekiyor, çünkü her güncelleme ağırlığı yalnızca $0.001 \cdot \|x\|$ kadar oynatıyor ve yanlış başlangıç yönünü "ezmek" yüzlerce adım sürüyor. Perceptron'da $\eta$ ayarlamak yerine sıfırdan başlamak yeterlidir.

### 5.3 $(R/\gamma)^2$ sınırı

5 boyutlu, $R \approx 2$ olan veride marjı küçülttükçe:

| $\gamma$ | Sınır $(R/\gamma)^2$ | Ort. hata (20 sıra) | En kötü | Epoch |
|---|---|---|---|---|
| 0.50 | 17 | 4.0 | 6 | 2.0 |
| 0.20 | 99 | 9.5 | 14 | 2.2 |
| 0.10 | 395 | 23.7 | 37 | 3.3 |
| 0.05 | 1526 | 50.9 | 78 | 6.0 |
| 0.02 | 8757 | 159.3 | 216 | 15.3 |

- Sınır hiçbir zaman aşılmıyor (teorem bir **en kötü durum** garantisidir, rastgele sırada gerçek sayı çok daha küçük).
- Marj 25 kat küçülünce ($0.5 \to 0.02$) hata sayısı ~40 kat artıyor: "zor" problem, sınıfların birbirine çok yaklaştığı problemdir. Örnek sayısı aynı (500) kalmasına rağmen epoch sayısı 2'den 15'e çıkıyor.
- Pratik sonuç: perceptron ayrılabilir veride **her zaman** durur, ama ne zaman duracağı verinin marjına bağlıdır; çok küçük marjda "yakınsamadı" ile "ayrılamaz" ayırt edilemez.

### 5.4 Sapma (bias) terimi

$(3, 3)$ etrafına yerleşmiş ve sınırı $x_1 = 3$ olan veride, sabit 1 sütunu eklenmezse karar sınırı orijinden geçmek zorundadır ve doğruluk 0.495'te (yazı-tura) kalıyor; bias'lı sürüm 11 epoch'ta 1.000'a ulaşıyor. Alternatif çözüm, veriyi önce merkezlemektir (ortalamayı çıkarmak).

### 5.5 XOR: ağırlıklar tam olarak başa dönüyor

Sabit sırayla ve $w_0 = 0$ ile bir epoch'u elle izleyelim: $(0,0)$: $0 \le 0$ hata, $w = (0,0,-1)$; $(0,1)$: $-1$, hata, $w = (0,1,0)$; $(1,0)$: $0$, hata, $w = (1,1,1)$; $(1,1)$: $y = -1$ ve $w^\top x = 3$, hata, $w = (0,0,0)$. Dört örneğin dördü de hatalı ve epoch sonunda ağırlık **tam olarak sıfıra** dönüyor: algoritma aynı döngüyü sonsuza kadar tekrarlar. Bu, döngü teoreminin en çıplak örneğidir: ayrılamayan veride ağırlıklar sınırlı bir kümede dolaşır ama hiçbir yere varmaz.

Çözümün iki yolu var: 

1. **Özellik eklemek:** $x_1 x_2$ sütunu eklenince veri 3 boyutta ayrılabilir hâle gelir ve perceptron 12 epoch'ta (29 hata) $w = (2, 2, -5, -1)$ bulur: $2x_1 + 2x_2 - 5x_1x_2 - 1 > 0$ yalnızca $(0,1)$ ve $(1,0)$ için doğrudur.
2. **Gizli katman:** Geri yayılım notundaki iki katmanlı ağ bu özelliği kendisi öğrenir. (Basamak fonksiyonunun türevi sıfır olduğu için perceptron kuralı çok katmana genişletilemez; geri yayılım sigmoid/tanh gibi türevlenebilir aktivasyonlara bu yüzden ihtiyaç duyar.)

### 5.6 Gürültülü veri: son ağırlığa güvenmemek

Etiketlerin %10'u ters çevrilmiş (Bayes optimumu ≈ 0.90) 300 örneklik eğitim setinde:

| Yöntem | Test doğruluğu (epoch 11–30) |
|---|---|
| Son ağırlık | ort 0.784, std 0.121, en kötü **0.463** |
| Ortalama perceptron | ort 0.885, std **0.002**, en kötü 0.883 |
| Pocket (en iyi eğitim hatası) | 0.901 |

Son ağırlık her epoch'un sonunda, o anda rastlanan gürültülü bir örnek yüzünden yapılmış bir güncellemenin izini taşır: 10. epoch'ta test doğruluğu 0.491'e, 30. epoch'ta eğitim doğruluğu 0.573'e düşüyor. Epoch sayısını "biraz daha eğiteyim" diye artırmak bu durumu düzeltmez, yalnızca hangi noktada durduğunuzu değiştirir. Ortalama perceptron aynı güncellemeleri kullanır ama dalgalanmanın ortalamasını aldığı için neredeyse sabit kalır; pocket ise Bayes optimumuna ulaşıyor (bedeli her güncellemede bir tam eğitim seti değerlendirmesi).

scikit-learn'ün `Perceptron`'u son ağırlığı döndürür: aynı veride `tol=None, shuffle=False` ile 0.817 veriyor. Varsayılan ayarlardaki `tol` tabanlı erken durdurma ve `early_stopping=True` seçeneği bu dalgalanmayı kısmen yumuşatır, ama ortalama alma içermez. Ortalama için `SGDClassifier(loss="perceptron", average=True)` kullanılabilir.

### 5.7 Marj: "ayırdım" ile "iyi ayırdım" farklıdır

2 boyutlu, gerçek marjı 0.1 olan ayrılabilir veride perceptron her çalıştırmada eğitim hatası 0 olan bir sınır buluyor, ama bu sınırın en yakın örneğe uzaklığı 0.0013 ile 0.098 arasında değişiyor (ortalama 0.044). Sert marjlı SVM 0.102 ile maksimumu buluyor. Test doğruluğunda fark: perceptron ort 0.970 (en kötü 0.947), SVM 0.999. Perceptron'un kaybında marj terimi olmadığı için "ilk bulduğu" ayırıcıda durur; SVM ise ayırıcılar arasından en geniş koridoru seçer. Hinge kaybı (SVM notu) tam olarak bu "1" marj payını ekleyerek perceptron'u SVM'e dönüştürür.

### 5.8 Çekirdek perceptron

İç içe iki halkada doğrusal perceptron hiç yakınsamıyor (50. epoch'ta hâlâ 137 hata, test 0.488). RBF çekirdekli dual perceptron ($\gamma = 1$) 4 epoch'ta sıfır eğitim hatasına ulaşıyor ve test doğruluğu 0.998; 300 örnekten yalnızca 18'inde $\alpha_i > 0$. Yani çekirdek perceptron, SVM'den çok daha basit bir kuralla, seyrek bir "destek kümesi" ile doğrusal olmayan bir sınır öğreniyor. Bedel: tahmin maliyeti destek sayısıyla orantılıdır ve ayrılamayan veride destek kümesi sürekli büyür.

## 6. Kütüphanelerde Karşılığı

```python
from sklearn.linear_model import Perceptron, SGDClassifier

# Klasik perceptron (son ağırlık); sapma otomatik eklenir, y {0,1} veya {-1,+1} olabilir
clf = Perceptron(max_iter=1000, tol=1e-3, eta0=1.0, shuffle=True, random_state=0)
clf.fit(X_train, y_train)

# Ortalama perceptron
avg = SGDClassifier(loss="perceptron", learning_rate="constant", eta0=1.0,
                    penalty=None, average=True, random_state=0).fit(X_train, y_train)

# Marjlı akrabası: doğrusal SVM (hinge kaybı)
svm = SGDClassifier(loss="hinge", alpha=1e-4).fit(X_train, y_train)
```

- `Perceptron`, `SGDClassifier(loss="perceptron", eta0=1, learning_rate="constant", penalty=None)` ile aynıdır; `penalty="l2"` ile düzenlileştirme eklenebilir.
- Çok sınıflı problemlerde scikit-learn bire-karşı-hepsi (OvR) kullanır. Alternatif olarak çok sınıflı perceptron her sınıfa bir ağırlık vektörü tutar ve hata durumunda doğru sınıfın vektörünü $+x$, tahmin edilen sınıfınkini $-x$ günceller.
- Çekirdek perceptron scikit-learn'de hazır yoktur; Bölüm 4'teki 10 satırlık dual döngü yeterlidir. Büyük veride `Nystroem`/`RBFSampler` ile yaklaşık özellik üretip doğrusal `Perceptron` kullanmak (çekirdek hilesi notu) daha ölçeklenebilirdir.
- PyTorch/Keras'ta perceptron, tek `Linear`/`Dense` katman + basamak fonksiyonudur; basamağın gradyanı sıfır olduğu için pratikte yerine sigmoid + log-kayıp, yani lojistik regresyon eğitilir.

## 7. Sık Yapılan Hatalar

1. **Etiketleri {0, 1} bırakıp $w \leftarrow w + y\,x$ kuralını kullanmak.** $y = 0$ olan örnekler hiç güncelleme üretmez; ya $y \in \{-1,+1\}$'e çevirin ya da $w \leftarrow w + (y - \hat y)\,x$ biçimini kullanın.
2. **Hata koşulunu $< 0$ yazmak.** $w = 0$ başlangıcında $w^\top x = 0$ olur ve hiçbir örnek hata sayılmaz: algoritma sıfır ağırlıkla "yakınsamış" görünür. Koşul $\le 0$ olmalıdır.
3. **Sapma sütununu unutmak.** Sınır orijinden geçmeye zorlanır (Bölüm 5.4'te 0.495).
4. **Ayrılamayan veride son ağırlığı raporlamak.** Test doğruluğu 0.46 ile 0.89 arasında zıplayabilir; ortalama perceptron veya pocket kullanın.
5. **Ölçeklemeyi ihmal etmek.** Kuralda $\eta$ önemsizdir ama **özellikler arası** ölçek önemlidir: $R$ büyük özelliklerin etkisiyle şişer, göreli marj küçülür ve $(R/\gamma)^2$ sınırı, dolayısıyla güncelleme sayısı, artar. Standartlaştırma genellikle yakınsamayı hızlandırır.
6. **"Eğitim hatası 0 = iyi model" sanmak.** Perceptron'un bulduğu ayırıcı sınıflara çok yakın geçebilir (marj 0.0013); genelleme için marjı büyük bir çözüm (SVM) veya ortalama alınmış ağırlıklar daha güvenilirdir.
7. **Sabit sırada eğitmek.** Sıralı (ör. önce tüm negatifler) veride perceptron bir sınıfa doğru sürüklenir; her epoch'ta karıştırın.

## 8. Alıştırma

**Soru.** OR kapısı: $x \in \{(0,0), (0,1), (1,0), (1,1)\}$, yalnızca $(0,0)$ negatif. Bias'lı girdiler, $w_0 = 0$, $\eta = 1$, sabit sıra.

(a) İlk iki epoch'u elle izleyin. Her güncellemeden sonra $w$ nedir?
(b) Algoritma kaçıncı epoch'ta hatasız bir tur atar ve son ağırlık nedir?
(c) OR için Novikoff sınırını hesaplayın ($u \propto (2, 2, -1)$ yönünü deneyin). Ölçtüğünüz hata sayısıyla karşılaştırın.
(d) Bu dört örneğe bir beşinci örnek olarak $(1, 1)$'i **negatif** etiketle ekleyin. Ne olur, neden?

**Çözüm.**

(a) Epoch 1: $(0,0)$: $w^\top x = 0 \le 0$, hata → $w = (0, 0, -1)$. $(0,1)$: $-1$, $y = +1$, hata → $(0, 1, 0)$. $(1,0)$: $0$, hata → $(1, 1, 1)$. $(1,1)$: $3 > 0$, doğru. Epoch 2: $(0,0)$: $1$, $y = -1$, hata → $(1, 1, 0)$. $(0,1)$: 1, doğru. $(1,0)$: 1, doğru. $(1,1)$: 2, doğru.

(b) Epoch 3: $(0,0)$: $w^\top x = 0 \le 0$, hata → $(1, 1, -1)$; sonra $(0,1)$: 0, hata → $(1, 2, 0)$; $(1,0)$: 1 doğru; $(1,1)$: 3 doğru. Epoch 4: $(0,0)$: 0, hata → $(1, 2, -1)$; $(0,1)$: 1; $(1,0)$: 0, hata → $(2, 2, 0)$; $(1,1)$: 4. Epoch 5: $(0,0)$: 0, hata → $(2, 2, -1)$; diğerleri $1, 1, 3$, doğru. Epoch 6 hatasız: son ağırlık $\mathbf{w = (2, 2, -1)}$, toplam **9 hata**. (Betikteki `perceptron` fonksiyonuyla `y = [-1, 1, 1, 1]` vererek doğrulayabilirsiniz.)

(c) $w = (2,2,-1)$ için $y\,w^\top x$ değerleri $1, 1, 1, 3$; $\|w\| = 3$, yani $\gamma = 1/3$. $R = \sqrt 3$. Sınır $(R/\gamma)^2 = 3 \cdot 9 = \mathbf{27}$; ölçülen 9 hata sınırın altında.

(d) $(1,1)$ hem pozitif hem negatif etiketli olur: aynı girdiye iki farklı etiket veren hiçbir ayırıcı yoktur, veri ayrılamaz. Perceptron sonsuza kadar güncellemeye devam eder (döngü), son ağırlık her epoch'ta farklı olabilir. Burada ortalama perceptron veya pocket, 5 örnekten en fazla 4'ünü doğru sınıflandıran kararlı bir çözüm verir.

**Ek deneme:** Betiğin 6. bölümünde gürültü oranını `0.10`'dan `0.0`'a ve `0.25`'e değiştirin. (i) Gürültü yokken son ağırlık ile ortalama perceptron arasındaki fark kapanıyor mu? (ii) %25 gürültüde son ağırlığın en kötü test doğruluğu nereye iniyor? (iii) 3. bölümde `d=5` yerine `d=50` alıp sınırın ve ölçülen hata sayısının boyuttan bağımsız olup olmadığını kontrol edin (ipucu: $R$'yi de yazdırın; $d$ ile birlikte $R$ büyür).
