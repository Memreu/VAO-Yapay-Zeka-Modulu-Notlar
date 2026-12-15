# Dropout'u Sıfırdan Yazmak: Ters Dropout, 1/(1−p) Ölçeği, Aşırı Güven ve MC Dropout

> **Bağlantılı olduğu dersler:** Ders 3 – Derin Öğrenme Mimarileri · Ders 6 – Yapay Sinir Ağları · Ek not 2026-11-27 (Geri Yayılım), Ek not 2026-12-01 (Bagging), Ek not 2026-12-10 (Olasılık Kalibrasyonu), Ek not 2026-12-14 (Batch Norm)
> **Seviye:** Orta · **Gereksinim:** Python 3.8+ ve NumPy (Bölüm 4'teki betik tek başına çalışır, 4 çekirdekte ~1 dakika sürer)

## 1. Neden Ayrı Bir Not?

Dünkü notta (2026-12-14) Batch Norm'un **eğitim modu / çıkarım modu** farkının ne kadar sinsi bir hata kaynağı olduğunu gördük. Aynı ayrıma sahip ikinci katman dropout'tur (Srivastava, Hinton vd. 2014). Dropout bir düzenlileştirme (regularization) yöntemidir ve fikri tek cümledir: *eğitimde her adımda nöronların rastgele bir kısmını sıfırla.* Ama ayrıntıları — neden $1/(1-p)$ ile çarpıldığı, geri geçişte ne olduğu, çıkarımda neyin "doğru" olduğu — sık karıştırılır. Bu notta:

1. İleri ve geri geçişi elle yazacağız, beklenen değer ve varyansı ölçeceğiz.
2. Gradyan kontrolüyle geri geçişi doğrulayacağız.
3. Aşırı öğrenen bir ağı farklı $p$ değerleriyle eğitip **neyin** iyileştiğini (doğruluk mu, olasılık kalitesi mi?) ölçeceğiz.
4. Çıkarımda "ağırlık ölçekleme" ile **MC dropout** ortalamasını karşılaştıracağız.
5. İki klasik hatayı (eval unutmak, test ölçeğini unutmak) sayılarla göstereceğiz.

## 2. İleri ve Geri Geçiş

Bir gizli katmanın aktivasyonları $h$ olsun, $p$ **bırakma (drop) olasılığı** olsun. Her eleman için bağımsız bir Bernoulli maskesi çekilir: $r_i = 1$ (olasılık $1-p$) ya da $0$ (olasılık $p$).

**Ters (inverted) dropout** — bugün bütün kütüphanelerin kullandığı biçim:

$$\text{eğitim: } \tilde h_i = \frac{r_i\,h_i}{1-p}, \qquad \text{çıkarım: } \tilde h_i = h_i.$$

$1/(1-p)$ çarpanı beklenen değeri korur:

$$\mathbb E[\tilde h_i] = \frac{(1-p)\,h_i}{1-p} = h_i, \qquad \operatorname{Var}[\tilde h_i] = \frac{p}{1-p}\,h_i^2.$$

Böylece çıkarımda hiçbir şey yapmak gerekmez; ağ eğitimde gördüğü ölçeğin **ortalamasını** görür.

**Klasik (orijinal makaledeki) dropout** ölçeği çıkarıma bırakır: eğitimde $\tilde h = r\,h$, çıkarımda $\tilde h = (1-p)\,h$. Matematiksel olarak eşdeğerdir, ama çıkarım kodunu değiştirmeyi gerektirdiği için terk edilmiştir.

**Geri geçiş** çok basittir, çünkü maske sabit bir çarpandır:

$$\frac{\partial L}{\partial h_i} = \frac{r_i}{1-p}\cdot\frac{\partial L}{\partial \tilde h_i}.$$

Yani ileri geçişte kullanılan **aynı maske** gradyana da uygulanır: sıfırlanan nöronun o adımda gradyanı da sıfırdır, ağırlıkları güncellenmez.

### 2.1 Elle bir örnek

$h = [2,\ 0,\ 4,\ 1]$, $p = 0.5$, çekilen maske $r = [1,\ 0,\ 0,\ 1]$:

- İleri: $\tilde h = [2,0,0,1]\cdot\frac{1}{0.5} = [4,\ 0,\ 0,\ 2]$.
- Yukarıdan gelen gradyan $\partial L/\partial \tilde h = [0.1,\ 0.2,\ 0.3,\ 0.4]$ ise geri: $\partial L/\partial h = [0.2,\ 0,\ 0,\ 0.8]$.

Dikkat: $h_3 = 4$ büyük bir aktivasyondu ama bu adımda maske onu kapattı; ağ bu adımda **onsuz** tahmin yapmak zorunda kaldı. Dropout'un düzenlileştirici etkisi buradan gelir: hiçbir nöron, belirli bir başka nöronun her zaman orada olacağına güvenemez (makalenin deyişiyle *co-adaptation* engellenir).

### 2.2 Topluluk (ensemble) yorumu

$n$ nöronlu bir katmanda $2^n$ farklı maske, yani $2^n$ farklı **alt ağ** vardır; iki adet 256'lık katmanda $2^{512}$. Her eğitim adımı bunlardan birini, **ağırlıkları paylaşarak** bir adım eğitir. Çıkarımda ideal olan bütün alt ağların tahminlerinin ortalamasıdır — bu, 2026-12-01 notundaki bagging'in aşırı paylaşımlı bir versiyonudur.

$2^{512}$ ağın ortalaması alınamaz; ters dropout'ta "maskesiz ağı çalıştırmak" bu ortalamaya bir **yaklaşımdır** (*ağırlık ölçekleme çıkarımı*). Doğrusal bir katman için yaklaşım **tamdır**:

$$\mathbb E_r\Big[w^\top \tfrac{r\odot h}{1-p}\Big] = w^\top h.$$

Ama araya ReLU ve sigmoid girince $\mathbb E[f(z)] \neq f(\mathbb E[z])$ (Jensen) ve ikisi ayrışır. Bölüm 4'te bu farkı ölçeceğiz. Ayrışmanın tersinden gidilen yol da vardır: çıkarımda dropout'u **açık** bırakıp $T$ kez çalıştırmak ve ortalamak — **MC dropout** (Gal & Ghahramani 2016).

## 3. Neyi Ölçeceğiz?

- **Veri:** 10 özellik, yalnızca ilk ikisi bilgili: $\text{logit} = 2x_1 - 1.5x_2 + x_1x_2$, etiket bu logit'in sigmoid'inden Bernoulli ile çekiliyor (yani etiketler doğası gereği gürültülü). 300 eğitim, 20 000 test örneği. Gerçek olasılık bilindiği için **Bayes-optimal** doğruluk ve log-kayıp hesaplanabiliyor.
- **Model:** 10–256–256–1 ReLU ağı, He başlatma (2026-12-13), tam yığın gradyan inişi, lr = 0.05, 3000 adım. 300 örnek için ~70 000 parametre: bilerek aşırı öğrenmeye hazır bir kurgu.
- **Metrikler:** doğruluk, log-kayıp (2026-12-10'daki gibi olasılık kalitesini ölçer) ve "0.99'dan daha emin" tahminlerin oranı.

## 4. Kod

```python
import numpy as np

def dropout_fwd(h, p, rng, train=True):
    """Ters (inverted) dropout: eğitimde maske ve 1/(1-p) ölçek, çıkarımda kimlik."""
    if not train or p == 0:
        return h, None
    mask = (rng.random(h.shape) >= p) / (1 - p)
    return h * mask, mask

# --- 1) Beklenen değer ve varyans ---
rng = np.random.default_rng(0)
h = np.array([1., 2., 3., 4.])
outs = np.stack([dropout_fwd(h, 0.5, rng)[0] for _ in range(200_000)])
print("E[çıktı]  :", outs.mean(0).round(3))
print("Var[çıktı]:", outs.var(0).round(3), " teorik p/(1-p)·h² =", (0.5/0.5*h**2))

# --- 2) Veri: 2 bilgili + 8 gürültü özellik, 300 eğitim örneği ---
NF = 10
def make(n, rng):
    X = rng.normal(size=(n, NF))
    logit = 2.0*X[:, 0] - 1.5*X[:, 1] + 1.0*X[:, 0]*X[:, 1]
    y = (rng.random(n) < 1/(1+np.exp(-logit))).astype(float)
    return X, y, logit
Xtr, ytr, _ = make(300, np.random.default_rng(1))
Xte, yte, lte = make(20_000, np.random.default_rng(2))
mu, sd = Xtr.mean(0), Xtr.std(0)
Xtr, Xte = (Xtr-mu)/sd, (Xte-mu)/sd

def init(rng, sizes):
    return [(rng.normal(size=(a, b))*np.sqrt(2/a), np.zeros(b))
            for a, b in zip(sizes[:-1], sizes[1:])]

def forward(params, X, p, rng, train, scale=1.0):
    cache, h = [], X
    for i, (W, b) in enumerate(params):
        z = h @ W + b
        if i < len(params) - 1:
            a, m = dropout_fwd(np.maximum(z, 0), p, rng, train)
            cache.append((h, z, m)); h = a * scale
        else:
            cache.append((h, z, None))
    return z[:, 0], cache

def loss_grad(params, X, y, p, rng):
    s, cache = forward(params, X, p, rng, True)
    L = np.mean(np.logaddexp(0, s) - y*s)
    d = ((1/(1+np.exp(-s)) - y)/len(y))[:, None]
    grads = [None]*len(params)
    for i in reversed(range(len(params))):
        hin, z, m = cache[i]; W, b = params[i]
        grads[i] = (hin.T @ d, d.sum(0))
        if i > 0:
            d = d @ W.T
            _, zp, mp = cache[i-1]
            if mp is not None:
                d = d * mp          # ileri geçişteki AYNI maske
            d = d * (zp > 0)
    return L, grads

def evaluate(params, X, y, p, rng, mc=0, scale=1.0):
    if mc:
        pr = np.mean([1/(1+np.exp(-forward(params, X, p, rng, True)[0])) for _ in range(mc)], 0)
    else:
        pr = 1/(1+np.exp(-forward(params, X, p, rng, False, scale)[0]))
    pr = np.clip(pr, 1e-12, 1-1e-12)
    return np.mean((pr > 0.5) == y), -np.mean(y*np.log(pr) + (1-y)*np.log(1-pr)), pr

# --- 3) Gradyan kontrolü: aynı tohum = aynı maske ---
P = init(np.random.default_rng(5), [NF, 16, 16, 1])
args = (Xtr[:20], ytr[:20], 0.5)
_, g = loss_grad(P, *args, np.random.default_rng(9))
W = P[0][0]; i, j, e = 3, 4, 1e-6
W[i, j] += e;   Lp, _ = loss_grad(P, *args, np.random.default_rng(9))
W[i, j] -= 2*e; Lm, _ = loss_grad(P, *args, np.random.default_rng(9)); W[i, j] += e
num = (Lp-Lm)/(2*e)
print(f"gradyan kontrolü: analitik {g[0][0][i,j]:.10f}  sayısal {num:.10f}  göreli fark {abs(num-g[0][0][i,j])/abs(num):.1e}")

# --- 4) p taraması: 10-256-256-1 ReLU ağı, tam yığın GD, lr=0.05, 3000 adım ---
pb = 1/(1+np.exp(-lte))
print(f"Bayes-optimal: test acc {np.mean((pb>0.5)==yte):.4f}  log-kayıp {-np.mean(yte*np.log(pb)+(1-yte)*np.log(1-pb)):.3f}")
models = {}
for p in [0.0, 0.2, 0.5, 0.8]:
    params = init(np.random.default_rng(3), [NF, 256, 256, 1])
    r = np.random.default_rng(4)
    for _ in range(3000):
        _, g = loss_grad(params, Xtr, ytr, p, r)
        params = [(W-0.05*gW, b-0.05*gb) for (W, b), (gW, gb) in zip(params, g)]
    a_tr, l_tr, _ = evaluate(params, Xtr, ytr, p, r)
    a_te, l_te, pr = evaluate(params, Xte, yte, p, r)
    conf = np.mean((pr > 0.99) | (pr < 0.01))
    models[p] = params
    print(f"p={p}: eğitim acc {a_tr:.3f} kayıp {l_tr:.3f} | test acc {a_te:.4f} kayıp {l_te:.3f} | %{100*conf:.1f} tahmin 0.99'dan emin")

# --- 5) Çıkarım: ağırlık ölçekleme vs MC ortalaması, ve iki klasik hata ---
params, r = models[0.5], np.random.default_rng(7)
a, l, pd = evaluate(params, Xte, yte, 0.5, r)
print(f"çıkarım modu (deterministik): acc {a:.4f} kayıp {l:.3f}")
for T in [1, 10, 100]:
    am, lm, pm = evaluate(params, Xte, yte, 0.5, r, mc=T)
    print(f"MC ortalaması T={T:3d}: acc {am:.4f} kayıp {lm:.3f}  ort|p_det−p_mc| {np.mean(np.abs(pd-pm)):.4f}")
ab, lb, _ = evaluate(params, Xte, yte, 0.5, r, scale=1/(1-0.5))
print(f"klasik dropout + test ölçeğini unutmak (her katman ×2): acc {ab:.4f} kayıp {lb:.3f}")
```

Çıktı:

```
E[çıktı]  : [1.001 2.    2.994 4.   ]
Var[çıktı]: [ 1.  4.  9. 16.]  teorik p/(1-p)·h² = [ 1.  4.  9. 16.]
gradyan kontrolü: analitik 0.0006788561  sayısal 0.0006788561  göreli fark 7.9e-08
Bayes-optimal: test acc 0.8169  log-kayıp 0.400
p=0.0: eğitim acc 1.000 kayıp 0.003 | test acc 0.7704 kayıp 1.251 | %68.4 tahmin 0.99'dan emin
p=0.2: eğitim acc 1.000 kayıp 0.003 | test acc 0.7701 kayıp 1.194 | %66.6 tahmin 0.99'dan emin
p=0.5: eğitim acc 0.983 kayıp 0.100 | test acc 0.7691 kayıp 0.633 | %35.3 tahmin 0.99'dan emin
p=0.8: eğitim acc 0.810 kayıp 0.366 | test acc 0.7492 kayıp 0.480 | %5.3 tahmin 0.99'dan emin
çıkarım modu (deterministik): acc 0.7691 kayıp 0.633
MC ortalaması T=  1: acc 0.7645 kayıp 0.782  ort|p_det−p_mc| 0.1096
MC ortalaması T= 10: acc 0.7847 kayıp 0.532  ort|p_det−p_mc| 0.0612
MC ortalaması T=100: acc 0.7861 kayıp 0.507  ort|p_det−p_mc| 0.0544
klasik dropout + test ölçeğini unutmak (her katman ×2): acc 0.7758 kayıp 1.956
```

## 5. Sonuçları Okumak

### 5.1 Beklenen değer, varyans ve gradyan

- 200 000 çekilişte ortalama $[1, 2, 3, 4]$'e, varyans $p/(1-p)\cdot h^2 = h^2$'ye (p = 0.5 için) oturuyor. $1/(1-p)$ ölçeği beklenen değeri koruyor, ama dropout **gürültü ekliyor**; bu gürültünün büyüklüğü aktivasyonun karesiyle orantılı.
- Gradyan kontrolü $7.9\times10^{-8}$ göreli farkla geçiyor. Püf noktası: sayısal türevi alırken **aynı tohumu** (aynı maskeyi) kullanmak. Her değerlendirmede farklı maske çekilirse $L(w+\epsilon)$ ile $L(w-\epsilon)$ farklı ağlara ait olur ve kontrol anlamsızlaşır — dropout'lu ağda gradyan kontrolü yaparken ya maskeyi sabitleyin ya dropout'u kapatın.

### 5.2 Dropout neyi iyileştirdi?

| p | Eğitim acc | Test acc | Test log-kayıp | 0.99'dan emin tahmin |
|---|---|---|---|---|
| 0.0 | 1.000 | 0.7704 | 1.251 | %68.4 |
| 0.2 | 1.000 | 0.7701 | 1.194 | %66.6 |
| 0.5 | 0.983 | 0.7691 | 0.633 | %35.3 |
| 0.8 | 0.810 | 0.7492 | 0.480 | %5.3 |
| *Bayes-optimal* | — | *0.8169* | *0.400* | — |

1. **Doğruluk neredeyse hiç değişmedi** (0.770 → 0.769), p = 0.8'de ise düştü (0.749). Bu veride tek başına doğruluğa bakan biri "dropout işe yaramıyor" derdi.
2. **Log-kayıp yarıya indi** (1.251 → 0.633 → 0.480). Dropout'suz ağ 300 eğitim örneğini ezberlemiş (eğitim kaybı 0.003) ve test tahminlerinin %68'inde 0.99'dan emin — oysa gerçek olasılıklar bu kadar uç değil. Yanlış çıkan her "%99 eminim" tahmini log-kayba $-\ln 0.01 \approx 4.6$ ekler. Dropout'un burada asıl yaptığı, ağın **aşırı güvenini** törpülemek.
3. **p = 0.2 bu kurguda neredeyse etkisiz.** 256 nöronlu katmanda %20'yi kapatmak, 300 örneği ezberlemeyi engellemeye yetmiyor. Düzenlileştirmenin dozu veri/parametre oranına göre seçilmeli; "0.2 iyi bir varsayılan" diye bir şey yok.
4. **p = 0.8 eksik öğreniyor** (eğitim acc 0.810): bir yandan log-kaybı en iyisi, öte yandan doğruluğu en kötüsü. $p$ bir yanlılık–varyans düğmesidir; doğrulama setinde ve **asıl önemsediğiniz metrikte** ayarlanmalıdır (2026-11-21).
5. Hiçbiri Bayes-optimal'e (0.817 / 0.400) yaklaşamadı: 8 gürültü özelliği ve 300 örnekle model, $x_1 x_2$ etkileşimini gürültüden ayırmakta zorlanıyor. Dropout sihirli bir değnek değil; daha fazla veri veya daha küçük model çoğu zaman daha etkilidir.

> Not: Sonuçlar tek bir tohumla alındı; farklı tohumlarda test doğruluğu ±0.01 civarında oynar. Log-kayıptaki fark (1.25 vs 0.63) bu oynamadan çok daha büyüktür.

### 5.3 Çıkarım: deterministik mi, MC ortalaması mı?

p = 0.5 ile eğitilmiş aynı ağ:

| Çıkarım yöntemi | Test acc | Test log-kayıp |
|---|---|---|
| Dropout kapalı (ağırlık ölçekleme) | 0.7691 | 0.633 |
| Dropout açık, tek geçiş (T = 1) | 0.7645 | 0.782 |
| MC ortalaması, T = 10 | 0.7847 | 0.532 |
| MC ortalaması, T = 100 | 0.7861 | 0.507 |

- **T = 1, "eval modunu unutmak" demektir**: tahminler gürültülü ve tekrarlanamaz (aynı girdiye her çağrıda farklı cevap), her iki metrik de kötüleşiyor.
- **Deterministik ve MC tahminleri aynı değil**: olasılıklar arasında ortalama 0.054 fark var. Bölüm 2.2'deki gibi, doğrusal olmayan katmanlar yüzünden ağırlık ölçekleme yalnızca bir yaklaşım.
- **MC ortalaması burada daha iyi** (log-kayıp 0.633 → 0.507, doğruluk +0.017). Bedeli: çıkarım maliyeti $T$ kat. Kazancın çoğu T = 10'da geliyor.
- MC dropout ayrıca her tahmin için bir **belirsizlik ölçüsü** verir: $T$ geçişin standart sapması. Bu, Bayesçi bir sinir ağının kaba ama ucuz bir yaklaşımıdır (gerçek bir posterior değildir; belirsizliği çoğu zaman olduğundan az gösterir).

### 5.4 Klasik dropout + test ölçeğini unutmak

Klasik dropout ile eğitip çıkarımda $(1-p)$ ile çarpmayı unutmak, ters dropout'lu ağda her gizli katmanı $1/(1-p) = 2$ ile çarpmakla aynıdır. İki gizli katman ve ReLU ile logit'ler kabaca 4 katına çıkar:

- Doğruluk neredeyse değişmedi (0.7758): ReLU pozitif homojen olduğu için logit'in **işareti** çoğunlukla korunur (sapmalar bu eşitliği bozar, o yüzden birebir değil).
- Log-kayıp **0.633 → 1.956**: olasılıklar uçlara itildi. Yine, yalnızca doğruluğa bakan bu hatayı fark etmez. Ters dropout'un tercih edilmesinin nedeni tam olarak bu hatayı imkânsız kılmasıdır.

## 6. Kütüphanelerdeki Karşılığı

```python
# PyTorch — p = BIRAKMA olasılığı, ters dropout
import torch, torch.nn as nn
model = nn.Sequential(nn.Linear(10, 256), nn.ReLU(), nn.Dropout(p=0.5),
                      nn.Linear(256, 256), nn.ReLU(), nn.Dropout(p=0.5),
                      nn.Linear(256, 1))
model.train()   # maske açık
model.eval()    # maske kapalı — değerlendirmeden önce ŞART

# MC dropout: yalnızca Dropout katmanlarını eğitim moduna al (BN'yi değil!)
model.eval()
for m in model.modules():
    if isinstance(m, nn.Dropout):
        m.train()
with torch.no_grad():
    olas = torch.stack([torch.sigmoid(model(x)) for _ in range(100)]).mean(0)

# Keras — rate = BIRAKMA olasılığı
from tensorflow import keras
katman = keras.layers.Dropout(rate=0.5)
# model.fit → eğitim modu; model.predict / model(x) → çıkarım modu
# MC dropout: model(x, training=True)  (dikkat: BN katmanlarını da eğitim moduna sokar)
```

- **$p$'nin anlamı her yerde aynı değil.** Orijinal makalede $p$ **tutma** (retain) olasılığıdır ($p = 0.5$ gizli, $p = 0.8$ girdi için önerilir); PyTorch `p` ve Keras `rate` **bırakma** olasılığıdır; eski TensorFlow 1 `tf.nn.dropout(x, keep_prob=...)` yine tutma olasılığı alırdı. Kod taşırken $p \leftrightarrow 1-p$ karışıklığı, düzenlileştirmeyi ya tamamen kaldırır ya da ağı boğar.
- **Evrişim katmanlarında** komşu pikseller yüksek korelasyonlu olduğu için tek tek pikselleri düşürmek az bilgi siler; `nn.Dropout2d` / `SpatialDropout2D` **bütün kanalı** düşürür.
- **Transformer'larda** tipik değer $p = 0.1$'dir (dikkat ağırlıklarına, artık bağlantılara ve gömmelere uygulanır).
- **Dropout + Batch Norm:** dropout eğitimde varyansı artırır, çıkarımda bu ek varyans kaybolur; BN'nin koşu istatistikleri eğitimdeki varyansa göre ayarlandığı için çıkarımda kayma oluşur ("variance shift", Li vd. 2019). Pratik öneri: dropout'u son BN katmanından **sonra** koyun ya da BN'li CNN'lerde dropout'u yalnızca sınıflandırıcı başlığında kullanın.

## 7. Sık Yapılan Hatalar

1. **Değerlendirmeden önce `model.eval()` çağırmamak.** Tahminler her çağrıda değişir, metrikler kötüleşir (Bölüm 5.3, T = 1 satırı: log-kayıp 0.633 → 0.782).
2. **Yalnızca doğrulukla değerlendirmek.** Bu deneyde dropout'un etkisi doğrulukta görünmez (0.770 vs 0.769), log-kayıpta ise yarı yarıyadır. Olasılık çıktısı kullanılacaksa log-kayıp/Brier/ECE'ye bakın (2026-12-10).
3. **$p$'yi tutma/bırakma olasılığı olarak karıştırmak** (Bölüm 6). `Dropout(0.8)` PyTorch'ta nöronların %80'ini kapatır.
4. **Klasik dropout'ta test ölçeğini unutmak** — ya da kendi yazdığınız katmanda hem eğitimde $1/(1-p)$ ile hem testte $(1-p)$ ile çarpmak. Her iki durumda logit'ler ölçeğini kaybeder (Bölüm 5.4: log-kayıp 1.956).
5. **Geri geçişte farklı maske kullanmak.** Gradyan, ileri geçişteki **aynı** maske ve aynı $1/(1-p)$ ile çarpılmalıdır. Gradyan kontrolünde de maske sabitlenmelidir (Bölüm 5.1).
6. **Çıkış katmanına dropout koymak.** Son doğrusal katmanın **çıktısını** (logit'leri) rastgele sıfırlamak, kaybı doğrudan gürültülendirir; dropout gizli katmanlara (ve isteğe bağlı olarak girdiye) uygulanır.
7. **MC dropout için `model.train()` çağırmak.** Bu, BN katmanlarını da eğitim moduna sokar ve 2026-12-14'teki bütün sorunları geri getirir; yalnızca Dropout modüllerini açın.
8. **Küçük/eksik öğrenen modele dropout eklemek.** Dropout varyansı azaltır, yanlılığı artırır. Eğitim hatası zaten yüksekse (p = 0.8 satırı: eğitim acc 0.810), dropout'u azaltmak gerekir, artırmak değil.

## 8. Alıştırma

**a)** $p = 0.25$ ile ters dropout'ta tutulan nöronlar hangi sayıyla çarpılır? $h = 3$ olan bir nöronun eğitimdeki çıktısının beklenen değeri ve varyansı nedir?

**b)** 100 nöronlu bir katmanda $p = 0.5$ ise her adımda kaç nöron açık kalır (beklenen değer ve standart sapma)? Bu katmanın çıktısının "etkin genişliği" hakkında ne söyler?

**c)** Bölüm 2.2'deki eşitliği kanıtlayın: $\mathbb E_r[w^\top (r\odot h)]/(1-p) = w^\top h$. Ardından $h = [1, 1]$, $w = [1, 1]$, $p = 0.5$ için $\mathbb E[\mathrm{ReLU}(w^\top\tilde h - 2)]$ ile $\mathrm{ReLU}(w^\top h - 2)$'yi karşılaştırın.

**d)** Bir öğrenci kendi katmanını şöyle yazmış: eğitimde `h * mask / (1-p)`, çıkarımda `h * (1-p)`. $p = 0.5$ ve iki gizli katmanlı bir ReLU ağı için çıkarımdaki logit'ler (sapmaları yok sayarak) olması gerekenin kaç katıdır?

**e)** Bölüm 5.2'deki tablo için bir ekip arkadaşınız "dropout doğruluğu artırmadı, kaldıralım" diyor. Ona hangi iki sayıyı gösterip nasıl itiraz edersiniz?

<details>
<summary>Çözümler</summary>

**a)** $1/(1-0.25) = 4/3 \approx 1.333$. Çıktı olasılık 0.75 ile $3\cdot 4/3 = 4$, olasılık 0.25 ile $0$. $\mathbb E = 0.75\cdot 4 = 3$ (korunuyor). $\operatorname{Var} = \mathbb E[\tilde h^2] - 9 = 0.75\cdot16 - 9 = 3$; formülle $\tfrac{p}{1-p}h^2 = \tfrac{0.25}{0.75}\cdot 9 = 3$. ✓

**b)** Açık nöron sayısı $\text{Binom}(100, 0.5)$: ortalama 50, standart sapma $\sqrt{100\cdot0.5\cdot0.5} = 5$. Yani adımların ~%95'inde 40–60 nöron açıktır. Her adımda ağ fiilen yarı genişlikte bir katmanla tahmin yapmayı öğrenir; çıkarımda ise 100'ünün "ortalamasını" kullanır.

**c)** Doğrusallıktan: $\mathbb E[w^\top(r\odot h)] = \sum_i w_i h_i\,\mathbb E[r_i] = (1-p)\,w^\top h$; $1/(1-p)$ ile bölünce $w^\top h$. ReLU örneği: $\tilde h \in \{[2,2], [2,0], [0,2], [0,0]\}$, her biri 1/4 olasılıkla; $w^\top\tilde h - 2 \in \{2, 0, 0, -2\}$, ReLU sonrası $\{2, 0, 0, 0\}$ → beklenen değer **0.5**. Maskesiz: $\mathrm{ReLU}(2 - 2) = $ **0**. Doğrusal olmayan katman, ağırlık ölçekleme yaklaşımını bozar; MC ortalaması ile deterministik çıkarımın farkı (Bölüm 5.3'teki 0.054) buradan gelir.

**d)** Doğru çıkarım `h` olmalıydı; `h * (1-p)` her gizli katmanı $0.5$ ile çarpar. ReLU pozitif homojen olduğundan iki katmanda çarpanlar birleşir: logit'ler olması gerekenin $0.5^2 = $ **1/4**'ü. Sonuç: tahminler 0.5'e doğru büzülür, sınıflandırma işareti çoğunlukla korunur ama olasılıklar anlamsızlaşır (Bölüm 5.4'ün tersi yöndeki hatası).

**e)** (1) Test log-kaybı 1.251 → 0.633: dropout'suz model yanlış tahminlerinde de %99 emin. (2) "0.99'dan emin" tahmin oranı %68.4 → %35.3: gerçek olasılıklar bu kadar uç değilken model öyle davranıyor. Tahmin olasılıkları bir eşik ayarında, risk skorunda ya da beklenen maliyet hesabında kullanılacaksa dropout'suz model zararlıdır. Ayrıca MC ortalamasıyla doğruluk da 0.786'ya çıkıyor (Bölüm 5.3).

</details>

## 9. Özet

- Ters dropout eğitimde nöronları $p$ olasılıkla sıfırlar ve kalanları $1/(1-p)$ ile büyütür; beklenen değer korunur, varyans $\tfrac{p}{1-p}h^2$ kadar artar. Çıkarımda katman kimlik fonksiyonudur.
- Geri geçişte gradyan aynı maske ve aynı ölçekle çarpılır; gradyan kontrolü (maske sabitken) $10^{-8}$ düzeyinde geçti.
- Dropout $2^n$ ağırlık paylaşan alt ağı birlikte eğitir; maskesiz çıkarım bunların ortalamasına bir yaklaşımdır — doğrusal katmanda tam, doğrusal olmayanda değil.
- 300 örneklik, aşırı öğrenen bir ağda dropout test doğruluğunu değiştirmedi (0.770 → 0.769) ama log-kaybı yarıya indirdi (1.251 → 0.633) ve aşırı emin tahminleri %68'den %35'e düşürdü. p = 0.8 ise eksik öğrendi.
- MC dropout (T = 100) deterministik çıkarımdan daha iyi sonuç verdi (0.507 vs 0.633 log-kayıp); bedeli T kat çıkarım maliyeti. `eval()` unutmak T = 1 demektir ve iki metriği de kötüleştirir.
- $p$'nin tutma mı bırakma mı olduğu kütüphaneye göre değişir; dropout'u BN ile birlikte kullanırken sırasına dikkat edin.
