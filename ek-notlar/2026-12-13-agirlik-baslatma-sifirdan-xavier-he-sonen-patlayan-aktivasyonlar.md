# Ağırlık Başlatmayı Sıfırdan Anlamak: Sönen/Patlayan Aktivasyonlar, Xavier ve He Başlatma, Simetri Sorunu

> **Bağlantılı olduğu dersler:** Ders 3 – Derin Öğrenme Mimarileri · Ders 6 – Yapay Sinir Ağları · Ek not 2026-11-20 (Gradyan İnişi), Ek not 2026-11-27 (Geri Yayılım), Ek not 2026-12-06 (Momentum/Adam), Ek not 2026-12-12 (Evrişim Katmanı)
> **Seviye:** Orta · **Gereksinim:** Python 3.8+ ve NumPy (her betik kendi başına çalışır)

## 1. Neden Ayrı Bir Not?

Geri yayılım notunda (2026-11-27) ağırlıkları "küçük rastgele sayılar" ile başlattık ve XOR öğrenildi. İki katmanlı bir ağda bu yeter. Ama 10–20 katmanlı bir ağda **aynı fikir** ağı hiç eğitilemez hâle getirebilir: ya aktivasyonlar katman katman sıfıra iner ya da sonsuza kaçar. Bu notta:

1. Bir katmanın çıkışındaki varyansı girişindeki varyansa bağlayan formülü türeteceğiz.
2. Buradan **Xavier (Glorot)** ve **He (Kaiming)** başlatmalarının neden $1/n$ ve $2/n$ olduğunu çıkaracağız.
3. 20 katmanlı bir ağda dört başlatmanın ileri ve geri yönde neler yaptığını sayılarla göreceğiz.
4. Aynı derin ağı dört başlatmayla eğitip farkı ölçeceğiz.
5. Bütün ağırlıkları **aynı sayıyla** (ör. 0) başlatmanın neden işe yaramadığını (simetri sorunu) göstereceğiz.
6. PyTorch ve Keras'ın varsayılan başlatmalarını bu çerçeveyle okuyacağız.

## 2. Varyans Nasıl Taşınır?

Bir tam bağlı katman: $z_j = \sum_{i=1}^{n_{in}} w_{ij}\, h_i$, ardından $h'_j = f(z_j)$. Varsayımlar: ağırlıklar birbirinden ve girdiden bağımsız, ortalaması 0, varyansı $\sigma_w^2$. Bağımsız terimlerin toplamının varyansı varyansların toplamıdır ve $E[w]=0$ olduğundan

$$\operatorname{Var}(z_j) = \sum_{i=1}^{n_{in}} \operatorname{Var}(w_{ij} h_i) = n_{in}\, \sigma_w^2\, E[h_i^2].$$

Dikkat: burada $\operatorname{Var}(h)$ değil **ikinci moment** $E[h^2]$ geçer (ReLU çıktısının ortalaması sıfır değildir).

**Aktivasyonun katkısı.**

- **tanh** (ve doğrusal): 0 civarında $\tanh(z) \approx z$, yani $E[h^2] \approx \operatorname{Var}(z)$.
- **ReLU:** $z$ sıfır etrafında simetrikse yarısı sıfırlanır: $E[\max(z,0)^2] = \tfrac12 \operatorname{Var}(z)$.

Böylece bir katmandan diğerine:

$$\operatorname{Var}(z^{(l+1)}) = \underbrace{n_{in}\, \sigma_w^2 \cdot c}_{\text{katman çarpanı } \gamma}\; \operatorname{Var}(z^{(l)}), \qquad c = \begin{cases}1 & \text{tanh/doğrusal}\\ \tfrac12 & \text{ReLU}\end{cases}$$

$L$ katman sonra varyans $\gamma^L$ ile çarpılır. $\gamma = 0.9$ bile 50 katmanda $0.9^{50} \approx 0.005$ eder; $\gamma = 1.1$ ise $117$. Tek kararlı seçim $\gamma = 1$:

$$\boxed{\text{tanh: } \sigma_w^2 = \frac{1}{n_{in}} \quad (\text{Xavier/LeCun}), \qquad \text{ReLU: } \sigma_w^2 = \frac{2}{n_{in}} \quad (\text{He})}$$

### 2.1 Geri yön ve Glorot'un uzlaşması

Geri yayılımda gradyan $\partial L/\partial h_i = \sum_j w_{ij}\, \partial L/\partial z_j$ olarak akar; toplam bu kez **çıkış** nöronları üzerindedir. Aynı akıl yürütme $n_{out}\,\sigma_w^2\,c = 1$ ister. İleri yön $n_{in}$, geri yön $n_{out}$ istediği için Glorot ve Bengio (2010) ikisinin ortalamasını önerdi:

$$\sigma_w^2 = \frac{2}{n_{in} + n_{out}}.$$

Kare katmanlarda ($n_{in} = n_{out}$) bu $1/n$ ile aynıdır. He başlatmanın varsayılanı ileri yönü (`fan_in`) korumaktır.

### 2.2 Düzgün (uniform) dağılımla

$U(-a, a)$'nın varyansı $a^2/3$'tür. İstenen $\sigma_w^2$ için $a = \sqrt{3\sigma_w^2}$:

| Başlatma | Normal: std | Düzgün: sınır $a$ |
|---|---|---|
| Xavier (Glorot) | $\sqrt{2/(n_{in}+n_{out})}$ | $\sqrt{6/(n_{in}+n_{out})}$ |
| He (Kaiming), fan_in | $\sqrt{2/n_{in}}$ | $\sqrt{6/n_{in}}$ |
| LeCun | $\sqrt{1/n_{in}}$ | $\sqrt{3/n_{in}}$ |

### 2.3 Elle bir hesap

$n = 256$ genişlikli ReLU katmanları, ağırlıklar $N(0, 0.01^2)$ ("küçük rastgele sayılar"):

$$\gamma = 256 \cdot 0.0001 \cdot \tfrac12 = 0.0128 \;\Rightarrow\; \text{std çarpanı } \sqrt{0.0128} = 0.113.$$

Her katmanda sinyal yaklaşık 9 kat küçülür; 20 katman sonra $0.113^{19} \approx 10^{-18}$ mertebesine iner. $N(0,1)$ ile ise $\gamma = 128$, std çarpanı $\sqrt{128} = 11.3$: her katmanda 11 kat büyür. He ile $\gamma = 256 \cdot \tfrac{2}{256} \cdot \tfrac12 = 1$.

He ile ilk katmanda $z \sim N(0, 2)$ olur ve $h = \max(z, 0)$'ın standart sapması $\sqrt{2}\cdot\sqrt{\tfrac12(1 - \tfrac1\pi)} = \sqrt{1 - 1/\pi} \approx 0.826$ çıkar. Bölüm 3'teki tabloda bu değeri (0.831) göreceğiz.

## 3. Deney 1: 20 Katmanda İleri Yön

256 genişlikli, 20 katmanlı, sapmasız bir ağa $N(0,1)$ girdiler veriyoruz ve her katmanın **aktivasyon** standart sapmasını ölçüyoruz.

```python
import numpy as np

def ileri_istatistik(baslatma, aktivasyon, L=20, n=256, N=1000, tohum=0):
    rng = np.random.default_rng(tohum)
    h = rng.standard_normal((N, n))
    stdler = []
    for l in range(L):
        W = baslatma(rng, n, n)
        z = h @ W
        h = np.maximum(z, 0) if aktivasyon == "relu" else np.tanh(z)
        stdler.append(h.std())
    return stdler

baslatmalar = {
    "N(0, 0.01^2)": lambda r, i, o: r.normal(0, 0.01, (i, o)),
    "N(0, 1)":      lambda r, i, o: r.normal(0, 1.0, (i, o)),
    "Xavier 1/n":   lambda r, i, o: r.normal(0, np.sqrt(1 / i), (i, o)),
    "He 2/n":       lambda r, i, o: r.normal(0, np.sqrt(2 / i), (i, o)),
}
for akt in ["tanh", "relu"]:
    print(f"--- aktivasyon: {akt}")
    for ad, f in baslatmalar.items():
        s = ileri_istatistik(f, akt)
        print(f"{ad:13s} katman 1: {s[0]:.3g}  5: {s[4]:.3g}  10: {s[9]:.3g}  20: {s[19]:.3g}")
```

Çıktı:

```
--- aktivasyon: tanh
N(0, 0.01^2)  katman 1: 0.157  5: 0.000102  10: 1.12e-08  20: 1.17e-16
N(0, 1)       katman 1: 0.975  5: 0.974  10: 0.974  20: 0.974
Xavier 1/n    katman 1: 0.629  5: 0.32  10: 0.235  20: 0.155
He 2/n        katman 1: 0.722  5: 0.566  10: 0.564  20: 0.551
--- aktivasyon: relu
N(0, 0.01^2)  katman 1: 0.094  5: 1.59e-05  10: 3.04e-10  20: 1.03e-19
N(0, 1)       katman 1: 9.4  5: 1.59e+05  10: 3.04e+10  20: 1.03e+21
Xavier 1/n    katman 1: 0.588  5: 0.152  10: 0.0276  20: 0.000855
He 2/n        katman 1: 0.831  5: 0.86  10: 0.883  20: 0.876
```

**Okuma:**

- **ReLU + $N(0, 0.01^2)$:** 1. katmandan 5. katmana oran $1.59\cdot10^{-5} / 0.094 = 1.69\cdot10^{-4}$, yani katman başına $\sqrt[4]{1.69\cdot10^{-4}} = 0.114$. Bölüm 2.3'te elle bulduğumuz 0.113 ile aynı.
- **ReLU + $N(0,1)$:** katman başına $\approx 11.3$ kat büyüme; 20. katmanda $10^{21}$. Float32'de birkaç katman daha eklenince `inf`/`NaN` görülür.
- **ReLU + Xavier:** $\gamma = \tfrac12$, std çarpanı $0.707$; $0.588 \cdot 0.707^{19} \approx 8.1\cdot10^{-4}$ (ölçülen 0.000855). Xavier ReLU için **yarım ayar** eksiktir.
- **ReLU + He:** 20 katman boyunca ~0.85 civarında sabit. Teorinin öngördüğü tek kararlı satır bu.
- **tanh + $N(0,1)$:** Standart sapma 0.974 ile "sağlıklı" görünür ama bu bir tuzaktır: değerler $\pm1$'e yapışmıştır. Son katmanda nöronların **%86'sı** $|h| > 0.99$ doygunluk bölgesindedir ve orada $\tanh'(z) = 1 - h^2 \approx 0$ olur (Deney 2).
- **tanh + Xavier:** yavaşça küçülür (0.629 → 0.155). Bunun nedeni $\tanh$'ın 0'dan uzaklaştıkça $z$'den daha küçük kalması ($|\tanh z| < |z|$); yine de 20 katmanda bir mertebeden az kayıp var, sönme yok.

## 4. Deney 2: Geri Yönde Gradyanlar

Aynı ağın sonuna rastgele bir $\partial L/\partial h_L$ koyup geri yayıyoruz ve her katmanın ağırlık gradyanının normunu $\lVert \partial L / \partial W_l \rVert$ ölçüyoruz.

```python
import numpy as np

def gradyan_normlari(std_f, akt, L=20, n=256, N=500, tohum=0):
    rng = np.random.default_rng(tohum)
    hs, zs, Ws = [rng.standard_normal((N, n))], [], []
    for l in range(L):
        W = rng.normal(0, std_f(n), (n, n)); z = hs[-1] @ W
        Ws.append(W); zs.append(z)
        hs.append(np.maximum(z, 0) if akt == "relu" else np.tanh(z))
    g = rng.standard_normal((N, n))            # ∂L/∂h_L yerine rastgele bir sinyal
    normlar = []
    for l in reversed(range(L)):
        dz = g * ((zs[l] > 0) if akt == "relu" else 1 - np.tanh(zs[l])**2)
        normlar.append(np.linalg.norm(hs[l].T @ dz / N))   # ∂L/∂W_l
        g = dz @ Ws[l].T                                     # ∂L/∂h_{l-1}
    normlar = normlar[::-1]
    doygun = np.mean(np.abs(hs[-1]) > 0.99)
    return normlar, doygun

stdler = {"0.01": lambda n: 0.01, "1": lambda n: 1.0,
          "Xavier": lambda n: np.sqrt(1 / n), "He": lambda n: np.sqrt(2 / n)}
for ad, f in stdler.items():
    for akt in ["tanh", "relu"]:
        nr, d = gradyan_normlari(f, akt)
        ek = f"  doygun(|h|>0.99)={d:.3f}" if akt == "tanh" else ""
        print(f"{ad:7s} {akt}: |dW1|={nr[0]:.3g} |dW10|={nr[9]:.3g} "
              f"|dW20|={nr[19]:.3g} oran1/20={nr[0]/nr[19]:.3g}{ek}")
```

Çıktı:

```
0.01    tanh: |dW1|=8.64e-15 |dW10|=8.67e-15 |dW20|=8.55e-15 oran1/20=1.01  doygun(|h|>0.99)=0.000
0.01    relu: |dW1|=7.98e-18 |dW10|=9.59e-18 |dW20|=1.15e-17 oran1/20=0.694
1       tanh: |dW1|=1.79e+09 |dW10|=9.72e+04 |dW20|=2.08 oran1/20=8.59e+08  doygun(|h|>0.99)=0.864
1       relu: |dW1|=7.98e+20 |dW10|=9.59e+20 |dW20|=1.15e+21 oran1/20=0.694
Xavier  tanh: |dW1|=2.19 |dW10|=1.87 |dW20|=1.86 oran1/20=1.18  doygun(|h|>0.99)=0.000
Xavier  relu: |dW1|=0.0106 |dW10|=0.0127 |dW20|=0.0152 oran1/20=0.694
He      tanh: |dW1|=14.4 |dW10|=7.63 |dW20|=4.81 oran1/20=2.99  doygun(|h|>0.99)=0.001
He      relu: |dW1|=7.65 |dW10|=9.19 |dW20|=11 oran1/20=0.694
```

**İnce bir nokta:** $N(0, 0.01^2)$ ile ReLU'da katmanlar arası oran (0.694) He ile **aynı** çıktı. Sebep: $\partial L/\partial W_l = h_{l-1}^\top \delta_l$. Derin katmanlarda $h_{l-1}$ (ileri sinyal) küçük, $\delta_l$ (geri sinyal) büyüktür; sığ katmanlarda tersi. ReLU pozitif homojen olduğundan ($\max(0, a z) = a \max(0, z)$, $a > 0$) bu iki etki çarpımda birbirini dengeler. Ama **toplam ölçek** $10^{-17}$'dir: $\eta = 0.05$ ile bir adım ağırlığı $10^{-18}$ kadar değiştirir, ağ fiilen donmuştur. Yani "katmanlar arası oran 1" yetmez, ölçek de doğru olmalı. $N(0,1)$'de aynı oran $10^{21}$ ölçeğinde: ilk adım ağırlıkları uçurur.

**tanh + $N(0,1)$** en karışık durum: ilk katmanın gradyanı son katmanınkinden $8.6\cdot10^{8}$ kat büyük. Doygun olmayan az sayıda nöron, katman başına $\sqrt{256} = 16$ kat büyütülen sinyali taşır. Derin katmanlar donar, sığ katmanlar patlar.

## 5. Deney 3: Aynı Ağı Dört Başlatmayla Eğitmek

Görev: $[-1, 1]^2$'de $x_1^2 + x_2^2 < 0.5$ dairesini ayırmak (etiketlerin ~%39'u 1, yani "hep 0 de" doğruluğu ~%61). Ağ: $L$ gizli ReLU katmanı (genişlik 64), doğrusal çıkış, lojistik kayıp (lojistik regresyon notu, 2026-12-04), düz SGD ($\eta = 0.05$, yığın 64, 3000 adım). Sapmalar sıfırla başlar. Ölçüt: 50 adımlık hareketli ortalama kaybın **0.2'nin altına ilk indiği adım**; 5 farklı tohum.

```python
import numpy as np

def veri(N, rng):
    X = rng.uniform(-1, 1, (N, 2))
    y = (X[:, 0]**2 + X[:, 1]**2 < 0.5).astype(float)   # daire içi = 1 (~%39)
    return X, y

def egit(std_f, L=10, n=64, adim=3000, eta=0.05, B=64, tohum=0):
    rng = np.random.default_rng(tohum)
    Xtr, ytr = veri(2000, rng); Xte, yte = veri(2000, rng)
    boy = [2] + [n] * L + [1]
    Ws = [rng.normal(0, std_f(boy[i]), (boy[i], boy[i + 1])) for i in range(L + 1)]
    bs = [np.zeros(boy[i + 1]) for i in range(L + 1)]

    def ileri(X):
        hs, zs = [X], []
        for i, (W, b) in enumerate(zip(Ws, bs)):
            z = hs[-1] @ W + b
            zs.append(z)
            hs.append(np.maximum(z, 0) if i < L else z)   # son katman doğrusal
        return hs, zs

    kayiplar = []
    with np.errstate(all="ignore"):                       # N(0,1)'de taşma beklenir
        for _ in range(adim):
            idx = rng.integers(0, len(Xtr), B)
            hs, zs = ileri(Xtr[idx]); s = zs[-1][:, 0]; yy = ytr[idx]
            kayiplar.append(np.mean(np.logaddexp(0, s) - yy * s))
            g = ((1 / (1 + np.exp(-s)) - yy) / B)[:, None]  # ∂L/∂s = (p − y)/B
            for i in reversed(range(L + 1)):
                if i < L:
                    g = g * (zs[i] > 0)
                dW, db = hs[i].T @ g, g.sum(0)
                g = g @ Ws[i].T
                Ws[i] -= eta * dW; bs[i] -= eta * db
        dogruluk = np.mean((ileri(Xte)[1][-1][:, 0] > 0) == (yte > 0.5))
    k = np.convolve(kayiplar, np.ones(50) / 50, "valid")   # 50 adımlık hareketli ortalama
    esik = np.where(k < 0.2)[0]
    return (int(esik[0]) + 50 if len(esik) else None), np.mean(kayiplar[-200:]), dogruluk

baslatmalar = {
    "N(0, 0.01²)": lambda n: 0.01,
    "N(0, 1)":     lambda n: 1.0,
    "Xavier 1/n":  lambda n: np.sqrt(1 / n),
    "He 2/n":      lambda n: np.sqrt(2 / n),
}
for L in [10, 20]:
    for ad, f in baslatmalar.items():
        sonuc = [egit(f, L=L, tohum=t) for t in range(5)]
        adimlar = [a for a, _, _ in sonuc]
        print(f"L={L:2d} {ad:12s} kayıp<0.2 adımı: {adimlar}  "
              f"son kayıp ort: {np.mean([b for _, b, _ in sonuc]):.3f}  "
              f"test doğr. ort: {np.mean([c for _, _, c in sonuc]):.3f}")
```

Çıktı (çalışma süresi ~1.5 dakika):

```
L=10 N(0, 0.01²)  kayıp<0.2 adımı: [None, None, None, None, None]  son kayıp ort: 0.670  test doğr. ort: 0.615
L=10 N(0, 1)      kayıp<0.2 adımı: [None, None, None, None, None]  son kayıp ort: nan  test doğr. ort: 0.615
L=10 Xavier 1/n   kayıp<0.2 adımı: [371, 349, 287, 317, 308]  son kayıp ort: 0.030  test doğr. ort: 0.982
L=10 He 2/n       kayıp<0.2 adımı: [173, 171, 163, 166, 171]  son kayıp ort: 0.029  test doğr. ort: 0.980
L=20 N(0, 0.01²)  kayıp<0.2 adımı: [None, None, None, None, None]  son kayıp ort: 0.668  test doğr. ort: 0.615
L=20 N(0, 1)      kayıp<0.2 adımı: [None, None, None, None, None]  son kayıp ort: nan  test doğr. ort: 0.615
L=20 Xavier 1/n   kayıp<0.2 adımı: [762, 866, 677, 532, 430]  son kayıp ort: 0.030  test doğr. ort: 0.982
L=20 He 2/n       kayıp<0.2 adımı: [264, 178, 211, 222, 233]  son kayıp ort: 0.027  test doğr. ort: 0.981
```

**Okuma:**

- **$N(0, 0.01^2)$:** 3000 adımda kayıp 0.67'de takılı kalır. Bu, $\ln 2 = 0.693$'e (her şeye $p = 0.5$ demek) ve "çoğunluk sınıfı" kaybına (~0.67) çok yakındır: ağ yalnızca çıkış sapmasını öğrenmiştir. Test doğruluğu 0.615, yani hep "0" diyor.
- **$N(0, 1)$:** İlk adımlarda çıktılar $10^{10}$'ların üzerinde, gradyan güncellemeleri ağırlıkları taşırır ve kayıp `NaN` olur. Doğruluk yine 0.615'tir, çünkü `NaN > 0` her zaman `False`'tur. **NaN kayıp, "çoğunluk sınıfı" doğruluğu gösterebilir**; doğruluğa bakıp "en azından bir şey öğrendi" demeyin.
- **Xavier vs He:** İkisi de sonunda aynı kayba (~0.03) ve doğruluğa (~%98) ulaşır, ama He **daha hızlı başlar**: 10 katmanda medyan 171'e karşı 317 adım (~1.9 kat), 20 katmanda 222'ye karşı 677 adım (~3 kat). Bölüm 3'teki $0.707^{L}$ küçülmesi derinlik arttıkça daha çok zarar verir.
- **Sınır:** 30 katmanda (tabloda yok) her iki başlatmada da 3 tohumdan birinin takılıp kaldığını gördüm. Varyansı korumak gerekli ama yeterli değildir: çok derin ağlar için **artık bağlantılar** (*residual*, ResNet) ve **normalizasyon** (BatchNorm/LayerNorm) eklenir. Bunlar başlatmaya olan bağımlılığı büyük ölçüde azaltır.

## 6. Deney 4: Simetri Sorunu, Hepsini Aynı Sayıyla Başlatmak

Varyans formülü "ortalama 0, varyans $\sigma^2$" der ama **rastgelelik** şartını ayrıca belirtmek gerekir. Tek gizli katmanlı (16 tanh nöron) bir ağı üç şekilde başlatıyoruz:

```python
import numpy as np
rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (2000, 2)); y = (X[:, 0]**2 + X[:, 1]**2 < 0.5).astype(float)

def egit(W1, w2, adim=5000, eta=0.5):
    W1 = W1.copy(); w2 = w2.copy(); b1 = np.zeros(W1.shape[1]); b2 = 0.0
    for _ in range(adim):
        H = np.tanh(X @ W1 + b1); s = H @ w2 + b2; p = 1 / (1 + np.exp(-s))
        g = (p - y) / len(y)
        dw2 = H.T @ g; db2 = g.sum()
        dZ = np.outer(g, w2) * (1 - H**2)
        W1 -= eta * X.T @ dZ; b1 -= eta * dZ.sum(0); w2 -= eta * dw2; b2 -= eta * db2
    acc = np.mean(((np.tanh(X @ W1 + b1) @ w2 + b2) > 0) == (y > 0.5))
    return W1, acc

n = 16
W1, acc = egit(np.full((2, n), 0.5), np.full(n, 0.5))
print("sabit 0.5: sütunlar arası std =", W1.std(axis=1), "doğruluk", acc)
print("ilk 3 gizli birim ağırlıkları:\n", W1[:, :3].round(4))
W1, acc = egit(np.zeros((2, n)), np.zeros(n))
print("sıfır: W1 max |.| =", np.abs(W1).max(), "doğruluk", acc)
W1, acc = egit(rng.normal(0, np.sqrt(1/2), (2, n)), rng.normal(0, np.sqrt(1/n), n))
print("Xavier: sütunlar arası std =", W1.std(axis=1).round(3), "doğruluk", acc)
```

Çıktı:

```
sabit 0.5: sütunlar arası std = [0. 0.] doğruluk 0.4805
ilk 3 gizli birim ağırlıkları:
 [[ 1.6031  1.6031  1.6031]
 [-0.2166 -0.2166 -0.2166]]
sıfır: W1 max |.| = 0.0 doğruluk 0.604
Xavier: sütunlar arası std = [2.158 2.289] doğruluk 0.9945
```

- **Sabit 0.5:** 16 nöron aynı girdiyi aynı ağırlıkla görür, aynı çıktıyı üretir, aynı gradyanı alır ve **aynı kalır**: 5000 adım sonra sütunlar arası standart sapma tam 0. Ağ fiilen **tek nöronlu**dur ve tek bir tanh doğrusu daireyi ayıramaz (doğruluk 0.48, çoğunluk sınıfından bile kötü).
- **Sıfır:** Daha da kötü: $w_2 = 0$ olduğundan gizli katmana gradyan gitmez ($\partial L/\partial Z \propto w_2$), $H = \tanh(0) = 0$ olduğundan $w_2$'ye de gitmez. Yalnızca çıkış sapması öğrenilir (0.604 = çoğunluk sınıfı).
- **Xavier:** Nöronlar farklı başlar, farklı özellikler öğrenir: doğruluk 0.9945.

**Sapmalar (bias) için** bu sorun yoktur: ağırlıklar simetriyi zaten kırdığı için sapmaları 0 ile başlatmak standarttır.

## 7. Kütüphanelerin Varsayılanları

| Kütüphane / katman | Varsayılan ağırlık başlatma | Varyans |
|---|---|---|
| PyTorch `nn.Linear`, `nn.Conv2d` | `kaiming_uniform_(a=√5)` → $U(-1/\sqrt{n_{in}},\, 1/\sqrt{n_{in}})$ | $\tfrac{1}{3 n_{in}}$ |
| Keras `Dense`, `Conv2D` | `glorot_uniform` → $U(\pm\sqrt{6/(n_{in}+n_{out})})$ | $\tfrac{2}{n_{in}+n_{out}}$ |

Sapmalar: Keras'ta sıfır, PyTorch'ta $U(\pm 1/\sqrt{n_{in}})$.

**PyTorch'un varsayılanı ReLU için He değildir.** ReLU'da katman çarpanı $\gamma = n \cdot \tfrac{1}{3n} \cdot \tfrac12 = \tfrac16$ olur (Alıştırma b). Sığ ağlarda fark etmez, derin düz ağlarda önemlidir. Açıkça istemek için:

```python
import torch.nn as nn

katman = nn.Linear(256, 256)
nn.init.kaiming_normal_(katman.weight, nonlinearity="relu")   # std = √(2/fan_in)
nn.init.zeros_(katman.bias)
# tanh için: nn.init.xavier_uniform_(katman.weight, gain=nn.init.calculate_gain("tanh"))
```

```python
from tensorflow import keras
keras.layers.Dense(256, activation="relu", kernel_initializer="he_normal")
```

Not: PyTorch ağırlığı `(n_out, n_in)` şeklinde saklar; `fan_in` girişteki boyuttur. Evrişimde $n_{in} = C_{in} \cdot k \cdot k$ alınır (evrişim notu, 2026-12-12: bir çıktı hücresi bu kadar girdiyle çarpılıp toplanır). Keras'ın `he_normal`'ı kesilmiş (*truncated*) normal kullanır, standart sapma yine $\sqrt{2/n_{in}}$ olacak şekilde ölçeklenir.

## 8. Sık Yapılan Hatalar

1. **Tüm ağırlıkları 0 (veya aynı sabit) ile başlatmak.** Simetri kırılmaz, katman tek nörona çöker (Bölüm 6). Doğrusal/lojistik regresyonda sıfır başlatma sorun değildir, çünkü gizli katman yoktur.
2. **"Küçük rastgele sayılar" = 0.01 sanmak.** Sabit bir std, katman genişliğinden bağımsızdır; doğru ölçek $1/\sqrt{n_{in}}$ ile orantılıdır. 256 genişlikte 0.01, He'nin $0.088$'inden ~9 kat küçüktür ve derin ağı dondurur (Bölüm 5).
3. **ReLU ağında Xavier kullanıp "eğitim yavaş" demek.** Her katmanda varyansın yarısı kaybolur; derinlikle fark büyür (20 katmanda ~3 kat yavaş başlangıç).
4. **tanh/sigmoid ağda büyük başlatmanın "aktivasyonlar sağlıklı" görünmesine aldanmak.** std ≈ 1 ama nöronlar doygun (%86), gradyanlar katmanlar arasında $10^9$ kat dengesiz.
5. **NaN kaybı fark etmeden doğruluğa bakmak.** `NaN` tahminler sabit bir sınıfa düşer ve çoğunluk oranı kadar doğruluk verir.
6. **Evrişimde fan_in'i yanlış hesaplamak.** $n_{in}$ yalnızca $C_{in}$ değil, $C_{in} \cdot k^2$'dir.
7. **Başlatmayı tek çare sanmak.** Çok derin ağlarda artık bağlantı ve normalizasyon şarttır; Adam gibi uyarlamalı optimizasyon (2026-12-06) gradyan ölçeğini kısmen düzeltir ama sönmüş bir ileri sinyali geri getiremez.

## 9. Alıştırma

**a)** $n_{in} = 512$, $n_{out} = 256$ olan bir ReLU katmanı için He normal standart sapmasını, He düzgün sınırını ve Xavier düzgün sınırını hesaplayın.

**b)** PyTorch'un varsayılan $\operatorname{Var}(w) = 1/(3n_{in})$ başlatmasıyla 10 ReLU katmanından sonra ileri sinyalin **varyansı** yaklaşık kaç katına iner?

**c)** Neden tanh için $\sigma_w^2 = 1/n_{in}$ seçerken $c = 1$ aldık, oysa $|\tanh z| < |z|$? Bu yaklaşım Bölüm 3'teki tabloda nasıl görünüyor?

**d)** Eğimi $\alpha$ olan Leaky ReLU ($f(z) = z$, $z > 0$; $\alpha z$, $z \le 0$) için $E[f(z)^2]$'yi $\operatorname{Var}(z)$ cinsinden yazıp varyansı koruyan $\sigma_w^2$'yi bulun. $\alpha = \sqrt5$ koyunca ne çıkıyor?

<details>
<summary>Çözümler</summary>

**a)** He normal: $\sqrt{2/512} = 0.0625$. He düzgün: $\sqrt{6/512} \approx 0.108$. Xavier düzgün: $\sqrt{6/768} \approx 0.0884$.

**b)** Katman çarpanı $\gamma = n \cdot \tfrac{1}{3n} \cdot \tfrac12 = \tfrac16$. 10 katmanda $(1/6)^{10} \approx 1.65\cdot10^{-8}$; standart sapma için $(1/\sqrt6)^{10} = (1/6)^5 \approx 1.29\cdot10^{-4}$. (Sapmalar ve sonraki eğitim bunu kısmen telafi eder, ama başlangıçta sinyal çok zayıftır.)

**c)** $\tanh'(0) = 1$ olduğundan, varyans küçükken $\tanh(z) \approx z$ iyi bir yaklaşımdır; doğrusal ağda Xavier varyansı tam olarak korur. Gerçekte $E[\tanh(z)^2] < \operatorname{Var}(z)$ olduğu için her katmanda biraz kayıp vardır. Tabloda bu, Xavier + tanh satırının 0.629 → 0.155 şeklinde **yavaşça** küçülmesi olarak görünür (ReLU + 0.01'deki gibi üstel çöküş değil).

**d)** $z$ simetrikse yarı zaman $z^2$, yarı zaman $\alpha^2 z^2$: $E[f(z)^2] = \tfrac{1+\alpha^2}{2}\operatorname{Var}(z)$. Koşul $n_{in}\sigma_w^2\tfrac{1+\alpha^2}{2} = 1$, yani $\sigma_w^2 = \dfrac{2}{(1+\alpha^2)\, n_{in}}$ (PyTorch'ta `kaiming_*_(a=α)`; $\alpha = 0$ He'ye döner). $\alpha = \sqrt5$: $\sigma_w^2 = \tfrac{2}{6 n_{in}} = \tfrac{1}{3 n_{in}}$. Bu tam olarak PyTorch'un `nn.Linear` varsayılanıdır. Yani `a=√5` gerçek bir Leaky ReLU eğimi değil, eski `U(±1/√n)` başlatmasını Kaiming formülüyle yeniden üretmenin bir yoludur.

</details>

## 10. Özet

- Bir katman varyansı $\gamma = n_{in}\,\sigma_w^2\,c$ ile çarpar ($c = 1$ tanh/doğrusal, $\tfrac12$ ReLU). $L$ katmanda $\gamma^L$: $\gamma \neq 1$ ise sinyal üstel olarak söner ya da patlar.
- $\gamma = 1$ koşulu tanh için **Xavier/LeCun** ($1/n_{in}$, geri yönle uzlaşı $2/(n_{in}+n_{out})$), ReLU için **He** ($2/n_{in}$) verir.
- 20 katmanlı ReLU ağında 0.01 başlatma sinyali $10^{-19}$'a indirdi, $N(0,1)$ $10^{21}$'e çıkardı, He ~0.85'te sabit tuttu. Eğitimde 0.01 ve $N(0,1)$ hiç öğrenemedi (biri donuk, biri NaN), He Xavier'den 20 katmanda ~3 kat hızlı başladı.
- Ağırlıklar **rastgele** olmalıdır: sabit başlatma nöronları kopya yapar, sıfır başlatma gradyanı tamamen keser. Sapmalar 0 ile başlatılabilir.
- PyTorch varsayılanı $1/(3n_{in})$, Keras'ınki Glorot'tur. Derin ReLU ağlarında He'yi açıkça seçin; çok derin ağlarda artık bağlantı ve normalizasyon da ekleyin.
