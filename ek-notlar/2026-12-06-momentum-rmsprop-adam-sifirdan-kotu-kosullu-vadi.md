# Momentum, RMSProp ve Adam'ı Sıfırdan Yazmak: Kötü Koşullu Vadi, Bias Düzeltmesi ve Adam'ın Kör Noktası

> **Bağlantılı olduğu dersler:** Ders 2 – Denetimli Öğrenme (Curve Fitting) · Ders 3 – Sinir ağlarında eğitim · Ders 4–5 – Gradyan inişi ile optimizasyon · Ek not 2026-11-20 (Gradyan İnişi ve Öğrenme Oranı), Ek not 2026-11-27 (Geri Yayılım)
> **Seviye:** Orta · **Gereksinim:** Sadece standart Python (ek kütüphane yok, Python 3.8+)

## 1. Neden Ayrı Bir Not?

[Gradyan inişi notunda](2026-11-20-gradyan-inisi-ve-ogrenme-orani.md) şu sonuca varmıştık: öğrenme oranı $\eta$'yı **en dik** yön sınırlar ($\eta < 2/\lambda_{\max}$), yakınsama hızını ise **en düz** yön belirler. Koşul sayısı $\kappa = \lambda_{\max}/\lambda_{\min}$ büyüdükçe kayıp yüzeyi dar bir vadiye döner; gradyan inişi (GD) vadinin duvarları arasında zikzak çizerken vadi tabanında neredeyse hiç ilerleyemez. O notu "Adam, RMSProp gibi algoritmalar bu sorunu kısmen hafifletir" diyerek bitirmiştik. Bu not o cümleyi sayılarla açıyor.

Keras'ta `optimizer="adam"` ya da PyTorch'ta `torch.optim.Adam(...)` yazmak bir satırdır; ama şu sorulara cevap veremiyorsak o satırı körlemesine kullanıyoruz demektir:

1. Momentum zikzağı nasıl söndürüyor ve ne kadar hızlandırıyor? (Cevap: $\kappa$ yerine $\sqrt{\kappa}$ adım.)
2. RMSProp neden hedefe hiç ulaşamadan **takılıp kalabiliyor**?
3. Adam'daki **bias düzeltmesi** olmasa ilk adımlar küçük mü olur, büyük mü? (Cevap: sanılanın tersine, ~3 kat **büyük**.)
4. Adam koşul sayısından gerçekten bağımsız mı? (Cevap: sadece vadi **eksenlere hizalıysa**.)

## 2. Dört Güncelleme Kuralı

Aşağıda $g_t = \nabla L(\theta_t)$, tüm işlemler **koordinat koordinat** (eleman bazında) yapılır.

| Yöntem | Güncelleme | Fikir |
|---|---|---|
| **GD** | $\theta_{t+1} = \theta_t - \eta\, g_t$ | Yokuş aşağı adım |
| **Momentum** (ağır top) | $v_t = \beta v_{t-1} + g_t, \quad \theta_{t+1} = \theta_t - \eta\, v_t$ | Geçmiş gradyanları biriktiren bir "hız" |
| **RMSProp** | $s_t = \rho s_{t-1} + (1-\rho) g_t^2, \quad \theta_{t+1} = \theta_t - \eta\, \dfrac{g_t}{\sqrt{s_t} + \varepsilon}$ | Her koordinatı kendi gradyan büyüklüğüne böl |
| **Adam** | $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$<br>$v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$<br>$\hat m_t = \dfrac{m_t}{1-\beta_1^t},\ \hat v_t = \dfrac{v_t}{1-\beta_2^t}$<br>$\theta_{t+1} = \theta_t - \eta\, \dfrac{\hat m_t}{\sqrt{\hat v_t} + \varepsilon}$ | Momentum + RMSProp + başlangıç düzeltmesi |

Tipik varsayılanlar: $\beta = 0.9$; $\rho = 0.9$; Adam için $\beta_1 = 0.9,\ \beta_2 = 0.999,\ \varepsilon = 10^{-8}$.

### 2.1 Momentum neden zikzağı söndürür?

Dar vadide gradyanın iki bileşeni vardır:

- **Duvarlara dik bileşen** her adımda işaret değiştirir ($+,-,+,-,\dots$). Hız $v$ bunları toplarken birbirini **götürür**.
- **Vadi tabanı boyunca bileşen** hep aynı işaretlidir. Hız bunları **biriktirir**; sabit bir gradyan için $v \to g/(1-\beta)$ olur, yani $\beta = 0.9$ ile taban boyunca etkin adım **10 kat** büyür.

Karesel bir kayıpta ($L = \tfrac12 \theta^\top H \theta$, özdeğerler $\mu = \lambda_{\min}$, $L = \lambda_{\max}$) teorik olarak en iyi ayar şudur (Polyak'ın ağır top yöntemi):

$$
\eta^* = \frac{4}{(\sqrt{L} + \sqrt{\mu})^2}, \qquad \beta^* = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^2
$$

Bu ayarla hata her adımda yaklaşık $\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}$ katına iner; en iyi GD'de bu oran $\frac{\kappa-1}{\kappa+1}$'dir. Kabaca: GD $\sim \kappa$, momentum $\sim \sqrt{\kappa}$ adımda hedefe varır.

### 2.2 RMSProp ve Adam neden ölçekten bağımsızdır?

Adam'ın ilk adımına bakalım: $m_1 = (1-\beta_1) g_1$ ve $v_1 = (1-\beta_2) g_1^2$. Düzeltmeyle $\hat m_1 = g_1$ ve $\hat v_1 = g_1^2$, dolayısıyla

$$
\Delta\theta_1 = -\eta\, \frac{g_1}{\sqrt{g_1^2}} = -\eta\, \operatorname{sign}(g_1)
$$

İlk adım, gradyan ne kadar büyük olursa olsun **her koordinatta tam $\eta$** kadardır. Kaybı 1000 ile çarpsanız da adım değişmez. Bu iki şey demektir:

- ✅ Bir koordinatın gradyanı 100 kat büyükse (dik duvar), Adam o koordinatta 100 kat daha temkinli davranır: bu, köşegen bir **ön koşullandırmadır** (*diagonal preconditioning*).
- ⚠️ $\eta$ artık "gradyanla çarpılan bir katsayı" değil, **parametre uzayında bir mesafedir**. Adam'da $\eta = 0.001$ "her adımda her ağırlığı en fazla ~0.001 oynat" demektir.

### 2.3 Bias düzeltmesi ne işe yarar?

$m_0 = v_0 = 0$ ile başlandığı için ilk adımlarda iki ortalama da sıfıra doğru **çarpıktır**: $m_1 = 0.1\, g_1$, $v_1 = 0.001\, g_1^2$. Düzeltme olmasa oran

$$
\frac{m_1}{\sqrt{v_1}} = \frac{0.1\, g_1}{\sqrt{0.001}\, |g_1|} = \frac{0.1}{0.0316} \approx 3.16 \cdot \operatorname{sign}(g_1)
$$

olurdu. $\beta_2$, $\beta_1$'den çok daha büyük olduğu için payda payın çarpıklığından **daha çok** küçülür; sonuç olarak ilk adımlar $\eta$ yerine yaklaşık $3.16\,\eta$ olur ve sonraki birkaç yüz adımda da büyük kalmaya devam eder. Bölüm 5.3'teki deney bunu gösteriyor. ("Bias düzeltmesi küçük ilk adımları büyütür" ifadesi yaygın ama $\beta_2 > \beta_1$ olduğunda yanlış; düzeltme asıl olarak **erken dönemdeki fazla büyük** adımları engeller.)

## 3. Elle Bir Adım

Kayıp: $f(x, y) = \tfrac12(x^2 + 100\,y^2)$, başlangıç $(x, y) = (10, 1)$. Gradyan $(x,\ 100y) = (10,\ 100)$.

| Yöntem | Adım $\Delta = \theta_1 - \theta_0$ | Yeni nokta |
|---|---|---|
| GD, $\eta = 0.0198$ | $-0.0198 \cdot (10, 100) = (-0.198,\ -1.98)$ | $(9.802,\ -0.98)$ — $y$ karşı duvara savruldu |
| Adam, $\eta = 0.1$ | $-0.1 \cdot (\operatorname{sign} 10, \operatorname{sign} 100) = (-0.1,\ -0.1)$ | $(9.9,\ 0.9)$ — iki eksende eşit adım |

GD, $y$ yönünde 10 kat büyük bir adım atıyor çünkü orada gradyan 10 kat büyük; dik eksende hedefi aşıp neredeyse aynı yükseklikte karşı tarafa geçiyor ($|y|$: $1 \to 0.98$). Adam her iki eksende de aynı mesafeyi yürüyor.

## 4. Çalışan Örnek (Kütüphanesiz)

Aşağıdaki kod dört algoritmayı aynı vadide yarıştırıyor ve "$f < 10^{-6}$'ya kaç adımda ulaştı?" sorusunu soruyor. `vadi(kappa, aci)` fonksiyonu vadiyi isteğe bağlı olarak döndürebiliyor; bu, Bölüm 5.4'teki deney için gerekli.

```python
import math

# ---------- Kayıp yüzeyi: (isteğe bağlı döndürülmüş) karesel vadi ----------
# f = 0.5 * (u^2 + kappa * w^2),  (u, w) = (x, y)'nin aci kadar döndürülmüşü
def vadi(kappa, aci_derece=0.0):
    c, s = math.cos(math.radians(aci_derece)), math.sin(math.radians(aci_derece))
    def f(p):
        u, w = c*p[0] + s*p[1], -s*p[0] + c*p[1]
        return 0.5 * (u*u + kappa*w*w)
    def grad(p):
        u, w = c*p[0] + s*p[1], -s*p[0] + c*p[1]
        return [c*u - s*kappa*w, s*u + c*kappa*w]
    return f, grad

BASLANGIC, HEDEF, MAKS = [10.0, 1.0], 1e-6, 5000

def calistir(f, grad, adim, maks=MAKS):
    """f < HEDEF olana kadar kaç adım gerektiğini döndürür."""
    p, durum = BASLANGIC[:], {}
    for t in range(1, maks + 1):
        p = adim(p, grad(p), t, durum)
        if not all(math.isfinite(v) for v in p) or f(p) > 1e12:
            return t, float("inf"), p
        if f(p) < HEDEF:
            return t, f(p), p
    return maks, f(p), p

# ---------- Dört optimizasyon algoritması ----------
def gd(eta):
    def adim(p, g, t, d):
        return [p[i] - eta*g[i] for i in range(2)]
    return adim

def momentum(eta, beta):
    def adim(p, g, t, d):
        v = d.setdefault("v", [0.0, 0.0])
        for i in range(2):
            v[i] = beta*v[i] + g[i]                 # hız = geçmiş gradyanların üstel toplamı
        return [p[i] - eta*v[i] for i in range(2)]
    return adim

def rmsprop(eta, rho=0.9, eps=1e-8):
    def adim(p, g, t, d):
        s = d.setdefault("s", [0.0, 0.0])
        for i in range(2):
            s[i] = rho*s[i] + (1 - rho)*g[i]**2     # gradyan karesinin hareketli ortalaması
        return [p[i] - eta*g[i]/(math.sqrt(s[i]) + eps) for i in range(2)]
    return adim

def adam(eta, b1=0.9, b2=0.999, eps=1e-8, duzeltme=True):
    def adim(p, g, t, d):
        m = d.setdefault("m", [0.0, 0.0])
        v = d.setdefault("v", [0.0, 0.0])
        yeni = []
        for i in range(2):
            m[i] = b1*m[i] + (1 - b1)*g[i]          # 1. moment (momentum)
            v[i] = b2*v[i] + (1 - b2)*g[i]**2       # 2. moment (RMSProp)
            m_sap = m[i]/(1 - b1**t) if duzeltme else m[i]
            v_sap = v[i]/(1 - b2**t) if duzeltme else v[i]
            yeni.append(p[i] - eta*m_sap/(math.sqrt(v_sap) + eps))
        return yeni
    return adim

def agir_top_en_iyi(kappa):                         # L = kappa, mu = 1 için teorik en iyi ayar
    k = math.sqrt(kappa)
    return 4/(k + 1)**2, ((k - 1)/(k + 1))**2

# ---------- 1) kappa = 100'lük vadide karşılaştırma ----------
f, grad = vadi(100)
eta_hb, beta_hb = agir_top_en_iyi(100)
print("1) kappa = 100, hedef f < 1e-6")
print(f"   GD sınırı 2/L = 0.0200, GD en iyi 2/(L+mu) = {2/101:.4f}")
print(f"   Ağır top en iyi: eta = {eta_hb:.4f}, beta = {beta_hb:.4f}")
deneyler = [
    ("GD        eta=0.0198",              gd(2/101)),
    ("GD        eta=0.021",               gd(0.021)),
    ("Momentum  eta=0.0198 beta=0.9",     momentum(2/101, 0.9)),
    (f"Momentum  eta={eta_hb:.4f} beta={beta_hb:.4f}", momentum(eta_hb, beta_hb)),
    ("RMSProp   eta=0.01",                rmsprop(0.01)),
    ("Adam      eta=0.1",                 adam(0.1)),
    ("Adam      eta=0.5",                 adam(0.5)),
]
for ad, adim in deneyler:
    t, fv, _ = calistir(f, grad, adim)
    not_ = "ıraksadı" if fv == float("inf") else ("ulaşamadı" if fv >= HEDEF else "")
    print(f"   {ad:36s} {t:5d} adım  f = {fv:9.2e} {not_}")

# ---------- 2) RMSProp neden takıldı? ----------
print("\n2) RMSProp (eta = 0.01) yörüngesi")
p, d, adim = BASLANGIC[:], {}, rmsprop(0.01)
for t in range(1, 2002):
    p = adim(p, grad(p), t, d)
    if t in (500, 1000, 2000, 2001):
        print(f"   t = {t:4d}  x = {p[0]:+.5f}  y = {p[1]:+.5f}  f = {f(p):.3e}")

# ---------- 3) Bias düzeltmesi: Adam'ın ilk 3 adımı ----------
print("\n3) Adam (eta = 0.1) ilk 3 adımın büyüklüğü |Δx|, |Δy|")
for duz in (True, False):
    p, d, adim, satir = BASLANGIC[:], {}, adam(0.1, duzeltme=duz), []
    for t in range(1, 4):
        q = adim(p, grad(p), t, d)
        satir.append(f"({abs(q[0]-p[0]):.4f}, {abs(q[1]-p[1]):.4f})")
        p = q
    print(f"   {'düzeltmeli ' if duz else 'düzeltmesiz'}  " + "  ".join(satir))

# ---------- 4) kappa büyüdükçe gereken adım sayısı ----------
print("\n4) Gereken adım sayısı (5000 = ulaşamadı)")
print(f"   {'kappa':>6s} {'GD':>6s} {'Momentum':>9s} {'Adam':>6s} {'Adam(45°)':>10s}")
for kappa in (10, 100, 1000, 10000):
    f, grad = vadi(kappa)
    f45, grad45 = vadi(kappa, 45)
    sonuc = [calistir(f, grad, gd(2/(kappa + 1)))[0],
             calistir(f, grad, momentum(*agir_top_en_iyi(kappa)))[0],
             calistir(f, grad, adam(0.5))[0],
             calistir(f45, grad45, adam(0.5))[0]]
    print(f"   {kappa:6d} {sonuc[0]:6d} {sonuc[1]:9d} {sonuc[2]:6d} {sonuc[3]:10d}")
```

Çıktı:

```text
1) kappa = 100, hedef f < 1e-6
   GD sınırı 2/L = 0.0200, GD en iyi 2/(L+mu) = 0.0198
   Ağır top en iyi: eta = 0.0331, beta = 0.6694
   GD        eta=0.0198                   461 adım  f =  9.80e-07 
   GD        eta=0.021                    125 adım  f =       inf ıraksadı
   Momentum  eta=0.0198 beta=0.9          131 adım  f =  2.89e-07 
   Momentum  eta=0.0331 beta=0.6694        69 adım  f =  7.60e-07 
   RMSProp   eta=0.01                    5000 adım  f =  1.26e-03 ulaşamadı
   Adam      eta=0.1                      305 adım  f =  9.04e-07 
   Adam      eta=0.5                      152 adım  f =  5.74e-08 

2) RMSProp (eta = 0.01) yörüngesi
   t =  500  x = +4.96958  y = +0.00500  f = 1.235e+01
   t = 1000  x = +0.23257  y = +0.00500  f = 2.829e-02
   t = 2000  x = +0.00500  y = +0.00500  f = 1.262e-03
   t = 2001  x = -0.00500  y = -0.00500  f = 1.262e-03

3) Adam (eta = 0.1) ilk 3 adımın büyüklüğü |Δx|, |Δy|
   düzeltmeli   (0.1000, 0.1000)  (0.1000, 0.0996)  (0.0999, 0.0988)
   düzeltmesiz  (0.3162, 0.3162)  (0.4245, 0.4136)  (0.4935, 0.4323)

4) Gereken adım sayısı (5000 = ulaşamadı)
    kappa     GD  Momentum   Adam  Adam(45°)
       10     45        18    150        178
      100    461        69    152        718
     1000   5000       257    152       2752
    10000   5000       935    172       5000
```

## 5. Sonuçları Okumak

### 5.1 GD ve momentum: $\kappa$ yerine $\sqrt{\kappa}$

$\kappa = 100$ vadisinde en iyi ayarlı GD 461 adım istiyor; $\eta$'yı sınırın (0.0200) hemen üstüne, 0.021'e çıkarmak bile ıraksamaya yetiyor. Yani GD'de "daha hızlı olsun diye $\eta$'yı biraz artırayım" diye bir seçenek yok: dik eksen izin vermiyor.

Aynı $\eta = 0.0198$ ile momentum eklemek ($\beta = 0.9$) adım sayısını **461 → 131**'e indiriyor; teorik en iyi ayar ($\eta = 0.0331$, $\beta = 0.669$) ise **69** adıma. Dikkat: en iyi momentum ayarında $\eta$, GD'nin kararlılık sınırının (0.020) **üstünde**. Tek başına ıraksayacak bir adım büyüklüğü, momentum sayesinde kararlı hâle geliyor çünkü dik eksendeki salınım hız terimiyle sönümleniyor.

Bölüm 4 tablosundaki ilk iki sütun teoriyi doğruluyor: $\kappa$ 10 kat büyüdüğünde GD'nin adım sayısı ~10 kat (45 → 461 → 5000'i aşıyor), momentumunki ~$\sqrt{10} \approx 3.2$ kat büyüyor (18 → 69 → 257 → 935).

### 5.2 RMSProp: sabit $\eta$ ile sonsuz salınım

RMSProp 5000 adımda bile $f = 1.26 \cdot 10^{-3}$'te takılı kaldı. 2. bölümdeki yörünge nedenini gösteriyor: $t = 2000$ ve $t = 2001$'de nokta $(+0.005, +0.005)$ ile $(-0.005, -0.005)$ arasında gidip geliyor.

Sebep, Bölüm 2.2'deki ölçek bağımsızlığının bedeli: minimuma yaklaşırken gradyan küçülür ama $\sqrt{s_t}$ de aynı oranda küçülür, dolayısıyla adım $\eta\, g/\sqrt{s} \approx \eta \cdot \operatorname{sign}(g)$ olarak **sabit kalır**. Nokta minimumun bir tarafından diğerine hep $\eta = 0.01$ kadar zıplar ve $\pm \eta/2 = \pm 0.005$ aralığında bir **limit döngüsüne** girer. Sonuç: $f \approx \tfrac12(0.005^2 + 100 \cdot 0.005^2) = 1.26 \cdot 10^{-3}$, tam olarak gözlenen değer.

Çözüm, $\eta$'yı zamanla küçültmektir (öğrenme oranı takvimi, *learning rate schedule*). Örneğin $\eta_t = 0.1/\sqrt{t}$ ile aynı RMSProp, 5000 adımda $f \approx 2.5 \cdot 10^{-5}$'e iniyor. Derin öğrenmede kosinüs azaltımı veya "plato olunca $\eta$'yı 10'a böl" takvimlerinin varlık sebebi budur.

Adam aynı sorunu neden yaşamadı? Momentum terimi $\hat m$, zıt işaretli gradyanları ortalayıp küçültürken $\hat v$ (çok daha uzun hafızalı, $\beta_2 = 0.999$) büyük kalıyor; oran $\hat m / \sqrt{\hat v}$ salınım başladığında küçülüyor ve adımlar kendiliğinden daralıyor. (Bu her problemde garanti değildir; stokastik gradyanlarla Adam da bir gürültü tabanında asılı kalır ve takvime ihtiyaç duyar.)

### 5.3 Bias düzeltmesi: ilk adımlar

Düzeltmeli Adam'ın ilk adımları her iki eksende tam $0.1 = \eta$; düzeltmesiz sürümde ise $0.316$, ardından $0.42$, $0.49$… diye **büyüyor**. Bölüm 2.3'teki hesap: $(1-\beta_1)/\sqrt{1-\beta_2} = 3.16$. Sabit bir gradyan için düzeltmesiz oran $(1 - 0.9^t)/\sqrt{1 - 0.999^t}$ gibi davranır: $t = 10$'da ~6.5, $t = 100$'de ~3.2, $t = 1000$'de ~1.3. Yani düzeltmesiz Adam eğitimin ilk yüzlerce adımında olması gerekenden birkaç kat büyük adımlar atar; bu da derin ağlarda erken ıraksamaya ya da kötü bir bölgeye savrulmaya yol açabilir. Düzeltme, $\eta$'yı eğitimin başından itibaren gerçekten "adım büyüklüğü" yapar.

### 5.4 Adam'ın kör noktası: döndürülmüş vadi

Tablonun son iki sütunu bu notun belki de en önemli sonucu:

- **Eksenlere hizalı** vadide Adam, $\kappa$ 10'dan 10 000'e çıksa da ~150–170 adımda bitiriyor. Koordinat başına ölçekleme, dik ekseni ve düz ekseni ayrı ayrı normalleştiriyor: $\kappa$ pratikte 1'e iniyor.
- **Aynı vadiyi 45° döndürünce** (özdeğerler, yani zorluk aynı!) Adam 178 → 718 → 2752 → 5000+ adıma çıkıyor; $\kappa = 1000$'de en iyi ayarlı momentumdan **~10 kat yavaş** (2752'ye karşı 257), $\kappa = 10\,000$'de 5000 adımda bile bitiremiyor.

Sebep: Adam her **koordinatı** ayrı ölçekler; ama döndürülmüş vadide dik ve düz yönler koordinat eksenleri değil, eksenlerin karışımıdır. Her iki koordinatın gradyanı da hem dik hem düz yönden pay aldığı için $\sqrt{\hat v}$ ikisinde de benzer büyüklükte çıkar ve ön koşullandırma işe yaramaz. Köşegen ön koşullandırma ancak Hessian köşegene yakınsa yardım eder.

Gerçek sinir ağlarında Hessian ne tamamen köşegen ne de tamamen "döndürülmüş"tür; Adam'ın pratikte çok iyi çalışması, ağırlıkların ölçeklerinin katmandan katmana çok farklı olmasını (gömme tabloları, sapma terimleri, son katman) koordinat başına ölçeklemenin iyi yakalamasındandır. Ama "Adam her zaman en hızlısıdır" diye bir teorem yoktur; görüntü sınıflandırmada iyi ayarlanmış SGD + momentum'un genellemede Adam'ı geçtiği çok sayıda örnek vardır.

## 6. Hangisini Ne Zaman Kullanmalı?

| Durum | Öneri | Neden |
|---|---|---|
| Transformer, dil modeli, gömme tabloları, seyrek gradyanlar | **Adam / AdamW**, $\eta \approx 10^{-4}$–$10^{-3}$, ısınma (*warmup*) + azaltım | Parametre ölçekleri çok farklı; koordinat başına ölçekleme büyük kazanç |
| CNN ile görüntü sınıflandırma, uzun eğitim | **SGD + momentum** ($\beta = 0.9$), $\eta \approx 0.1$, takvimli | Genellemede genellikle eşit veya daha iyi; daha az bellek |
| Küçük, iyi ölçeklenmiş, tam-batch problemler (lojistik regresyon vb.) | L-BFGS veya sade GD | Gürültü yok; ikinci dereceden bilgi ucuz |
| "Hangi $\eta$ bilmiyorum, bir şey çalışsın" | **Adam**, $\eta = 10^{-3}$ | Ölçek bağımsızlığı sayesinde varsayılan değer çoğu zaman makul |
| Ağırlık çürümesi (L2) kullanılacaksa | **AdamW** | Adam'da L2 terimi gradyana eklenince $\sqrt{\hat v}$'ye bölünür ve büyük gradyanlı ağırlıklar daha az düzenlileşir; AdamW çürümeyi gradyandan ayırıp doğrudan $\theta \leftarrow \theta - \eta\lambda\theta$ uygular |

## 7. Kütüphane Karşılıkları ve Varsayılan Farkları

Bu nottaki fonksiyonlar PyTorch'un güncelleme kurallarıyla aynı biçimde yazıldı. Varsayılanlar kütüphaneden kütüphaneye değiştiği için "aynı ayarlar, farklı sonuç" şaşkınlığı yaşamamak adına:

| Bu not | PyTorch | Keras / TensorFlow | Dikkat |
|---|---|---|---|
| `momentum(eta, 0.9)` | `torch.optim.SGD(params, lr=eta, momentum=0.9)` | `keras.optimizers.SGD(learning_rate=eta, momentum=0.9)` | Keras hızı $v \leftarrow \beta v - \eta g$ biçiminde tutar; sabit $\eta$ ile aynı yörüngeyi verir |
| `rmsprop(eta, rho=0.9)` | `torch.optim.RMSprop(params, lr=eta, alpha=0.9)` | `keras.optimizers.RMSprop(learning_rate=eta, rho=0.9)` | PyTorch'ta varsayılan `alpha=0.99`, Keras'ta `rho=0.9` |
| `adam(eta)` | `torch.optim.Adam(params, lr=eta)` | `keras.optimizers.Adam(learning_rate=eta)` | `eps` varsayılanı PyTorch'ta $10^{-8}$, Keras'ta $10^{-7}$ |
| — | `torch.optim.AdamW(params, lr, weight_decay=0.01)` | `keras.optimizers.AdamW(...)` | Ağırlık çürümesi gradyandan ayrık |

## 8. Sık Yapılan Hatalar

| Hata | Belirtisi | Çözüm |
|---|---|---|
| SGD'den Adam'a geçip aynı $\eta$'yı kullanmak ($\eta = 0.1$) | Kayıp ilk adımlarda patlar ya da `nan` | Adam'da $\eta$ bir mesafedir; $10^{-3}$ civarından başlayın (Bölüm 2.2) |
| Adam'dan SGD'ye geçip $\eta = 10^{-3}$ bırakmak | Kayıp neredeyse hiç inmiyor | SGD'de $\eta$ gradyan ölçeğine bağlıdır; logaritmik ızgarada yeniden arayın |
| Momentum eklerken $\eta$'yı aynı bırakmak | Beklenenden büyük salınım | Etkin adım ~$\eta/(1-\beta)$'dır; $\beta = 0.9$ ile 10 kat büyür. Gerekirse $\eta$'yı küçültün |
| Sabit $\eta$ ile "neden tam sıfıra inmiyor?" diye şaşırmak | Kayıp bir platoda titreşiyor | Bölüm 5.2: uyarlamalı yöntemlerde adım minimuma yakın sabit kalır; takvim ekleyin |
| Bias düzeltmesini kendi kodunda unutmak | İlk yüzlerce adım ~3 kat fazla büyük | $\hat m = m/(1-\beta_1^t)$, $\hat v = v/(1-\beta_2^t)$; $t$ **1'den** başlar |
| Adam'da L2'yi kayba eklemek | Düzenlileştirme beklenenden zayıf/dengesiz | AdamW kullanın (Bölüm 6) |
| Optimizer durumunu kaydetmemek | Eğitime devam edince kayıpta sıçrama | Kontrol noktasına `optimizer.state_dict()` (m, v, adım sayısı) da yazılmalı |
| Adam'ı "koşul sayısını çözer" sanmak | Bazı problemlerde momentumdan bile yavaş | Bölüm 5.4: yalnızca eksenlere hizalı ölçek farklarını düzeltir; özellik ölçeklemesi hâlâ önemli |

## 9. Alıştırma

**a)** $f(w) = w^2$, $w_0 = 1$. Momentum ($\eta = 0.25$, $\beta = 0.5$) ile ilk üç adımdaki $v$ ve $w$ değerlerini hesaplayın. Aynı $\eta$ ile sade GD'nin ilk üç adımıyla karşılaştırın (Gradyan inişi notundaki alıştırma). Momentum minimumu aştı mı?

**b)** Aynı fonksiyonda Adam ($\eta = 0.1$, varsayılan $\beta$'lar, $\varepsilon$'u ihmal edin) ile ilk iki adımı hesaplayın.

**c)** Kaybı $f(w) = 1000\, w^2$ yapsaydık (b)'deki ilk adım ne olurdu? GD ($\eta = 0.25$) için ne olurdu?

**d)** Bir arkadaşınız Adam'la eğittiği modelde kaybın sonlara doğru inmeyip küçük bir bantta titrediğini, bunun "modelin kapasitesinin dolduğu" anlamına geldiğini söylüyor. Başka hangi açıklama mümkün ve nasıl test edersiniz?

<details>
<summary><b>Çözüm</b></summary>

**a)** $g = 2w$. 
$t=1$: $v_1 = 0.5 \cdot 0 + 2 = 2$, $w_1 = 1 - 0.25 \cdot 2 = 0.5$. 
$t=2$: $v_2 = 0.5 \cdot 2 + 1 = 2$, $w_2 = 0.5 - 0.5 = 0$. 
$t=3$: $v_3 = 0.5 \cdot 2 + 0 = 1$, $w_3 = 0 - 0.25 = -0.25$. 
GD aynı $\eta$ ile $1 \to 0.5 \to 0.25 \to 0.125$ diye monoton iner. Momentum 2. adımda tam minimuma geldi ama hızı sıfır olmadığı için 3. adımda **aştı** ($-0.25$). Gradyan sıfır olsa bile birikmiş hız topu yuvarlamaya devam eder; momentumun hem gücü hem salınım kaynağı budur.

**b)** $t=1$: $g = 2$, $m_1 = 0.2$, $v_1 = 0.004$, $\hat m_1 = 2$, $\hat v_1 = 4$ → adım $0.1 \cdot 2/2 = 0.1$, $w_1 = 0.9$. 
$t=2$: $g = 1.8$, $m_2 = 0.9 \cdot 0.2 + 0.1 \cdot 1.8 = 0.36$, $\hat m_2 = 0.36/0.19 = 1.8947$; $v_2 = 0.999 \cdot 0.004 + 0.001 \cdot 3.24 = 0.007236$, $\hat v_2 = 0.007236/0.001999 = 3.6198$, $\sqrt{\hat v_2} = 1.9026$ → adım $0.1 \cdot 0.9959 = 0.0996$, $w_2 = 0.8004$.

**c)** Adam'ın ilk adımı yine tam $0.1$ olur ($\hat m_1/\sqrt{\hat v_1} = \operatorname{sign}(g_1)$, ölçek sadeleşir). GD'de $g = 2000\,w$ ve çarpan $1 - 0.25 \cdot 2000 = -499$: $w_1 = -499$, hemen ıraksar. Kararlılık için $\eta < 2/2000 = 0.001$ gerekirdi.

**d)** Kapasiteden önce akla gelmesi gereken açıklama **sabit öğrenme oranının yarattığı gürültü tabanıdır** (Bölüm 5.2): adım büyüklüğü minimuma yakın küçülmediği için parametreler minimum etrafında dolaşır. Test: eğitimin son kısmında $\eta$'yı 10 kat düşürün (veya kosinüs/adım takvimi ekleyin). Kayıp belirgin şekilde aşağı iniyorsa sorun optimizasyondaydı; aynı seviyede kalıyorsa kapasite (veya veri) sınırına yaklaşılmış olabilir. Bunu eğitim kaybı üzerinde kontrol edin: doğrulama kaybı ayrıca aşırı öğrenmeyi de yansıtır.

</details>

## 10. Özet

- **GD**'de $\eta$'yı dik yön sınırlar, hızı düz yön belirler: adım sayısı $\sim \kappa$.
- **Momentum** zıt işaretli gradyanları birbirine götürüp aynı işaretlileri biriktirir; en iyi ayarla adım sayısı $\sim \sqrt{\kappa}$ (bu notta 461 → 69) ve GD'nin kararlılık sınırının üstündeki $\eta$'lar kullanılabilir hâle gelir.
- **RMSProp/Adam** her koordinatı kendi gradyan büyüklüğüne böler: ilk adım $\eta \cdot \operatorname{sign}(g)$'dir, $\eta$ bir **mesafedir** ve kayıp ölçeğinden bağımsızdır.
- Sabit $\eta$ ile uyarlamalı yöntemler minimum etrafında $\sim\eta$ genlikli salınıma takılabilir (RMSProp: $\pm 0.005$'te limit döngüsü); **öğrenme oranı takvimi** bunu çözer.
- Adam'daki **bias düzeltmesi** olmasa $\beta_2 > \beta_1$ yüzünden ilk adımlar ~3 kat **büyük** olurdu.
- Adam yalnızca **eksenlere hizalı** kötü koşullanmayı düzeltir: aynı vadi 45° döndürülünce momentumdan 10 kat yavaşlayabilir. Özellik ölçeklemesi ve iyi ayarlı SGD + momentum hâlâ geçerli araçlardır.
