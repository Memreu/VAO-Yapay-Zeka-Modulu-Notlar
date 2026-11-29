# Doğrusal SVM'i Sıfırdan Yazmak: Hinge Kaybı, Alt-Gradyan İnişi ve C'nin Etkisi

> **Bağlantılı olduğu dersler:** Ders 6 – Bölüm 3: Destek Vektör Makineleri (3.1 Marj, 3.2 Sert Marj ve Destek Vektörleri, 3.3 Yumuşak Marj ve C) · Ders 4–5 – Gradyan inişi ve düzenlileştirme
> **Seviye:** Başlangıç / Orta · **Gereksinim:** Sadece standart Python (ek kütüphane yok, Python 3.8+)

## 1. Hatırlatma: SVM Neyi Arıyor?

Ders 6'da SVM'i iki cümleyle özetlemiştik: sınıfları ayıran doğrulardan **en kalın tampon bölgeye (marj)** sahip olanı seç; gerçek veride hatalara izin vermek için **yumuşak marj** ve **C** parametresini kullan. Derste formülleri yazdık ama optimizasyonun nasıl çözüldüğünü kütüphaneye bıraktık.

Bu notta:

1. Kısıtlı yumuşak marj problemini **hinge kaybı** ile kısıtsız bir probleme çeviriyoruz,
2. Elle bir hesapla her noktanın kayba katkısını görüyoruz,
3. Kütüphanesiz bir **alt-gradyan inişi** ile SVM'i eğitip dersteki üç iddiayı sayılarla test ediyoruz: C büyüdükçe marj daralır, sonuç yalnızca destek vektörlerine bağlıdır, etiketler $\pm 1$ olmalıdır.

## 2. Kısıtlardan Hinge Kaybına

Dersteki yumuşak marj problemi:

$$
\min_{w,\,b,\,\xi}\ \tfrac12\|w\|^2 + C\sum_n \xi_n
\quad \text{kısıt:}\quad y_n(w^\top x_n + b) \ge 1 - \xi_n,\quad \xi_n \ge 0
$$

Optimumda her $\xi_n$ olabildiğince küçük seçilir, yani kısıtı sağlayan en küçük değer: $\xi_n = \max\big(0,\ 1 - y_n(w^\top x_n + b)\big)$. Bunu yerine koyunca kısıtlar kaybolur:

$$
J(w, b) = \tfrac12\|w\|^2 + C\sum_n \max\big(0,\ 1 - m_n\big), \qquad m_n = y_n\,(w^\top x_n + b)
$$

$\max(0, 1 - m)$ terimine **hinge (menteşe) kaybı** denir. $m_n$'e **fonksiyonel marj** diyelim; nokta için üç durum vardır:

| $m_n$ | Durum | Hinge kaybı |
|---|---|---|
| $m_n > 1$ | Doğru tarafta, marjın dışında | $0$ (nokta modeli hiç etkilemez) |
| $m_n = 1$ | Tam marj çizgisinde: **destek vektörü** | $0$ |
| $0 < m_n < 1$ | Doğru tarafta ama marjın içinde | $0$ ile $1$ arası |
| $m_n \le 0$ | Yanlış sınıflandırılmış | $\ge 1$ |

> **Destek vektörü kimdir?** Sert marjda yalnızca $m_n = 1$ olan noktalar; yumuşak marjda ise $m_n \le 1$ olan **bütün** noktalar (marj çizgisindekiler, marjın içindekiler ve yanlış taraftakiler). Aşağıdaki koddaki `destek` sütunu bu ikinci tanımı sayar; `ihlal` sütunu ise yalnızca $m_n < 1$ olanları.

Böylece SVM, Ders 5'teki Ridge'e çok benzeyen bir yapıya kavuşur: **kayıp + düzenlileştirme**. Tek fark, karesel hata yerine hinge kaybı kullanılması ve C'nin kayıp teriminin önünde durmasıdır. Yani $C$, Ridge'deki $\alpha$'nın **tersi** gibi davranır: büyük $C$ = zayıf düzenlileştirme.

> **Marj kalınlığı üzerine küçük bir not:** Karar sınırı $w^\top x + b = 0$, iki marj çizgisi $w^\top x + b = \pm 1$'dir. Sınırdan bir marj çizgisine uzaklık $1/\|w\|$, **iki marj çizgisi arasındaki toplam genişlik** $2/\|w\|$'dir. Ders notundaki $1/\|w\|$ yarı genişliktir; aşağıdaki tablolarda toplam genişliği ($2/\|w\|$) raporluyoruz.

### Alt-gradyan

Hinge kaybı $m = 1$ noktasında kırılır, orada türevi yoktur; ama **alt-gradyan** (*subgradient*) kullanabiliriz. Marjı ihlal eden ($m_n < 1$) noktaların kümesine $\mathcal{I}$ dersek:

$$
\frac{\partial J}{\partial w} = w - C\sum_{n \in \mathcal{I}} y_n x_n, \qquad
\frac{\partial J}{\partial b} = -C\sum_{n \in \mathcal{I}} y_n
$$

Yorumu çok sade: her adımda $w$ biraz küçülür (marjı genişletme isteği), marjı ihlal eden her nokta ise $w$'yu kendi tarafına doğru çeker. Marjın dışındaki noktalar gradyanda **hiç yer almaz**.

## 3. Elle Hesap: Hangi Nokta Ne Kadar Ceza Ödüyor?

$w = [1, 0]$, $b = -1$ alalım. Karar sınırı $x_1 = 1$ doğrusu, marj çizgileri $x_1 = 0$ ve $x_1 = 2$.

| Nokta $x$ | $y$ | $f(x) = w^\top x + b$ | $m = y\,f(x)$ | Durum | Hinge |
|---|---|---|---|---|---|
| $(3, 0)$ | $+1$ | $2$ | $2$ | Marjın dışında | $0$ |
| $(1.5, 1)$ | $+1$ | $0.5$ | $0.5$ | Marjın içinde | $0.5$ |
| $(0.5, 0)$ | $+1$ | $-0.5$ | $-0.5$ | Yanlış taraf | $1.5$ |
| $(0, 2)$ | $-1$ | $-1$ | $1$ | **Tam marj çizgisinde** | $0$ |
| $(1.2, 0)$ | $-1$ | $0.2$ | $-0.2$ | Yanlış taraf | $1.2$ |

Toplam hinge $= 3.2$, $\tfrac12\|w\|^2 = 0.5$. $C = 1$ için $J = 0.5 + 1 \cdot 3.2 = 3.7$.

Dikkat: $(1.5, 1)$ noktası **doğru sınıflandırılmış** olduğu hâlde ceza ödüyor. SVM'i lojistik regresyondan ve sade "doğruluk" hedefinden ayıran şey budur: doğru tarafta olmak yetmez, güvenli mesafede olmak gerekir.

## 4. Çalışan Örnek: Sıfırdan Doğrusal SVM

İki Gauss bulutu (20'şer nokta) ve $+$ bulutunun içine düşmüş tek bir aykırı $-$ noktası kullanıyoruz.

```python
import random, math

def f(w, b, x):
    return w[0]*x[0] + w[1]*x[1] + b

def amac(w, b, X, y, C):
    hinge = sum(max(0.0, 1 - yi*f(w, b, xi)) for xi, yi in zip(X, y))
    return 0.5*(w[0]**2 + w[1]**2) + C*hinge

def svm_egit(X, y, C, adim=20000, lr0=1.0):
    """Tam yığın alt-gradyan inişi: J = ½‖w‖² + C·Σ max(0, 1 − y·f(x))."""
    w, b = [0.0, 0.0], 0.0
    en_iyi = (float("inf"), w[:], b)
    for t in range(1, adim + 1):
        gw, gb = [w[0], w[1]], 0.0            # ½‖w‖²'nin gradyanı (b cezalanmaz!)
        for xi, yi in zip(X, y):
            if yi*f(w, b, xi) < 1:             # marj ihlali: hinge aktif
                gw[0] -= C*yi*xi[0]; gw[1] -= C*yi*xi[1]; gb -= C*yi
        lr = lr0/math.sqrt(t) / max(1.0, C)    # azalan adım (alt-gradyan için şart)
        w = [w[0] - lr*gw[0], w[1] - lr*gw[1]]; b -= lr*gb
        J = amac(w, b, X, y, C)
        if J < en_iyi[0]:                      # alt-gradyan monoton değildir: en iyiyi sakla
            en_iyi = (J, w[:], b)
    return en_iyi[1], en_iyi[2]

def ozet(w, b, X, y, tol=1e-2):
    m = [yi*f(w, b, xi) for xi, yi in zip(X, y)]
    norm = math.hypot(*w)
    return {"marj": 2/norm,
            "destek": sum(mi <= 1 + tol for mi in m),
            "ihlal": sum(mi < 1 - tol for mi in m),
            "dogruluk": sum(mi > 0 for mi in m)/len(m)}

# --- Test 1: cevabı elle bilinen problem ---
X1 = [(2, 0), (0, 0)]; y1 = [+1, -1]
w, b = svm_egit(X1, y1, C=100)
print("Test 1  w =", [round(v, 3) for v in w], " b =", round(b, 3),
      " marj =", round(2/math.hypot(*w), 3))

# --- Veri: iki Gauss bulutu + bir aykırı nokta ---
random.seed(0)
X, y = [], []
for _ in range(20):
    X.append((random.gauss(2, 0.7), random.gauss(2, 0.7))); y.append(+1)
    X.append((random.gauss(-1, 0.7), random.gauss(-1, 0.7))); y.append(-1)
X.append((1.0, 1.2)); y.append(-1)                     # aykırı: + bulutuna yakın bir "−"

print("\nTest 2  C taraması")
print(f"{'C':>6} | {'w1':>6} {'w2':>6} {'b':>6} | {'J':>6} | {'marj':>5} | {'destek':>6} | {'ihlal':>5} | {'eğitim doğr.':>12}")
for C in [0.01, 0.1, 1, 10]:
    w, b = svm_egit(X, y, C)
    o = ozet(w, b, X, y)
    print(f"{C:>6} | {w[0]:6.2f} {w[1]:6.2f} {b:6.2f} | {amac(w,b,X,y,C):6.3f} | {o['marj']:5.2f} | {o['destek']:6d} | {o['ihlal']:5d} | {o['dogruluk']:12.3f}")

print("\nTest 3  destek vektörleri dışındakileri silmek")
C = 1
w, b = svm_egit(X, y, C)
DV = [(xi, yi) for xi, yi in zip(X, y) if yi*f(w, b, xi) <= 1 + 1e-2]
w2, b2 = svm_egit([d[0] for d in DV], [d[1] for d in DV], C)
print("  tüm veri  (n=%d): w = [%.3f, %.3f], b = %.3f" % (len(X), w[0], w[1], b))
print("  sadece DV (n=%d): w = [%.3f, %.3f], b = %.3f" % (len(DV), w2[0], w2[1], b2))

print("\nTest 4  etiketler {0,1} olursa")
y01 = [(yi + 1)//2 for yi in y]
w3, b3 = svm_egit(X, y01, C=1)
print("  w = [%.3f, %.3f], b = %.3f, doğruluk = %.3f" % (w3[0], w3[1], b3,
      sum((f(w3, b3, xi) > 0) == (yi == 1) for xi, yi in zip(X, y01))/len(X)))
```

Çıktı (yaklaşık 2 saniye):

```
Test 1  w = [1.0, 0.0]  b = -1.0  marj = 2.0

Test 2  C taraması
     C |     w1     w2      b |      J |  marj | destek | ihlal | eğitim doğr.
  0.01 |   0.28   0.28  -0.31 |  0.154 |  5.00 |     28 |    21 |        0.976
   0.1 |   0.45   0.42  -0.40 |  0.438 |  3.22 |      9 |     6 |        0.976
     1 |   0.62   0.43  -0.52 |  2.088 |  2.66 |      5 |     2 |        0.976
    10 |   2.24   1.35  -4.20 | 16.621 |  0.76 |      3 |     2 |        1.000

Test 3  destek vektörleri dışındakileri silmek
  tüm veri  (n=41): w = [0.620, 0.426], b = -0.521
  sadece DV (n=5): w = [0.619, 0.425], b = -0.518

Test 4  etiketler {0,1} olursa
  w = [0.000, 0.000], b = 20.000, doğruluk = 0.488
```

> **Doğrulama:** Aynı veri `sklearn.svm.SVC(kernel="linear")` ile çözüldüğünde amaç fonksiyonu $J$ dört $C$ değerinde de üç basamağa kadar aynı çıkıyor ($0.154$, $0.438$, $2.087$, $16.621$) ve $C \le 1$ için $w$, $b$ ve marj değerleri tablodakilerle iki basamağa kadar örtüşüyor.

### 4.1 Test 1: Cevabı Bilinen Problem

İki nokta, $(2, 0)$ sınıfı $+1$ ve $(0, 0)$ sınıfı $-1$. Simetri gereği en iyi sınır tam ortadaki $x_1 = 1$ doğrusudur ve iki nokta da marj çizgisinde olmalıdır: $w = [1, 0]$, $b = -1$, marj $= 2/\|w\| = 2$, yani iki nokta arasındaki mesafenin tamamı. Kodumuz bunu buluyor; büyük $C$ ($100$) burada hata yapılmadığı için sert marj SVM'ine denk gelir.

### 4.2 Test 2: C Büyüdükçe Marj Daralır

Dersteki iddianın sayısal hali:

- **$C = 0.01$:** Hata cezası çok ucuz, model geniş bir marjı ($5.0$) tercih ediyor. Bedeli: 41 noktanın 28'i marjda ya da içinde, 21'i marjı ihlal ediyor. Sınır neredeyse iki bulut merkezinin tam ortasında: $w_1 \approx w_2$.
- **$C = 1$:** Dengeli nokta. Marj $2.66$, yalnızca 5 destek vektörü.
- **$C = 10$:** Aykırı $-$ noktasını doğru tarafa almak artık daha "ucuz". Model marjı $0.76$'ya daraltıp $b$'yi büyük ölçüde kaydırarak eğitim doğruluğunu $1.000$'e çıkarıyor. Tek bir aykırı nokta, karar sınırını bütün veriyi temsil etmeyecek biçimde büküyor: tipik **aşırı uyum** (Ders 4–5).

Eğitim doğruluğunun $C = 0.01$ ile $C = 1$ arasında hiç değişmediğine dikkat edin ($0.976$, yani yalnızca aykırı nokta yanlış). $C$'nin etkisi doğrulukta değil, **marjda ve sınırın konumunda** görünür; doğru $C$ eğitim doğruluğuna değil, çapraz doğrulamaya bakılarak seçilir (bkz. 2026-11-21 notu).

### 4.3 Test 3: Sonuç Yalnızca Destek Vektörlerine Bağlıdır

Ders 6'daki "destek vektörü olmayan noktaları silseniz bile hiper düzlem değişmez" cümlesini doğrudan test ettik: 41 noktadan yalnızca $m_n \le 1$ olan 5'ini tutup modeli **sıfırdan** yeniden eğittik. $w$ ve $b$, alt-gradyan yaklaşıklığından gelen üçüncü basamaktaki küçük farklar dışında aynı çıktı.

Nedeni 2. bölümdeki alt-gradyanda saklı: $m_n > 1$ olan noktalar gradyana hiç girmez. Optimumda onları silmek $J$'nin optimum noktasını değiştirmez. Bu, SVM'i k-NN gibi bütün veriyi hafızada tutan yöntemlerden ayırır; tahmin için yalnızca $w$ ve $b$ (çekirdekli SVM'de ise yalnızca destek vektörleri) yeterlidir.

### 4.4 Test 4: Etiketler $\{0, 1\}$ Olursa

Formüllerin tamamı $y \in \{-1, +1\}$ varsayar. $0/1$ etiketle $y = 0$ olan noktaların marjı $m_n = 0 \cdot f(x) = 0$ olur, hinge kaybı sabit $1$'dir ve gradyana katkıları sıfırdır, yani model **negatif sınıfı hiç görmez**. Geriye "bütün pozitifleri $f(x) \ge 1$ yap" problemi kalır; en ucuz çözümü $w = 0$, $b \ge 1$'dir. Kod tam olarak bunu buluyor: $w = [0, 0]$, her şeyi pozitif tahmin eden bir model ve %48.8 doğruluk. Hata mesajı yok, sessizce yanlış bir model var.

## 5. Sık Yapılan Hatalar

**1. Etiketleri $\pm 1$'e çevirmemek.** 4.4'teki gibi sessizce anlamsız bir model üretir. Kendi SVM'inizi yazıyorsanız ilk satırda `y = [2*yi - 1 for yi in y]` dönüşümünü yapın. (`sklearn` bu dönüşümü kendi içinde yapar, bu yüzden hata yalnızca elle yazılan kodda ortaya çıkar.)

**2. $b$'yi de düzenlileştirmek.** $\tfrac12\|w\|^2$ terimine $b$ girmez. $b$'yi de cezalandırmak sınırı orijine doğru çeker ve verinin nerede durduğuna bağlı bir sonuç verir: veriyi 100 birim kaydırmak başka bir model üretir. Kodda bu yüzden `gw` $w$ ile başlar, `gb` $0$ ile.

**3. Özellikleri ölçeklememek.** Marj Öklid uzaklığıyla ölçülür. Bir özellik metre, diğeri milimetre cinsindense, büyük ölçekli özellik "uzaklığı" tek başına belirler ve $\|w\|$ cezası iki özelliği eşit olmayan biçimde etkiler. SVM, k-NN ve PCA gibi ölçeklemeye **duyarlı** yöntemlerdendir (bkz. 2026-11-24 PCA notu); `StandardScaler` her zaman bir `Pipeline` içinde, yalnızca eğitim verisine fit edilmelidir (bkz. 2026-11-18 veri sızıntısı notu).

**4. Alt-gradyan inişini sabit öğrenme oranıyla çalıştırmak.** Hinge kaybının kırık noktalarında gradyan aniden değişir, sabit adımla iterasyonlar optimumun etrafında zıplar ve hiç durulmaz. Azalan adım ($\eta_t \propto 1/\sqrt{t}$) ve "şimdiye kadarki en iyi $J$'yi sakla" hilesi bu yüzden koddadır. Ayrıca büyük $C$'de problem kötü koşullanır (bkz. 2026-11-20 gradyan inişi notu): bu veride $C = 100$ için 20 000 adım sonunda $J \approx 58.8$, 100 000 adım sonunda bile $J \approx 29.99$ kalırken optimum $29.59$'dur (tablonun $C = 10$'da durmasının sebebi budur). Büyük $C$ için `sklearn`'ün kullandığı ikincil (dual) çözücüler çok daha hızlıdır.

**5. $C$'yi $\alpha$ / $\lambda$ gibi okumak.** Ridge ve Lasso'da büyük $\alpha$ daha güçlü düzenlileştirme demektir; SVM'de büyük $C$ **daha zayıf** düzenlileştirme demektir. Bazı kaynaklar SVM'i $\tfrac{\lambda}{2}\|w\|^2 + \tfrac1N\sum \text{hinge}$ biçiminde yazar; o durumda $\lambda = 1/(NC)$'dir.

**6. $f(x)$'i olasılık sanmak.** $w^\top x + b$ bir **uzaklık skoru**dur, $[0, 1]$ aralığında değildir ve kalibre değildir. Olasılık gerekiyorsa `SVC(probability=True)` (içeride Platt ölçeklemesi ve ek bir çapraz doğrulama yapar) ya da lojistik regresyon kullanılmalıdır. Eşik ayarlamak için ise skorun kendisi (`decision_function`) yeterlidir (bkz. 2026-11-17 dengesiz veri notu).

## 6. Kütüphane Karşılığı

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

model = SVC(kernel="linear", C=1.0).fit(X, y)
print(model.coef_, model.intercept_)   # w ve b
print(model.support_)                  # destek vektörlerinin indeksleri
print(model.decision_function(X[:3]))  # f(x) = w·x + b skorları

# Gerçek veride ölçeklemeyle birlikte:
pipe = make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0))
```

`SVC(kernel="linear")`, 4. bölümdeki amaç fonksiyonunun aynısını çözer (bu nottaki veride $J$ değerleri üç basamağa kadar eşleşiyor). `LinearSVC` ise büyük veri için daha hızlıdır ama varsayılan olarak **kare hinge** kaybını kullanır ve $b$'yi de hafifçe düzenlileştirir; bu yüzden katsayıları `SVC`'ninkilerden biraz farklı çıkabilir. Ders 6'daki çekirdek numarası için yalnızca `kernel="rbf"` yazmak yeterlidir; o durumda $w$ açıkça hesaplanmaz, model destek vektörleri üzerinden tahmin yapar.

## 7. Alıştırma

**a)** 3. bölümdeki beş noktada $w = [2, 0]$, $b = -2$ alın. Karar sınırı değişir mi? Her noktanın hinge kaybını ve $C = 1$ için $J$'yi hesaplayın. $w = [1, 0]$, $b = -1$ ile karşılaştırın.

**b)** 2. bölümdeki alt-gradyana bakarak açıklayın: bütün noktalar $m_n > 1$ koşulunu sağlıyorsa bir gradyan adımı $w$'ya ne yapar? Bu neden marjın "kendiliğinden" genişlemesi demektir?

**c)** 4. bölümdeki koddan aykırı noktayı (`X.append((1.0, 1.2)); y.append(-1)` satırını) silin ve modeli $C = 1$ ile $C = 10$ için yeniden eğitin. Sonuçlar arasında fark var mı? Aykırı noktalı tabloyla karşılaştırın.

<details>
<summary>Çözüm</summary>

**a)** Karar sınırı değişmez: $2x_1 - 2 = 0 \iff x_1 = 1$. Ama marj çizgileri $x_1 = 0.5$ ve $x_1 = 1.5$'e yaklaşır (marj $2$'den $1$'e iner) ve bütün $m_n$ değerleri iki katına çıkar:

| Nokta | $m$ | Hinge |
|---|---|---|
| $(3, 0)$ | $4$ | $0$ |
| $(1.5, 1)$ | $1$ | $0$ |
| $(0.5, 0)$ | $-1$ | $2.0$ |
| $(0, 2)$ | $2$ | $0$ |
| $(1.2, 0)$ | $-0.4$ | $1.4$ |

Toplam hinge $= 3.4$, $\tfrac12\|w\|^2 = 2$, $J = 5.4$ ($w = [1, 0]$ için $3.7$ idi). Doğru taraftaki noktaların cezası azaldı ($(1.5, 1)$ artık ceza ödemiyor), ama yanlış taraftakilerin cezası arttı ve $\|w\|^2$ dört katına çıktı. Ders: aynı karar sınırını veren sonsuz $(w, b)$ çifti vardır; SVM bunların arasından $J$'yi en küçük yapan **ölçeği** de seçer. $\tfrac12\|w\|^2$ terimi olmasaydı (yalnızca hinge), $w$'yu büyütmek doğru taraftaki noktaların cezasını sınırsızca düşürürdü.

**b)** $\mathcal{I}$ boştur, gradyan yalnızca $w$'dur ve güncelleme $w \leftarrow (1 - \eta)\,w$ olur: $w$ yönünü korur, boyu küçülür. $\|w\|$ küçüldükçe $2/\|w\|$ büyür, yani marj genişler. Bu, marj çizgisi ilk noktaya değene kadar sürer; o andan sonra o nokta $\mathcal{I}$'ye girer ve $w$'yu geri çeker. Denge, marj çizgisine dayanan noktalar, yani **destek vektörleri** tarafından kurulur.

**c)** Çıktı:

```
aykırısız C=1: w=[0.65, 0.51] b=-0.48 marj=2.41 destek=2 ihlal=0 doğr=1.000
aykırısız C=10: w=[0.65, 0.51] b=-0.48 marj=2.41 destek=2 ihlal=0 doğr=1.000
```

Fark yok. Aykırı nokta olmadan veri doğrusal olarak ayrılabiliyor ve $C = 1$ zaten hiçbir ihlal olmayan çözüme (sert marj çözümü) ulaşıyor. $C$'yi artırmak, cezalandırılacak ihlal kalmadığı için hiçbir şeyi değiştirmez. Aykırı noktalı veride ise $C = 1 \to 10$ geçişi marjı $2.66$'dan $0.76$'ya indirmişti. Yani 4.2'deki marj çöküşünün tamamı **tek bir noktanın** eseridir: büyük $C$, modeli aykırı değerlere karşı hassas hale getirir. Ders 6'daki "büyük C → aşırı uyum" uyarısının mekanizması budur.

</details>
