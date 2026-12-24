# SARSA ile Q-Learning'i Sıfırdan Karşılaştırmak: Uçurum Yürüyüşü, On-Policy / Off-Policy Farkı ve Expected SARSA

> **Bağlantılı olduğu dersler:** Ders 2 – Grid World ve Keşif–Sömürü · Ders 9 – Pekiştirmeli Öğrenme · Ek not 2026-11-19 (Q-Learning), Ek not 2026-11-30 (Çok Kollu Haydut), Ek not 2026-12-20 (Değer ve Politika Yinelemesi), Ek not 2026-12-23 (REINFORCE)
> **Seviye:** Orta · **Gereksinim:** Python 3.8+ ve NumPy (Bölüm 4'teki betik tek başına çalışır, ~65 saniye sürer)

## 1. Neden Ayrı Bir Not?

Ek not 2026-11-19'da Q-Learning'i yazdık. Güncelleme kuralı tek satırdı ve içinde bir $\max$ vardı. O $\max$'ı **bir sonraki adımda gerçekten seçilen eylemle** değiştirirsek **SARSA** elde ederiz. Fark küçük görünür ama iki algoritma başka şeyler öğrenir:

- **Q-Learning (off-policy):** Keşif yaparken bile **açgözlü (en iyi) politikanın** değerini öğrenir.
- **SARSA (on-policy):** **O anda uygulanan ε-greedy politikanın** değerini öğrenir. Keşif hataları da bu değerin içindedir.

Farkın en net görüldüğü yer klasik **uçurum yürüyüşü** (cliff walking) ortamıdır. Bu notta:

1. Üç güncelleme kuralını (SARSA, Q-Learning, Expected SARSA) aynı geçiş üzerinde elle hesaplayacağız,
2. Q-Learning'in uçurumun kenarından giden **en kısa yolu** (−13), SARSA'nın ise uzak ve **güvenli yolu** (−17) öğrendiğini göreceğiz,
3. Eğitim sırasında ise durumun tersine döndüğünü ölçeceğiz: Q-Learning bölüm başına ortalama **−49.3**, SARSA **−26.3** alıyor, çünkü Q-Learning bölümlerin %33'ünde uçuruma düşüyor,
4. ε'yi taradığımızda farkın ε ile büyüdüğünü (ε = 0.2'de −111'e karşı −41), ε → 0 olunca ise kaybolduğunu göstereceğiz,
5. Expected SARSA'nın α = 1.0'da bile kararlı kaldığını (−20.6), SARSA'nın ise aynı ayarda çöktüğünü (−126) göreceğiz.

## 2. Teori

### 2.1 Üç TD hedefi

Hepsi aynı zamansal fark (TD) güncellemesini kullanır:

$$
Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha\,\big[\,\text{hedef} - Q(S_t, A_t)\,\big].
$$

Farklı olan yalnızca **hedeftir**:

| Yöntem | Hedef | Öğrendiği politika |
|---|---|---|
| SARSA | $R_{t+1} + \gamma\, Q(S_{t+1}, A_{t+1})$ | uygulanan (ε-greedy) politika → **on-policy** |
| Q-Learning | $R_{t+1} + \gamma\, \max_{a} Q(S_{t+1}, a)$ | açgözlü politika → **off-policy** |
| Expected SARSA | $R_{t+1} + \gamma\, \sum_a \pi(a \mid S_{t+1})\, Q(S_{t+1}, a)$ | $\pi$ ne ise o (burada ε-greedy) |

İsim de buradan gelir: SARSA güncellemesi için $(S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1})$ beşlisi gerekir. Yani **bir sonraki eylem güncellemeden önce seçilmelidir** ve bir sonraki adımda gerçekten o eylem oynanmalıdır.

ε-greedy politikada açgözlü eylemin olasılığı $1 - \varepsilon + \varepsilon/|A|$, diğerlerinin her birininki $\varepsilon/|A|$'dır. Expected SARSA, SARSA'nın beklentisini alır: aynı şeyi öğrenir, ama $A_{t+1}$'in rastgele seçilmesinden gelen varyansı taşımaz. $\varepsilon = 0$ olursa Expected SARSA tam olarak Q-Learning'e dönüşür.

### 2.2 Hangisi neye yakınsar?

- Q-Learning, her durum–eylem çifti sonsuz kez ziyaret edilirse ve α uygun biçimde azaltılırsa $Q^*$'a yakınsar. **Davranış politikasının ne olduğu önemli değildir**, çünkü hedef davranıştan bağımsızdır.
- Sabit ε ile SARSA, $Q^{\pi_\varepsilon}$'ye, yani "**ben bundan sonra da %ε oranında rastgele davranacağım**" varsayımıyla hesaplanan değere yakınsar. ε zamanla sıfıra inerse (GLIE koşulu) SARSA da $Q^*$'a yakınsar.

### 2.3 Uçurum yürüyüşü

4 × 12'lik ızgara. Başlangıç S sol altta, hedef G sağ altta, aradaki 10 hücre uçurum (C):

```
. . . . . . . . . . . .
. . . . . . . . . . . .
. . . . . . . . . . . .
S C C C C C C C C C C G
```

Her adımın ödülü −1'dir. Uçuruma basmanın ödülü −100'dür ve ajan başlangıca geri döner (bölüm bitmez). İndirim faktörü γ = 1'dir.

- **En kısa yol** uçurumun hemen üstünden gider: 1 yukarı + 11 sağ + 1 aşağı = 13 adım, getiri **−13**.
- **En güvenli yol** en üst satırdan gider: 3 yukarı + 11 sağ + 3 aşağı = 17 adım, getiri **−17**.

ε = 0.1 ile kenardan yürüyen bir ajan her adımda $0.1 \cdot \tfrac14 = 2.5\%$ olasılıkla "aşağı" seçer ve düşer. 11 adımlık kenarda en az bir kez düşme olasılığı $1 - 0.975^{11} \approx \%24$'tür. SARSA bu riski değerine katar, Q-Learning katmaz.

## 3. Elle Bir Güncelleme

Ajan başlangıçtan (3,0) "yukarı" gidip (2,0)'a varsın, $R = -1$ olsun. α = 0.5, γ = 1, ε = 0.1, $Q((3,0),\uparrow) = 0$ olsun. (2,0)'daki değerler de şunlar olsun:

| eylem | ↑ | → | ↓ | ← |
|---|---|---|---|---|
| $Q((2,0), \cdot)$ | −3 | −2 | **−1.5** | −4 |

ε yüzünden bir sonraki eylem olarak **↑** seçilmiş olsun.

- **SARSA:** hedef $= -1 + Q((2,0),\uparrow) = -1 - 3 = -4$, yeni değer $0 + 0.5(-4 - 0) = \mathbf{-2.0}$.
- **Q-Learning:** hedef $= -1 + \max = -1 - 1.5 = -2.5$, yeni değer $\mathbf{-1.25}$. Seçilen ↑ eylemi hiç kullanılmaz.
- **Expected SARSA:** olasılıklar ↓ için $0.9 + 0.025 = 0.925$, diğerleri için $0.025$. Beklenen değer $0.025(-3 - 2 - 4) + 0.925(-1.5) = -1.6125$, hedef $-2.6125$, yeni değer $\mathbf{-1.306}$.

Betik bu üç sayıyı aynen üretir (Bölüm 5.1). Expected SARSA, açgözlü değerden biraz kötümser ama SARSA'nın şanssız tek örneğine bağlı değil.

## 4. Kod

Tek dosya, yalnızca NumPy. 50 tohum × 3 yöntem × 500 bölüm ve taramalar toplam ~65 saniye sürer.

```python
import numpy as np

ROWS, COLS = 4, 12
START, GOAL = (3, 0), (3, 11)
ACTS = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # yukarı, sağ, aşağı, sol
ADI = "↑→↓←"

def adim(s, a):
    r, c = s
    dr, dc = ACTS[a]
    r = min(max(r + dr, 0), ROWS - 1)
    c = min(max(c + dc, 0), COLS - 1)
    if r == 3 and 1 <= c <= 10:          # uçurum
        return START, -100, False
    return (r, c), -1, (r, c) == GOAL

def eps_greedy(Q, s, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(4))
    q = Q[s]
    return int(rng.choice(np.flatnonzero(q == q.max())))

def calistir(yontem, n_bolum=500, alpha=0.5, eps=0.1, gamma=1.0, seed=0, eps_azalt=False):
    rng = np.random.default_rng(seed)
    Q = np.zeros((ROWS, COLS, 4))
    getiriler, dusus = [], []
    for ep in range(n_bolum):
        e = eps / (1 + ep / 50) if eps_azalt else eps
        s = START
        a = eps_greedy(Q, s, e, rng)
        G, d, bitti, t = 0, 0, False, 0
        while not bitti and t < 10000:
            s2, r, bitti = adim(s, a)
            G += r; d += (r == -100); t += 1
            a2 = eps_greedy(Q, s2, e, rng)
            if bitti:
                hedef = r
            elif yontem == "sarsa":
                hedef = r + gamma * Q[s2][a2]
            elif yontem == "q":
                hedef = r + gamma * Q[s2].max()
            else:  # expected sarsa
                q = Q[s2]; en = np.flatnonzero(q == q.max())
                p = np.full(4, e / 4); p[en] += (1 - e) / len(en)
                hedef = r + gamma * p @ q
            Q[s][a] += alpha * (hedef - Q[s][a])
            s, a = s2, a2
        getiriler.append(G); dusus.append(d)
    return Q, np.array(getiriler), np.array(dusus)

def acgozlu_yol(Q):
    s, yol, G = START, [START], 0
    for _ in range(100):
        a = int(np.argmax(Q[s]))
        s, r, bitti = adim(s, a)
        G += r; yol.append(s)
        if bitti: return yol, G
    return yol, -999  # hedefe ulaşamadı

def harita(Q):
    yol, _ = acgozlu_yol(Q)
    satirlar = []
    for r in range(ROWS):
        sat = ""
        for c in range(COLS):
            if (r, c) == START: ch = "S"
            elif (r, c) == GOAL: ch = "G"
            elif r == 3: ch = "C"
            elif (r, c) in yol: ch = ADI[int(np.argmax(Q[r, c]))]
            else: ch = "."
            sat += ch + " "
        satirlar.append(sat)
    return "\n".join(satirlar)

if __name__ == "__main__":
    # 1) Elle tek güncelleme
    Q = np.zeros((ROWS, COLS, 4)); Q[2, 0] = [-3, -2, -1.5, -4]
    r, alpha = -1, 0.5
    a2_kesif = 0  # ε yüzünden "yukarı" seçildi
    print("Elle: SARSA hedefi", r + Q[2, 0][a2_kesif], "-> Q", 0 + alpha*(r + Q[2,0][a2_kesif]))
    print("Elle: Q hedefi   ", r + Q[2, 0].max(), "-> Q", alpha*(r + Q[2,0].max()))
    p = np.full(4, 0.1/4); p[np.argmax(Q[2,0])] += 0.9
    print("Elle: E-SARSA hedefi", r + p @ Q[2,0], "-> Q", alpha*(r + p@Q[2,0]))

    # 2) 50 tohum ortalaması
    N = 50
    sonuc = {}
    for y in ["sarsa", "q", "esarsa"]:
        G = np.zeros((N, 500)); D = np.zeros((N, 500)); yolG = []
        for sd in range(N):
            Qy, g, d = calistir(y, seed=sd)
            G[sd] = g; D[sd] = d; yolG.append(acgozlu_yol(Qy)[1])
            if sd == 0: sonuc[y] = Qy
        print(f"{y:7s} son 100 bölüm ort. getiri {G[:, -100:].mean():7.2f}  "
              f"ilk 50 ort. {G[:, :50].mean():8.2f}  son100 düşüş/bölüm {D[:, -100:].mean():.3f}  "
              f"açgözlü yol getirisi: {dict(zip(*np.unique(yolG, return_counts=True)))}")
    for y in ["sarsa", "q"]:
        print(y); print(harita(sonuc[y]))
    print("Q(3,0)-başlangıç değerleri: SARSA", sonuc["sarsa"][3,0].round(1), " Q", sonuc["q"][3,0].round(1))
    print("Q-learn (2,5) ↓ (uçurumun hemen üstü) Q:", sonuc["q"][2,5].round(1), " SARSA:", sonuc["sarsa"][2,5].round(1))

    # 3) ε taraması
    for eps in [0.0, 0.01, 0.05, 0.1, 0.2]:
        out = []
        for y in ["sarsa", "q"]:
            gs = [calistir(y, eps=eps, seed=sd)[1][-100:].mean() for sd in range(20)]
            yl = [acgozlu_yol(calistir(y, eps=eps, seed=sd)[0])[1] for sd in range(20)]
            out.append(f"{y}: {np.mean(gs):7.2f} (yol {np.median(yl):.1f})")
        print(f"eps={eps}: ", " | ".join(out))

    # 4) azalan ε
    for y in ["sarsa", "q"]:
        res = [calistir(y, seed=sd, eps_azalt=True) for sd in range(20)]
        print("azalan eps", y, np.mean([r[1][-100:].mean() for r in res]).round(2),
              "yol", np.mean([acgozlu_yol(r[0])[1] for r in res]))

    # 5) alpha taraması
    for alpha in [0.1, 0.5, 1.0]:
        out = []
        for y in ["sarsa", "q", "esarsa"]:
            out.append(f"{y} {np.mean([calistir(y, alpha=alpha, seed=sd)[1][-100:].mean() for sd in range(20)]):7.2f}")
        print(f"alpha={alpha}: ", " | ".join(out))
```

`calistir` fonksiyonundaki sıra önemlidir: **önce** $A_{t+1}$ seçilir, **sonra** güncelleme yapılır, **ve** bir sonraki adımda tam bu $A_{t+1}$ oynanır (`s, a = s2, a2`). Q-Learning de aynı döngüyü kullanıyor. Onun için `a2`'nin önceden seçilmesi sonucu değiştirmez, çünkü hedefte kullanılmaz.

## 5. Sonuçlar

### 5.1 Elle hesabın doğrulanması

```
Elle: SARSA hedefi -4.0 -> Q -2.0
Elle: Q hedefi    -2.5 -> Q -1.25
Elle: E-SARSA hedefi -2.6125 -> Q -1.30625
```

### 5.2 Öğrenilen yollar (tohum 0, ε = 0.1, α = 0.5, 500 bölüm)

```
SARSA                          Q-Learning
→ → → → → → → → → → ↓ .        . . . . . . . . . . . .
↑ . . . . . . . . . → ↓        . . . . . . . . . . . .
↑ . . . . . . . . . . ↓        → → → → → → → → → → → ↓
S C C C C C C C C C C G        S C C C C C C C C C C G
```

Q-Learning tam kenardan yürüyor (−13). SARSA en üst satıra çıkıyor (−17). Başlangıç hücresindeki değerler de bunu söylüyor:

| | ↑ | → (uçurum) | ↓ | ← |
|---|---|---|---|---|
| SARSA $Q(S,\cdot)$ | **−20.0** | −119.9 | −21.4 | −22.1 |
| Q-Learning $Q(S,\cdot)$ | **−13.0** | −113.0 | −14.0 | −14.0 |

Q-Learning'in −13'ü, açgözlü yolun **gerçek** getirisidir. SARSA'nın −20'si ise "yolun 17 adımı + ε yüzünden yapılacak ortalama fazla adımlar ve ara sıra düşmeler"dir. İkisi de "doğru"dur ama farklı sorulara cevap verir.

Uçurumun hemen üstündeki (2,5) hücresi farkı daha da açık gösterir:

| | ↑ | → | ↓ (uçurum) | ← |
|---|---|---|---|---|
| Q-Learning | −9.0 | **−7.0** | −113.0 | −9.0 |
| SARSA | −13.8 | −19.1 | −80.8 | **−13.6** |

Q-Learning için "sağ" en iyi eylemdir (−7, kalan 7 adım). SARSA için bu hücre zaten tehlikelidir ve "sağ" (−19.1), uzaklaşan eylemlerden (−13.6) belirgin biçimde kötüdür.

### 5.3 Eğitim sırasında alınan ödül (50 tohum ortalaması)

| Yöntem | İlk 50 bölüm | Son 100 bölüm | Son 100'de bölüm başına düşüş | Açgözlü yolun getirisi (50 tohum) |
|---|---|---|---|---|
| SARSA | −110.1 | **−26.3** | 0.044 | −17: 40, −19: 3, hedefe ulaşamıyor: 7 |
| Q-Learning | −114.1 | **−49.3** | 0.327 | −13: 50 |
| Expected SARSA | −92.0 | **−20.7** | 0.035 | −15: 50 |

Bu, notun ana dersidir:

- **Öğrenilen açgözlü politika** açısından Q-Learning en iyisidir: 50 tohumun 50'sinde −13.
- **Keşif sürerken toplanan ödül** açısından Q-Learning en kötüsüdür: ε-greedy davranırken kenardan yürüdüğü için bölümlerin ~%33'ünde uçuruma düşer. Bu oran, 2.3'teki %24'lük kaba tahmine yakındır. Fark, sol uçta ve aşağı inişte kalan riskli adımlardan ve düşmelerden sonra yeniden yürümekten gelir.
- **Expected SARSA** hem daha hızlı öğrenir (ilk 50 bölümde −92) hem de en çok ödülü toplar. Açgözlü yolu da SARSA'nınkinden kısadır (−15, ortadaki satırı kullanır).

Gerçek bir robotta "eğitim sırasında uçurumdan düşmek" pahalıysa SARSA'nın temkini bir **özelliktir**. Simülasyonda eğitip sonra açgözlü politikayı dağıtacaksanız Q-Learning'in bulduğu yol daha iyidir.

### 5.4 SARSA'nın açgözlü yolu neden bazen hedefe varmıyor?

SARSA'da 50 tohumun 7'sinde açgözlü yol hedefe ulaşmadı. Tohum 5'te ajan (0,4) hücresinde, en üst satırda "↑" seçip duvara çarpıyor ve yerinde sayıyor. O hücredeki değerler şöyle:

```
Q((0,4), ·) = [-15.8, -15.9, -16.0, -15.9]   (↑, →, ↓, ←)
```

Dört değer 0.2 aralığına sıkışmış. Sabit ve büyük bir α = 0.5 ile her güncelleme son birkaç örneğin gürültüsünü taşıdığı için sıralama rastgele bozulabiliyor. Ayrıca bir ε-politika için "bir adım boşa duvara çarpmak", "doğru yöne gitmek"ten yalnızca ~1 birim kötüdür. Bu fark da gürültünün içinde kayboluyor.

| Ayar | Hedefe ulaşamayan açgözlü yol (50 tohum) |
|---|---|
| α = 0.5, 500 bölüm | 7 |
| α = 0.5, 2000 bölüm | 7 (daha uzun eğitim düzeltmiyor) |
| α = 0.1, 500 bölüm | 4 |
| α = 0.1, 2000 bölüm | 1 |
| α = 0.5, azalan ε (ε/(1+bölüm/50)) | 0 |

Ders şu: SARSA'dan açgözlü politikayı çıkaracaksanız ya α'yı küçültün ya da ε'yi azaltın. Q-Learning'de bu sorun görülmüyor, çünkü $\max$ hedefi gürültüsüzdür ve değerler arasında tam bir adımlık (−1) temiz farklar oluşur.

### 5.5 ε taraması (20 tohum, α = 0.5)

| ε | SARSA son 100 | SARSA yolu | Q-Learning son 100 | Q-Learning yolu |
|---|---|---|---|---|
| 0.00 | −13.0 | −13 | −13.0 | −13 |
| 0.01 | −16.5 | −15 | −15.7 | −13 |
| 0.05 | −21.4 | −17 | −29.2 | −13 |
| 0.10 | −26.5 | −17 | −50.5 | −13 |
| 0.20 | −41.4 | −17 | −110.9 | −13 |

(Yol sütunları medyandır.)

- **ε = 0'da ikisi aynıdır.** Açgözlü davranışta $A_{t+1} = \arg\max$ olduğundan SARSA hedefi Q-Learning hedefine eşitlenir. Keşif yoksa bile öğrenme oluyor, çünkü tüm $Q$ değerleri 0'dan başlıyor ve ödüller hep negatif. Bu **iyimser başlatma**, denenmemiş eylemleri daha çekici gösterdiği için kendiliğinden keşif yaptırıyor.
- ε büyüdükçe SARSA yolu güvenliğe kaçıyor (−15 → −17). Q-Learning'in yolu hiç değişmiyor (−13), ama eğitim sırasında topladığı ödül ε = 0.2'de −111'e çöküyor. Bu, ε-greedy ile kenardan yürümenin bedeli.

### 5.6 Azalan ε: iki yöntem birbirine yaklaşır

ε'yi $0.1/(1 + \text{bölüm}/50)$ ile azaltınca (20 tohum) şu sonuçlar çıkıyor:

| | Son 100 bölüm | Açgözlü yol |
|---|---|---|
| SARSA | −17.9 | −17 |
| Q-Learning | −16.3 | −13 |

Bölüm 500'de ε ≈ 0.009'a iniyor, Q-Learning'in düşme bedeli neredeyse kalmıyor ve toplanan ödülde öne geçiyor. SARSA ise GLIE teorisine göre sonunda $Q^*$'a, yani −13'lük yola gidecek. Ama ε küçülürken SARSA'nın erken öğrendiği temkinli değerler yavaş unutuluyor: 500 bölümde hâlâ −17 yolunda.

### 5.7 α taraması: Expected SARSA'nın varyans avantajı (20 tohum, ε = 0.1)

| α | SARSA | Q-Learning | Expected SARSA |
|---|---|---|---|
| 0.1 | −21.6 | −47.5 | −21.8 |
| 0.5 | −26.5 | −50.5 | **−20.8** |
| 1.0 | **−126.3** | −50.5 | **−20.6** |

- α = 1.0'da güncelleme eski değeri tamamen silip yerine hedefi yazar. SARSA'nın hedefi **tek bir rastgele $A_{t+1}$'e** bağlı olduğundan, ε yüzünden bir kez "uçuruma doğru" eylem seçilmesi o hücrenin değerini anında −100'lere çeker. Bir sonraki seferde de tersi olur. Değerler sürekli sıçradığı için SARSA çöküyor (−126).
- Expected SARSA'nın hedefi, $A_{t+1}$'e göre zaten beklenti alınmış olduğundan bu kaynaktan varyans taşımaz. Ortam bu örnekte deterministik olduğu için α = 1.0'ın sakıncası yok, sonuç α = 0.1'dekinden bile iyi.
- Q-Learning'in hedefi de gürültüsüz ($\max$), bu yüzden α'ya duyarsız, ama bedeli daima ε-greedy ile kenardan yürümek (~−50).

## 6. Kütüphanelerde Karşılığı

- **Gymnasium**'da aynı ortam hazırdır: `gymnasium.make("CliffWalking-v0")` (sürümünüze göre `-v1`; durumlar 0–47 arası tamsayı, eylemler 0: yukarı, 1: sağ, 2: aşağı, 3: sol, uçurum −100 ve başa dönüş). Yukarıdaki `adim` fonksiyonu yerine `env.step(a)` kullanılabilir. Q tablosu `np.zeros((48, 4))` olur.
- Derin RL'de **DQN** Q-Learning'in, **on-policy** politika-değer (actor-critic) yöntemlerinin çoğu (A2C, PPO'nun değer başlığı) ise on-policy değer kestiriminin genellemesidir. Off-policy yöntemler (DQN, SAC) **deneyim tekrar arabelleği** (replay buffer) kullanabilir, çünkü hedefleri veriyi üreten politikaya bağlı değildir. SARSA bunu doğrudan yapamaz: arabellekteki eski $A_{t+1}$'ler artık güncel politikadan gelmiyordur.

## 7. Sık Yapılan Hatalar

1. **SARSA'da $A_{t+1}$'i güncellemeden sonra yeniden seçmek.** Güncellemede kullanılan eylem ile bir sonraki adımda oynanan eylem aynı olmalı. Yoksa ortaya ne SARSA ne de Q-Learning olan, belirsiz bir algoritma çıkar.
2. **Terminal durumda $Q(S_{t+1}, \cdot)$'yı hedefe eklemek.** Hedef yalnızca $R$ olmalıdır (`if bitti: hedef = r`). Terminal hücrenin Q değerleri hiç güncellenmediği için burada 0 kalıyor ve zarar vermiyor. Ama başlangıç değerleri sıfırdan farklıysa sonuç yanlış olur.
3. **"Q-Learning daha iyi, çünkü yolu daha kısa" demek.** Bu, hangi ölçütle değerlendirdiğinize bağlıdır: açgözlü politikanın getirisi mi, eğitim sırasında toplanan ödül mü? Tablo 5.3'te iki ölçüt zıt sonuç veriyor.
4. **SARSA'nın Q değerini açgözlü politikanın değeri sanmak.** Sabit ε ile $Q(S,\uparrow) = -20$ ε-politikanın değeridir. Açgözlü yolu izlerseniz −17 alırsınız.
5. **Sabit büyük α ile SARSA'dan politika çıkarmak.** Bölüm 5.4: neredeyse eşit değerler gürültüyle sıralanır ve ajan duvara takılabilir. α'yı ya da ε'yi azaltın, ya da Expected SARSA kullanın.
6. **Expected SARSA'da eşitlikleri yanlış dağıtmak.** Birden fazla eylem en büyük değeri paylaşıyorsa $(1-\varepsilon)$ olasılık bunlara eşit bölünmeli (koddaki `p[en] += (1 - e) / len(en)`). Aksi hâlde hedef, uygulanan politikayla uyuşmaz.
7. **Eşitlikte hep ilk eylemi seçmek** (`np.argmax`). Sıfırla başlatılan tabloda bu, ajanı ilk bölümlerde sistematik olarak "yukarı"ya iter. Koddaki `eps_greedy` eşitlikleri rastgele bozuyor. (Yalnızca sonuçtaki açgözlü yolu çizerken `argmax` kullanmak sorun değil.)

## 8. Alıştırma

**Soru.** ε = 0.1'de, uçurumun hemen üstündeki satırdan (3. satırdan değil, 2. satırdan) sağa doğru yürüyen ve **hep sağa gitmeyi amaçlayan** bir ajan düşünün. Her adımda ε-greedy yüzünden %2.5 olasılıkla "aşağı" seçip uçuruma düşer. (a) Kenarda ilerlemesi gereken 10 hücre boyunca (2,1)'den (2,10)'a kadar en az bir kez düşme olasılığı nedir? (b) Bu ajanın beklenen getirisi, kenar yolunun −13'ünden neden belirgin biçimde kötüdür? (c) SARSA neden bu riski "görür", Q-Learning neden görmez?

**Çözüm.**

(a) Her hücrede düşmeme olasılığı $0.975$'tir. 10 hücrede hiç düşmeme olasılığı $0.975^{10} \approx 0.776$, en az bir kez düşme olasılığı da $\approx \%22.4$'tür. Ayrıca (2,0)'a çıkış ve (2,11)'den iniş sırasında da küçük riskler var.

(b) Her düşüş −100 ödül verir **ve** ajanı başa göndererek yolun yeniden yürünmesine yol açar (bir −13 daha ve yeni bir düşme riski). Kabaca beklenen getiri $-13 - 0.22 \cdot (100 + 13) / (1 - 0.22) \approx -45$'tir. Rastgele yön değiştirmelerden gelen birkaç fazla adım da eklenince Tablo 5.3'teki Q-Learning'in eğitim getirisi −49.3 ile uyumlu bir sayı çıkar.

(c) SARSA'nın hedefi $Q(S_{t+1}, A_{t+1})$, ε yüzünden seçilen "aşağı" eylemini de örnekler. Bu yüzden kenar hücrelerin değeri −100'lük düşüşlerle aşağı çekilir ve politika uzaklaşan eylemi tercih etmeye başlar. Q-Learning'in hedefi ise $\max_a Q(S_{t+1}, a)$'dır. "Bir sonraki adımda en iyisini yapacağım" varsayar ve davranış politikasının yaptığı keşif hatalarını hiçbir zaman değere yansıtmaz.

**Ek deneme:** Betikte `calistir("esarsa", eps=0.2)` ile Expected SARSA'yı ε = 0.2'de çalıştırın ve açgözlü yolun −17'ye kayıp kaymadığına bakın. Sonra `gamma=0.9` ile tekrarlayın. İndirim, uzun güvenli yolu daha mı az çekici yapıyor?
