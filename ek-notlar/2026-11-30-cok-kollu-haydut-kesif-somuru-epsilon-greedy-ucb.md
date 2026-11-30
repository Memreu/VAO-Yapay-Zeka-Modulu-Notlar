# Keşif–Sömürü İkilemini Sayılarla Görmek: Çok Kollu Haydut, ε-Greedy ve UCB

> **Bağlantılı olduğu dersler:** Ders 2 – Bölüm 4: Keşif ve Sömürü İkilemi · Ders 9 – Bölüm 4: Keşfetme ve Sömürme İkilemi, Bölüm 3: Getiri
> **Seviye:** Başlangıç / Orta · **Gereksinim:** Sadece standart Python (ek kütüphane yok, Python 3.8+)

## 1. Neden Durumsuz Bir Problemle Başlıyoruz?

Ders 2 ve Ders 9'da keşif–sömürü ikilemini sözel olarak tartıştık: bildiğin en iyi eylemi mi seçersin (**sömürü**), yoksa daha iyisi olabilir diye başka bir şeyi mi denersin (**keşif**)? Q-Learning notunda (2026-11-19) bunu ε-greedy ile çözmüştük, ama orada keşfin etkisi durumlar, geçişler ve iskonto ile iç içe geçiyordu.

**Çok kollu haydut** (*multi-armed bandit*) bu ikilemi her şeyden arındırır: tek bir durum var, $K$ tane kol (eylem) var, her kolun bilinmeyen bir ortalama ödülü var. Her adımda bir kol çekersin ve ödül alırsın. Durum değişmez, gelecek yoktur ($\gamma$ yok); geriye yalnızca "hangi kolu çekeyim?" sorusu kalır. Gerçek hayattaki karşılıkları: hangi reklam metnini göstereyim, hangi ilacı deneyeyim, hangi ürünü önereyim (çevrim içi A/B testi).

Bu notta:

1. Ortalamayı bellek tutmadan güncellemeyi (**artımlı ortalama**) ve **pişmanlık** (*regret*) ölçüsünü tanımlıyoruz,
2. Elle bir UCB hesabı yapıyoruz,
3. Kütüphanesiz bir simülasyonla dört iddiayı test ediyoruz: açgözlü ajan yanlış kola kilitlenir, sabit ε'nin pişmanlığı doğrusal büyür, ε'yi çok hızlı azaltmak açgözlülüğe geri döndürür, UCB'nin pişmanlığı logaritmik büyür.

## 2. Üç Temel Araç

### 2.1 Artımlı ortalama

Kol $a$ için tahminimiz $Q(a)$, o koldan şimdiye kadar alınan ödüllerin ortalamasıdır. Bütün ödülleri saklamak yerine:

$$
Q_{n+1} = Q_n + \frac{1}{n}\big(r_n - Q_n\big)
$$

Bu, Q-Learning'deki TD güncellemesinin ($Q \leftarrow Q + \alpha\,[\text{hedef} - Q]$) en sade halidir: hedef $r_n$, öğrenme oranı $\alpha = 1/n$. Örnek: ödüller $1, 0, 1, 1$ gelirse

| $n$ | $r_n$ | $Q_n$ (önce) | $Q_{n+1} = Q_n + (r_n - Q_n)/n$ |
|---|---|---|---|
| 1 | 1 | 0 | $0 + (1 - 0)/1 = 1$ |
| 2 | 0 | 1 | $1 + (0 - 1)/2 = 0.5$ |
| 3 | 1 | 0.5 | $0.5 + (1 - 0.5)/3 = 0.667$ |
| 4 | 1 | 0.667 | $0.667 + (1 - 0.667)/4 = 0.75$ |

Sonuç $3/4 = 0.75$, yani sıradan ortalama. Dikkat: $n = 1$'de başlangıç değeri $Q_0$ ne olursa olsun **tamamen silinir** ($Q_1 = r_1$). Bu ayrıntı 5. bölümde önemli olacak.

### 2.2 Pişmanlık (regret)

Toplam ödül rastgeledir ve problemden probleme ölçeği değişir; stratejileri karşılaştırmak için şu ölçü kullanılır:

$$
R_T = \sum_{t=1}^{T} \big(\mu^* - \mu_{a_t}\big)
$$

$\mu^*$ en iyi kolun ortalaması, $\mu_{a_t}$ $t$ anında seçilen kolun ortalaması. Her yanlış seçim, o kolun en iyiden **açığı** ($\Delta_a = \mu^* - \mu_a$) kadar pişmanlık yazar. Hep en iyi kolu çeken bir kâhinin pişmanlığı $0$'dır.

Asıl soru $R_T$'nin **nasıl büyüdüğüdür**:

- **Doğrusal** ($R_T \propto T$): ajan sonsuza kadar sabit oranda hata yapıyor; öğrenme bir yerde duruyor.
- **Logaritmik** ($R_T \propto \log T$): adım sayısı 10 katına çıkınca pişmanlık yalnızca sabit bir miktar artıyor. Teorik olarak elde edilebilecek en iyi büyüme hızı budur.

### 2.3 Üç strateji

| Strateji | Seçim kuralı | Keşif nasıl yapılır? |
|---|---|---|
| **ε-greedy** | $\varepsilon$ olasılıkla rastgele kol, aksi halde $\arg\max_a Q(a)$ | Körlemesine: kötü olduğu bilinen kol da en iyiye yakın kol kadar sık denenir |
| **Azalan ε** | Aynı, ama $\varepsilon_t = c/t$ | Zamanla azalır |
| **UCB** (*Upper Confidence Bound*) | $\arg\max_a \Big[Q(a) + \sqrt{\dfrac{c \ln t}{N(a)}}\Big]$ | Yönlendirilmiş: az denenmiş ($N(a)$ küçük) kollara bonus verir |

UCB'nin fikri "**belirsizlik karşısında iyimserlik**"tir: her kolu, verinin hâlâ izin verdiği **en iyimser** değeriyle değerlendir. Bonus terimi bir güven aralığının yarı genişliğidir: kol çok çekildikçe ($N(a) \uparrow$) daralır; kol uzun süre çekilmezse $\ln t$ büyüdükçe yavaşça genişler ve kol eninde sonunda yeniden denenir. $c = 2$ seçimi klasik **UCB1** algoritmasıdır.

## 3. Elle Hesap: UCB Hangi Kolu Seçer?

$t = 100$ adımdayız, üç kol var:

| Kol | $Q(a)$ | $N(a)$ | Bonus $\sqrt{2 \ln 100 / N(a)}$ | UCB skoru |
|---|---|---|---|---|
| A | $0.60$ | $50$ | $\sqrt{9.210 / 50} = 0.429$ | $1.029$ |
| B | $0.55$ | $30$ | $\sqrt{9.210 / 30} = 0.554$ | $\mathbf{1.104}$ |
| C | $0.40$ | $20$ | $\sqrt{9.210 / 20} = 0.679$ | $1.079$ |

($2 \ln 100 = 9.210$.) Açgözlü ajan A'yı seçerdi. UCB ise **B'yi** seçer: B'nin tahmini A'dan yalnızca $0.05$ düşük, ama 30 gözlemle bu fark gürültü içinde kalabilir. C'nin bonusu en büyük olsa da tahmini o kadar düşük ki iyimser değeri bile B'ye yetişmiyor. Yani UCB rastgele keşfetmez; "hâlâ en iyi **olabilecek**" kolu dener.

## 4. Çalışan Örnek: Beş Kollu Bernoulli Haydut

Beş kol, ödül $1$ (başarı) ya da $0$; gizli başarı olasılıkları $[0.10, 0.30, 0.50, 0.55, 0.60]$. En iyi iki kol arasındaki fark yalnızca $0.05$: kolay bir problem değil. Her strateji 300 (uzun deneyde 100) kez baştan oynatılıp ortalaması alınıyor, çünkü tek bir oyunun sonucu şansa çok bağlıdır.

```python
import random, math

P = [0.10, 0.30, 0.50, 0.55, 0.60]      # kolların gizli başarı olasılıkları (ajan bilmez)
EN_IYI = max(P)

def argmax_rastgele(Q, rng):
    """En büyük değeri seç; eşitlikte RASTGELE kır (her zaman ilk indeksi değil)."""
    m = max(Q)
    return rng.choice([a for a, q in enumerate(Q) if q == m])

def oyna(strateji, T, rng, eps=0.1, Q0=0.0, c=2.0, kontrol=()):
    K = len(P)
    Q, N = [Q0]*K, [0]*K
    pisman, iz = 0.0, {}
    for t in range(1, T + 1):
        if strateji == "eps":                          # sabit ε-greedy
            a = rng.randrange(K) if rng.random() < eps else argmax_rastgele(Q, rng)
        elif strateji == "eps_azalan":                 # ε_t = c / t
            a = rng.randrange(K) if rng.random() < min(1.0, c/t) else argmax_rastgele(Q, rng)
        elif strateji == "ucb":                        # UCB: Q + sqrt(c·ln t / N)
            a = t - 1 if t <= K else argmax_rastgele(
                [Q[i] + math.sqrt(c*math.log(t)/N[i]) for i in range(K)], rng)
        r = 1.0 if rng.random() < P[a] else 0.0       # Bernoulli ödül
        N[a] += 1
        Q[a] += (r - Q[a]) / N[a]                      # artımlı ortalama
        pisman += EN_IYI - P[a]                        # beklenen pişmanlık (regret)
        if t in kontrol:
            iz[t] = pisman
    return iz, N

def deney(stratejiler, T, tekrar, kontrol, tohum=42):
    kilitler = {}
    print(f"{'strateji':<18} | " + " ".join(f"{'R@'+str(k):>8}" for k in kontrol)
          + f" | {'en iyi kol payı':>15}")
    for ad, kw in stratejiler:
        rng = random.Random(tohum)
        top = dict.fromkeys(kontrol, 0.0); pay = 0.0; kilit = [0]*len(P)
        for _ in range(tekrar):
            iz, N = oyna(T=T, rng=rng, kontrol=kontrol, **kw)
            for k in kontrol: top[k] += iz[k] / tekrar
            pay += N[P.index(EN_IYI)] / T / tekrar
            kilit[N.index(max(N))] += 1
        print(f"{ad:<18} | " + " ".join(f"{top[k]:8.1f}" for k in kontrol) + f" | {100*pay:14.1f}%")
        kilitler[ad] = kilit
    return kilitler

print("Deney 1: T = 2 000 adım, 300 tekrar ortalaması")
kilit = deney([
    ("açgözlü (ε=0)",     dict(strateji="eps", eps=0.0)),
    ("ε=0.01",            dict(strateji="eps", eps=0.01)),
    ("ε=0.1",             dict(strateji="eps", eps=0.1)),
    ("ε=0.3",             dict(strateji="eps", eps=0.3)),
    ("iyimser Q0=1, ε=0", dict(strateji="eps", eps=0.0, Q0=1.0)),
    ("UCB1 (c=2)",        dict(strateji="ucb", c=2.0)),
], T=2000, tekrar=300, kontrol=(100, 500, 1000, 2000))
print("  açgözlü ajanın en çok çektiği kol:", dict(zip(P, kilit["açgözlü (ε=0)"])))

print("\nDeney 2: T = 20 000 adım, 100 tekrar ortalaması")
deney([
    ("ε=0.1",             dict(strateji="eps", eps=0.1)),
    ("ε_t=5/t",           dict(strateji="eps_azalan", c=5)),
    ("ε_t=50/t",          dict(strateji="eps_azalan", c=50)),
    ("UCB1 (c=2)",        dict(strateji="ucb", c=2.0)),
    ("UCB (c=0.5)",       dict(strateji="ucb", c=0.5)),
], T=20000, tekrar=100, kontrol=(1000, 5000, 10000, 20000))
```

Çıktı (yaklaşık 15 saniye; `R@t` = $t$ adım sonundaki ortalama pişmanlık, "en iyi kol payı" = bütün adımlar içinde $0.60$'lık kolun çekilme oranı):

```
Deney 1: T = 2 000 adım, 300 tekrar ortalaması
strateji           |    R@100    R@500   R@1000   R@2000 | en iyi kol payı
açgözlü (ε=0)      |     11.7     57.6    115.0    229.9 |           24.7%
ε=0.01             |      9.4     37.4     61.2     97.4 |           45.5%
ε=0.1              |      8.7     26.8     44.1     73.4 |           64.6%
ε=0.3              |      9.6     38.4     70.6    130.7 |           63.0%
iyimser Q0=1, ε=0  |      6.6     27.7     53.8    105.6 |           45.7%
UCB1 (c=2)         |     11.8     41.0     66.4    103.2 |           52.0%
  açgözlü ajanın en çok çektiği kol: {0.1: 17, 0.3: 47, 0.5: 75, 0.55: 87, 0.6: 74}

Deney 2: T = 20 000 adım, 100 tekrar ortalaması
strateji           |   R@1000   R@5000  R@10000  R@20000 | en iyi kol payı
ε=0.1              |     44.2    147.2    254.7    447.5 |           86.2%
ε_t=5/t            |     40.1    160.9    302.3    582.8 |           55.7%
ε_t=50/t           |     49.0     96.2    139.4    210.6 |           84.5%
UCB1 (c=2)         |     65.8    173.6    245.3    326.3 |           80.3%
UCB (c=0.5)        |     36.4     74.4     93.5    115.4 |           92.4%
```

### 4.1 Açgözlü Ajan İlk Şanslı Kola Kilitlenir

$\varepsilon = 0$ ve $Q_0 = 0$ ile başlayan ajanın pişmanlığı neredeyse tam doğrusal büyüyor ($115 \to 230$) ve en iyi kolu zamanın yalnızca %24.7'sinde çekiyor. Mekanizma çok basit:

- Başta bütün $Q$'lar $0$, eşitlik rastgele kırılıyor.
- Bir kol **ilk kez** $1$ ödül verdiği anda onun $Q$'su pozitif oluyor. Ödüller negatif olamadığı için bu $Q$ bir daha asla $0$'a inmez; diğer kollar $0$'da kalır.
- Ajan o kolu **sonsuza kadar** çeker. Diğer kolların ne kadar iyi olduğunu bir daha hiç öğrenmez.

Hangi kola kilitlendiği, "ilk ödülü hangi kol verdi" sorusuna bağlıdır. Her adımda kollar eşit olasılıkla seçildiği için ilk ödülün kol $i$'den gelme olasılığı $p_i / \sum_j p_j$'dir. $\sum p = 2.05$ ile 300 oyunda beklenen dağılım $[14.6,\ 43.9,\ 73.2,\ 80.5,\ 87.8]$, gözlenen $[17,\ 47,\ 75,\ 87,\ 74]$ (fark, 300 tekrarlık örneklemenin gürültüsü içinde). Teoride oyunların yaklaşık %70'inde (bu çalıştırmada 226/300 = %75) ajan en iyi olmayan bir kola kilitleniyor; %6'sında ise $0.10$'luk berbat kola.

### 4.2 Sabit ε: Pişmanlık Doğrusal, Eğimini Hesaplayabiliriz

Sabit $\varepsilon$ ile ajan, en iyi kolu bulduktan **sonra bile** adımların $\varepsilon$ kadarında rastgele kol çeker. Rastgele seçimin beklenen açığı, açıkların ortalamasıdır:

$$
\bar\Delta = \frac{0.50 + 0.30 + 0.10 + 0.05 + 0}{5} = 0.19
\quad\Rightarrow\quad
\text{uzun vadeli eğim} \approx \varepsilon \cdot \bar\Delta
$$

$\varepsilon = 0.1$ için $0.019$ / adım, yani 10 000 adımda $\approx 190$. Deney 2'de $R_{10000} \to R_{20000}$ artışı $447.5 - 254.7 = 192.8$. Formül tutuyor: **ajan öğrenmeyi bitirmiş, geriye yalnızca keşfin sabit vergisi kalmış**.

Deney 1'deki ε taraması da dersteki ikilemin kendisi:

- $\varepsilon = 0.01$: vergisi düşük ama keşif o kadar az ki çoğu oyunda en iyi kol 2 000 adımda bulunamıyor (%45.5).
- $\varepsilon = 0.3$: en iyi kolu hızla buluyor ama sonra adımların %30'unu boşa harcıyor ($R_{2000} = 130.7$).
- $\varepsilon = 0.1$: bu ufukta en iyi denge ($73.4$). Ama "en iyi ε" ufka bağlıdır; ufuk uzadıkça daha küçük ε tercih edilir.

### 4.3 Azalan ε: Çok Hızlı Azaltmak Açgözlülüğe Döndürür

Doğrusal vergiden kurtulmanın bariz yolu ε'yi zamanla azaltmaktır. Deney 2:

- $\varepsilon_t = 5/t$: 20 000 adımda pişmanlık **en kötü** ($582.8$), en iyi kol payı %55.7. $\sum_t 5/t \approx 5 \ln T$, yani bütün oyun boyunca toplam yalnızca $\approx 50$ rastgele adım yapılıyor; beş kolu, birbirine $0.05$ yakın iki kolu ayırt edecek kadar deneyecek keşif bütçesi yok. Ajan çoğu oyunda 4.1'deki gibi yanlış bir kola kilitleniyor ve doğrusal büyüme geri dönüyor.
- $\varepsilon_t = 50/t$: ilk 50 adım tamamen rastgele, sonra yavaşça azalıyor. Artış $R_{10000} \to R_{20000}$ yalnızca $71$; sabit ε'nin üçte birinden az.

Ders: azalan ε teoride logaritmik pişmanlık verebilir, ama sabiti **problemin zorluğuna** (en küçük açık $\Delta_{\min}$'e) göre ayarlanmalıdır ve gerçek hayatta $\Delta_{\min}$ bilinmez.

### 4.4 UCB: Pişmanlık Logaritmik, Ama $c$ Önemli

$c = 0.5$ ile UCB açık ara en iyisi: $R_{20000} = 115.4$, en iyi kol payı %92.4. Büyümeye bakın:

| Aralık | $\ln$ artışı | Pişmanlık artışı |
|---|---|---|
| $5\,000 \to 10\,000$ | $\ln 2 = 0.69$ | $19.1$ |
| $10\,000 \to 20\,000$ | $\ln 2 = 0.69$ | $21.9$ |

Ufuk iki katına çıkarken pişmanlığa eklenen miktar **sabit kalıyor**; logaritmik büyümenin imzası budur. Aynı aralıklarda $\varepsilon = 0.1$'in artışı $107.5$ ve $192.8$, yani ufukla birlikte büyüyor.

Peki klasik UCB1 ($c = 2$) neden 2 000 adımda $\varepsilon = 0.1$'den kötü ($103.2$ ve $73.4$)? $c = 2$ sabiti, $[0, 1]$ aralığındaki **her** ödül dağılımı için geçerli olan bir garantiden (Hoeffding eşitsizliği) gelir; bu yüzden temkinlidir. Bonus o kadar büyük ki ajan $0.50$ ve $0.55$'lik kolları uzun süre "belki en iyisidir" diye denemeye devam ediyor. Uzun vadede yine de kazanıyor: Deney 2'de $R_{10000} \to R_{20000}$ artışı $81$, $\varepsilon = 0.1$'in $193$'üne karşı. $c$'yi küçültmek pratikte işe yarar ama garantiyi zayıflatır; çok küçük $c$ ise UCB'yi açgözlü ajana yaklaştırır.

### 4.5 İyimser Başlangıç (Neden Yarım Kaldı?)

$Q_0 = 1$ ile başlamak, açgözlü ajanı her kolu en az bir kez denemeye zorlar (denenmemiş her kol "mükemmel" görünür). Pişmanlık açgözlüye göre yarıya iniyor ($229.9 \to 105.6$) ama hâlâ doğrusal. Sebep 2.1'deki ayrıntı: $\alpha = 1/n$ ile ilk güncelleme $Q_0$'ı tamamen siler, yani iyimserlik yalnızca **bir çekim** sürer. Sonrasında ajan yine açgözlüdür ve şansına göre yanlış kolda kalabilir. İyimser başlangıç, sabit adım boyuyla ($\alpha = 0.1$ gibi; o zaman $Q_0$'ın etkisi yavaşça söner) ya da UCB'nin bonus terimiyle birlikte anlam kazanır. UCB aslında iyimserliği **kalıcı** ve **ölçülü** hale getirilmiş halidir.

## 5. Sık Yapılan Hatalar

**1. Eşitliği her zaman ilk indekse kırmak.** Python'da `Q.index(max(Q))` ya da NumPy'da `np.argmax(Q)` eşitlikte **ilk** kolu döndürür. Başta bütün $Q$'lar $0$ iken açgözlü ajan hep 0. kolu çeker: ödül gelmediği sürece eşitlik yine kol 0'a kırılır, ödül geldiği anda da $Q$'su pozitif olur ve kilitlenir. Sonuç: **her** oyunda bizim verideki en kötü kol ($0.10$). 4.1'deki %6 bile bunun yanında iyi bir sonuçtur. Koddaki `argmax_rastgele` bu yüzden var.

**2. UCB'de $N(a) = 0$ iken bonusu hesaplamak.** $\sqrt{\ln t / 0}$ sıfıra bölmedir. Standart çözüm: ilk $K$ adımda her kolu bir kez çek (koddaki `t - 1 if t <= K`), ya da $N(a) = 0$ olan kola sonsuz skor ver.

**3. Değerlendirmeyi keşifle karıştırmak.** "Hangi kol en iyi?" sorusunun cevabı eğitim sonunda $\arg\max_a Q(a)$'dır; ε-greedy'nin rastgele adımları bu soruya ait değildir. Q-Learning notundaki "açgözlü politikayla değerlendir" kuralının aynısı.

**4. Ödül ölçeğini unutmak.** UCB bonusu ödüllerin $[0, 1]$ aralığında olduğunu varsayar. Ödüller TL cinsinden $0$–$1000$ arasındaysa, $Q$ farkları bonusu ezer ve UCB açgözlüye dönüşür. Ödülleri ölçekleyin ya da $c$'yi ödül aralığının karesiyle çarpın. (Ders 4–6'daki "özellikleri ölçekle" uyarısının pekiştirmeli öğrenmedeki karşılığı.)

**5. Durağan olmayan problemde $1/n$ kullanmak.** Artımlı ortalama bütün geçmişe eşit ağırlık verir. Kolların ortalaması zamanla değişiyorsa (bir reklamın etkisi zamanla azalıyorsa) 5 000 çekimlik eski veri yeni değişikliği boğar. Bu durumda sabit $\alpha$ ($Q \leftarrow Q + \alpha\,(r - Q)$) kullanılır: eski ödüllerin ağırlığı $(1 - \alpha)^k$ ile üstel olarak söner.

**6. Tek bir oyuna bakarak strateji seçmek.** Tek oyunda açgözlü ajan şanslıysa en iyi sonucu verebilir (oyunların ~%25'inde doğru kola kilitleniyor). Stratejiler, bu nottaki gibi yüzlerce tekrarın ortalamasıyla karşılaştırılmalıdır; tıpkı modellerin tek bir eğitim/test bölünmesiyle değil çapraz doğrulamayla karşılaştırılması gibi (bkz. 2026-11-21 notu).

## 6. Bu Fikirler Nerede Karşınıza Çıkar?

- **Q-Learning ve derin RL:** Ders 9'daki her algoritma bir keşif stratejisi ister. ε-greedy (DQN'de azalan ε), sayaç tabanlı bonuslar (UCB'nin çok durumlu genellemesi) ve iyimser başlangıç, bu notta gördüğümüz fikirlerin durumlu versiyonlarıdır.
- **AlphaGo / MCTS:** Monte Carlo ağaç aramasındaki **UCT** kuralı, ağacın her düğümünde UCB'yi çalıştırır: hangi hamleyi daha derin inceleyeceğine bu notta 3. bölümde yaptığımız hesapla karar verir.
- **A/B testi:** Klasik A/B testinde trafik deney süresince %50–%50 bölünür ve kötü seçenek de yarı trafiği alır (saf keşif). Haydut algoritmaları trafiği deney sırasında iyi görünen seçeneğe kaydırarak pişmanlığı azaltır; bedeli, istatistiksel çıkarımın daha karmaşık hale gelmesidir.
- **LLM'lerde sıcaklık:** Ders 3'teki sıcaklık parametresi de bir keşif–sömürü ayarıdır: düşük sıcaklık en olası kelimeyi seçer (sömürü), yüksek sıcaklık daha az olası kelimeleri de dener (keşif). Bkz. 2026-11-28 dikkat notu.

## 7. Alıştırma

**a)** 3. bölümdeki tabloda $t = 100$ yerine $t = 1000$ olsun ve $Q$, $N$ değerleri aynı kalsın (yani arada hiçbir kol çekilmemiş gibi düşünün). UCB1 ($c = 2$) skorlarını hesaplayın. Hangi kol seçilir? $t$ büyürken az denenmiş kollara ne oluyor?

**b)** 4.2'deki formülü kullanarak $\varepsilon = 0.3$ için 1 000 adımlık pişmanlık artışını tahmin edin ve Deney 1'deki $R_{1000} \to R_{2000}$ artışıyla karşılaştırın.

**c)** $Q_0 = 0$ ile başlayan açgözlü ajanı düşünün, ama bu kez ödüller $\{0, 1\}$ yerine $\{-1, +1\}$ olsun (başarısızlık $-1$). Ajan yine ilk ödül veren kola kalıcı olarak kilitlenir mi? Açıklayın.

<details>
<summary>Çözüm</summary>

**a)** $2 \ln 1000 = 13.816$.

| Kol | Bonus | UCB skoru |
|---|---|---|
| A ($N = 50$) | $\sqrt{13.816 / 50} = 0.526$ | $1.126$ |
| B ($N = 30$) | $\sqrt{13.816 / 30} = 0.679$ | $1.229$ |
| C ($N = 20$) | $\sqrt{13.816 / 20} = 0.831$ | $\mathbf{1.231}$ |

Artık **C** seçilir (B ile kıl payı). $t$ büyürken çekilmeyen kolların bonusu $\sqrt{\ln t}$ ile büyür: yavaş ama sınırsız. Bu yüzden UCB hiçbir kolu kalıcı olarak terk etmez; uzun süre ihmal edilen her kol eninde sonunda bir kez daha denenir. Açgözlü ajanın 4.1'deki kilitlenmesinin UCB'de olamamasının sebebi budur. (Gerçek bir çalıştırmada $t = 100$ ile $1000$ arasında kollar çekileceği için $N$'ler değişir; soru yalnızca bonusun $t$'ye bağımlılığını göstermek için.)

**b)** $\varepsilon \cdot \bar\Delta = 0.3 \times 0.19 = 0.057$ / adım, yani 1 000 adımda $\approx 57$. Deney 1'de $130.7 - 70.6 = 60.1$. Yakın; kalan küçük fark, 1 000. adımda bazı oyunlarda en iyi kolun henüz bulunamamış olmasından ve 300 tekrarlık gürültüden gelir.

**c)** Hayır, kalıcı kilitlenme ortadan kalkar. Bir kol $-1$ verdiğinde $Q$'su negatife düşer ve henüz denenmemiş ($Q = 0$) kolların altında kalır; ajan diğer kollara geçer. Bir kol $+1$ verip pozitif olsa bile, sonraki $-1$'ler ortalamasını $0$'ın altına çekebilir ve ajan yine kol değiştirir. Yani $Q_0 = 0$, $\{-1, +1\}$ ödüllerde **göreli olarak iyimser** bir başlangıçtır (ortalama ödülün $0$ olduğu bir kol için tam "nötr", $\mu < 0.5$ olan kollar için iyimser). Bu, 4.5'teki iyimser başlangıçla aynı etkidir ve aynı sınırlamayı taşır: keşif yalnızca $Q$'lar $0$'ın altına düşene kadar sürer; $Q$'su pozitif kalan bir kol bulunduktan sonra ajan yine açgözlüdür. Ders: "açgözlü" bir ajanın ne kadar keşif yaptığı, ödül ölçeğine ve başlangıç değerine gizlice bağlıdır.

</details>
