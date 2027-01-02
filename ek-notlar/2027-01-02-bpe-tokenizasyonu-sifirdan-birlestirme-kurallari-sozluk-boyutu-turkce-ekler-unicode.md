# BPE (Byte Pair Encoding) Tokenizasyonunu Sıfırdan Yazmak: Birleştirme Kuralları, Sözlük Boyutu, Türkçe Ekler, Birleştirme Sırası ve Unicode Tuzakları

> **Bağlantılı olduğu dersler:** Ders 3 – Transformer mimarisi · Ek not 2026-11-28 (Dikkat mekanizması), Ek not 2026-12-18 (Softmax ve çapraz entropi), Ek not 2026-12-19 (Word2Vec)
> **Seviye:** Başlangıç–Orta · **Gereksinim:** Yalnızca Python 3.8+ standart kütüphanesi (Bölüm 4'teki betik tek başına çalışır, ~1 saniye sürer; Bölüm 6'daki karşılaştırma için `tokenizers`)

## 1. Neden Ayrı Bir Not?

Ders 3'te Transformer'ı anlatırken girdinin "token" dizisi olduğunu kabul edip geçmiştik; dikkat ve softmax notlarında da hep hazır bir sözlük vardı. Ama metin modele **nasıl** parçalanarak girer? İki uç da kötüdür:

- **Sözcük düzeyi** sözlük, eğitimde görülmeyen her sözcüğe `<UNK>` der. Türkçe gibi eklemeli bir dilde bu felakettir: *göl*, *göller*, *göllerimiz*, *göllerimizden* dört ayrı sözcüktür ve bir kökün yüzlerce biçimi olabilir.
- **Karakter düzeyi** sözlük hiç `<UNK>` üretmez ama diziler çok uzar; dikkatin maliyeti uzunluğun karesiyle büyür ve model "ler"in bir ek olduğunu her seferinde harflerden yeniden çıkarmak zorunda kalır.

BPE (Sennrich, Haddow ve Birch, 2016; kökeni Gage'in 1994 sıkıştırma algoritması) ikisinin arasını **veriden öğrenir**: en sık yan yana gelen iki sembolü tekrar tekrar birleştirerek sık dizileri tek token yapar, seyrek sözcükleri parçalara böler. GPT ailesi, RoBERTa, LLaMA gibi modellerin tokenizer'ları bunun bayt düzeyi çeşitleridir.

Bu notta:

1. Klasik `low / lower / newest / widest` derleminde ilk 10 birleştirmeyi elle izleyeceğiz,
2. 23 kök × 20 çekim biçiminden oluşan **sentetik bir Türkçe derlemde** BPE'nin `ler`, `lar`, `imiz`, `ımız`, `den` gibi ekleri kimse söylemeden bulduğunu göreceğiz,
3. Eğitimde **hiç görülmemiş** kök+ek birleşimlerinde sözcük düzeyi sözlüğün OOV oranının 1.000, BPE'nin ise 0 olduğunu ölçeceğiz,
4. Birleştirme sayısı arttıkça dizinin kısaldığını (8.68 → 2.00 token/sözcük) ama token sınırlarının ek sınırlarıyla uyumunun önce artıp sonra **düştüğünü** göreceğiz,
5. Kodlamada birleştirmeleri **öğrenilme sırasıyla** uygulamanın neden şart olduğunu, açgözlü en-uzun-eşleşmenin test sözcüklerinin %18'inde farklı sonuç verdiğini göstereceğiz,
6. Naif `str.replace` hatasını, NFC/NFD normalizasyonunu, Türkçe `İ` tuzağını ve bayt düzeyi BPE'yi inceleyeceğiz.

## 2. Teori

### 2.1 Eğitim: en sık çifti birleştir

Derlemi önce boşluklara göre sözcüklere ayırıp **sözcük frekansı** tablosu çıkarırız (her sözcüğü bir kez işleyip frekansla çarpmak, derlemi baştan sona dolaşmaktan çok daha hızlıdır). Her sözcük karakter dizisine çevrilir ve sonuna bir **sözcük sonu işareti** `</w>` eklenir:

$$
\text{newest} \;\to\; (\texttt{n}, \texttt{e}, \texttt{w}, \texttt{e}, \texttt{s}, \texttt{t}, \texttt{</w>}).
$$

Sonra $K$ kez şu tekrarlanır:

1. Tüm sözcüklerde yan yana duran her sembol çiftini $(a, b)$, sözcük frekansıyla ağırlıklandırarak say: $\;c(a,b) = \sum_{w} f(w)\cdot \#\{(a,b) \text{ çifti } w \text{ içinde}\}$.
2. En sık çifti $(a^*, b^*)$ seç (eşitlikte deterministik bir kural; bu notta sözlükçe küçük olan).
3. Her sözcükte $a^*\,b^*$ komşuluklarını soldan sağa tek sembol $a^*b^*$ ile değiştir.
4. Birleştirme kuralı $(a^*, b^*)$'ı **sıra numarasıyla** listeye ekle.

Başlangıç sözlüğü karakterlerdir; her birleştirme sözlüğe tam bir token ekler. Dolayısıyla **sözlük boyutu = karakter sayısı + K** ve $K$ tek hiperparametredir (GPT-2'de ~50 000, LLaMA'da 32 000).

Birleştirmeler sözcük sınırını **asla geçmez**; çiftler yalnızca bir sözcüğün içinde sayılır. `</w>` işareti iki iş görür: (i) sözcük sonundaki *est* ile ortadaki *est*'i ayırır (*newest* vs *establish*), (ii) çözme (decode) sırasında boşlukların nereye konacağını söyler.

### 2.2 Kodlama: kuralları öğrenilme sırasıyla uygula

Yeni bir sözcüğü kodlarken sözcüğü karakterlere ayırır, içindeki komşu çiftler arasından **sıra numarası en küçük** (en önce öğrenilmiş) kuralı bulup uygularız; uygulanabilir kural kalmayana kadar sürer. Bu, eğitim sırasında o sözcüğe ne olacaksa aynısını yeniden üretir.

Sık yapılan bir kısayol, sözlükteki en uzun tokenı soldan açgözlü eşleştirmektir (WordPiece'in çıkarımı aslında böyle çalışır). Bu **BPE değildir**: Bölüm 5.5'te ikisinin görülmemiş sözcüklerin %18'inde farklı bölütleme verdiğini göreceğiz.

### 2.3 Neden `<UNK>` yok?

Her sözcük en kötü ihtimalle karakterlerine kadar bölünebilir; başlangıç sözlüğü tüm karakterleri içerdiği sürece hiçbir sözcük "bilinmeyen" olmaz. **Bayt düzeyi BPE** (GPT-2) başlangıç sözlüğünü 256 bayt yaparak bunu tamamen garanti eder: eğitimde hiç görülmemiş bir karakter (ör. `ñ`) bile UTF-8 baytlarına (`195, 177`) düşer.

### 2.4 BPE neyi optimize eder, neyi etmez?

BPE açgözlü bir **sıkıştırma** algoritmasıdır: her adımda token sayısını en çok azaltan birleştirmeyi seçer. Dilbilimsel bir hedefi yoktur; ekleri bulması, eklerin sık olmasının bir yan ürünüdür. $K$ çok büyürse sık sözcükler ekleriyle birlikte tek token olur (`lerimizden</w>`) ve token sınırları morfem sınırlarından uzaklaşır. Bölüm 5.3'te bu ödünleşimi sayılarla göreceğiz. (Unigram LM tokenizer'ı, SentencePiece'in varsayılanı, olasılıksal bir hedefi doğrudan optimize eden alternatiftir.)

## 3. Elle Bir Örnek

Derlem: `low` ×5, `lower` ×2, `newest` ×6, `widest` ×3. Başlangıçta sözcükler `l o w </w>`, `l o w e r </w>`, `n e w e s t </w>`, `w i d e s t </w>`.

**Birleştirme 1.** Çift sayıları (frekansla ağırlıklı): `e s` → 6 (newest) + 3 (widest) = **9**; `s t` → 9; `t </w>` → 9; `l o` → 5 + 2 = 7; `o w` → 7; `n e` → 6; `e w` → 6; `w e` → 2 + 6 = 8 ... En büyük değer 9 ve üç çift eşit; sözlükçe en küçüğü `e s` seçilir. Artık `n e w es t </w>` ve `w i d es t </w>`.

**Birleştirme 2–3.** `es t` (9) ve ardından `est </w>` (9): `est</w>` tek token olur. Dikkat: `lowest` derlemde yok, ama *en sonda* `est` öğrenildi.

**Birleştirme 4–5.** `l o` (7), `lo w` (7): `low` tokenı.

**Birleştirme 6–8.** `e w` (6), `ew est</w>` (6), `n ewest</w>` (6): *newest* tek token oldu. **Birleştirme 9:** `low </w>` (5). **Birleştirme 10:** `d est</w>` (3).

Son bölütleme: `low</w>` ×5, `low e r </w>` ×2, `newest</w>` ×6, `w i dest</w>` ×3.

Görülmemiş sözcükler: `lowest` → `low` + `est</w>` (iki parça, hiç görülmemiş olmasına rağmen anlamlı bir bölünme); `newer` → `n ew e r </w>`; `wider` → `w i d e r </w>`. Son ikisi kötü görünür çünkü derlemde *-er* yalnızca 2 kez geçiyordu: BPE sık olanı öğrenir.

## 4. Kod

Aşağıdaki betik yalnızca standart kütüphaneyle tek başına çalışır.

```python
import random, re, unicodedata
from collections import Counter

def get_pairs(vocab):
    pairs = Counter()
    for word, f in vocab.items():
        for a, b in zip(word, word[1:]):
            pairs[(a, b)] += f
    return pairs

def merge_word(word, pair):
    a, b = pair; out = []; i = 0
    while i < len(word):
        if i < len(word) - 1 and word[i] == a and word[i+1] == b:
            out.append(a + b); i += 2
        else:
            out.append(word[i]); i += 1
    return tuple(out)

def train_bpe(word_freq, num_merges, log=0):
    vocab = {tuple(w) + ("</w>",): f for w, f in word_freq.items()}
    merges = []
    for k in range(num_merges):
        pairs = get_pairs(vocab)
        if not pairs: break
        best = min(pairs, key=lambda p: (-pairs[p], p))  # eşitlikte sözlükçe küçük çift
        if k < log:
            print(f"  birleştirme {k+1:2d}: {best[0]!r:>8} + {best[1]!r:<7} (frekans {pairs[best]})")
        merges.append(best)
        vocab = {merge_word(w, best): f for w, f in vocab.items()}
    return merges, vocab

def encode_word(w, ranks):
    word = tuple(w) + ("</w>",)
    while len(word) > 1:
        cand = [(ranks.get(p, 1e18), p) for p in zip(word, word[1:])]
        r, p = min(cand)
        if r == 1e18: break
        word = merge_word(word, p)
    return list(word)

def encode_greedy(w, tokenset):
    s = w + "</w>"; out = []; i = 0
    while i < len(s):
        for j in range(len(s), i, -1):
            piece = s[i:j]
            if piece in tokenset or j == i + 1:
                out.append(piece); i = j; break
    return out

print("=== 1. Elle örnek (Sennrich ve ark. 2016 derlemi) ===")
toy = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
m, v = train_bpe(toy, 10, log=10)
print("  son bölütleme:", {" ".join(k): f for k, f in v.items()})
ranks = {p: i for i, p in enumerate(m)}
for w in ["lowest", "newer", "wider"]:
    print(f"  görülmemiş '{w}' -> {encode_word(w, ranks)}")

# ---------- Sentetik Türkçe (eklemeli) derlem ----------
STEMS = ["ev","yol","göl","el","kız","gün","okul","masal","kalem","defter","bilgisayar",
         "tren","kol","göz","dil","duvar","insan","orman","öğretmen","müdür","köy","kum",
         "yüz","saat","çocuk"]
STEMS = [s for s in STEMS if s not in ("saat","çocuk")]  # ünsüz yumuşaması/benzeşmesi yok
V = "aeıioöuü"
def last_vowel(w): return [c for c in w if c in V][-1]
def h2(w, front, back): return front if last_vowel(w) in "eiöü" else back
def h4(w):
    return {"e":"i","i":"i","ö":"ü","ü":"ü","a":"ı","ı":"ı","o":"u","u":"u"}[last_vowel(w)]
def make(stem, pl, poss, case):
    w = stem; morphs = [stem]
    if pl:   s = h2(w, "ler", "lar"); w += s; morphs.append(s)
    if poss: x = h4(w); s = x + "m" + x + "z"; w += s; morphs.append(s)
    if case == "abl": s = h2(w, "den", "dan")
    elif case == "loc": s = h2(w, "de", "da")
    elif case == "dat": s = h2(w, "e", "a")
    elif case == "acc": s = h4(w)
    else: s = ""
    if s: w += s; morphs.append(s)
    return w, morphs

FORMS = [(pl, poss, c) for pl in (0,1) for poss in (0,1) for c in (None,"abl","loc","dat","acc")]
rng = random.Random(0)
stem_w = [1/(r+1) for r in range(len(STEMS))]
form_w = [1/(r+1)**0.7 for r in range(len(FORMS))]
rng.shuffle(form_w)
def sample(n, allowed):
    out = []
    while len(out) < n:
        s = rng.choices(STEMS, stem_w)[0]; f = rng.choices(FORMS, form_w)[0]
        if (s, f) in allowed: out.append(make(s, *f))
    return out
allc = [(s, f) for s in STEMS for f in FORMS]
rng.shuffle(allc)
test_only = set(allc[:60])          # bu kök+ek birleşimleri eğitimde HİÇ yok
train_allowed = set(allc[60:])
train = sample(30000, train_allowed)
test  = sample(3000, test_only)
wf = Counter(w for w, _ in train)
print(f"\n=== 2. Sentetik Türkçe derlem: {len(STEMS)} kök x {len(FORMS)} biçim ===")
print(f"  eğitim: {len(train)} sözcük, {len(wf)} farklı tür; test: {len(test)} sözcük (hepsi eğitimde görülmemiş birleşim)")
word_oov = sum(w not in wf for w, _ in test) / len(test)
print(f"  sözcük düzeyi sözlükte test OOV oranı: {word_oov:.3f}")

def boundaries(tokens):
    b, pos = set(), 0
    for t in tokens[:-1]:
        pos += len(t.replace("</w>","")); b.add(pos)
    return b
def morph_f1(data, enc):
    tp = fp = fn = 0
    for w, morphs in data:
        toks = enc(w)
        pb = boundaries(toks); pb.discard(len(w))
        tb, pos = set(), 0
        for mm in morphs[:-1]: pos += len(mm); tb.add(pos)
        tp += len(pb & tb); fp += len(pb - tb); fn += len(tb - pb)
    p = tp/(tp+fp) if tp+fp else 0; r = tp/(tp+fn) if tp+fn else 0
    return p, r, (2*p*r/(p+r) if p+r else 0)

print("\n=== 3. Birleştirme sayısı taraması (test, görülmemiş sözcükler) ===")
print("  birleşt. | sözlük | token/sözcük | ek sınırı P / R / F1")
full_m, _ = train_bpe(wf, 400)
base = sorted(set("".join(wf)) | {"</w>"})
for K in [0, 10, 25, 50, 100, 200, 400]:
    rk = {p: i for i, p in enumerate(full_m[:K])}
    enc = lambda w: encode_word(w, rk)
    tpw = sum(len(enc(w)) for w, _ in test) / len(test)
    p, r, f = morph_f1(test, enc)
    print(f"  {K:8d} | {len(base)+K:6d} | {tpw:12.2f} | {p:.3f} / {r:.3f} / {f:.3f}")

rk50 = {p: i for i, p in enumerate(full_m[:50])}
learned = ["".join(a+b) for a, b in full_m[:50]]
print("\n  ilk 50 birleştirmede öğrenilen ek parçaları:",
      sorted({t for t in learned if t.replace("</w>","") in
              {"ler","lar","imiz","ımız","umuz","ümüz","den","dan","de","da"} or t in
              {"ler","lar","den</w>","dan</w>","de</w>","da</w>","imiz","ımız"}}))
for w in ["göllerimizden", "ormanlarımıza", "bilgisayarlarımızı", "öğretmenlerimizde"]:
    print(f"  {w:20s} -> 50: {encode_word(w, rk50)}")
rk400 = {p: i for i, p in enumerate(full_m)}
for w in ["göllerimizden", "ormanlarımıza"]:
    print(f"  {w:20s} -> 400: {encode_word(w, rk400)}")

print("\n=== 4. Sık vs seyrek sözcük (100 birleştirme, eğitim türleri) ===")
rk100 = {p: i for i, p in enumerate(full_m[:100])}
types = sorted(wf, key=wf.get, reverse=True)
top, rare = types[:50], types[-50:]
tl = lambda ws: sum(len(encode_word(w, rk100)) for w in ws) / len(ws)
print(f"  en sık 50 tür (frekans {wf[top[-1]]}–{wf[top[0]]}): {tl(top):.2f} token/sözcük")
print(f"  en seyrek 50 tür (frekans {wf[rare[-1]]}–{wf[rare[0]]}): {tl(rare):.2f} token/sözcük")

print("\n=== 5. Birleştirme sırası vs açgözlü en uzun eşleşme ===")
tokset = set(base)
for a, b in full_m[:100]: tokset.add(a + b)
rk100 = {p: i for i, p in enumerate(full_m[:100])}
diff = [(w, encode_word(w, rk100), encode_greedy(w, tokset)) for w, _ in test]
diff = [d for d in diff if d[1] != d[2]]
print(f"  test sözcüklerinin {len(diff)/len(test):.3f}'ünde iki yöntem farklı bölütlüyor")
seen = set()
for w, a, g in diff:
    if w in seen: continue
    seen.add(w); print(f"  {w}: sıra={a}  açgözlü={g}")
    if len(seen) == 3: break

print("\n=== 6. Naif str.replace hatası ===")
sym = "ne s t </w>"            # semboller: 'ne','s','t'
print("  doğru (e,s) birleştirmesi:", merge_word(("ne","s","t","</w>"), ("e","s")))
print("  naif replace('e s','es') :", sym.replace("e s", "es").split())
safe = re.sub(r"(?<!\S)e s(?!\S)", "es", sym)
print("  sınırlı regex             :", safe.split())
print("  'aaaa' için (a,a) çift sayımı:", get_pairs({tuple("aaaa"): 1})[("a","a")],
      "| birleştirme sonrası:", merge_word(tuple("aaaa"), ("a","a")))

print("\n=== 7. Bayt düzeyi ve Unicode ===")
for s in ["kalem", "göğüs", "İğdır", "😀"]:
    print(f"  {s!r}: {len(s)} karakter, {len(s.encode('utf-8'))} UTF-8 bayt")
nfc = unicodedata.normalize("NFC", "göz"); nfd = unicodedata.normalize("NFD", "göz")
print(f"  NFC 'göz' {len(nfc)} kod noktası, NFD 'göz' {len(nfd)} kod noktası, eşit mi? {nfc == nfd}")
print(f"  NFD 'göz' bizim BPE ile: {encode_word(nfd, rk400)}")
print(f"  'İ'.lower() = {'İ'.lower()!r} ({len('İ'.lower())} kod noktası); 'I'.lower() = {'I'.lower()!r}")
print(f"  görülmemiş karakter 'ñ' içeren 'señor': {encode_word('señor', rk400)}  (karakter düzeyi: ñ tek başına kalıyor;")
print(f"  sözlükte olmasaydı UNK; bayt düzeyinde {list('ñ'.encode())} baytlarına düşer)")
```

Çıktı:

```text
=== 1. Elle örnek (Sennrich ve ark. 2016 derlemi) ===
  birleştirme  1:      'e' + 's'     (frekans 9)
  birleştirme  2:     'es' + 't'     (frekans 9)
  birleştirme  3:    'est' + '</w>'  (frekans 9)
  birleştirme  4:      'l' + 'o'     (frekans 7)
  birleştirme  5:     'lo' + 'w'     (frekans 7)
  birleştirme  6:      'e' + 'w'     (frekans 6)
  birleştirme  7:     'ew' + 'est</w>' (frekans 6)
  birleştirme  8:      'n' + 'ewest</w>' (frekans 6)
  birleştirme  9:    'low' + '</w>'  (frekans 5)
  birleştirme 10:      'd' + 'est</w>' (frekans 3)
  son bölütleme: {'low</w>': 5, 'low e r </w>': 2, 'newest</w>': 6, 'w i dest</w>': 3}
  görülmemiş 'lowest' -> ['low', 'est</w>']
  görülmemiş 'newer' -> ['n', 'ew', 'e', 'r', '</w>']
  görülmemiş 'wider' -> ['w', 'i', 'd', 'e', 'r', '</w>']

=== 2. Sentetik Türkçe derlem: 23 kök x 20 biçim ===
  eğitim: 30000 sözcük, 400 farklı tür; test: 3000 sözcük (hepsi eğitimde görülmemiş birleşim)
  sözcük düzeyi sözlükte test OOV oranı: 1.000

=== 3. Birleştirme sayısı taraması (test, görülmemiş sözcükler) ===
  birleşt. | sözlük | token/sözcük | ek sınırı P / R / F1
         0 |     24 |         8.68 | 0.270 / 1.000 / 0.425
        10 |     34 |         6.52 | 0.398 / 1.000 / 0.570
        25 |     49 |         4.72 | 0.452 / 0.841 / 0.588
        50 |     74 |         3.45 | 0.627 / 0.738 / 0.678
       100 |    124 |         2.55 | 0.819 / 0.678 / 0.742
       200 |    224 |         2.08 | 0.994 / 0.581 / 0.733
       400 |    424 |         2.00 | 0.993 / 0.547 / 0.705

  ilk 50 birleştirmede öğrenilen ek parçaları: ['da</w>', 'dan</w>', 'de', 'de</w>', 'den</w>', 'imiz', 'lar', 'ler', 'ümüz', 'ımız']
  göllerimizden        -> 50: ['göl', 'lerimiz', 'den</w>']
  ormanlarımıza        -> 50: ['o', 'r', 'ma', 'n', 'larımız', 'a</w>']
  bilgisayarlarımızı   -> 50: ['b', 'il', 'g', 'i', 'sa', 'y', 'ar', 'larımız', 'ı</w>']
  öğretmenlerimizde    -> 50: ['ö', 'ğ', 'r', 'e', 't', 'm', 'e', 'n', 'lerimizde</w>']
  göllerimizden        -> 400: ['göl', 'lerimizden</w>']
  ormanlarımıza        -> 400: ['orman', 'larımıza</w>']

=== 4. Sık vs seyrek sözcük (100 birleştirme, eğitim türleri) ===
  en sık 50 tür (frekans 141–1780): 1.88 token/sözcük
  en seyrek 50 tür (frekans 6–15): 3.96 token/sözcük

=== 5. Birleştirme sırası vs açgözlü en uzun eşleşme ===
  test sözcüklerinin 0.181'ünde iki yöntem farklı bölütlüyor
  evlerimizde: sıra=['ev', 'lerimizde</w>']  açgözlü=['evlerimiz', 'de</w>']
  tren: sıra=['t', 're', 'n</w>']  açgözlü=['tren', '</w>']

=== 6. Naif str.replace hatası ===
  doğru (e,s) birleştirmesi: ('ne', 's', 't', '</w>')
  naif replace('e s','es') : ['nes', 't', '</w>']
  sınırlı regex             : ['ne', 's', 't', '</w>']
  'aaaa' için (a,a) çift sayımı: 3 | birleştirme sonrası: ('aa', 'aa')

=== 7. Bayt düzeyi ve Unicode ===
  'kalem': 5 karakter, 5 UTF-8 bayt
  'göğüs': 5 karakter, 8 UTF-8 bayt
  'İğdır': 5 karakter, 8 UTF-8 bayt
  '😀': 1 karakter, 4 UTF-8 bayt
  NFC 'göz' 3 kod noktası, NFD 'göz' 4 kod noktası, eşit mi? False
  NFD 'göz' bizim BPE ile: ['g', 'o', '̈', 'z', '</w>']
  'İ'.lower() = 'i̇' (2 kod noktası); 'I'.lower() = 'i'
  görülmemiş karakter 'ñ' içeren 'señor': ['s', 'e', 'ñ', 'or', '</w>']  (karakter düzeyi: ñ tek başına kalıyor;
  sözlükte olmasaydı UNK; bayt düzeyinde [195, 177] baytlarına düşer)
```

## 5. Sonuçları Okumak

### 5.1 Elle örneğin doğrulanması

Betiğin ilk bölümü Bölüm 3'teki 10 birleştirmeyi aynı sırayla ve aynı frekanslarla (9, 9, 9, 7, 7, 6, 6, 6, 5, 3) üretiyor. Eşitlik kuralını değiştirirseniz (ör. sözlükçe *büyük* çift) ilk birleştirme `t </w>` olur ve ara tokenlar farklılaşır (`t</w>`, `st</w>`, `est</w>`); 3. adımın sonunda yine `est</w>` vardır ama yol farklıdır. Eşitlik kuralı küçük bir ayrıntı gibi görünür, ancak **aynı derlemde iki farklı kütüphanenin farklı sözlük üretmesinin** sık nedenlerinden biridir.

### 5.2 Görülmemiş sözcükler ve OOV

Sentetik derlemde 23 kökün her biri 20 biçimde (çoğul ± iyelik ± beş durum eki; ünlü uyumu kurallı) çekiliyor; 460 birleşimin 60'ı **yalnızca testte** var. Sözcük düzeyi sözlük bu test sözcüklerinin **tamamını** (OOV = 1.000) tanımıyor. BPE ise hepsini, eğitimde başka sözcüklerde gördüğü parçalarla kodluyor: `göllerimizden` → `göl` + `lerimiz` + `den</w>` (50 birleştirmeyle). Gerçek Türkçede de durum aynıdır: yeterince büyük bir derlemde bile bir sonraki belgede daha önce görülmemiş çekimli biçimler çıkar.

### 5.3 Sözlük boyutu: sıkıştırma ile morfem uyumu arasında

| birleştirme | token/sözcük | ek sınırı kesinlik | duyarlılık | F1 |
|---:|---:|---:|---:|---:|
| 0 (karakter) | 8.68 | 0.270 | 1.000 | 0.425 |
| 50 | 3.45 | 0.627 | 0.738 | 0.678 |
| 100 | 2.55 | 0.819 | 0.678 | **0.742** |
| 200 | 2.08 | 0.994 | 0.581 | 0.733 |
| 400 | 2.00 | 0.993 | 0.547 | 0.705 |

- **Token/sözcük** monoton düşüyor: karakter düzeyinde ortalama 8.68 token (sözcük sonu işareti dahil) 400 birleştirmede 2.00'a iniyor. Dikkatin maliyeti $O(n^2)$ olduğundan dizinin ~4.3 kat kısalması dikkat katmanlarının hesabında ~19 kat kazanç demek.
- **Kesinlik** artıyor: çok birleştirmeyle koyulan her token sınırı gerçek bir ek sınırına denk geliyor (0.993). Karakter düzeyinde her harf arası bir "sınır" olduğu için kesinlik düşük, duyarlılık 1.
- **Duyarlılık** düşüyor: 400 birleştirmede `göllerimizden` → `göl` + `lerimizden</w>`; kök doğru ayrılıyor ama ek zinciri tek token. F1 100 civarında tepe yapıp geriliyor.

Pratikteki karşılığı: sözlük boyutu bir sıkıştırma–genelleme ayarıdır. Çok küçük sözlük uzun diziler, çok büyük sözlük seyrek görülen (az eğitilmiş) gömme vektörleri ve morfolojiyi "ezberleyen" tokenlar demektir. Çok dilli modellerde sözlüğün büyük kısmı İngilizceye gittiği için Türkçe metin aynı içerikte belirgin biçimde daha fazla token tutar.

### 5.4 Sık sözcükler kısa, seyrek sözcükler uzun

100 birleştirmeyle eğitimdeki en sık 50 sözcük türü ortalama **1.88** token, en seyrek 50 tür **3.96** token. BPE'nin örtük "bütçe dağıtımı" budur: sık olan tek token olur, seyrek olan parçalanır. Bölüm 3'teki `wider` → `w i d e r </w>` aynı etkinin küçük ölçekli hâlidir.

### 5.5 Birleştirme sırası şart

100 birleştirmelik sözlükle test sözcüklerinin **%18.1**'inde sıra tabanlı kodlama ile açgözlü en-uzun-eşleşme farklı sonuç veriyor:

- `evlerimizde`: sıra → `ev` + `lerimizde</w>`, açgözlü → `evlerimiz` + `de</w>`. Açgözlü yöntem sözlükte duran `evlerimiz` tokenını yakalıyor, ama BPE eğitimi `lerimiz` + `de</w>` kuralını 35. sırada, `ev` + `lerimiz` kuralını ise 45. sırada öğrenmişti; sıra tabanlı kodlama önce 35. kuralı uygular.
- `tren`: sıra → `t` + `re` + `n</w>`, açgözlü → `tren` + `</w>`. Sözlükte `tren` tokenı var (ortada geçen biçimlerden), ama sonunda `</w>` olan `tren` eğitimde yok; sıra tabanlı kodlama `n </w>` birleştirmesini daha önce öğrendiği için başka bir yola giriyor.

İkisi de "geçerli" bölütlemedir ama model **eğitimde gördüğü** bölütlemeye alışmıştır; çıkarımda farklı bir bölütleme, dağılım kayması demektir. Bir tokenizer'ı yeniden yazıyorsanız (ör. başka bir dilde çıkarım için) orijinalin kodlama kuralını birebir taklit etmelisiniz.

### 5.6 Naif `str.replace` ve tekrarlı karakterler

Sembolleri boşlukla birleştirip `"ne s t </w>".replace("e s", "es")` yazmak, `ne` ile `s` arasındaki sınırı da yakalar ve yanlış bir `nes` tokenı üretir: `(e, s)` kuralı `(ne, s)` çiftine uygulanmamalıdır. Sennrich'in orijinal kodu bu yüzden `(?<!\S)e s(?!\S)` gibi çevre sınırlı bir düzenli ifade kullanır; betikteki `merge_word` ise semboller üzerinde doğrudan çalışır.

İkinci incelik: `aaaa` içinde `(a, a)` çifti 3 kez sayılır ama soldan sağa birleştirme yalnızca 2 birleştirme yapar (`aa aa`). Çift sayımı örtüşen çiftlerde abartılıdır; çoğu uygulama bunu düzeltmez, çünkü etkisi gerçek metinde küçüktür, ama `hahahaha` veya `!!!!` gibi dizilerde birleştirme sırasını değiştirebilir.

### 5.7 Unicode: aynı görünen, farklı kodlanan

- `göğüs` 5 karakter ama 8 UTF-8 bayttır (`ö`, `ğ`, `ü` ikişer bayt); bayt düzeyi BPE'de Türkçe harfler ilk birleştirmeler öğrenilene kadar 2 token sayılır.
- NFC `göz` 3 kod noktası, NFD `göz` 4 kod noktasıdır (`o` + birleşik iki nokta U+0308) ve **eşit değildir**. NFC derlemde eğitilmiş BPE, NFD metni `g o ̈ z </w>` diye parçalar: `göz` tokenı hiç kullanılmaz. macOS dosya adları ve bazı kopyala–yapıştır kaynakları NFD üretir; tokenizer'dan önce her zaman aynı normalizasyon uygulanmalıdır.
- `"İ".lower()` Python'da `i̇` yani **2 kod noktası** (`i` + U+0307) döndürür, Türkçedeki `i` değil; `"I".lower()` ise `ı` değil `i` verir. Küçük harfe çevirme tokenizer'ın ön işlemesindeyse Türkçe metin için dile duyarlı bir dönüşüm gerekir.
- Eğitimde görülmemiş `ñ`, karakter düzeyi BPE'de tek başına kalır (sözlükte yoksa `<UNK>`); bayt düzeyi BPE'de `[195, 177]` baytlarına düşer ve hiçbir girdi kodlanamaz hâle gelmez.

## 6. Kütüphanelerde Karşılığı

```python
from tokenizers import Tokenizer, models, trainers, pre_tokenizers

tok = Tokenizer(models.BPE(end_of_word_suffix="</w>"))
tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
trainer = trainers.BpeTrainer(vocab_size=123, min_frequency=1,
                              end_of_word_suffix="</w>", special_tokens=[])
tok.train_from_iterator(metinler, trainer)      # metinler: str listesi
print(tok.encode("göllerimizden").tokens)        # ['göl', 'lerimi', 'zden</w>']
```

- Aynı sentetik derlemde HuggingFace `tokenizers` (0.23) ile eğitilen sözlük, bizimkiyle 100 birleştirmenin yalnızca 38'ini paylaşıyor ve test sözcüklerinin %55.7'sini aynı bölütlüyor. Fark kuralın kendisinde değil, **ayrıntılarda**: kütüphane `</w>`'yi ayrı bir sembol olarak değil son harfe yapışık olarak başlatıyor (`n</w>`, `a</w>`, ... başlangıç alfabesi 24 yerine 35 sembol), bu yüzden hem aynı `vocab_size` daha az birleştirmeye (88) denk geliyor hem de `d e </w>` yerine `d e</w>` çiftleri sayılıyor; eşitlik kuralı da farklı. Sözlükleri karşılaştırırken bu tür kuralların aynı olduğundan emin olun.
- GPT-2/RoBERTa: `pre_tokenizers.ByteLevel()` + `decoders.ByteLevel()`; boşluk `</w>` yerine **sonraki** sözcüğün başına `Ġ` olarak eklenir. `tiktoken` (OpenAI) aynı fikrin hızlı bir çıkarım uygulamasıdır.
- SentencePiece (`model_type="bpe"` veya varsayılan `"unigram"`): metni önceden sözcüklere ayırmaz, boşluğu `▁` sembolü olarak işler; Japonca/Çince gibi boşluksuz diller ve Türkçe için pratik bir tercihtir.
- `transformers` tarafında `AutoTokenizer.from_pretrained(...)` modelle birlikte eğitilmiş sözlüğü yükler; **kendi tokenizer'ınızı önceden eğitilmiş bir modelle kullanamazsınız**, çünkü gömme tablosu o sözlüğün indekslerine bağlıdır.

## 7. Sık Yapılan Hatalar

1. **Sözcük sınırlarını yok saymak.** Çiftleri tüm metin üzerinde sayarsanız sözcük sınırını aşan tokenlar (`r_g` gibi, bir sözcüğün sonu ile sonrakinin başı) oluşur ve çözme bozulur. Önce sözcüklere (veya bayt düzeyinde ön-tokenlara) ayırın.
2. **Kodlamada birleştirmeleri frekansa göre ya da açgözlü en-uzun-eşleşmeyle uygulamak.** Sıra numarasına göre uygulayın (Bölüm 5.5: %18 fark).
3. **`str.replace` ile birleştirmek.** Sembol sınırını geçen yanlış tokenlar üretir (`nes`); semboller üzerinde çalışın veya sınırlı düzenli ifade kullanın.
4. **Unicode normalizasyonunu eğitim ve çıkarımda farklı yapmak.** NFC/NFD farkı `göz` tokenını görünmez kılar; `İ`/`ı` dönüşümü için dile duyarlı küçük harf kullanın.
5. **Sözlük boyutunu "ne kadar büyük o kadar iyi" sanmak.** Dizi kısalır ama seyrek tokenlar az eğitilir ve morfolojik genelleme azalır (Bölüm 5.3'te F1 100'den sonra düşüyor).
6. **Token sayısını sözcük sayısı sanmak.** Maliyet, bağlam penceresi ve fiyatlandırma token üzerindendir; Türkçe metin aynı içerikteki İngilizceden genellikle daha fazla token tutar.
7. **Özel tokenları (`<pad>`, `<eos>`) birleştirme sürecine sokmak.** Bunlar sözlüğe ayrıca eklenmeli ve BPE'nin hiç bölmediği/birleştirmediği tokenlar olarak işaretlenmelidir.

## 8. Alıştırma

**Soru.** Derlem: `hug` ×10, `pug` ×5, `pun` ×12, `bun` ×4, `hugs` ×5. Sözcük sonu işareti `</w>`, eşitlikte sözlükçe küçük çift.

(a) İlk birleştirmeden önce en sık üç çift ve sayıları nedir?
(b) İlk 5 birleştirmeyi yazın. 1. birleştirmeden sonra `p u` çiftinin sayısı neden 17'den 12'ye düşer?
(c) 5 birleştirmeyle `bug`, `mug` ve `puns` nasıl kodlanır? `mug`'daki `m` derlemde hiç yok: karakter düzeyi ve bayt düzeyi BPE'de ne olur?
(d) `puns` neden `pun` tokenını kullanamıyor? Bunu düzeltmek için ne değiştirilebilir?

**Çözüm.**

(a) `u g`: 10 + 5 + 5 = **20**; `p u`: 5 + 12 = **17**; `u n`: 12 + 4 = **16** (`n </w>` da 16).

(b) 1) `u g` (20) → `h ug </w>`, `p ug </w>`, `h ug s </w>`. `pug` içindeki `u` artık `ug`'nin parçası olduğundan `p u` çifti yalnızca `pun`'da kalır: 12. 2) `n </w>` (16; `u n` ile eşit, `n` < `u`). 3) `u n</w>` (16). 4) `h ug` (15). 5) `p un</w>` (12). Sonuç: `hug </w>` ×10, `p ug </w>` ×5, `pun</w>` ×12, `b un</w>` ×4, `hug s </w>` ×5.

(c) `bug` → `b` + `ug` + `</w>`; `mug` → `m` + `ug` + `</w>`; `puns` → `p` + `u` + `n` + `s` + `</w>`. `m` başlangıç alfabesinde olmadığı için karakter düzeyi BPE'de `<UNK>` olur (betikteki `encode_word` onu olduğu gibi bırakır); bayt düzeyi BPE'de `m` zaten 256 baytın biridir (`109`) ve sorun yoktur.

(d) Öğrenilen tokenlar `un</w>` ve `pun</w>`; ikisi de **sözcük sonunu** içeriyor. `puns`'ta `n`'den sonra `s` geldiği için `n </w>` kuralı hiç uygulanamıyor ve zincir başlamıyor. Daha fazla birleştirme (derlemde `un` sözcük içinde geçerse) ya da `</w>`'yi sona değil **başa** koyan bir şema (GPT-2'nin `Ġ` yaklaşımı: `Ġpun` + `s`) bunu çözer.

**Ek deneme:** Betiğin 2. bölümünde `test_only` kümesini 60 yerine 200 birleşim yapın (eğitimde daha az çeşit). (i) 100 birleştirmedeki F1 ve token/sözcük nasıl değişiyor? (ii) `stem_w`'yi eşit ağırlıklı yapınca seyrek köklerin (`bilgisayar`, `öğretmen`) bölütlemesi düzeliyor mu? (iii) `train_bpe`'deki eşitlik kuralını `max(pairs, key=lambda p: (pairs[p], p))` yapıp Bölüm 1'in ilk üç birleştirmesini karşılaştırın.
