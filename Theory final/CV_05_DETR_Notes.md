# Computer Vision — Part 5: DETR (DEtection TRansformer) — Learning Notes

> Deck: **"DETR Slides"** (82 slides, video screenshots) → `detr_XX`
> Paper: **"End-to-End Object Detection with Transformers"** (Carion et al., Facebook AI)
> Pehli dafa seekhne ke liye: har concept ke andar **"Samjho"** wala hissa hai jo batata hai **kyun** aur **kaise**. Sirf slides ka content.
> Diagrams `DETR_diagrams` folder mein hain — wo folder is file ke saath rakhein.

---

## 0. Pehle background — DETR kis masle ko hal karta hai?

Ab tak jo detectors padhe (Faster R-CNN, YOLO, SSD, RetinaNet) un sab mein **do "haath ke banaye" (hand-designed) hisse** the:

1. **Anchors** — pehle se tay box shapes. Inhein **carefully** choose karna padta tha (kitne scales, kitne aspect ratios, k-means waghera).
2. **NMS** — kyunke ek hi object par **kai boxes** aa jate the, aakhir mein duplicates hatane ke liye NMS chalana padta tha.

> **Samjho:** Ye dono cheezein network **seekhta nahi** — insaan ne rules bana kar lagayi hain. DETR ka idea: **"detection ko seedha ek set prediction problem bana do"** — network khud hi **har object ke liye sirf ek box** de, taa ke **na anchors chahiye, na NMS**. Yahi "End-to-End" ka matlab hai.

![Object detector](DETR_diagrams/detr_03.png)

---

## 1. DETR ka poora pipeline — ek nazar mein (slides 4–13)

**Image → Backbone (CNN) → Transformer Encoder → Transformer Decoder → Class MLP + Box MLP → N predictions**

Step by step:
1. **Backbone (CNN):** image se **feature map** nikalta hai (chhota grid, har cell ek image patch ka summary)
2. Feature map ko **tokens (patches ki list)** mein tod do → **Transformer Encoder** in tokens ko aapas mein "baat" karwa kar behtar features banata hai
3. **Transformer Decoder** ko **N "object queries"** dete hain (chhote learned vectors — jaise N khaali "slots")
4. Decoder har query ko encoder ke features se jod kar ek **object embedding** banata hai → **N object queries → N object predictions**
5. Har output par do chhote networks:
   - **Class MLP** → class (car, person, … ya **background / no object**)
   - **Box MLP** → box (**cx, cy, w, h**)

![Encoder + decoder + queries](DETR_diagrams/detr_08.png)
![Decoder looks at encoder](DETR_diagrams/detr_09.png)
![Class and Box MLP](DETR_diagrams/detr_10.png)

> **Samjho:** N fixed hai (e.g. image mein 2 objects hon tab bhi N predictions aayengi). Jo slots kisi object ke kaam ke nahi, wo **"background"** predict karte hain. Example output: car (0.8), background (0.7), person (0.9), background (0.8), background (0.6), background (0.9).

---

## 2. Anchors wala tareeqa vs DETR — matching ka farq (slides 14–22)

Training mein sawal hota hai: **kaunsi prediction kis ground-truth (target) box se compare ho?** Isay **matching / assignment** kehte hain.

### Purana tareeqa (anchor based)
- Anchor ko us target se assign karo jiske saath **maximum IoU** ho, **agar IoU > 0.5**
- Match score: **boxes ki doori + IoU**, aur **person class score**
- **Masla:** ek hi person ke saath **do (ya zyada) anchors** assign ho jate hain → **ek object ke multiple predicted boxes** → aakhir mein **NMS chahiye**, aur **anchors carefully decide** karne padte hain ❌❌

![Anchor assignment](DETR_diagrams/detr_14.png)
![Match score](DETR_diagrams/detr_15.png)
![Both anchors to person](DETR_diagrams/detr_16.png)
![Multiple boxes](DETR_diagrams/detr_17.png)
![Need NMS](DETR_diagrams/detr_19.png)

### DETR ka tareeqa
- **Predictions ko targets se unique assignments** ke saath match karta hai
- **Unique assignment = One-to-one matching** — har target ko **sirf ek** prediction, aur har prediction **zyada se zyada ek** target
- **Optimal assignment** = wo assignment jiski **total cost sab se kam** ho
- **High matching score = Lower cost**

![Unique assignments](DETR_diagrams/detr_21.png)
![Optimal assignments](DETR_diagrams/detr_22.png)

> **Samjho:** Kyunke training mein har object ke liye **sirf ek** prediction ko "sahi" mana jata hai aur baaqi sab ko **background** sikhaya jata hai, network khud seekh leta hai ke **duplicate na banaye**. Isliye test time par **NMS ki zaroorat nahi**.

### Cost kaise nikalte hain (slides 23–27)
- Har **target** aur har **prediction** ke beech ek **cost of matching** (e.g. ek prediction ki probabilities: person 1, car 0, background 0 → person target ke liye cost kam; doosri: person 0.1, car 0.1, background 0.8 → cost zyada)
- **Saare pairs** ki cost nikalo (har target × har prediction)
- Phir wo assignment chuno jahan **total cost minimum** → e.g. person target → person prediction, car target → car prediction; **baaqi saari predictions → background**

![Cost of matching](DETR_diagrams/detr_24.png)
![All pairs](DETR_diagrams/detr_25.png)
![Final assignment](DETR_diagrams/detr_27.png)

---

## 3. Backbone (slides 29–32)

- **ResNet-50 / ResNet-101**, ImageNet par pretrained; aakhri **classification layers (FC + ImageNet class probabilities) hata do**
- Output: **C × feat_h × feat_w** feature map
  - Example: input **3 × 640 × 640** → **C × 20 × 20** (ResNet image ko 32 guna chhota karta hai: 640/32 = 20)
- Phir ek **1×1 conv** se channels **C → d_model** (transformer ka size): **d_model × feat_h × feat_w**

![Backbone output](DETR_diagrams/detr_31.png)
![1x1 to d_model](DETR_diagrams/detr_32.png)

> **Samjho:** ResNet ka C (e.g. 2048) bahut bada hai; transformer ko chhota fixed size chahiye (d_model). **1×1 conv** sirf **channels kam** karta hai, spatial size (20×20) wahi rehta hai — Part 1 wala 1×1 conv yaad karo.

---

## 4. DETR Encoder (slides 33–39)

### Input ko tokens banana
- **d_model × feat_h × feat_w** ko **flatten** karo → **(feat_h · feat_w) × d_model**
- Yaani 20×20 = **400 tokens**, har token ek **d_model size ka vector** (ek image patch)

### Encoder layer ke andar
Kai **Transformer Encoder Layers** stack hain. Har layer:
1. **Norm**
2. **Multi-Head (Self) Attention** → **+ (residual add)**
3. **Norm**
4. **MLP** → **+ (residual add)**

![Encoder layer](DETR_diagrams/detr_34.png)

### Positional Encoding (slides 35–36)
- **Sinusoidal positional encoding:** **d_model/2** dimensions **height (h)** position ke liye + **d_model/2** **width (w)** ke liye → milkar **d_model**
- Har layer mein ye positional encoding **Q aur K** mein add hoti hai (V mein nahi)

![Positional encoding](DETR_diagrams/detr_36.png)

> **Samjho:** Attention ko khud **pata nahi hota ke token image mein kahan tha** (flatten karte hi position kho jati hai). Positional encoding har token par uska **"address" (row, column)** chipka deti hai, taa ke model ko pata rahe kaun upar hai, kaun left. Q aur K mein add hoti hai kyunke **"kaun kis par dhyan de"** ka faisla Q·K se hota hai — wahan position ka pata hona zaroori hai.

### Self-attention ka faida — "Car or Boat?" (slides 37–39)
- Ek token (gaadi ka hissa) poochta hai: **"Car or Boat?"**
- Self-attention se wo **poori image** ke tokens dekhta hai — neeche **paani** dikhta hai → **"Must be Boat"**

![Car or boat](DETR_diagrams/detr_38.png)
![Must be boat](DETR_diagrams/detr_39.png)

> **Samjho:** CNN ka har feature sirf apne **aas paas (receptive field)** ko dekhta hai. Encoder ki self-attention har patch ko **poori image** dekhne deti hai — **global context**. Isse model objects ko behtar samajhta hai aur alag alag objects ke hisse alag kar pata hai.

Output: same shape — **(feat_h · feat_w) × d_model** (lekin ab "smart", context wale features).

---

## 5. DETR Decoder (slides 40–49)

### Object Queries
- Decoder ko **N object queries** milti hain (slides mein 6 rang-birange boxes)
- Har query **image ke ek hisse / ek object** ko "dhoondne" ki zimmedar ban jati hai (slide 42–44: red query person ke paas, white query doosri jagah — green glow = wo hissa jahan query dhyan de rahi hai)

![Query looks at object](DETR_diagrams/detr_42.png)
![Query attention region 1](DETR_diagrams/detr_43.png)
![Query attention region 2](DETR_diagrams/detr_44.png)

> **Samjho:** Object query ko ek **"sawal"** samjho: "Image mein mere hisse ka object kya hai aur kahan hai?" Training ke dauran har query **specialize** ho jati hai (e.g. koi left side ke objects, koi bade objects). Ye queries **learned** hain — `nn.Embedding(num_queries, d_model)`.

### Decoder layer ke andar
Kai **Transformer Decoder Layers** stack. Har layer:
1. **Norm → Multi-Head Self-Attention** (queries aapas mein) → **+**
2. **Norm → Multi-Head Cross-Attention** (queries → encoder output) → **+**
3. **Norm → MLP** → **+**

**(a) Self-attention (queries ke beech)**
- Decoder ka input **zero se initialize** hota hai
- **Output Positional Encoding** (= learned object queries, `nn.Embedding(num_queries, d_model)`) **Q aur K** mein add hoti hai
- Har query baaqi queries ko dekhti hai

![Self attention queries](DETR_diagrams/detr_46.png)

> **Samjho:** Queries aapas mein "baat" karti hain: "Person maine pakad liya, tum doosra object dekho." Isi se **duplicates nahi bante** — ye NMS ka kaam network ke andar hi ho jata hai.

**(b) Cross-attention (queries → image features)**
- **Q** = decoder query (+ object query positional encoding)
- **K** = encoder output + **sinusoidal positional encoding**
- **V** = encoder output
- Har query **saare encoder tokens** ko dekhti hai aur jo kaam ke hain unse information leti hai

![Cross attention](DETR_diagrams/detr_47.png)
![Cross attention QKV](DETR_diagrams/detr_48.png)

> **Samjho:** Yahan query "image se sawal poochti" hai — Q·K batata hai **image ke kaunse patches** us query ke object se related hain, aur V se un patches ki information uthati hai. Isi tarah query ko **object ki jagah aur shakal** ka pata chalta hai.

### Output
- Decoder se **N output embeddings** → har ek par **shared Class MLP** aur **Box MLP**
- Box MLP output: **cx, cy, w, h** (center x, center y, width, height)
- Result: **N (class, box)** predictions

![Prediction heads](DETR_diagrams/detr_51.png)

---

## 6. Set Prediction Loss + Hungarian Matching (slides 52–76)

Training ka sab se important hissa: N predictions ko targets se **one-to-one** kaise match karein? → **Hungarian Matching Algorithm**

![Targets vs predictions](DETR_diagrams/detr_63.png)

### 6.1 Hungarian Algorithm — job assignment example (slides 54–69)

> **Samjho:** Socho 4 log (A, B, C, D) aur 4 jobs (1–4). Har banda har job ka alag kharcha (cost) leta hai. **Har bande ko ek job** deni hai aur **total kharcha minimum** rakhna hai. Hungarian algorithm ye **optimal one-to-one** assignment dhoondta hai. DETR mein: **log = targets, jobs = predictions**.

**N = 4. Cost matrix:**

| | Job 1 | Job 2 | Job 3 | Job 4 |
|---|---|---|---|---|
| **A** | 10 | 7 | 8 | 2 |
| **B** | 1 | 5 | 6 | 3 |
| **C** | 2 | 10 | 3 | 9 |
| **D** | 4 | 3 | 2 | 3 |

![Cost matrix](DETR_diagrams/detr_56.png)

**Algorithm ke steps:**
1. **Har row se us row ka minimum subtract karo**
2. **Har column se us column ka minimum subtract karo**
3. **Minimum number of lines** dhoondo jo **saare zeros** ko cross kar dein
4. Agar **N lines** lagi → zero-cost assignment mil sakta hai (done)
5. Warna, jo entries **cross nahi hui** un mein **minimum number** dhoondo
6. Wo number **saari uncrossed entries se subtract** karo, aur jin entries par **do lines** guzarti hain un mein **add** karo
7. **Step 4 tak repeat** karo

![Steps](DETR_diagrams/detr_57.png)

**Step 1 — Row reduction** (A−2, B−1, C−2, D−2):

| | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| A | 8 | 5 | 6 | 0 |
| B | 0 | 4 | 5 | 2 |
| C | 0 | 8 | 1 | 7 |
| D | 2 | 1 | 0 | 1 |

> **Samjho (kyun allowed hai?):** Kisi bande ke saare jobs se ek hi number ghatane se **kaunsa job sab se sasta hai** wo nahi badalta — sirf numbers chhote ho jate hain. Same logic columns par (har job kisi ko to deni hi hai).

**Step 2 — Column reduction** (column mins: 0, 1, 0, 0 → sirf column 2 se 1 ghatao):

| | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| A | 8 | 4 | 6 | **0** |
| B | **0** | 3 | 5 | 2 |
| C | **0** | 7 | 1 | 7 |
| D | 2 | **0** | **0** | 1 |

![After reductions](DETR_diagrams/detr_65.png)

**Step 3–4:** Saare zeros **3 lines** se cover ho jate hain (**row A, column 1, row D**) → 3 < N = 4 → abhi assignment nahi.

**Step 5–6:** Uncovered entries (rows B, C × columns 2, 3, 4): 3, 5, 2, 7, 1, 7 → **minimum = 1**
- Uncovered sab se **1 ghatao**: B → 2, 4, 1; C → 6, 0, 6
- Do lines wale intersections (A∩col1, D∩col1) mein **1 jodo**: 8 → 9, 2 → 3

| | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| A | 9 | 4 | 6 | **0** |
| B | **0** | 2 | 4 | 1 |
| C | 0 | 6 | **0** | 6 |
| D | 3 | **0** | 0 | 1 |

![Adjust step](DETR_diagrams/detr_67.png)
![After adjust](DETR_diagrams/detr_68.png)

**Ab 4 lines chahiye → 4 zero-cost assignments:**
- **A → Job 4** (cost 2), **B → Job 1** (cost 1), **C → Job 3** (cost 3), **D → Job 2** (cost 3)
- **Total minimum cost = 2 + 1 + 3 + 3 = 9**

![Final assignment](DETR_diagrams/detr_69.png)

> **Samjho:** Har row aur har column mein **ek hi** zero chuna — yahi **one-to-one** hai. Original matrix mein in positions ki cost jodo to minimum total milta hai.

### 6.2 DETR mein matching cost (slides 70–74)

Ek target (e.g. person) aur ek prediction (class, bbox) ke beech cost:

| Cost | Formula | Samjho |
|---|---|---|
| **Classification Cost** | **1 − prob_person** → practically **−prob_person** | Prediction jitni yaqeen se "person" kahe, cost utni kam |
| **Localization Cost (L1)** | **L1(target_xywh, pred_xywh)** | Boxes ke coordinates mein kitna farq |
| **GIoU Cost** | **−GIoU** | Boxes kitna overlap karte hain (zyada overlap → kam cost) |

**Total Cost = λ₁(−prob_person) + λ₂·L1(target, pred) + λ₃(−GIoU)**

![Classification cost](DETR_diagrams/detr_72.png)
![L1 scale problem](DETR_diagrams/detr_73.png)
![Total cost](DETR_diagrams/detr_74.png)

> **Samjho — sirf L1 kyun kaafi nahi?** **Same relative error** (box ka 10% hila hua) **bade box** mein L1 distance **zyada** deta hai, chhote mein **kam**. Yaani L1 bade boxes ko zyada saza deta hai. **GIoU (IoU-based)** scale par depend nahi karta, isliye dono saath use hote hain.

Phir ye cost har (target, prediction) pair ke liye nikal kar **Hungarian algorithm** chalao → har target ka ek unique match (e.g. person ↔ blue prediction, car ↔ red prediction).

![Matching result](DETR_diagrams/detr_76.png)

---

## 7. DETR Loss (slides 77–81)

Matching ke baad loss:

**(a) Classification Loss — saari N predictions par**
- Matched predictions → unka **target class** (person, car)
- Unmatched predictions → **background**
- **Cross Entropy(target, prediction)**, weight **λ_cls**

![Classification loss labels](DETR_diagrams/detr_77.png)

**(b) Localization Loss — sirf matched predictions par**
- **L1(target_xywh, pred_xywh)**, weight **λ_L1**
- **GIoU Loss(target_xywh, pred_xywh)**, weight **λ_giou**

**Total Loss = λ_cls · CE + λ_L1 · L1 + λ_giou · GIoU loss**

![DETR loss](DETR_diagrams/detr_79.png)

> **Samjho:** Background predictions ka **box loss nahi** hota (unka koi asli box hai hi nahi) — unhein sirf "background" kehna sikhaya jata hai.

### Auxiliary losses — har decoder layer par (slides 80–81)
- Sirf last decoder layer nahi — **har decoder layer ka output** bhi **shared Class MLP + Box MLP** se guzarta hai
- Har layer ka apna **Matcher** (Hungarian) aur apna **Loss**
- **Total Loss = saari layers ke losses ka sum**

![Aux losses](DETR_diagrams/detr_81.png)

> **Samjho:** Beech wali layers ko bhi seedha signal milta hai ke "sahi objects predict karo" → training **tez aur stable** hoti hai (Part 4 ke stacked hourglass ki **intermediate supervision** jaisa idea).

**Reference:** youtube.com/watch?v=v900ZFKkWxA

---

# QUICK REVISION — Exam ke liye

| Concept | Ek line |
|---|---|
| DETR ka goal | Detection = **set prediction**; **no anchors, no NMS**, end-to-end |
| Pipeline | Backbone (ResNet-50/101) → **1×1 conv** (C → d_model) → flatten → **Encoder** → **Decoder (N object queries)** → **Class MLP + Box MLP** |
| Feature map | 3×640×640 → **C×20×20** → d_model×20×20 → **400 tokens × d_model** |
| Encoder layer | Norm → **Multi-head self-attention** → + → Norm → MLP → + |
| Positional enc. | **Sinusoidal**, d_model/2 for h + d_model/2 for w; added to **Q, K** |
| Self-attention faida | **Global context** ("Car or Boat?" → water dekh kar "Boat") |
| Object queries | **N learned** embeddings `nn.Embedding(num_queries, d_model)`, decoder input **zero** se init |
| Decoder layer | Self-attn (queries aapas mein — duplicates rokta hai) → **Cross-attn** (Q = queries, K = enc + pos, V = enc) → MLP |
| Output | N × (class incl. **background**, box **cx, cy, w, h**) |
| Anchor matching problem | IoU > 0.5 → multiple anchors per object → **NMS** + anchor design |
| DETR matching | **One-to-one, optimal (lowest cost)** — **Hungarian algorithm** |
| Hungarian steps | Row min subtract → column min subtract → min lines to cover zeros → if < N: subtract uncovered min, add at double-line intersections → repeat |
| Example answer | A→4, B→1, C→3, D→2, **total = 9** |
| Matching cost | **λ₁(−prob_class) + λ₂·L1(box) + λ₃(−GIoU)** |
| Why GIoU | L1 bade boxes par zyada (scale dependent); GIoU scale-invariant |
| Loss | **CE** (all N; unmatched → background) + **L1 + GIoU** (sirf matched) |
| Aux loss | Har decoder layer → shared heads → apna matcher + loss → **sum** |
