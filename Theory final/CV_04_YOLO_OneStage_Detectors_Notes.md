# Computer Vision — Part 4: YOLO, YOLO v2, Passthrough Layer + One-stage Detectors — Learning Notes

> Char decks ek saath:
> - **YOLO** (video slides, 65) → `y1_XX`
> - **YOLO v2** (74 slides) → `y2_XX`
> - **Passthrough Layer** (13 slides) → `pt_XX`
> - **Object Detection — One-stage** (Prof. Leal-Taixé, 99 slides) → `os_XX`
>
> Ye notes **pehli dafa seekhne** ke liye likhe hain: har topic par pehle **"Idea kya hai"** (simple samjhao), phir slides ke points. Sirf slides ka content.
> Diagrams `YOLO_OneStage_diagrams` folder mein hain — wo folder is file ke saath rakhein.

---

## 0. Background — 2 minute mein (pehle ye samjho)

- **Object detection** = image mein har object ka **box (x, y, w, h)** + **class** batana.
- **Two-stage detectors** (R-CNN, Fast/Faster R-CNN — Part 3): pehle **"kahan object ho sakta hai"** (proposals) nikalo, phir har proposal ko **classify + refine** karo. Accurate, lekin **slow**.
- **One-stage detectors** (YOLO, SSD, RetinaNet): **ek hi network, ek hi dafa** image dekh kar seedha saare boxes + classes de deta hai. **Bahut fast**.

| | One-stage | Two-stage |
|---|---|---|
| Steps | Image → features → **seedha** class + box (x,y,w,h) | Image → features → **proposals** → class + **refine** (Δx,Δy,Δw,Δh) |
| Speed | Fast (real-time) | Slow |
| Examples | YOLO, SSD, RetinaNet, CornerNet, CenterNet, ExtremeNet | R-CNN, Fast R-CNN, Faster R-CNN |

(os 1–10 isi ka recap hain: R-CNN, Fast R-CNN, RPN.)

---

# PART A — YOLO v1 (You Only Look Once)

## 1. Idea kya hai? (y1 2–3, os 11–13)

> **Simple:** Sliding window mein hum har jagah window chala kar poochte the "yahan object hai?" — bahut slow. YOLO kehta hai: **image ko ek dafa** CNN se guzaro, aur CNN **ek hi baar mein saare boxes aur unki probabilities** bata de. Isliye naam: **You Only Look Once**.

- Paper: Redmon, Divvala, Girshick, Farhadi — CVPR 2016
- Detection ko **regression problem** banaya: image → seedha **bounding box coordinates + class probabilities**
- **Single CNN predicts multiple bounding boxes and probabilities for those boxes**

![YOLO idea](YOLO_OneStage_diagrams/y1_03.png)

---

## 2. Grid ka concept (y1 4–9)

> **Simple:** Image ko **S × S grid** (khaane) mein baant do. Har object us khaane ki **zimmedari** hai jis mein us object ka **center** gira hai.

- **Image ko S × S grid cells** mein divide karo (example **S = 3**, asal implementation **S = 7**)
- **Har target object us cell ko assign** hota hai jis mein object ka **center** hai (e.g. car ka center cell 5 mein → cell 5 car ka zimmedar; person ka center cell 6 mein → cell 6)
- **Har grid cell B bounding boxes** predict karta hai (example B = 1, implementation **B = 2**)
- YOLO ko train kiya jata hai ke har cell ke predicted boxes **us cell ke assigned target ke jitna qareeb ho sake**

![Grid](YOLO_OneStage_diagrams/y1_04.png)
![Center assignment](YOLO_OneStage_diagrams/y1_06.png)
![B boxes](YOLO_OneStage_diagrams/y1_08.png)

---

## 3. Ek box kya predict karta hai? (y1 10–15)

Har box ke **5 numbers**:

| Value | Matlab |
|---|---|
| **x, y** | Box ka **center**, **grid cell ke top-left corner** ke relative (0–1 ke beech) |
| **w, h** | Box ki width/height **poori image** ke relative (**w = 1** matlab box ki width = image ki width) |
| **score (confidence)** | Model ko kitna yaqeen hai ke box mein **object hai** + box object par **kitna achha fit** hai |

![x y relative to cell](YOLO_OneStage_diagrams/y1_12.png)
![score](YOLO_OneStage_diagrams/y1_15.png)

---

## 4. Ek grid cell ka poora output (y1 16–21)

- Har cell: **B boxes × 5** (x, y, w, h, conf) **+ C class probabilities** (p1 … pC)
- **Cell output = (5 × B) + C**
- Pascal VOC: B = 2, C = 20 → **(5 × 2) + 20 = 30** numbers per cell
- **Class probabilities = Pr(Class_i | Object)** — "agar object hai, to kis class ka?"

![Cell output](YOLO_OneStage_diagrams/y1_18.png)

**Do important rules:**
- **Har grid cell sirf ek set of class probabilities** predict karta hai (B chahe kitne bhi hon) → ek cell = ek hi class
- Cell **multiple boxes (B > 1)** predict karta hai, lekin training mein **sirf ek box "responsible"** hota hai — wo jiska target ke saath **sab se zyada IoU** ho. Isse har box predictor **specialize** ho jata hai (kuch sizes/aspect ratios mein behtar) → recall improve

![Responsible box](YOLO_OneStage_diagrams/y1_20.png)

---

## 5. Architecture (y1 22–33)

- Poora output ek tensor: **S × S × ((5 × B) + C)** → S = 7: **7 × 7 × 30**

![Output tensor](YOLO_OneStage_diagrams/y1_24.png)

- Backbone **GoogLeNet se inspired** (inception ki jagah **1×1 conv + 3×3 conv**)
- Pehle **ImageNet par 224 × 224** par classification ke liye train (ImageNet class probabilities)
- Phir detection ke liye: **4 conv layers + 2 fully connected layers** add → output **S × S × (5B + C)**
- Detection ke liye input resolution **224 × 224 → 448 × 448** (fine detail ke liye)

![Architecture](YOLO_OneStage_diagrams/y1_31.png)

---

## 6. YOLO Loss (y1 34–51)

> **Simple:** Loss ke **3 hisse** hain — box ki jagah sahi hai? (localization), object hai ya nahi (confidence), class sahi hai? (classification). Sab **squared errors** hain.

![3 losses](YOLO_OneStage_diagrams/y1_37.png)

### (a) Localization Loss
- Center: **(x_i − x̂_i)² + (y_i − ŷ_i)²**
- Size: **(√w_i − √ŵ_i)² + (√h_i − √ĥ_i)²**
- **√ kyun?** Width mein 0.1 ki galti **chhote box** ke liye badi baat hai, bade box ke liye chhoti. Seedha (w − ŵ)² dono ko barabar saza deta. **Square root** lene se chhote boxes ki galti par **zyada loss** aata hai.

![sqrt reason](YOLO_OneStage_diagrams/y1_42.png)

### (b) Confidence Loss
- Object wale box: **(C_i − Ĉ_i)²**; jahan object nahi: **λ_noobj (C_i − Ĉ_i)²**
- **Target confidence = Pr(Object) × IoU(pred, truth)**
  - Cell mein object nahi → target **0**
  - Object hai → target = **predicted box aur GT ka IoU**

### (c) Classification Loss
- **Σ (p_i(c) − p̂_i(c))²** — sirf un cells ke liye jahan object hai

### Poora loss

$$
\lambda_{coord}\sum_{i=0}^{S^2}\sum_{j=0}^{B}\mathbb{1}^{obj}_{ij}\big[(x_i-\hat x_i)^2+(y_i-\hat y_i)^2\big]
+\lambda_{coord}\sum\sum\mathbb{1}^{obj}_{ij}\big[(\sqrt{w_i}-\sqrt{\hat w_i})^2+(\sqrt{h_i}-\sqrt{\hat h_i})^2\big]
$$
$$
+\sum\sum\mathbb{1}^{obj}_{ij}(C_i-\hat C_i)^2
+\lambda_{noobj}\sum\sum\mathbb{1}^{noobj}_{ij}(C_i-\hat C_i)^2
+\sum_{i=0}^{S^2}\mathbb{1}^{obj}_{i}\sum_{c}(p_i(c)-\hat p_i(c))^2
$$

- **𝟙^obj_ij** = 1 agar cell i ka box j us object ka **responsible** hai
- **λ_coord = 5** (box ki galti ko zyada weight)
- **λ_noobj = 0.5** (zyada tar cells khali hote hain; unka loss kam karo warna wo training ko dominate kar dein)

![Full loss](YOLO_OneStage_diagrams/y1_46.png)
![Confidence target](YOLO_OneStage_diagrams/y1_49.png)

### Test time par final score
- **Pr(Class_i | Object) × Pr(Object) × IoU = Pr(Class_i) × IoU** → class-specific confidence (e.g. car: 0.8, person: 0.92)

![Final score](YOLO_OneStage_diagrams/y1_51.png)

---

## 7. Targets + Training (y1 52–64)

**Targets kaise banate hain:**
- Cell size: **cell.pixels.w = W/S**, **cell.pixels.h = H/S**
- **x_offset = (x % cell.pixels.w) / cell.pixels.w**, **y_offset = (y % cell.pixels.h) / cell.pixels.h** (center cell ke andar kahan)
- **h = h/H, w = w/W** (image ke relative)
- Confidence target: object wale cells mein **IoU**, baaqi **0**
- Class target: **one-hot** (e.g. [0, 1] ya [1, 0])

**Training summary:**
1. Network ko **ImageNet par 224×224** par pretrain
2. Backbone mein **YOLO layers add**, classification-specific layers hatao
3. Target box coordinates ko **YOLO format** mein convert, sab targets **0–1 mein normalize**
4. YOLO loss = **localization + confidence + classification**
5. Detection network **448 × 448** resized images par train

![Training](YOLO_OneStage_diagrams/y1_63.png)

---

# PART B — YOLO v2 (YOLO9000: Better, Faster, Stronger)

## 8. Kyun v2? (y2 2–6)

> **Simple:** YOLO v1 **fast** tha (155 FPS) lekin **accuracy kam** (63.4 mAP) aur **localization kamzor**, khaas kar **chhote objects**. v2 ne kai chhote improvements jod kar **78.6 mAP** tak pahunchaya, speed barqarar rakhte hue.

| Method | mAP | FPS | # Boxes | Input |
|---|---|---|---|---|
| Faster R-CNN (VGG16) | 73.2 | 7 | ~6000 | ~1000×600 |
| Fast YOLO | 52.7 | **155** | 98 | 448×448 |
| YOLO (VGG16) | 66.4 | 21 | 98 | 448×448 |
| SSD300 | 74.3 | 46 | 8732 | 300×300 |
| SSD512 | 76.8 | 19 | 24564 | 512×512 |

- Authors: **Joseph Redmon, Ali Farhadi** (Redmon and Farhadi, CVPR 2017)

![v1 vs SSD vs Faster](YOLO_OneStage_diagrams/y2_02.png)

**Har modification ka asar (VOC2007 mAP):** YOLO **63.4** → batch norm 65.8 → hi-res classifier 69.5 → convolutional + anchor boxes 69.2 → new network 69.6 → dimension priors + location prediction 74.4 → passthrough 75.4 → multi-scale 76.8 → hi-res detector **78.6**

![Modifications](YOLO_OneStage_diagrams/y2_04.png)

---

## 9. Improvements ek ek karke

### (1) Batch Normalization (y2 7)
- **Saari conv layers** mein batch norm
- **mAP +2%**, overfitting se bachaya, **regularization effect → dropout hata diya**

![Batch norm](YOLO_OneStage_diagrams/y2_07.png)

### (2) High Resolution Classifier (y2 8–9)
- v1: classifier **224** par train, phir seedha detection **448** par → network ko achanak resolution badalna padta
- v2: 224 par train (160 epochs) → **448 par ImageNet par 10 epochs fine-tune** → phir detection fine-tune
- **mAP +4%**

![Hi-res classifier](YOLO_OneStage_diagrams/y2_09.png)

### (3) High Resolution Feature maps / Grid (y2 10–14)
- v1: **7 × 7** grid (input 448). v2: ek maxpool hata kar aur input **416** → **13 × 13** grid
- Zyada cells = chhote objects (jaise apple, coffee cup) ke centers alag alag cells mein → **behtar detection**

![7x7 vs 13x13](YOLO_OneStage_diagrams/y2_14.png)

---

## 10. Passthrough Layer (y2 15–17 + Passthrough deck)

> **Simple:** Gehri layers (13×13) mein **detail kho jati hai** — chhote objects ke liye pichhli **26×26** layer ki **fine detail** chahiye. Passthrough layer 26×26 feature map ko **tod kar** 13×13 ke size ka bana deti hai (**space → channels**) aur deep features ke saath **jod (concatenate)** deti hai.

**Kaise (step by step):**
1. 26 × 26 × C feature map lo (high resolution)
2. Har **2 × 2 block** ke 4 pixels ko **4 alag channels** mein daal do → size aadha, channels 4 guna: **26×26×C → 13×13×4C**
3. Isay deep **13 × 13 × C1** feature map ke saath **concatenate (channel-wise)** → **13 × 13 × (4C + C1)**

| Feature map | Spatial block | # blocks | Passthrough output |
|---|---|---|---|
| C × 4 × 4 | C × 2 × 2 | 4 | 4C × 2 × 2 |
| C × M × N | C × 2 × 2 | M/2 × N/2 | **4C × M/2 × N/2** |

- YOLO v2 mein: 26×26×512 → 13×13×**2048**, + 13×13×1024 → **13 × 13 × 3072** (2048 + 1024)
- **~1% mAP rise**

![Passthrough concat](YOLO_OneStage_diagrams/y2_17.png)
![Passthrough 4x4](YOLO_OneStage_diagrams/pt_07.png)
![Passthrough split](YOLO_OneStage_diagrams/pt_09.png)
![Passthrough summary](YOLO_OneStage_diagrams/pt_11.png)

Passthrough deck ka "Better" list (YOLOv2 ke improvements):
- Batch Normalization in all conv layers
- Fine-tune classification network on higher resolution images
- **Anchor boxes** (Faster R-CNN ke RPN jaise)
- **K-means clustering** se prior boxes
- x, y ko **grid cell ki location** ke relative predict
- **Fine-grained features** (passthrough) se **chhote objects** ka behtar localization — **26×26** wali layer chhote scale ke priors, **13×13** bade scale ke liye

![Better list](YOLO_OneStage_diagrams/pt_02.png)
![Two scales](YOLO_OneStage_diagrams/pt_03.png)

---

## 11. Problem with bounding boxes → Fully Convolutional (y2 18–24)

- v1: **7 × 7 × 2 = 98 boxes** (Faster R-CNN ~6000, SSD 8732–24564 ke muqable bahut kam → recall kam)
- 13 × 13 grid: **13 × 13 × 2 = 338**
- Grid **50 × 50** kar dein? → v1 ke **FC layers** (7×7×1024 → flatten 50176 → 4096 → 1470) mein **millions of parameters** aur barh jayenge → **Not Feasible**
- **Masla FC layers mein hai**

![FC problem](YOLO_OneStage_diagrams/y2_21.png)

**Solution: Fully Convolutional Network**
- **Last 2 FC layers hata di**
- Parameters ki ginti **negligible** — kernel size fixed hai, grid kitna bhi bada ho
- **YOLO-v2 ek fully convolutional network** hai

---

## 12. Ek cell = ek class ka masla (y2 25–27)

- v1 mein **1 class per grid cell** → max **49 objects** (7×7); 13×13 par **169**
- **Solution: class prediction per box** (har box ki apni class probabilities)

![1 class per cell](YOLO_OneStage_diagrams/y2_25.png)

---

## 13. Anchor Boxes (y2 28–35)

> **Simple:** Box ki shape **zero se** guess karna mushkil hai (insaan lamba, bus chauri). Isliye kuch **pehle se tay shapes (anchors)** rakho, aur network sirf ye seekhe ke **anchor ko kitna adjust** karna hai.

**Reason for poor localization (v1):**
- Boxes **grid cell ke relative** learn hote hain
- Objects **alag shapes** ke hote hain (e.g. bus wide, insaan tall — dono ka center ek hi cell mein)
- **Bounding box regression mushkil** → **Solution: Anchor boxes**

![Poor localization](YOLO_OneStage_diagrams/y2_29.png)

**Anchor boxes:**
- **Predefined shapes** ka set; bounding boxes **in anchors ke relative**
- Faster R-CNN har location par **9 anchors** (3 scales × 3 aspect ratios 2:1, 1:1, 1:2)

![Anchors](YOLO_OneStage_diagrams/y2_30.png)

- YOLO ne anchors apnaye: **mAP 0.3% kam (69.5 → 69.2)**, lekin **recall 81% → 88%**
- Recall barhna = model ke paas **improve karne ki gunjaish** hai
- mAP kaise barhayein? → **anchors dataset ke hisaab se chuno**

### Anchor boxes — K-means Clustering (y2 33–35)
- Predefined ki jagah **dataset se shapes** chuno: **K-means** se objects ki **average shapes aur locations**
- Pascal VOC aur COCO par → **5 boxes select**
- Faster R-CNN **9** anchors, YOLO-v2 **5** → computation **almost aadhi**

| Box Generation | # | Avg IoU |
|---|---|---|
| Cluster SSE | 5 | 58.7 |
| **Cluster IoU** | **5** | **61.0** |
| Anchor Boxes (hand-picked) | 9 | 60.9 |
| Cluster IoU | 9 | 67.2 |

→ **5 cluster anchors (61.0) ≈ 9 hand-picked (60.9)** — kam anchors, same quality.

![K-means](YOLO_OneStage_diagrams/y2_35.png)

---

## 14. Constrained (Direct Location) Predictions (y2 36–43)

> **Simple:** v1 output par **koi limit nahi** thi (−∞ se +∞), jabke target 0–1 mein tha → loss bahut bada, training unstable. v2 output ko **sigmoid** se **bandh** deta hai taa ke box ka center **apne hi cell ke andar** rahe.

**Problem:**
- v1 final layer mein **linear activation** (regression) → predictions **[−∞, +∞]**
- Targets grid cell ke relative **[0, 1]** → **Loss very high**, **unstable training**
- Faster R-CNN mein offsets **anchor ke relative**: x = (t_x · w_a) − x_a, y = (t_y · h_a) − y_a → shuru ke iterations mein box **image mein kahin bhi** chala jata → instability
- **Solution: constrain the predictions** + **grid based** location prediction

![Problem](YOLO_OneStage_diagrams/y2_37.png)

**Constrained predictions:**
- Location par **logistic (sigmoid)**: **σ(t_x), σ(t_y)** → range **[0, 1]**
- Width/height par **exponential**: **e^{t_w}, e^{t_h}** → range **[0, +∞]**

![Constrained](YOLO_OneStage_diagrams/y2_38.png)

**Final formulas:**
- **C_x, C_y** = cell ki position (image ke top-left se)
- **P_w, P_h** = anchor ki width, height
- Network predictions: **t_x, t_y, t_w, t_h, t_o**

$$ b_x = \sigma(t_x) + c_x \qquad b_y = \sigma(t_y) + c_y $$
$$ b_w = p_w\, e^{t_w} \qquad b_h = p_h\, e^{t_h} $$
$$ Pr(object) \times IOU(b, object) = \sigma(t_o) $$

- **t_o** = objectness score; **class probabilities har box ke liye**

![Formulas](YOLO_OneStage_diagrams/y2_42.png)

---

## 15. Output (y2 43–45)

- Har grid cell: **5 boxes**; har box: **(t_x, t_y, t_w, t_h, t_o) + 20 class probabilities**
- Per cell: **5 × (5 + 20) = 125** (Pascal VOC)
- Total: **13 × 13 × 125**
- v1: 7×7×30 → v2: 13×13×125 → **5% mAP rise**

![Per cell](YOLO_OneStage_diagrams/y2_43.png)
![Output size](YOLO_OneStage_diagrams/y2_45.png)

---

## 16. Targets + Loss (y2 46–62)

**Targets:**
- **Anchor** = GT box ke saath **highest IoU** wala anchor
- **Grid cell** = jahan object ka **center** gira
- x, y targets **grid cell** ke relative; w, h targets **anchor** ke relative
- Objectness target: object wale cells **1**, baaqi **0**
- Class target: **one-hot vector**

**Loss** (har grid cell **W×H = 13×13** aur har anchor **A** par):

$$
loss_t=\sum_{i=0}^{W}\sum_{j=0}^{H}\sum_{k=0}^{A}
\mathbb{1}_{MaxIOU<Thresh}\lambda_{noobj}(-b^o_{ijk})^2
+\mathbb{1}_{t<12800}\lambda_{prior}\sum_{r\in(x,y,w,h)}(prior^r_k-b^r_{ijk})^2
$$
$$
+\mathbb{1}^{truth}_k\Big(\lambda_{coord}\sum_{r\in(x,y,w,h)}(truth^r-b^r_{ijk})^2
+\lambda_{obj}(IOU^k_{truth}-b^o_{ijk})^2
+\lambda_{class}\sum_{c=1}^{C}(truth^c-b^c_{ijk})^2\Big)
$$

Har term ka matlab:
1. **No-object loss:** jis box ka kisi GT se max IoU threshold se kam → sirf **objectness** ko 0 ki taraf
2. **Anchor–prediction alignment:** predictions ko **anchor shapes ke qareeb** rakho — sirf **pehle 12,800 iterations** (shuru mein stable karne ke liye)
3. **Coordinate loss:** responsible box ka x,y,w,h vs truth
4. **Objectness loss:** objectness ko **IoU** ke barabar
5. **Class loss:** squared error (v1 jaisa); "truth" = ground truth targets

![Loss](YOLO_OneStage_diagrams/y2_48.png)

---

## 17. Multi-Scale Training + Results (y2 53–56)

- YOLO-v2 **fully convolutional** → **koi bhi image resolution** le sakta hai
- Resolution **32 ka multiple** (network 32 se downsample karta hai)
- Scales **{288, 320, …, 608}**; **har 10 batches** par random scale → **data augmentation** jaisa
- **Kam resolution = kam accuracy lekin tez**: **288×288 → 69 mAP, 90 FPS**; **544×544 → 78.6 mAP, 40 FPS**
- Apni zaroorat ke hisaab se resolution chuno

![Multi-scale](YOLO_OneStage_diagrams/y2_54.png)
![VOC accuracy](YOLO_OneStage_diagrams/y2_55.png)

- **COCO:** YOLOv2 — AP 21.6 (0.5:0.95), **44.0 (@0.5)**, 19.2 (@0.75); SSD512 sab se upar (26.8 / 46.5 / 27.8)

---

## 18. Darknet-19 Backbone (y2 5, 57–58)

> **Simple:** "Faster" wala hissa — VGG-16 bahut heavy tha; Darknet-19 halka aur tez backbone hai.

| Backbone | Top-1 | Top-5 | FLOPs | GPU Speed |
|---|---|---|---|---|
| VGG-16 | 70.5 | 90.0 | 30.95 Bn | 100 FPS |
| Extraction (YOLOv1) | 72.5 | 90.8 | 8.52 Bn | 180 FPS |
| ResNet50 | **75.3** | **92.2** | 7.66 Bn | 90 FPS |
| **Darknet-19** | 74.0 | 91.8 | **5.58 Bn** | **200 FPS** |

- **19 conv layers + 5 maxpool**, zyada tar **3×3** + beech mein **1×1**; end mein **global avgpool + softmax** (1000)
- YOLO-v2 ke liye: classification layers hata kar **3×3 conv** + **passthrough** + **1×1 conv** → classes + boundary boxes

![Darknet-19](YOLO_OneStage_diagrams/y2_57.png)
![Darknet for v2](YOLO_OneStage_diagrams/y2_58.png)

---

## 19. YOLO9000 — "Stronger" (y2 59–73)

> **Simple:** Detection datasets mein **kam classes** hain (COCO 80), classification datasets mein **bahut** (ImageNet 22k). YOLO9000 dono ko **jod kar 9000+ classes** detect karta hai.

| Dataset | COCO 2017 | Pascal VOC (07+12) |
|---|---|---|
| Categories | 80 | 20 |
| Training pictures | 117,264 | 16,551 |
| Testing pictures | 5,000 | 4,952 |
| Total boxes | 902,435 | 52,090 |
| Boxes / image | 7.4 | 2.4 |

**Masla — inhein combine kaise karein?**
- **COCO:** 100k images, **80 classes**, **detection labels**, **coarse** labels (dog, cat)
- **ImageNet:** 14 million images, **22k classes**, sirf **classification** labels, **finer** labels (Norfolk terrier, Siberian husky…)
- Ek simple softmax kaam nahi karega ("dog" aur "terrier" mutually exclusive nahi)

**Solution: WordTree** — labels ka **hierarchy (tree)**: physical object → animal → mammal → dog → hunting dog → terrier → Norfolk terrier

![WordTree](YOLO_OneStage_diagrams/y2_64.png)

- **Conditional probabilities** — har node par apne siblings mein **softmax**:

$$ Pr(\text{Norfolk terrier}) = Pr(\text{Norfolk terrier}|\text{terrier}) \times Pr(\text{terrier}|\text{hunting dog}) \times \dots \times Pr(\text{mammal}|\text{animal}) \times Pr(\text{animal}|\text{physical object}) $$

- **Darknet-19 on WordTree1k:** **1369 classes**, Top-1 **71.9%**, Top-5 **90.4%**
- Prediction: tree mein upar se neeche chalo, jab tak probability threshold se upar rahe (e.g. dog 0.9 → hunting dog → …)

![Conditional probability](YOLO_OneStage_diagrams/y2_66.png)
![WordTree1k softmax](YOLO_OneStage_diagrams/y2_67.png)
![Tree threshold](YOLO_OneStage_diagrams/y2_68.png)

**YOLO9000 Training:**
- ImageNet ke **top-9000 labels** + **COCO labels** hierarchy mein → **WordTree with 9418 labels**
- Sirf kuch categories ke paas bounding boxes
- **3 anchor boxes per grid cell**
- **Detection image** (COCO) → **detection + classification error** backprop; **classification image** (ImageNet) → sirf **classification error**

![YOLO9000 training](YOLO_OneStage_diagrams/y2_70.png)

**Results:**
- **19.7 mAP over 9000 classes**
- **16 mAP** un objects par jo **COCO mein nahi**
- Best: **animals** (red panda 50.7, tiger 61.0, armadillo 61.7); Worst: **apparel** (sunglasses 0.0, swimming trunks 0.0)

![YOLO9000 results](YOLO_OneStage_diagrams/y2_72.png)

---

# PART C — One-stage Detectors (Leal-Taixé deck)

## 20. YOLO — lecture ki nazar se (os 11–16)

- Sliding window ko efficient banao: window sirf **kuch locations** par → image ko **grid** mein baanto
- Har cell ke **center par ek box** = us object ka **initial guess**
- **Image se seedha box coordinates ka regression**
- **YOLOv2 anchors:** (7 × 7 × C) feature map → har grid location par **n boxes** (green = anchors, blue = predictions) → **3×3 conv** → **(7 × 7 × (25 × n))**, Faster R-CNN ke RPN jaisa
- **25 = 20 class prediction + 4 anchor-relative box regression + 1 object/non-object**

![YOLOv2 anchors lecture](YOLO_OneStage_diagrams/os_14.png)
![25 x n](YOLO_OneStage_diagrams/os_16.png)

## 21. SSD: Single Shot MultiBox Detector (os 17–18)  [Liu et al., ECCV 2016]

> **Simple:** YOLO sirf **last** feature map se predict karta hai. SSD **alag alag layers (alag scales)** se predict karta hai — bade feature maps chhote objects ke liye, chhote maps bade objects ke liye.

- **SSD predicts at different scales** — VGG-16 ke baad **sirf kuch extra layers!**

![SSD](YOLO_OneStage_diagrams/os_17.png)

| YOLO and SSD — PROS | CONS |
|---|---|
| **Very fast** | Performance **two-stage jitni achhi nahi** |
| **End-to-end trainable, fully convolutional** | **Chhote objects** mein mushkil |
| SSD YOLO se **zyada objects** detect karta hai | |

## 22. One-stage ka asal masla: Class Imbalance (os 19–20)

> **Simple:** Image mein objects thode, khali background bahut. One-stage detector **~100k locations** dekhta hai — zyada tar **aasaan background**. Ye "aasaan negatives" itne zyada hain ke training inhi mein lag jati hai.

- **Two-stage:** classifier sirf **"interesting" foreground regions (~1–2k proposals)** par → zyada tar background pehle hi filter; **foreground/background balance manageable**; classifier **rich information** wale proposals par focus
- **One-stage:** **~100k locations** densely → **foreground-background imbalance**
  - **Many negative examples, no useful signal**; **few positive examples, rich information**
  - **Hard negative mining** useful hai lekin **kafi nahi**

![Imbalance](YOLO_OneStage_diagrams/os_20.png)

## 23. RetinaNet + Focal Loss (os 21–27)  [Lin et al., ICCV 2017]

> **Simple:** Loss function badlo taa ke **aasaan examples ka loss bahut kam** ho jaye aur network **mushkil examples** par dhyan de.

**Cross-entropy ka masla:**
- Very hard example → loss **2.5**; well-classified (easy) → loss **0.1**
- **100 hard × 2.5 = 250** vs **100,000 easy × 0.1 = 10,000** → **easy examples loss par haavi!**

![CE problem](YOLO_OneStage_diagrams/os_21.png)

**Focal loss:**

$$ CE(p_t) = -\log(p_t) \qquad FL(p_t) = -(1 - p_t)^{\gamma}\log(p_t) $$

- **(1 − p_t)^γ** = "modulating factor": example aasaan (p_t → 1) → factor → 0 → loss bahut kam
- **γ = 0** → bilkul **cross-entropy**
- γ barhne se **easy examples down-weight**
- Example: **γ = 2, p_t = 0.9** → (1 − 0.9)² = 0.01 → **FL, CE se 100 guna kam**

![Focal loss](YOLO_OneStage_diagrams/os_24.png)

**RetinaNet ingredients:**
- **Focal loss**
- Powerful feature extraction: **ResNet**
- **Multi-scale prediction**
- **9 anchors per level**, har ek ka classification + regression target
- Result: COCO par speed/accuracy mein **YOLOv2, SSD, FPN** se behtar (RetinaNet-101-800: **37.8 AP**); YOLOv3 tez lekin kam AP

![RetinaNet results](YOLO_OneStage_diagrams/os_27.png)

---

## 24. Point-based Detectors — anchors se chhutkara (os 28–39)

> **Simple:** Anchors (pehle se tay boxes) ki jagah object ko **kuch khaas points** se represent karo — corners, center, ya extreme points — aur network un points ki **heatmaps** predict kare.

### CornerNet [Law and Deng, ECCV 2018]
- Box = **2 points: top-left + bottom-right corners**

![CornerNet idea](YOLO_OneStage_diagrams/os_29.png)

- Output:
  1. **Har corner type ke liye probability map (heatmap)**
  2. **Embedding** — kaunsa top-left kis bottom-right ke saath jaata hai (match karne ke liye)
  3. **Class**

![CornerNet outputs](YOLO_OneStage_diagrams/os_30.png)

- **Hourglass network** (Newell et al., pose estimation 2016); corners **lower resolution** par predict, phir **offset** regress (box correction)
- **Corner pooling:** corner aksar object ke **bahar** hota hai (wahan koi feature nahi) → feature map mein **right/neeche ki taraf max** le kar corner par jama karo

![Corner pooling](YOLO_OneStage_diagrams/os_32.png)

- **Problem:** bahut saare **galat boxes** (khaas kar chhote) → **too many False Positives**
- Hypothesis: network sirf **boundaries** dekhe to box ki **class** samajhna mushkil

### CenterNet [Duan et al., ICCV 2019]
- Idea: object ke **center** par focus karo class samajhne ke liye
- **Corners ko proposals** ki tarah use karo, aur **center** se class **verify** + outliers filter

![CenterNet](YOLO_OneStage_diagrams/os_34.png)

### ExtremeNet [Zhou et al., CVPR 2019]
- Corner representation achhi kyun nahi? Corner aksar **object par nahi hota** (e.g. giraffe ka top-left khaali aasmaan) → CNN ke liye predict karna mushkil
- **Extreme points** use karo: **sab se upar, neeche, left, right** points (ye hamesha object par hote hain) + **center**

![Corner not on object](YOLO_OneStage_diagrams/os_36.png)
![Extreme points](YOLO_OneStage_diagrams/os_37.png)

- 4 extreme heatmaps + center heatmap → peaks combine → geometric center ka score check: **low → reject, high → accept**
- **Box ke liye embeddings predict karne ki zaroorat nahi**
- Extreme points annotation mein bhi common (extreme clicking, ICCV 2017; Deep extreme cut, CVPR 2018)

![ExtremeNet pipeline](YOLO_OneStage_diagrams/os_38.png)

---

## 25. Detection Evaluation (os 40–56) — recap + naya example

- **Precision = TP / (TP + FP)** = jo boxes detect kiye un mein se **achhe** — *kitni sahi predictions*
- **Recall = TP / (TP + FN)** = saare GT boxes mein se kitne **achhe detect** hue — *kitne positives dhoonde*
- **Positive kya hai?** IoU **> 0.5** → positive match (dataset par depend: **0.5 ya 0.7**)
- **mAP:** har image + class ke liye boxes ko confidence se rank karo; **IoU > 0.5** par GT se assign; **har GT sirf ek predicted box** se match; har class ka AP; sab classes ka mean = **mAP**

**Example: 12 predictions, 6 true boxes image mein**

| Rank | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T/F | T | T | F | T | F | F | T | F | T | T | F | F |
| Precision | 1.0 | 1.0 | 0.67 | 0.75 | 0.6 | 0.5 | 0.57 | 0.5 | 0.56 | 0.6 | 0.55 | 0.5 |
| Recall | 0.17 | 0.33 | 0.33 | 0.5 | 0.5 | 0.5 | 0.67 | 0.67 | 0.83 | 1.0 | 1.0 | 1.0 |

(Rank k par: Precision = ab tak ke T / k; Recall = ab tak ke T / 6)

- Precision vs Recall plot karo → **AP = curve ke neeche ka area (filled)**

![AP area](YOLO_OneStage_diagrams/os_56.png)

## 26. NMS — recap + problem (os 57–66)

- CNN bahut saare boxes deta hai → **sab se confident** rakho → doosra, teesra confident (agar pehle se overlap nahi) → **region 4 ka region 1 se overlap threshold se zyada → remove** → baaqi black bhi remove; **region 8** kisi green (confirmed) se overlap nahi karta → **keep** → aakhir mein **4 confirmed boxes**

![NMS](YOLO_OneStage_diagrams/os_62.png)

**Problem — bahut zyada overlapping objects:** do asli objects ke boxes ka IoU 0.5 / 0.49
- **NMS threshold 0.4** → dono hat gaye → **False Negative**
- **NMS threshold 0.6** → dono reh gaye → (extra duplicate ke saath) **False Positive**

![NMS 0.4](YOLO_OneStage_diagrams/os_65.png)
![NMS 0.6](YOLO_OneStage_diagrams/os_66.png)

---

## 27. Detection beyond 2D boxes — Human Pose Estimation (os 67–96)

> **Simple:** Box ki jagah **points** predict karo: 3D box (center + orientation + width + height + depth), **face landmarks**, ya insaan ke **body joints** (pose).

![As points](YOLO_OneStage_diagrams/os_68.png)

### Task
- RGB image se har joint ke **2D (x, y)** coordinates
- **17 joints** (COCO): left/right ankle, knee, etc.
- Mushkil kyun: **occlusions, clothing, extreme poses, viewpoint changes**

![Pose task](YOLO_OneStage_diagrams/os_69.png)

### Approach 1: Direct regression (DeepPose, Toshev & Szegedy, CVPR 2014)
- Image 221×221×3 → CNN → feature map 13×13×192 → FC → **17 × 2** (har joint ka x, y)

![Direct regression](YOLO_OneStage_diagrams/os_72.png)

### Approach 2: Heatmap prediction (Tompson et al., NeurIPS 2014)
- Regression ki jagah **har joint ke liye ek poori heatmap image** — jahan joint hai wahan bright
- **Powerful:** har location par **confidence** predict karna, ek exact value regress karne se **aasaan**
- **GT heatmap** = joint position par **2D Gaussian** (e.g. variance 1.5 pixels)
- **Loss: MSE** (predicted vs GT heatmap)

![Heatmaps](YOLO_OneStage_diagrams/os_73.png)
![GT gaussian](YOLO_OneStage_diagrams/os_75.png)

### Structure ka faida
- Body parts **linked**, **symmetries**, **joint limits** (elbow peeche nahi mudti), **physical connectivity** (elbow–wrist)
- **Graphical models** se **kai logon** ka pose (DeepCut, CVPR 2016): CNN se saare joint detections → **joint type + person ID** se cluster → final predictions
- Alternative: **1. Object detection + 2. Pose estimation** (pehle har insaan ka box, phir uska pose)

![All detections](YOLO_OneStage_diagrams/os_77.png)
![Final multi-person](YOLO_OneStage_diagrams/os_79.png)

### Stacked Hourglass (Newell et al., ECCV 2016)
- Baar baar **bottom-up (high → low res)** aur **top-down (low → high res)** processing
- **Hourglass / U-Net / Autoencoder:** pehle resolution kam, phir wapas upsample
  - **Encoder:** normal conv filters + pooling; **Decoder:** upsampling (e.g. interpolation) + conv filters (backprop se learned, upsampling ko **refine** karte hain)
- **Residual connections** har resolution par **spatial knowledge preserve** karte hain

![Stacked hourglass](YOLO_OneStage_diagrams/os_81.png)
![Residual high-low-high](YOLO_OneStage_diagrams/os_88.png)

- Pehla hourglass **prediction** banata hai, agle **refine** karte hain → **final prediction**
- **Intermediate supervision:** har hourglass ke baad prediction par **loss** compute; prediction **1×1 convs** se wapas network mein jodi jati hai

![Refine](YOLO_OneStage_diagrams/os_90.png)
![Intermediate supervision](YOLO_OneStage_diagrams/os_91.png)

- **OpenPose** (Cao et al., TPAMI 2019) — use karne wala code: github.com/CMU-Perceptual-Computing-Lab/openpose
- Interesting read: Huang et al., "Speed/accuracy trade-offs for modern convolutional object detectors", CVPR 2017

---

# QUICK REVISION — Exam ke liye

| Concept | Ek line |
|---|---|
| YOLO idea | Ek CNN, ek pass → saare boxes + class probs (detection = regression) |
| Grid | **S×S** (S=7); object ka **center** jis cell mein, wo cell zimmedar |
| Box values | x,y (cell ke relative), w,h (image ke relative), confidence |
| Cell output | **5B + C** = 5×2 + 20 = **30**; tensor **7×7×30** |
| Responsible box | Cell ke B boxes mein se **highest IoU** wala |
| v1 limitation | **1 class per cell** (max 49 objects), 98 boxes, FC layers |
| v1 loss | Localization (√w, √h) + confidence + classification; **λ_coord=5, λ_noobj=0.5** |
| Confidence target | **Pr(Object) × IoU**; test score = Pr(Class_i) × IoU |
| v1 training | ImageNet 224 → add 4 conv + 2 FC → 448 detection |
| v2 improvements | BN (+2%), hi-res classifier (+4%), 13×13, anchors, k-means, sigmoid offsets, passthrough (+1%), multi-scale → **63.4 → 78.6** |
| Passthrough | 26×26×C → **13×13×4C** (2×2 blocks → channels) + concat → 13×13×3072 |
| Anchors | Recall 81 → **88%**, mAP 69.5 → 69.2; **k-means 5 anchors** (IoU 61.0 ≈ 9 hand-picked 60.9) |
| v2 box | **b_x=σ(t_x)+c_x, b_y=σ(t_y)+c_y, b_w=p_w e^{t_w}, b_h=p_h e^{t_h}**, σ(t_o)=Pr(obj)×IoU |
| v2 output | 5×(5+20)=**125** per cell, **13×13×125**, fully convolutional |
| v2 loss extra | Prior alignment only **t < 12800**; no-obj if max IoU < thresh |
| Multi-scale | {288…608}, multiple of 32, every 10 batches; 288 → 69 mAP 90 FPS; 544 → 78.6 mAP 40 FPS |
| Darknet-19 | **5.58 Bn FLOPs, 200 FPS**, 74.0 top-1 |
| YOLO9000 | COCO + ImageNet via **WordTree (9418 labels)**, conditional probs, 19.7 mAP on 9000 classes |
| SSD | Multi-scale predictions, few extra layers; fast, small objects weak |
| Imbalance | ~100k locations, easy negatives dominate (100×2.5=250 vs 100000×0.1=10000) |
| Focal loss | **FL = −(1−p_t)^γ log p_t**; γ=0 → CE; γ=2, p_t=0.9 → **100× kam** |
| RetinaNet | Focal loss + ResNet + multi-scale + 9 anchors/level |
| CornerNet | Top-left + bottom-right heatmaps + **embeddings** + corner pooling; many FPs |
| CenterNet | Corners = proposals, **center** verifies class |
| ExtremeNet | 4 **extreme points** + center; no embeddings |
| NMS issue | Overlapping objects: threshold 0.4 → FN, 0.6 → FP |
| Pose | 17 joints; direct regression (17×2) vs **heatmaps** (Gaussian GT, MSE); stacked hourglass + intermediate supervision |
