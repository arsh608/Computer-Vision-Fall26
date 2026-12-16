# Computer Vision — Part 2: Object Detection Intro + R-CNN, IoU, NMS, mAP — Complete Notes

> Do slide decks ek saath:
> - **"Object detection" — Introduction** (Prof. Leal-Taixé, CV3DST, 38 slides) → `odi_XXX`
> - **"Two Stage Object Detector" — Selective Search, RCNN, IoU, NMS, mAP** (105 slides, video screenshots) → `tsd_XXX`
>
> Sirf slides ka content hai. Diagrams `Detection_diagrams` folder mein hain — wo folder is file ke saath hi rakhein.

---

# DECK 1 — OBJECT DETECTION: INTRODUCTION

## PART 1 — Task Definition (odi 2–3)

- **Object detection problem:** image mein object ko ek **bounding box** se dhoondna.
- Bounding box = **(x, y, w, h)**
  - **(x, y)** = box ka ek corner point
  - **w** = width, **h** = height
- Poora task: **Bounding box (x, y, w, h) + class** (yaani box bhi aur ye bhi ke object kya hai).

![Task definition](Detection_diagrams/odi_002.png)

---

## PART 2 — A Bit of History: Traditional Methods (odi 4–21)

### Method 1: Template Matching + Sliding Window (slides 5–11)
- Ek **template** (jaise flamingo ki chhoti image) lo aur poori **image** par slide karo.
- **Har position par check karo ke image ke pixels aur template kitna correlate karte hain.**
  - Galat jagah → **LOW correlation**
  - Sahi jagah (flamingo par) → **HIGH correlation**

![Template matching](Detection_diagrams/odi_005.png)
![Low correlation](Detection_diagrams/odi_009.png)
![High correlation](Detection_diagrams/odi_008.png)

**Problems of template matching + sliding window:**
1. **Occlusions:** humein **POORA (WHOLE) object** dikhna chahiye — agar object ka kuch hissa chhupa ho to match fail
2. Ye **ek given instance** detect karta hai, **class of objects nahi** (e.g. ek khaas chair ka template doosri chairs nahi pakdega)
   - **Appearance and shape changes** (alag dikhne wali chairs)
   - **Pose changes** (same chair alag angle se)
3. Objects ki **position, scale aur aspect ratio unknown** hote hain → sliding window se search space **inefficiently** search hota hai

![Problems](Detection_diagrams/odi_010.png)

### Method 2: Feature Extraction + Classification (slide 12+)

#### Viola-Jones Detector (slides 13–16) [Viola and Jones, CVPR 2001]
- **Multiple weak learners** seekh kar ek **strong classifier** banana
- Yaani **bahut saare chhote decisions** lo aur unhein **combine** karke **strong final decision** banao
- **Haar features** — black/white rectangles wale patterns jo face par lagte hain (e.g. aankhon ki line darker, naak ki line lighter)

![Haar features](Detection_diagrams/odi_014.png)

**Steps:**
- **Step 1:** Apne **Haar-like features** select karo
- **Step 2:** **Integral image** — features ka **fast evaluation**
  - Check kar sakte hain image ke kaunse hisse mere feature (template) ke saath **sab se zyada cross-correlation** rakhte hain
- **Step 3:** **AdaBoost** se weak learners dhoondo
  - Test time par **saari image locations ke liye saare features evaluate nahi kar sakte**
  - **Weak learners ka best set** seekho
  - **Final classifier = saare weak learners ka linear combination**

![Viola-Jones faces](Detection_diagrams/odi_016.png)

#### Histogram of Oriented Gradients (HOG) (slides 17–20) [Dalal and Triggs, CVPR 2005]
- **Training samples ki average gradient image** → **gradients shape information** dete hain. Chalo ek descriptor banayein jo isay exploit kare.
- **Gradient:** blue arrows gradient dikhate hain, yaani **image ki greatest change ki direction**.

![HOG gradient](Detection_diagrams/odi_017.png)

- **HOG descriptor → Histogram of oriented gradients:** **dense grids** mein gradients compute karo aur **gradient direction ke basis par histogram** banao.

![HOG descriptor](Detection_diagrams/odi_018.png)

**HOG steps:**
- **Step 1:** Training set chuno jin images mein wo **object hai** jo detect karna hai
- **Step 2:** Images ka set chuno jin mein wo **object NAHI** hai
- **Step 3:** **Dono sets par HOG features** extract karo
- **Step 4:** Dono sets par **SVM classifier train** karo jo bataye feature vector object ka hai ya nahi (**0/1 classification**)

- **HOG features weighted by positive SVM weights** — wo jo pedestrian object classifier ne use kiye.

![HOG + SVM](Detection_diagrams/odi_020.png)

#### Deformable Part Model (DPM) (slide 21) [Felzenszwalb et al., CVPR 2008]
- Ye bhi **HOG features** par based hai, lekin **body part detection** par → **different body poses ke liye zyada robust**.

![DPM](Detection_diagrams/odi_021.png)

---

## PART 3 — Towards General Object Detection (odi 22–25)

### What defines an object?
- Humein ek **generic, class-agnostic objectness measure** chahiye: **image region mein object hone ka kitna chance hai**
  - Green box = **very likely to be an object**
  - Blue box = **maybe it is an object**
- Is measure se kuch **candidate object proposals** ya **regions of interest (RoI)** milte hain jahan focus karna hai → phir un par **+ classifier** lagao.

![Objectness](Detection_diagrams/odi_023.png)
![RoI + classifier](Detection_diagrams/odi_024.png)

### Object proposal methods
- **Selective search:** van de Sande et al., ICCV 2011
- **Edge boxes:** Zitnick and Dollar, ECCV 2014

---

## PART 4 — Non-Maximum Suppression (NMS) (odi 26–34)

### Do we want all proposals?
- **Ek object ko bahut saare boxes explain karne ki koshish karte hain**
- Humein ek method chahiye jo sirf **"best" boxes** rakhe → **NMS**

![Many boxes](Detection_diagrams/odi_026.png)

### NMS Algorithm (slides 28, 30)

```
Algorithm 1 Non-Max Suppression
1:  procedure NMS(B, c)
2:     B_nms ← ∅
3:     for b_i ∈ B do                      ← Start with anchor box i
4:        discard ← False
5:        for b_j ∈ B do                   ← For another box j
6:           if same(b_i, b_j) > λ_nms then    ← If they overlap
7:              if score(c, b_j) > score(c, b_i) then
8:                 discard ← True          ← Discard box i if its score is lower than score of j
9:        if not discard then
10:          B_nms ← B_nms ∪ b_i
11:    return B_nms
```

- **Overlap** = abhi define karna hai (→ IoU)
- **Score** = task par depend karta hai
- **λ_nms** = overlap ka threshold

Simple words: har box i ke liye check karo — agar koi doosra box j us se **zyada overlap** karta hai (λ_nms se zyada) **aur j ka score zyada** hai, to box i **discard**. Jo bach jayein wo final.

![NMS algorithm](Detection_diagrams/odi_028.png)

### Region overlap: IoU (slide 29)
Overlap ko **Intersection over Union (IoU)** ya **Jaccard Index** se measure karte hain:

$$ J(A, B) = \frac{|A \cap B|}{|A \cup B|} $$

![IoU Jaccard](Detection_diagrams/odi_029.png)

### NMS: the problem (slides 31–33) [Hosang, Benenson and Schiele, 2015]
Score s(x) vs domain x ka graph: do peaks = **2 ground truth positions** (ek chhota peak, ek bada).

![NMS problem](Detection_diagrams/odi_031.png)

| Threshold | Kya hota hai | Result |
|---|---|---|
| **Narrow threshold** | Kam boxes suppress hote hain, doosre peak ke aas paas extra boxes bach jate hain | **False positives → Low Precision** |
| **Wider threshold** | Zyada boxes suppress → chhote peak wala sahi object bhi suppress | **False negative → Low Recall** (aur false positive bhi) |

![Narrow threshold](Detection_diagrams/odi_032.png)
![Wide threshold](Detection_diagrams/odi_033.png)

- **NMS test time par use hota hai. Zyada tar detection methods (Deep Learning wale bhi) NMS use karte hain!**

![NMS result](Detection_diagrams/odi_034.png)

---

## PART 5 — Learning-based Detectors: Types (odi 35–37)

**One-stage detectors:**
Image → **Feature extraction** → **Classification** (class score: cat, dog, person) + **Localization** (bounding box **(x, y, w, h)**)

**Two-stage detectors:**
Image → **Feature extraction** → **Extraction of object proposals** → **Classification** (class score) + **Localization** (**refine** bounding box **(Δx, Δy, Δw, Δh)**)

![Types of detectors](Detection_diagrams/odi_036.png)

| One-stage | Two-stage |
|---|---|
| **YOLO, SSD, RetinaNet** | **R-CNN, Fast R-CNN, Faster R-CNN** |
| **CenterNet, CornerNet, ExtremeNet** | **SPP-Net, R-FCN, FPN** |

**Farq yaad rakho:** one-stage seedha box (x,y,w,h) predict karta hai; two-stage pehle proposals nikalta hai, phir unhein **refine** (Δx, Δy, Δw, Δh) karta hai.

---
---

# DECK 2 — TWO STAGE OBJECT DETECTOR: SELECTIVE SEARCH, RCNN, IoU, NMS, mAP

## PART 6 — Selective Search (tsd 2–10)

Do steps:
1. **Segment image into regions**
2. **Merge similar regions to create larger regions**

### Step 1: Segment Image into regions (slides 2–3)
- Image ke pixels ko graph ki tarah dekh kar **chhote chhote regions** mein segment karo (over-segmentation — bahut saare rang-birange tukde).

![Segment pixels](Detection_diagrams/tsd_002.png)
![Segmented image](Detection_diagrams/tsd_003.png)

### Step 2: Merge Similar regions (slides 4–9)
Regions ko **4 similarities** ki base par merge karo:

| Similarity | Matlab |
|---|---|
| **Color Similarity** | Do regions ke colors kitne milte hain |
| **Texture Similarity** | Texture (pattern) kitna milta hai |
| **Size Similarity** | **Chhote regions pehle merge** hon: **1 − (size_A + size_B) / size_Image** |
| **Shape Similarity** | Regions kitne achhe se fit hote hain (e.g. **A aur B** milkar compact shape banayein, **C** door) |

![Color texture](Detection_diagrams/tsd_005.png)
![Size similarity](Detection_diagrams/tsd_006.png)
![Shape similarity](Detection_diagrams/tsd_007.png)

**Slide 8:** Har similarity ke alag **weights / combinations** (e.g. 0.25, 0.33, 0, 1) try kiye jate hain, aur **alag color spaces** (✓HSV, ✓Lab, GrayScale) — yaani alag strategies se **N baar** chalaya jata hai (diversification).

![Strategies](Detection_diagrams/tsd_008.png)

- Merge karte karte regions bade hote jate hain; har stage ke regions ke **bounding boxes = region proposals**.

![Proposals](Detection_diagrams/tsd_010.png)

---

## PART 7 — RCNN (tsd 11–40)

### Step A: Extract Region Proposals from the image
- **Selective Search** se region proposals

### Step B: Extract feature representation for each region proposal (slides 11–23)
- **AlexNet** ko pehle **ImageNet** par train karo (**ImageNet Classification Scores**)
- Phir last layer badal kar **Detection Dataset Classification Scores** (detection classes + **Background**)

![AlexNet ImageNet](Detection_diagrams/tsd_011.png)
![Detection dataset](Detection_diagrams/tsd_012.png)
![Selective Search regions to CNN](Detection_diagrams/tsd_013.png)

- Har proposal alag size ka hota hai (e.g. 340 × 496) → **227 × 227** mein **warp/resize** (context ke liye **P = 16** pixels padding)

![Resize 227](Detection_diagrams/tsd_014.png)

- Har proposal ko label dene ke liye **IoU** use hota hai:

$$ IoU = \frac{\text{Intersection Area}}{\text{Union Area}} $$

(e.g. ek proposal aur GT box ka **IoU = 0.42**)

![IoU](Detection_diagrams/tsd_015.png)
![IoU 0.42](Detection_diagrams/tsd_016.png)

- Green = GT boxes, red = saare selective search proposals; har proposal ko GT ke saath match karo

![GT vs proposals](Detection_diagrams/tsd_017.png)
![Matching](Detection_diagrams/tsd_018.png)

- Proposals ko 227×227 mein resize karke **Batch** bana kar AlexNet mein do

![Batch](Detection_diagrams/tsd_020.png)

- **Har object proposal ko us ground-truth instance se associate karo jis ke saath uska maximum IoU overlap ho**

![Associate max IoU](Detection_diagrams/tsd_022.png)

### Step C: Train a SVM for each class (slides 24–26)
- **Har class ke liye SVM** jo feature representation ko **positive ya negative** classify kare
- AlexNet ki **4096-dim fc** features → **Linear SVM for Class K**

**Ground Truth Labels — SVM vs Fine-tuning (FT):**

| | SVM | FT (CNN fine-tuning) |
|---|---|---|
| **Positive / Class K** | Sirf **Ground Truth Box** | Proposal boxes **IoU ≥ 0.5** with GT box of class K |
| **Negative / Background** | Proposal boxes **< 0.3 IoU** with **all instances** of that class | Proposal boxes **< 0.5 IoU** with all GT boxes |

![SVM labels](Detection_diagrams/tsd_025.png)
![SVM vs FT labels](Detection_diagrams/tsd_026.png)

### RCNN training — poora flow (slides 27–31)
1. **Train CNN on large classification dataset** (ImageNet)
2. **Fine tune CNN with resized proposals** on **classes of detection dataset + background class**
   - Class K label: proposals with **IoU ≥ 0.5** with GT boxes of that class
   - Class Background: **all remaining proposals**
3. **Train a binary classifier (SVM) for each class** on the **fc layer representation** of proposals
   - Positive for class K: **GT boxes** for that class
   - Negative for class K: proposals with **< 0.3 IoU** with ALL GT boxes of class K

- Fine-tuning mein IoU ≥ 0.5 wale bhi positive → **more positive examples → helps avoid overfitting**

![RCNN training](Detection_diagrams/tsd_028.png)
![FT vs SVM labels](Detection_diagrams/tsd_029.png)

### Step D: BBox Regressor (slides 32–40)
4. **Train a class specific bounding box regressor on top of proposal features**

- **Proposal P:** P_x, P_y (center), P_w (width), P_h (height)
- **Ground truth G:** G_x, G_y, G_w, G_h

![Proposal box](Detection_diagrams/tsd_035.png)
![GT box](Detection_diagrams/tsd_036.png)

**Targets (jo regressor seekhta hai):**

$$ t_x = \frac{G_x - P_x}{P_w}, \quad t_y = \frac{G_y - P_y}{P_h}, \quad t_w = \log\left(\frac{G_w}{P_w}\right), \quad t_h = \log\left(\frac{G_h}{P_h}\right) $$

**Box wapas banana (inverse):**

$$ G_x = P_w \cdot t_x + P_x, \quad G_y = P_h \cdot t_y + P_y, \quad G_w = P_w \cdot e^{t_w}, \quad G_h = P_h \cdot e^{t_h} $$

- Center shift ko **width/height se normalize** (scale-invariant), size ke liye **log** ratio.

![BBox formulas](Detection_diagrams/tsd_038.png)

- CNN → **pool5** features → 4 FC heads → **t_x, t_y, t_w, t_h** predict

![Regressor network](Detection_diagrams/tsd_039.png)

- Test time: predicted **t̂** se **Ĝ_x = P_w·t̂_x + P_x**, **Ĝ_y = P_h·t̂_y + P_y**, **Ĝ_w = P_w·exp(t̂_w)**, **Ĝ_h = P_h·exp(t̂_h)**
- Regressor training ke liye sirf wo **(P, G) pairs** jin ka **maximum overlap IoU > 0.6**

![Regressor test](Detection_diagrams/tsd_040.png)

---

## PART 8 — NMS Step by Step (tsd 41–50)

Detection ke baad bahut saare overlapping boxes hain (person aur car par).

![NMS input](Detection_diagrams/tsd_042.png)

1. **Separate prediction instances by class** (persons alag, cars alag)

![Separate by class](Detection_diagrams/tsd_043.png)

2. **Sort predictions per class using confidence scores**
   - Persons: 0.9, 0.86, 0.85, 0.85, 0.84, 0.75
   - Cars: 0.92, 0.89, 0.83, 0.81, 0.8, 0.77, 0.76, 0.75, 0.75

![Sort](Detection_diagrams/tsd_044.png)

3. **Pick highest scoring instance** (0.9) → keep
4. **Remove instances having high overlap with this maximum score instance** (0.86, 0.85, 0.84 ❌ — sab usi pehle person ke boxes the)

![Remove overlap](Detection_diagrams/tsd_045.png)

5. Phir bache hue mein se **highest pick** (0.85 — doosra person) → keep; uske saath high overlap wala (0.75) ❌

![Pick next](Detection_diagrams/tsd_046.png)
![Remove next](Detection_diagrams/tsd_047.png)

6. Cars: 0.92 keep, baaki sab (0.89 … 0.75) ❌ (sab usi car par)

![Cars](Detection_diagrams/tsd_049.png)

**Final:** person 0.9, person 0.85, car 0.92

![NMS final](Detection_diagrams/tsd_050.png)

---

## PART 9 — RCNN Results (tsd 51–56) — Pascal VOC 2007 test (mAP)

| Pipeline | Accuracy (mAP) |
|---|---|
| Selective Search + AlexNet trained on ImageNet + SVM per class (fc features) + NMS | **44.7** |
| + **Fine tune CNN** with resized proposals (detection classes + background) | **54.2** |
| + **class specific bounding box regressor** | **58.5** |
| **VGG** (ImageNet) instead of AlexNet + sab steps | **66.0** |

→ Har step accuracy barhata hai: **fine-tuning (+9.5), bbox regression (+4.3), better backbone VGG (+7.5)**.

![Result 44.7](Detection_diagrams/tsd_052.png)
![Result 66.0](Detection_diagrams/tsd_055.png)
![Paper results](Detection_diagrams/tsd_056.png)

---

## PART 10 — IoU in detail (tsd 57–63)

**Intersection Over Union, Non Maximum Suppression, mean Average Precision** — teeno detail mein.

### Box format conversion (slides 59–60)
- Box ko **corners** (x1, y1) top-left, (x2, y2) bottom-right se bhi likh sakte hain, ya **center (x, y) + w, h** se
- Conversion:
  - **x1 = x − w/2**
  - **y1 = y − h/2**
  - **x2 = x + w/2**
  - **y2 = y + h/2**

![Corners](Detection_diagrams/tsd_059.png)
![Center to corners](Detection_diagrams/tsd_060.png)

### Intersection calculation (slides 62–63)
- Do boxes alag alag tarah overlap kar sakte hain (ek doosre ke andar, side se, corner se, bilkul nahi)
- **Intersection box:**
  - x1_inter = **max**(x1_A, x1_B), y1_inter = **max**(y1_A, y1_B)
  - x2_inter = **min**(x2_A, x2_B), y2_inter = **min**(y2_A, y2_B)
  - Intersection area = (x2 − x1) × (y2 − y1) (agar negative → 0, yaani overlap nahi)
- **Union = AREA(A) + AREA(B) − AREA(intersection)** (intersection do baar count na ho)

$$ IoU = \frac{\text{Intersection Area}}{\text{Area}_A + \text{Area}_B - \text{Intersection Area}} $$

![Overlap cases](Detection_diagrams/tsd_062.png)
![Union formula](Detection_diagrams/tsd_063.png)

---

## PART 11 — NMS Algorithm (summary) (tsd 64)

1. **Perform NMS separately for each class**
2. **Sort list of predictions by confidence scores**
3. **Repeat till list of predictions is not empty:**
   - **Remove the highest confidence score prediction** from list aur usay **list of detections to keep** mein add karo
   - **Remove all predictions having high overlap** (IoU > threshold) **with the selected highest confidence prediction**
4. **Return list of detections to keep**

![NMS steps](Detection_diagrams/tsd_064.png)

---

## PART 12 — mean Average Precision (mAP) (tsd 65–104)

- **mAP = computer vision community ka metric jo object detection models ki performance evaluate karta hai.**

### TP, FP, FN (slides 66–71)
- **Ground Truth** (blue) vs **Predictions** (red):
  - **TP (True Positive):** prediction jo sahi GT se match kare (overlap)
  - **FP (False Positive):** prediction jahan koi object nahi (ya galat)
  - **FN (False Negative):** GT object jo predict hi nahi hua

$$ \text{Precision} = \frac{TP}{TP + FP} \qquad \text{Recall} = \frac{TP}{TP + FN} $$

- **Precision:** jitni predictions ki, un mein se kitni sahi
- **Recall:** jitne asal objects the, un mein se kitne pakde

![TP FP](Detection_diagrams/tsd_066.png)
![Precision recall](Detection_diagrams/tsd_071.png)

| Case | Matlab |
|---|---|
| **High Precision but Low Recall** 👎 | Jo predict kiya wo sahi, lekin bahut objects miss |
| **High Recall but Low Precision** 👎 | Sab objects pakde, lekin bahut saare galat boxes bhi |
| **High Recall and High Precision** 👍 | Ideal |

![High P low R](Detection_diagrams/tsd_072.png)
![High R low P](Detection_diagrams/tsd_073.png)
![Both high](Detection_diagrams/tsd_074.png)

### Average Precision & Precision-Recall Curve (slides 75–80)
- **Different confidence thresholds** par precision aur recall nikalo → points plot karo → **Precision Recall Curve**
- **High confidence threshold:** kam predictions → **high precision, low recall** (curve ka left-top)
- **Low confidence threshold:** zyada predictions → **high recall, low precision** (curve ka right-bottom)
- **Average Precision (AP) = PR curve ke neeche ka area**
- Ideal: **High Recall + High Precision** → area poora (bada)

![PR curve](Detection_diagrams/tsd_075.png)
![Thresholds](Detection_diagrams/tsd_076.png)
![AP area](Detection_diagrams/tsd_079.png)
![Ideal AP](Detection_diagrams/tsd_080.png)

### Worked Example — AP for class "person" (slides 81–97)

**GT boxes:** 5 persons (aur cars alag). **Prediction boxes (person) confidence ke saath:** 0.91, 0.9, 0.83, 0.77, 0.72 (+ doosre)

![GT vs predictions](Detection_diagrams/tsd_085.png)

**Step 1:** Person predictions ko **confidence se sort** karo: **0.91, 0.9, 0.83, 0.77, 0.72**

**Step 2:** Har prediction ka GT ke saath IoU check karo — **Assume IoU threshold = 0.65**

| Prediction (conf) | IoU with GT | ≥ 0.65? | TP | FP |
|---|---|---|---|---|
| 0.91 | 0.71 | ✅ | 1 | 0 |
| 0.9 | 0.59 | ❌ | 0 | 1 |
| 0.83 | 0.79 | ✅ | 1 | 0 |
| 0.77 | 0.78 | ✅ | 1 | 0 |
| 0.72 | 0.71 | ✅ | 1 | 0 |

![IoU 0.71](Detection_diagrams/tsd_088.png)
![IoU 0.59 FP](Detection_diagrams/tsd_090.png)
![TP FP table](Detection_diagrams/tsd_092.png)

**Step 3:** **Cumulative TP, FP** → Precision = Cum TP / (Cum TP + Cum FP), Recall = Cum TP / **Num(GT) = 5**

| TP | FP | Cum TP | Cum FP | Precision | Recall |
|---|---|---|---|---|---|
| 1 | 0 | 1 | 0 | 1/1 = **1** | 1/5 = **0.2** |
| 0 | 1 | 1 | 1 | 1/2 = **0.5** | 1/5 = **0.2** |
| 1 | 0 | 2 | 1 | 2/3 = **0.67** | 2/5 = **0.4** |
| 1 | 0 | 3 | 1 | 3/4 = **0.75** | 3/5 = **0.6** |
| 1 | 0 | 4 | 1 | 4/5 = **0.8** | 4/5 = **0.8** |

**(Recall, Precision) points:** (0.2, 1), (0.2, 0.5), (0.4, 0.67), (0.6, 0.75), (0.8, 0.8)

![Cumulative table](Detection_diagrams/tsd_096.png)
![PR plot](Detection_diagrams/tsd_097.png)

**Step 4:** **AP_person = PR curve ke neeche ka Area**
**mAP = saari classes ke AP ka mean**; aksar **mAP@[.50:.05:.95]** — IoU thresholds 0.50 se 0.95 tak 0.05 ke steps par AP nikal kar average.

![AP area](Detection_diagrams/tsd_098.png)
![mAP](Detection_diagrams/tsd_099.png)

### Interpolated Precision (slides 100–104)
- PR curve zig-zag hoti hai (precision neeche upar). Isay smooth karne ke liye har point par **aage (right) wali maximum precision** le lo:

```
precisions[i] = max(precisions[i], precisions[i+1])   (right se left chalate hue)
```

$$ p_{interp}(r) = \max_{\tilde{r} : \tilde{r} \geq r} p(\tilde{r}) $$

- Yaani recall r par precision = **r ya us se zyada recall par jo bhi max precision** ho
- Example: recall 0.2 par precision 0.5 tha, lekin aage 0.8 hai → **0.8** ban jata hai. Curve "seedhi" steps ban jati hai: recall 0–0.2 → **1**, 0.2–0.8 → **0.8**

![Zigzag](Detection_diagrams/tsd_100.png)
![Interpolate](Detection_diagrams/tsd_101.png)
![Rectangles area](Detection_diagrams/tsd_102.png)
![p_interp](Detection_diagrams/tsd_103.png)

### 11-point interpolated AP (slide 104)
Recall **0, 0.1, 0.2, …, 1.0** (**11 points**) par p_interp lo aur average:

| Recall | 0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| p_interp | 1 | 1 | 1 | 0.8 | 0.8 | 0.8 | 0.8 | 0.8 | 0.8 | 0 | 0 |

$$ AP = \frac{1+1+1+0.8+0.8+0.8+0.8+0.8+0.8+0+0}{11} = \frac{7.8}{11} \approx 0.709 $$

(Recall 0.9 aur 1.0 kabhi achieve nahi hua (max 0.8) → precision **0**.)

![11-point AP](Detection_diagrams/tsd_104.png)

**References:** youtube.com/watch?v=5DvljLV4S1E, youtube.com/watch?v=duBGmrxNHS8

---

# QUICK REVISION — Exam ke liye yaad rakho

| Concept | Ek line |
|---|---|
| Detection output | Bounding box **(x, y, w, h) + class** |
| Template matching | Sliding window + correlation; problems: **occlusion, sirf instance (class nahi), unknown position/scale/aspect ratio** |
| Viola-Jones | **Haar features → Integral image → AdaBoost**; weak learners ka linear combination = strong classifier |
| HOG | Dense grids mein gradient direction ka histogram + **SVM (0/1)** |
| DPM | HOG + **body parts** → pose robust |
| Objectness | **Class-agnostic** measure → **RoI / object proposals** (Selective search, Edge boxes) |
| Selective Search | Segment → merge by **color, texture, size, shape** similarity; size sim = **1 − (s_A+s_B)/s_img** |
| One-stage | Feature → class + box **(x,y,w,h)**: YOLO, SSD, RetinaNet, CenterNet, CornerNet, ExtremeNet |
| Two-stage | Feature → **proposals** → class + **refine (Δx,Δy,Δw,Δh)**: R-CNN, Fast/Faster R-CNN, SPP-Net, R-FCN, FPN |
| RCNN steps | SS proposals → warp **227×227** → AlexNet features (4096) → **SVM per class** → **bbox regressor** → **NMS** |
| FT labels | Positive **IoU ≥ 0.5**, else background |
| SVM labels | Positive = **GT box only**, negative **IoU < 0.3** |
| BBox regression | t_x=(G_x−P_x)/P_w, t_y=(G_y−P_y)/P_h, t_w=log(G_w/P_w), t_h=log(G_h/P_h); pairs **IoU > 0.6** |
| RCNN results | 44.7 → **54.2** (FT) → **58.5** (BB reg) → **66.0** (VGG), VOC 2007 |
| IoU | Intersection / (A + B − Intersection); inter = max of x1,y1 & min of x2,y2 |
| NMS | Per class, sort, pick max, remove IoU > threshold, repeat |
| NMS threshold | Narrow → **FP, low precision**; wide → **FN, low recall** |
| Precision / Recall | **TP/(TP+FP)** / **TP/(TP+FN)** |
| AP | Area under **PR curve**; mAP = mean over classes (and IoU .50:.05:.95) |
| Interpolation | p_interp(r) = max p(r̃) for r̃ ≥ r |
| 11-point AP example | (3×1 + 6×0.8 + 2×0)/11 = **0.709** |
