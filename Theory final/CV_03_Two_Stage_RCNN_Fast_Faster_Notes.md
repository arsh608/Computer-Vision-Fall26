# Computer Vision — Part 3: Two-stage Detectors — R-CNN, SPP-Net, Fast R-CNN, Faster R-CNN — Complete Notes

> Teen slide decks ek saath:
> - **"Object Detection — Two-stage"** (Prof. Leal-Taixé, CV3DST, 81 slides) → `ts_XX`
> - **"Fast RCNN"** (34 slides, video screenshots) → `fr_XX`
> - **"Faster R-CNN"** (67 slides, video screenshots) → `fsr_XX`
>
> Sirf slides ka content hai. Diagrams `RCNN_family_diagrams` folder mein hain — wo folder is file ke saath hi rakhein.
> Note: ts deck ki slides 1–15 + 29–31 (task definition, template matching, Viola-Jones, HOG, DPM, one vs two-stage, NMS, IoU) **Part 2 ka recap** hain — wahan detail mein hai. Sirf ek naya point: HOG slide par **Features = histogram of oriented gradients, Classifier = SVM**.

---

# DECK 1 — TWO-STAGE OBJECT DETECTORS (Leal-Taixé)

## PART 1 — Localization: Bounding Box Regression (ts 16–21)

### Sirf Localization (ek object)
- Image → **Feature extraction (is dafa Neural Network / CNN se)** → **Output: Box coordinates (x, y, w, h)**
- **Ground truth: Box coordinates** → dono ke beech **L2 loss function**
- Yaani box dhoondna = **regression problem**

![Localization](RCNN_family_diagrams/ts_16.png)

### Localization + Classification
- CNN → Fully connected → do heads:
  - **Regression head** → Box coordinates (x, y, w, h) → **L2 loss**
  - **Classification head** → Class scores → **Softmax loss**

![Loc + cls heads](RCNN_family_diagrams/ts_20.png)

- Training ka typical tareeqa (Sermanet et al., ICLR 2014):
  1. Pehle **classification head train** karo, phir layers **freeze**
  2. Phir **regression head train** karo
  3. **Test time par dono use** karo!

---

## PART 2 — Overfeat (ts 22–33)  [Sermanet et al., ICLR 2014]

**Sliding window + box regression + classification**

- Image **221 × 221 × 3** → CNN → **Feature map 5 × 5 × 1024** → do branches:
  - **Boxes (1000 × 4)** — har class ke liye ek box
  - **Class scores 1000**

![Overfeat](RCNN_family_diagrams/ts_22.png)

- Badi image (**468 × 356 × 3**) par window ko alag alag positions par slide karo (slides 23–26), har position par box + score

![Sliding window](RCNN_family_diagrams/ts_23.png)

- **Bahut saari predictions** milti hain → unhein **combine** karke final detection (Overfeat mein **greedy method**) — ye wahi problem hai jo NMS solve karta hai

![Many predictions](RCNN_family_diagrams/ts_27.png)

- **In practice:** bahut saari sliding window locations aur **multiple scales**: Window positions + score maps → Box regression outputs → Final Predictions

![Overfeat practice](RCNN_family_diagrams/ts_32.png)

- Sawal (slide 33): **Kya cheez humein kisi bhi image size ke saath kaam karne se rokti hai?** → **FC layers** (fixed size input maangti hain)

![What prevents any size](RCNN_family_diagrams/ts_33.png)

---

## PART 3 — Multiple Objects: Regression ya Classification? (ts 34–42)

### What about multiple objects?
- **Localization: ✅ Regression** (ek object = 4 numbers)
- **Detection?**
  - **3 objects → 12 numbers output** (3 × 4)
  - **14 objects → 56 numbers** (14 × 4)
- **Variable sized output Neural Networks ke liye optimal nahi**
- Kuch workarounds:
  - **RNN:** Romera-Paredes and Torr, Recurrent Instance Segmentation, ECCV 2016
  - **Set prediction:** Rezatofighi et al., Deep Perm-Set Net (Arxiv 1805.00613)

![Multiple objects](RCNN_family_diagrams/ts_37.png)

### Detection as classification?
- Detection ke liye **❌ Regression** → iske bajaye **classification**: har window par poocho **"Is this a Flamingo?"** → NO, NO, … **YES!**
- **Detection: ✅ Classification**
- **Problem:**
  - **Saari possible positions, scales aur aspect ratios try karna expensive** hai
  - Kyun na sirf **boxes ka subset** try karein jin mein **sab se zyada potential** ho?

![Flamingo yes](RCNN_family_diagrams/ts_40.png)

### Region Proposals
- Humne ek method dekha jo **"interesting" regions** deta hai jin mein object ho sakta hai (selective search)
- **Step 1: Region proposals lo**
- **Step 2: Unhein classify karo**

---

## PART 4 — The R-CNN Family: R-CNN (ts 43–48)  [Girshick et al., CVPR 2014]

**Pipeline:** 1. Input image → 2. **Extract region proposals (~2k)** → 3. **Compute CNN features** (warped region) → 4. **Classify regions** (aeroplane? no. person? yes. tvmonitor? no.)

![R-CNN pipeline](RCNN_family_diagrams/ts_44.png)

- Har proposal → **Warping to a fix size 227 × 227** → **ConvNet** se extract features → **Classification head (SVMs)** + **Regression head (Bbox reg)** box location refine karne ke liye

![R-CNN heads](RCNN_family_diagrams/ts_45.png)

### R-CNN Training scheme
1. **Pre-train** CNN on **ImageNet**
2. **Finetune** CNN on detector ke number of classes par (**softmax loss**)
3. **Linear SVM** train karo image regions classify karne ke liye — **One SVM per class!** (**hinge loss**)
4. **Bounding box regressor** train karo (**L2 loss**)

### R-CNN PROS
- **Proposals → feature extraction → SVM classification** ka pipeline **well-known aur tested** hai. Sirf features badle (**HOG ki jagah CNN**).
- CNN har proposal ko **4096 vector** mein summarize karta hai (HOG se **bahut zyada compact**)
- **Transfer learning:** CNN ko C classes ki image classification par pre-train karo; **Z classes** ke liye sirf **FC layers badlo**.

### R-CNN CONS
- **Slow! 47 s/image** (VGG16 backbone). Har image mein **~2000 proposals**, sab ko **warp** karke CNN se forward karna padta hai.
- **Training bhi slow aur complex**
- **Object proposal algorithm fixed** hai. **Feature extraction aur SVM classifier alag alag train** → learning ka **full potential use nahi** hota.
- → "Pehle slowness solve karte hain"

---

## PART 5 — SPP-Net (ts 49–50)  [He et al., ECCV 2014]

- **R-CNN: 2000 nets on image regions** (har region alag CNN se)
- **SPP-net: 1 net on full image** — poori image ek dafa CNN se, phir feature map par regions
- Sawal: **in features ko common size mein kaise "pool" karein?** → **Spatial Pyramid Pooling**
- Conv layers **Frozen**

![SPP-Net](RCNN_family_diagrams/ts_49.png)

- **R-CNN ka test time slow hone ka masla solve** kiya
- Lekin R-CNN se inherited problems:
  - **Training ab bhi slow** (R-CNN se thoda fast)
  - **Training scheme ab bhi complex**
  - **Ab bhi end-to-end training nahi**

---

## PART 6 — Fast R-CNN (ts 51–64)  [Girshick, ICCV 2015]

- **Forward whole image through ConvNet** → **"conv5" feature map of image**
- **Regions of Interest (RoIs) from a proposal method** ko feature map par project karo
- **"RoI Pooling" (single-level SPP) layer** → **Fully-connected layers** → **Linear + softmax** (softmax classifier) aur **Linear** (bounding-box regressors)
- **Shared computation at test time (like SPP)**

![Fast R-CNN](RCNN_family_diagrams/ts_52.png)
![RoI Pooling layer](RCNN_family_diagrams/ts_53.png)

### RoI Pooling (slides 54–59)
- Image **(N × M × 3)** → CNN → **Feature map (L × K × C)**
- **FC layers fixed size expect karti hain (H × W × C)** → feature map ke region ko **(H × W × C)** mein badalna hai

![RoI need](RCNN_family_diagrams/ts_55.png)

- Region ko **zoom in** karo → us par **H × W grid** rakho → har grid cell mein **pooling** → **Feature map (H × W × C)**

![RoI grid](RCNN_family_diagrams/ts_58.png)

- **Backpropagation kaise?** → **Like max-pooling!** (gradient sirf us position par jata hai jo max thi)

![RoI backprop](RCNN_family_diagrams/ts_59.png)

### Fast R-CNN Results (VGG-16, Pascal VOC 2007)

| | R-CNN | Fast R-CNN |
|---|---|---|
| **Training Time** | 84 hours | **9.5 hours** (8.8× faster!) |
| **Test time per image** (proposals ke bagair) | 47 seconds | **0.32 seconds** (146× FASTER!) |
| **Test time with proposals** | 50 seconds | **2 seconds** (25×) |
| **mAP (VOC 2007)** | 66.0 | **66.9** (Better!) |

- Dhyan do: 0.32 s wale test times mein **proposal generation shamil nahi**! Proposals ke saath sirf **25×**.

---

## PART 7 — Faster R-CNN (ts 65–79)  [Ren et al., NIPS 2015]

- **Solution:** proposal generation ko **baqi pipeline ke saath integrate** karo
- **Region Proposal Network (RPN)** trained hai jo **seedha region proposals** produce kare
- **RPN ke baad sab kuch Fast R-CNN jaisa**

![Faster R-CNN](RCNN_family_diagrams/ts_66.png)

### Region Proposal Network — how to extract proposals (slides 67–72)
- Image (N × M × 3) → CNN → **(H × W × 4096)** feature map
- **Kitne proposals?** → ✓ ek **fixed number** decide karna hai
- **Kahan placed?** → ✓ **Densely** (har location par)

![RPN where](RCNN_family_diagrams/ts_67.png)

- **Har location par n = 9 anchors** se proposals ki ginti fix karte hain
- **9 anchors = 3 scales × 3 aspect ratios**
- **Har location ka ek descriptor** (256-d) nikalte hain → **2n scores** + **4n coordinates**

![Anchors](RCNN_family_diagrams/ts_68.png)

- **(H × W × 4096) → 3×3 conv → (H × W × 256) → 1×1 conv → (H × W × (2n + 4n))**
  - **2n:** har proposal ka classification score (**object / non-object**)
  - **4n:** **anchor regression to proposal box**
- **#anchors per image?** → **H × W × n**
- **Har feature map location par anchor correction + object/non-object classification milti hai** = **RPN**

![RPN heads](RCNN_family_diagrams/ts_71.png)
![RPN](RCNN_family_diagrams/ts_72.png)

### RPN: training and losses (slides 73–76)
- **Classification ground truth p\*:** anchor GT boxes se kitna overlap karta hai
  - **p\* = 1 if IoU > 0.7** → anchor **object (foreground)**
  - **p\* = 0 if IoU < 0.3** → **background**
  - **Baaqi training mein contribute nahi karte**
- Ek image ke liye **256 anchors randomly sample** karke mini-batch (**objects vs non-objects balanced**)
- **Classification loss = binary cross-entropy**
- Jin anchors mein **object hai** sirf wo **regression loss** compute karte hain
- Har anchor = center, width, height: **x_a, y_a, w_a, h_a**
- Network jo predict karta hai (normalized):

$$ t_x = \frac{x - x_a}{w_a}, \quad t_y = \frac{y - y_a}{h_a}, \quad t_w = \log\frac{w}{w_a}, \quad t_h = \log\frac{h}{h_a} $$

(normalized x, normalized y, normalized width, normalized height)
- Regression targets par **Smooth L1 loss**

### Faster R-CNN: Training (slide 77)
- **Pehli implementation:** RPN ki training baqi se **alag**
- **Ab jointly train** kar sakte hain!
- **Four losses:**
  1. **RPN classification** (object / non-object)
  2. **RPN regression** (anchor → proposal)
  3. **Fast R-CNN classification** (type of object)
  4. **Fast R-CNN regression** (proposal → box)

![Four losses](RCNN_family_diagrams/ts_77.png)

### Faster R-CNN summary (slide 78)
- Fast R-CNN se test time par **10× faster**
- **End-to-end trained** — feature extraction, region proposals, classifier aur regressor sab
- **Zyada accurate**, kyunke proposals **learned** hain. **RPN fully convolutional** hai

### Results (slide 79)

| | R-CNN | Fast R-CNN | Faster R-CNN |
|---|---|---|---|
| Test time per image (**with proposals**) | 50 s | 2 s | **0.2 s** |
| Speedup | 1× | 25× | **250×** |
| mAP (VOC 2007) | 66.0 | 66.9 | **66.9** |

**Related works:** Online hard example mining (CVPR 2016), **R-FCN** (2016), **Deformable convolutional networks** (ICCV 2017), **Feature Pyramid Networks (FPN)** (CVPR 2017)

---
---

# DECK 2 — FAST RCNN (video slides)

## PART 8 — Why Fast RCNN? (fr 2–9)

- R-CNN mein **har proposal alag alag CNN se** guzarta hai (2000 forward passes)
- **Fast RCNN idea:** poori image **ek dafa** CNN se guzaro → feature map (image width **W** → feature map **W/32**)
- Proposal ki coordinate **x** → feature map par **x/32** (proposal ko feature map par **project** karo)

![Projection W/32](RCNN_family_diagrams/fr_04.png)

- Har proposal ka feature map par alag size ka region aata hai

![Different sizes](RCNN_family_diagrams/fr_05.png)

- Masla: in **different size** regions ko **FC layers (predictions)** mein nahi daal sakte — FC ko **fixed size** chahiye ❌

![Different size to FC](RCNN_family_diagrams/fr_06.png)
![Problem](RCNN_family_diagrams/fr_07.png)

- **Solution: ROI Pooling Layer** → har region ko **fixed size** (e.g. 2×2) output

![ROI pooling layer](RCNN_family_diagrams/fr_08.png)

---

## PART 9 — ROI Pooling Layer (fr 10–14)

- Region ko **output grid** (e.g. 2×2) ke barabar **hisson** mein baanto, har hisse ka **MAX** lo
- Region chahe **square** ho ya **lamba/patla**, output **hamesha 2×2**

![MAX per cell](RCNN_family_diagrams/fr_10.png)

- Example: **400 × 400** image → feature map grid; proposal ke coordinates feature map ki grid par **snap (quantize)** hote hain (red = asli, green = grid par round kiya)
- Phir region ko cells **1, 2, 3, 4** mein baant kar har ek ka max

![Quantization](RCNN_family_diagrams/fr_13.png)

- **4×4** ya **5×5** region → **3×3 ROI Pooling Output**: har output cell region ke ek sub-window (alag size ho sakti hai, e.g. 5×5 mein 1 ya 2 cells) ka max

![4x4 5x5 to 3x3](RCNN_family_diagrams/fr_14.png)

---

## PART 10 — Fast RCNN Architecture (fr 15–18)

- Image → CNN → feature map → har proposal → **ROI Pooling** → **FC Layers** → do branches:
  - **Classification FC Layer:** **K + 1 probabilities** (K classes + Background)
  - **Bounding Box FC Layer:** **Class Specific Bounding Box Regressors — 4K values** (har class ke liye 4)

![Fast RCNN heads](RCNN_family_diagrams/fr_16.png)

- BBox targets R-CNN jaise hi: t_x = (G_x − P_x)/P_w, t_y = (G_y − P_y)/P_h, t_w = log(G_w/P_w), t_h = log(G_h/P_h)
- Prediction: Ĝ_x = P_w·t̂_x + P_x, Ĝ_y = P_h·t̂_y + P_y, Ĝ_w = P_w·exp(t̂_w), Ĝ_h = P_h·exp(t̂_h)

![BBox targets](RCNN_family_diagrams/fr_17.png)

---

## PART 11 — Fast RCNN Training (fr 19–28)

### Initializing from Pretrained Models (slides 20–23)
- Pretrained network (e.g. **VGG16**): conv layers + max pooling layers + FC layers + **FC with softmax (1000)**
- Badlaav:
  1. **Last max pooling layer → ROI Pooling Layer** (output **7 × 7 × 512**, jo pehli FC layer expect karti thi)
  2. **Last FC (1000 softmax) → do heads:** Classification FC (**K+1**) aur Bounding Box FC (**4K**)
  3. Network ab do inputs leta hai: **image + list of ROIs**

![Pretrained](RCNN_family_diagrams/fr_21.png)
![ROI input](RCNN_family_diagrams/fr_23.png)

### Fine Tuning and Mini Batch Sampling (slides 24–26)
- **N = 2 images** per mini-batch, **R = 128 ROIs** → **R/N = 64 ROIs from each image**
- (Ek hi image ke ROIs **computation share** karte hain → fast training)
- **25% ROIs:** proposals with **IoU ≥ 0.5** → **foreground class label**
- **Remaining ROIs:** proposals with **IoU in [0.1, 0.5)** → **Background class label**
- **IoU < 0.1** wale use nahi hote

![Mini batch](RCNN_family_diagrams/fr_25.png)
![IoU groups](RCNN_family_diagrams/fr_26.png)

### Multi-task Loss (slide 27)

$$ L(p, u, t^u, v) = L_{cls}(p, u) + \lambda\,[u \geq 1]\, L_{loc}(t^u, v) $$

- **p** = (p_0, …, p_K) — K+1 probabilities
- **u** = true class; **L_cls = −log p_u**
- **[u ≥ 1]** = 1 sirf jab object ho (**background u = 0** ke liye localization loss nahi)
- $$ L_{loc} = \sum_{i \in \{x,y,w,h\}} \text{smooth}_{L_1}(t^u_i - v_i) $$

![Multi-task loss](RCNN_family_diagrams/fr_27.png)

### Multi-scale training (slide 28)
- **Image pyramid** — training mein image ko **alag alag scales** par use karna

![Image pyramid](RCNN_family_diagrams/fr_28.png)

---

## PART 12 — Fast RCNN Inference + Changes + Results (fr 29–33)

| Single scale | Multi scale (image pyramid) |
|---|---|
| Selective Search se region proposals | Selective Search se region proposals |
| Forward pass → fc layers se Classification Scores + Box regression values | **Har proposal ke liye image ka wo scale chuno jahan scaled ROI ka area 224 × 224 ke sab se qareeb ho** |
| **NMS** se filter | Forward pass → scores + box regression; **NMS** |

![Inference](RCNN_family_diagrams/fr_29.png)
![Closest to 224](RCNN_family_diagrams/fr_30.png)

### Changes (R-CNN → Fast R-CNN)
- **ROI pooling** se proposal features extract
- **SVM aur multi stage training pipeline hata diya**
- **Single Stage Multi task training** — classification + localization loss
- **Multi Scale Training using Image Pyramids**

![Changes](RCNN_family_diagrams/fr_31.png)

### Results (inference time, VOC 2007)

| Model | Size | R-CNN | Fast R-CNN | Speedup |
|---|---|---|---|---|
| AlexNet | Small | 9.8 s/img | 0.1 s | **98×** |
| VGG_CNN_M_1024 (ZFNet) | Medium | 12.1 s/img | 0.15 s | **80×** |
| VGG16 | Large | 47 s/img | 0.32 s | **146×** |

![Speed results](RCNN_family_diagrams/fr_32.png)

**Multi-scale vs single scale (Table 7):**

| | SPPnet ZF (1 / 5 scales) | S (1 / 5) | M (1 / 5) | L (1) |
|---|---|---|---|---|
| test rate (s/im) | 0.14 / 0.38 | 0.10 / 0.39 | 0.15 / 0.64 | 0.32 |
| VOC07 mAP | 58.0 / 59.2 | 57.1 / 58.4 | 59.2 / 60.7 | **66.9** |

- Multi-scale se mAP **thoda** barhta hai lekin time **bahut** barhta hai → single scale best speed/accuracy tradeoff. (L multi-scale GPU memory ki wajah se nahi chala.)

![Multi-scale table](RCNN_family_diagrams/fr_33.png)

---
---

# DECK 3 — FASTER R-CNN (video slides)

## PART 13 — Why Faster RCNN? (fsr 2–13)

- **Fast RCNN** ne har proposal ki prediction ka time kam kiya:

| | Total Detection Time | = Proposal Generation (SS) | + Predictions for all SS proposals |
|---|---|---|---|
| **RCNN** | 48.5 s | 1.5 s | 47 s |
| **Fast RCNN** | **1.8 s** | **1.5 s** | 0.3 s |

- Ab **bottleneck = Selective Search proposal generation (1.5 s)**

![Detection time](RCNN_family_diagrams/fsr_05.png)

- **Faster RCNN:** proposal generation bhi network ke andar → **Region Proposal Network** usi feature map se proposals deta hai → ROI pooling → Classification + Bounding Box FC

![Faster RCNN idea](RCNN_family_diagrams/fsr_08.png)
![RPN black box](RCNN_family_diagrams/fsr_09.png)

- **"A long time ago":** proposal generation ke liye image par **alag scales aur aspect ratios** ki windows → **Computational cost ∝ Number of Scales × Number of Aspect Ratios × Width × Height**

![Cost](RCNN_family_diagrams/fsr_13.png)

---

## PART 14 — Region Proposal Network: Anchors (fsr 14–30)

- Backbone ka **feature map** — har cell image ke ek hisse ko represent karta hai
- **3×3 conv (stride 1, padding 1)** har location par chalao → har location ka **1 × 1 × C** feature vector (yaani 3×3 window ka summary)

![3x3 conv window](RCNN_family_diagrams/fsr_15.png)
![1x1xC](RCNN_family_diagrams/fsr_17.png)

- Har feature map location image par ek point (center) hai → wahan **anchor boxes** rakho

![Anchor centers](RCNN_family_diagrams/fsr_19.png)

- **Anchors = alag scales** (chhota, medium, bada) **× alag aspect ratios** (1:1, 2:1, 1:2)

![Scales](RCNN_family_diagrams/fsr_20.png)
![Aspect ratio wide](RCNN_family_diagrams/fsr_21.png)
![Aspect ratio tall](RCNN_family_diagrams/fsr_22.png)

- **3 scales × 3 aspect ratios = 9 anchors per location**

![9 anchors](RCNN_family_diagrams/fsr_23.png)
![Anchors on car](RCNN_family_diagrams/fsr_24.png)

### RPN outputs per location (slides 26–27)
- **Classification:** har anchor ke **2 scores** (p_bg, p_fg) → **2K** values (K = anchors per location = 9)
- **Regression:** har anchor ke **4 values** (t_x, t_y, t_w, t_h) → **4K** values
- **BBox Regressor Output: 4K × H_feat × W_feat**

![Per location](RCNN_family_diagrams/fsr_26.png)
![2K 4K](RCNN_family_diagrams/fsr_27.png)

### Kitne anchors? (slides 28–30)
- Image **1000 × 600**, backbone stride **16 pixels** → feature map **~60 × 40**
- **~60 × 40 × 9 ≈ 20,000 anchors**
- Image ki boundary cross karne wale anchors hata kar **~6,000**

![Feature map 60x40](RCNN_family_diagrams/fsr_28.png)
![20000 anchors](RCNN_family_diagrams/fsr_29.png)
![6000 anchors](RCNN_family_diagrams/fsr_30.png)

- **RPN:** backbone → 3×3 conv → do 1×1 conv branches: **2K** (cls) aur **4K** (reg)

![RPN structure](RCNN_family_diagrams/fsr_31.png)

---

## PART 15 — RPN + Fast RCNN (fsr 32–36)

- Pehle: RPN aur Fast RCNN ke **alag alag backbones**; Fast RCNN selective search ki jagah **RPN ke proposals** leta hai
- **Shared:** dono **ek hi backbone** share karte hain → backbone feature map → RPN proposals → **ROI Pooling** (usi feature map par) → Classification + BBox FC

![RPN + Fast RCNN Shared](RCNN_family_diagrams/fsr_36.png)

---

## PART 16 — Training RPN (fsr 37–46)

### Anchor labels (slides 39–40)
- **Positive:** anchor boxes with **≥ 0.7 IoU** with **any** GT box, **OR** anchor with the **highest overlap** with a GT box
  - (Kisi GT box ke liye agar koi anchor 0.7 tak na pahunche, to us GT ke saath **maximum IoU wala anchor** positive)
- **Negative:** anchor boxes with **< 0.3 IoU** with **ALL** GT boxes
- Baaqi ignore

![Anchor labels](RCNN_family_diagrams/fsr_39.png)
![Highest overlap](RCNN_family_diagrams/fsr_40.png)

### Mini-batch (slide 42)
- **N = 1 image**, **sample 256 anchors**: **128 positive + 128 negative** (positives kam hon to negatives se pura karo)

![256 anchors](RCNN_family_diagrams/fsr_42.png)

### RPN Loss (slides 43–44)

$$ L(\{p_i\}, \{t_i\}) = \frac{1}{N_{cls}} \sum_i L_{cls}(p_i, p_i^*) + \lambda \frac{1}{N_{reg}} \sum_i p_i^* L_{reg}(t_i, t_i^*) $$

- **p_i\* = 1** object ke liye, **0** background ke liye
- **p_i\* · L_reg** → regression loss **sirf positive anchors** par
- **t_i\*** = anchor box ko assigned GT box mein convert karne ki **transformation**
- **N_cls = 256** (mini-batch), **N_reg ≈ 2400** (anchor locations), **λ = 10** (dono terms ko barabar weight)

![RPN loss](RCNN_family_diagrams/fsr_44.png)

- Inference par: **anchor objectness scores** + **anchor regression values** → proposals; training mein 256 sampled anchors par **classification loss + localization loss**

![RPN training](RCNN_family_diagrams/fsr_46.png)

---

## PART 17 — Why not just RPN? Why not just Fast RCNN? (fsr 48–64)

### Why not just RPN?
- RPN har location par sirf **chhota sa (3×3 window wala) region** dekhta hai (yellow circle) — lekin object (jaise insaan) us window se **bahar tak** phail sakta hai
- Sirf us chhote view se box ko **precisely** regress aur **class** batana mushkil → isliye **second stage** (Fast RCNN) proposal ke **poore region ke ROI-pooled features** dekh kar classify + refine karta hai

![Why not RPN 1](RCNN_family_diagrams/fsr_49.png)
![Why not RPN 2](RCNN_family_diagrams/fsr_50.png)

### Why not just Fast RCNN?
- Fast RCNN ko **proposals bahar se** chahiye (selective search — slow)

| | One Stage | Two Stage |
|---|---|---|
| Idea | **Single network** se multiple categories ke **boxes seedha predict** | **Stage I:** candidate regions predict jin mein object ho sakta hai; **Stage II:** regions ko **categories mein classify** + **boxes better localize** |
| Faster RCNN | — | **Stage I = RPN**, **Stage II = Fast RCNN** |

![RPN + Fast RCNN](RCNN_family_diagrams/fsr_55.png)

### Joint Training (slides 56–58)
- Ek hi forward pass: backbone → RPN → **anchor regression values → proposals (post NMS filtering)** → sampled batch proposals → ROI pooling → Fast RCNN heads
- **Total loss = RPN classification + localization loss + Fast RCNN classification + localization loss**
- **Backward pass** dono losses se shared backbone tak

![Joint training](RCNN_family_diagrams/fsr_58.png)

### Alternate Training (4 stages) (slides 59–64)
- **Stage I:** **RPN train** karo (RPN classification + localization loss)
- **Stage II:** Stage I ke RPN ke proposals se **Fast RCNN train** karo (apne alag backbone ke saath; Fast RCNN classification + localization loss)
- **Stage III:** Fast RCNN wala backbone le kar **RPN fine-tune** (shared conv layers **fixed**, sirf RPN layers)
- **Stage IV:** shared backbone fixed rakh kar **Fast RCNN layers fine-tune**
- → Aakhir mein dono **same backbone share** karte hain

![Alternate training](RCNN_family_diagrams/fsr_60.png)
![Stage II](RCNN_family_diagrams/fsr_61.png)
![Stage III](RCNN_family_diagrams/fsr_62.png)
![Stage IV](RCNN_family_diagrams/fsr_64.png)

---

## PART 18 — Implementation Details + Results (fsr 65–66)

- **Model:** 1. **ZFNet**, 2. **VGG**
- **Anchors = 9:** Scales **128², 256², 512²** × Aspect Ratios **1:1, 1:2, 2:1**
- **NMS Threshold for RPN Proposal Filtering: 0.7**

![Implementation](RCNN_family_diagrams/fsr_65.png)

| | RCNN | Fast RCNN | Faster RCNN |
|---|---|---|---|
| **Proposal Generation Method** | Selective Search | Selective Search | **RPN** |
| **Proposal Generation Time** | 1500 ms | 1500 ms | **10 ms** |
| **Predictions for Generated Proposals Time / Image** | 47000 ms | 320 ms | **190 ms** |
| **Speedup Factor** | × | 25× | **250×** |

![Results](RCNN_family_diagrams/fsr_66.png)

---

# QUICK REVISION — Exam ke liye yaad rakho

| Concept | Ek line |
|---|---|
| Localization | CNN → (x,y,w,h), **L2 loss**; + classification head (**softmax loss**) |
| Overfeat | Sliding window + box regression + classification; 221×221 → 5×5×1024 → boxes 1000×4 + scores; greedy merge |
| Multiple objects | Variable output (3 obj = 12, 14 obj = 56 numbers) → regression nahi, **classification** + region proposals |
| R-CNN | ~2k proposals → warp **227×227** → CNN (4096-d) → **SVM per class (hinge)** + **bbox reg (L2)**; **47 s/img** |
| R-CNN training | ImageNet pretrain → finetune (softmax) → SVM → bbox regressor |
| SPP-Net | **1 net on full image**, spatial pyramid pooling; test fast, training still slow, not end-to-end |
| Fast R-CNN | Whole image ek dafa → **RoI Pooling** (H×W grid, max per cell) → FC → softmax (**K+1**) + bbox (**4K**) |
| RoI pooling backprop | **Like max-pooling** |
| Fast R-CNN sampling | N=2, R=128 (64/img), **25% IoU ≥ 0.5** fg, **[0.1, 0.5)** bg |
| Fast R-CNN loss | **L_cls(−log p_u) + λ[u≥1] Σ smoothL1(t^u − v)** |
| Fast R-CNN results | Train 84 h → **9.5 h**, test 47 s → **0.32 s** (146×), with proposals 50 → **2 s** (25×), mAP 66.0 → **66.9** |
| Bottleneck | Selective Search **1.5 s** |
| Faster R-CNN | **RPN** replaces SS; after RPN = Fast R-CNN; 0.2 s, **250×**, mAP 66.9 |
| RPN | 3×3 conv (256-d) → 1×1 convs → **2k** cls + **4k** reg; **k = 9 anchors** (3 scales × 3 ratios) |
| Anchors count | 1000×600, stride 16 → 60×40×9 ≈ **20,000** → ~**6,000** (cross-boundary removed) |
| RPN labels | **p\*=1 if IoU > 0.7** (or highest IoU with a GT), **p\*=0 if IoU < 0.3** |
| RPN batch | **256 anchors** (128 pos + 128 neg), BCE + **smooth L1** |
| RPN loss | (1/N_cls)ΣL_cls + λ(1/N_reg)Σp\*L_reg; **N_cls=256, N_reg≈2400, λ=10** |
| Targets | t_x=(x−x_a)/w_a, t_y=(y−y_a)/h_a, t_w=log(w/w_a), t_h=log(h/h_a) |
| 4 losses | RPN cls, RPN reg, Fast R-CNN cls, Fast R-CNN reg |
| Alternate training | I: RPN → II: Fast RCNN → III: RPN finetune (shared fixed) → IV: Fast RCNN finetune |
| Impl. | ZF / VGG; scales **128², 256², 512²**; ratios **1:1, 1:2, 2:1**; RPN NMS **0.7** |
| Times | Proposals 1500 → **10 ms**; predictions 47000 → 320 → **190 ms** |
