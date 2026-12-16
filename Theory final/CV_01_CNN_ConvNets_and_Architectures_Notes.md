# Computer Vision — Part 1: ConvNets + CNN Architectures — Complete Notes

> Do slide decks ek saath: **"Convolutional Neural Networks" (convnets.pdf, 89 slides)** aur **"CNN Architectures" (90 slides)**, dono Daniel Cremers (Introduction to Deep Learning) ke.
> Sirf slides ka content hai. Diagrams `CNN_diagrams` folder mein hain — wo folder is file ke saath hi rakhein.
> `conv_XX` = convnets.pdf ki slide XX, `arch_XX` = CNN architectures.pdf ki slide XX.

---

# DECK 1 — CONVOLUTIONAL NEURAL NETWORKS

## PART 1 — FC Layers images par kyun fail hoti hain? (conv 2–10)

### Fully Connected Neural Network (slide 2)
- Normal neural network: **input layer → hidden layers → output layer**, har neuron agli layer ke **har** neuron se connected.
- **Width** = ek layer mein kitne neurons; **Depth** = kitni layers.

![FC network](CNN_diagrams/conv_02.png)

### Problems using FC Layers on Images (slides 3–8)
Ek **tiny image (5 × 5)** ko FC layer (3 neurons) se process karo:

| Case | Har neuron ke weights |
|---|---|
| 5 × 5 image, **1 channel** (sirf ek row dekho) | 5 weights (slide 3) |
| Poori 5 × 5 image, 1 channel | **25 weights** (5×5) |
| Poori 5 × 5 image, **3 channels (RGB)** | **75 weights** (5×5×3) |
| 3 neuron layer | har neuron ke 75 → total 3 × 75 |

![Tiny image FC](CNN_diagrams/conv_03.png)

Ab **normal image** lo: **1000 × 1000 × 3**, aur **1000 neuron layer**:
- Har neuron ko 1000 × 1000 × 3 = 3 million weights chahiye
- 1000 neurons × 3 million = **3 billion weights** → **IMPRACTICAL!**

![3 billion weights](CNN_diagrams/conv_08.png)

### Why not simply more FC Layers? (slide 9)
Network ko arbitrarily complex nahi bana sakte. "Bas aur deep kar do, better ho jayega?" — **Nahi**, kyunke:
- **No structure!!** — FC mein image ka koi structure use nahi hota
- **It is just brute force!**
- **Optimization becomes hard**
- **Performance plateaus / drops!**

### Better Way than FC? (slide 10)
- Hum **degrees of freedom restrict** karna chahte hain
- Hum **structure wali layer** chahte hain
- **Weight sharing** → **image ke different parts ke liye same weights** use karna
- Yahi idea **Convolution** hai.

---

## PART 2 — CNNs in Computer Vision (conv 11)

CNNs ke 4 bade use cases:

| Task | Kya karta hai | Objects |
|---|---|---|
| **Classification** | Image ki class batao ("CAT") | Single object |
| **Classification + Localization** | Class + ek bounding box | Single object |
| **Object Detection** | Har object ka box + class (CAT, DOG, DUCK) | Multiple objects |
| **Instance Segmentation** | Har object ka pixel-level mask | Multiple objects |

![CNN tasks](CNN_diagrams/conv_11.png)

---

## PART 3 — What are Convolutions? (conv 12–25)

### Continuous definition (slide 13)

$$ (f * g)(t) = \int_{-\infty}^{\infty} f(\tau)\, g(t-\tau)\, d\tau $$

- Graph mein: **f = red, g = blue, f∗g = green**
- Examples: **convolution of two box functions**, **convolution of two Gaussians**
- Convolution = **ek function par filter apply karna**
- Jo **chhota** function hota hai usay **filter kernel** kehte hain.

![Convolution definition](CNN_diagrams/conv_13.png)

### Discrete case: Box filter (slides 14–22)
- **f** = [4, 3, 2, −5, 3, 5, 2, 5, 5, 6]
- **g** (box filter) = [1/3, 1/3, 1/3]
- Filter kernel ko **left se right "slide"** karo; har position par **ek output value** compute karo (multiply + sum).

![Box filter](CNN_diagrams/conv_14.png)

Step by step (har position par 3 values × 1/3 = average):

| Position | Calculation | Output |
|---|---|---|
| 1 | 4·⅓ + 3·⅓ + 2·⅓ | **3** |
| 2 | 3·⅓ + 2·⅓ + (−5)·⅓ | **0** |
| 3 | 2·⅓ + (−5)·⅓ + 3·⅓ | **0** |
| 4 | (−5)·⅓ + 3·⅓ + 5·⅓ | **1** |
| 5 | 3·⅓ + 5·⅓ + 2·⅓ | **10/3** |
| 6 | 5·⅓ + 2·⅓ + 5·⅓ | **4** |
| 7 | 2·⅓ + 5·⅓ + 5·⅓ | **4** |
| 8 | 5·⅓ + 5·⅓ + 6·⅓ | **16/3** |

**Output f∗g = [3, 0, 0, 1, 10/3, 4, 4, 16/3]** — sirf 8 values (input 10 thi).

### What to do at boundaries? (slides 23–25)
Kinaron (first aur last) par filter poora fit nahi hota → **"??"**

- **Option 1: Shrink** — boundary values chhor do; output chhota ho jata hai: [3, 0, 0, 1, 10/3, 4, 4, 16/3]
- **Option 2: Pad (often 0's)** — dono taraf **0** laga do:
  - Left: 0·⅓ + 4·⅓ + 3·⅓ = **7/3**
  - Right: 5·⅓ + 6·⅓ + 0·⅓ = **11/3**
  - Output: **[7/3, 3, 0, 0, 1, 10/3, 4, 4, 16/3, 11/3]** → size input jitna (10)

![Padding boundary](CNN_diagrams/conv_25.png)

---

## PART 4 — Convolutions on Images (2D) (conv 26–34)

**Image 5 × 5:**

|  |  |  |  |  |
|---|---|---|---|---|
| −5 | 3 | 2 | −5 | 3 |
| 4 | 3 | 2 | 1 | −3 |
| 1 | 0 | 3 | 3 | 5 |
| −2 | 0 | 1 | 4 | 4 |
| 5 | 6 | 7 | 9 | −1 |

**Kernel 3 × 3** (sharpen jaisa):

|  |  |  |
|---|---|---|
| 0 | −1 | 0 |
| −1 | 5 | −1 |
| 0 | −1 | 0 |

Kernel ko image par slide karo, har jagah **element-wise multiply + sum** → **Output 3 × 3**. (0 wale terms chhor diye; sirf center ×5 aur 4 neighbours ×(−1).)

| Output position | Calculation | Value |
|---|---|---|
| (1,1) | 5·3 + (−1)·3 + (−1)·2 + (−1)·0 + (−1)·4 = 15 − 9 | **6** |
| (1,2) | 5·2 + (−1)·2 + (−1)·1 + (−1)·3 + (−1)·3 = 10 − 9 | **1** |
| (1,3) | 5·1 + (−1)·(−5) + (−1)·(−3) + (−1)·3 + (−1)·2 = 5 + 3 | **8** |
| (2,1) | 5·0 + (−1)·3 + (−1)·0 + (−1)·1 + (−1)·3 = 0 − 7 | **−7** |
| (2,2) | 5·3 + (−1)·2 + (−1)·3 + (−1)·1 + (−1)·0 = 15 − 6 | **9** |
| (2,3) | 5·3 + (−1)·1 + (−1)·5 + (−1)·4 + (−1)·3 = 15 − 13 | **2** |
| (3,1) | 5·0 + (−1)·0 + (−1)·1 + (−1)·6 + (−1)·(−2) | **−5** |
| (3,2) | 5·1 + (−1)·3 + (−1)·4 + (−1)·7 + (−1)·0 = 5 − 14 | **−9** |
| (3,3) | 5·4 + (−1)·3 + (−1)·4 + (−1)·9 + (−1)·1 = 20 − 17 | **3** |

**Final Output 3 × 3:**

|  |  |  |
|---|---|---|
| 6 | 1 | 8 |
| −7 | 9 | 2 |
| −5 | −9 | 3 |

![2D conv first](CNN_diagrams/conv_26.png)
![2D conv last](CNN_diagrams/conv_34.png)

---

## PART 5 — Image Filters (conv 35)

**Har kernel ek alag image filter deta hai:**

| Filter | Kernel | Effect |
|---|---|---|
| **Edge detection** | [[−1,−1,−1],[−1,8,−1],[−1,−1,−1]] | Sirf edges dikhte hain |
| **Sharpen** | [[0,−1,0],[−1,5,−1],[0,−1,0]] | Image sharp |
| **Box mean** | (1/9) × [[1,1,1],[1,1,1],[1,1,1]] | Blur (average) |
| **Gaussian blur** | (1/16) × [[1,2,1],[2,4,2],[1,2,1]] | Smooth blur |

**"LET'S LEARN THESE FILTERS!"** → CNN ka main idea: filters hum haath se design nahi karte, network inhein **learn** karta hai.

![Image filters](CNN_diagrams/conv_35.png)

---

## PART 6 — Convolutions on RGB Images (conv 36–38)

- Images ki **depth** hoti hai: RGB → **3 channels**
- Image **32 × 32 × 3** (width × height × depth), filter **5 × 5 × 3**
- **Depth dimension MUST match** — filter input ki **poori depth** tak extend hota hai.
- Filter ko image par slide karo: har location par filter apply karo → **dot products**.

![RGB conv](CNN_diagrams/conv_36.png)

### Ek output number (slide 37)

$$ z_i = \mathbf{w}^T \mathbf{x}_i + b $$

- Ek waqt mein **1 number**: filter weights **w** aur image ke **i-th chunk x_i** ka dot product
- Yahan **5·5·3 = 75-dim dot product + bias**

### Activation map (slide 38)
- Filter ko **saari spatial locations** par slide karo aur saare z_i compute karo
- **Without padding: 28 × 28 locations** → output **28 × 28 × 1** = **activation map (feature map)**

![Activation map](CNN_diagrams/conv_38.png)

---

## PART 7 — Convolution Layer (conv 39–43)

- **Ek aur filter** (different weights) lagao → ek aur 28 × 28 activation map
- **5 filters** (har ek different weights) → **28 × 28 × 5** output = ye hai **Convolution "Layer"**

![Conv layer five filters](CNN_diagrams/conv_41.png)

### Basic conv layer define hoti hai (slide 42):
- **Filter width aur height** (depth implicitly input se aati hai)
- **Number of different filter banks** (#weight sets)
- **Har filter alag image characteristic capture karta hai**

### Different Filters (slide 43)
Har filter alag cheez pakadta hai: **horizontal edges, vertical edges, circles, squares, …** (Zeiler & Fergus, ECCV'14)

![Different filters](CNN_diagrams/conv_43.png)

---

## PART 8 — Dimensions of a Conv Layer (conv 44–58)

### Basic (slides 45–49)
- Input **7 × 7**, Filter **3 × 3** → filter 5 positions horizontal, 5 vertical → **Output 5 × 5**

### Stride (slides 50–56)
- **Stride S**: filter ko **har S-th spatial location** par apply karo, yaani image ko **subsample** karna.

| Input | Filter | Stride | Output |
|---|---|---|---|
| 7 × 7 | 3 × 3 | 1 | **5 × 5** |
| 7 × 7 | 3 × 3 | 2 | **3 × 3** |
| 7 × 7 | 3 × 3 | 3 | **? × ?** → fit nahi hota (remainder bachta hai) → **Illegal stride!** |

### Output size formula (slide 57)
Input N × N, Filter F × F, Stride S:

$$ \text{Output} = \left(\frac{N-F}{S} + 1\right) \times \left(\frac{N-F}{S} + 1\right) $$

- N=7, F=3, S=1: (7−3)/1 + 1 = **5**
- N=7, F=3, S=2: (7−3)/2 + 1 = **3**
- N=7, F=3, S=3: (7−3)/3 + 1 = **2.33** → **Fractions are illegal**

![Dimension formula](CNN_diagrams/conv_57.png)

### Bahut jaldi shrink hona (slide 58)
32×32×3 → (5 filters 5×5×3, Conv+ReLU) → **28×28×5** → (8 filters 5×5×5) → **24×24×8** → (12 filters 5×5×8) → **20×20×12**
- **32 → 28 → 24 → 20** itni jaldi shrink karna **typically achha idea nahi**.
- Note: har layer mein filter ki depth = pichhli layer ke filters ki ginti (3, 5, 8).

![Shrinking](CNN_diagrams/conv_58.png)

---

## PART 9 — Padding (conv 59–62)

**Why padding?**
- Sizes **bahut jaldi chhote** ho jate hain
- **Corner pixel sirf ek dafa** use hota hai (info loss)

**Example:** Input 7×7, Filter 3×3, **Padding P = 1**, Stride 1 → **Output 7 × 7**
- Sab se common: **'zero' padding**

**Output size with padding:**

$$ \left(\left\lfloor \frac{N + 2P - F}{S} \right\rfloor + 1\right) \times \left(\left\lfloor \frac{N + 2P - F}{S} \right\rfloor + 1\right) $$

- ⌊ ⌋ = **floor operator** (practice mein integer division hoti hai)

![Padding](CNN_diagrams/conv_61.png)

**Types of convolutions (slide 62):**
- **Valid convolution:** koi padding nahi
- **Same convolution:** output = input size → iske liye **P = (F − 1) / 2** set karo

---

## PART 10 — Dimension + Parameters Example (conv 63–67)

**Input 32×32×3, 10 filters 5×5, Stride 1, Pad 2** (depth 3 implicitly)

- Output = (32 + 2·2 − 5)/1 + 1 = **32** → **32 × 32 × 10**
- **Parameters:** har filter = 5×5×3 + 1 (bias) = **76 params** → 76 × 10 = **760 parameters** in layer

**Quiz (slides 66–67):** Conv layer: 4 filters, kernel size 5, stride 1, no padding, RGB image. Weight tensor ki shape?
- A1: (3, 4, 5, 5) ✅ ← **sahi**
- A2: (4, 5, 5)
- A3: image ki width/height par depend
- Matlab: **3** = input channels (RGB), **4** = output size (4 filters), **5 × 5** = filter size. Image size par depend **nahi** karta.

![Weight tensor quiz](CNN_diagrams/conv_67.png)

---

## PART 11 — CNN Prototype + Learned Filters (conv 68–70)

- **ConvNet = Conv Layers aur activations ka concatenation** (Conv + ReLU → Conv + ReLU → …)
- **CNN Learned Filters:** pehli layers **Low-Level features** (edges, colors) → **Mid-Level** → **High-Level features** → **Trainable Classifier**.

![Learned filters](CNN_diagrams/conv_70.png)

---

## PART 12 — Pooling (conv 71–78)

- Pooling = **downsampling**: e.g. 224×224×64 → pool → **112×112×64** (depth same rehti hai)

![Pooling](CNN_diagrams/conv_72.png)

### Max Pooling (slide 73)
**2 × 2 filters, stride 2** — har 2×2 block ka **maximum** lo:

| Input (4×4) | | | |
|---|---|---|---|
| 3 | 1 | 3 | 5 |
| 6 | 0 | 7 | 9 |
| 3 | 2 | 1 | 4 |
| 0 | 2 | 4 | 3 |

→ max(3,1,6,0)=**6**, max(3,5,7,9)=**9**, max(3,2,0,2)=**3**, max(1,4,4,3)=**4**
→ **Pooled output = [[6, 9], [3, 4]]**

![Max pooling](CNN_diagrams/conv_73.png)

### Conv vs Pooling (slide 74)
- **Conv Layer = 'Feature Extraction'** — ek region mein feature compute karta hai
- **Pooling Layer = 'Feature Selection'** — region mein **sab se strong activation** pick karta hai

### Pooling formula (slides 75–76)
- Input: **W_in × H_in × D_in**
- **Do hyperparameters:** spatial filter extent **F**, stride **S**
- Output:
  - W_out = (W_in − F)/S + 1
  - H_out = (H_in − F)/S + 1
  - **D_out = D_in** (depth change nahi hoti)
- **Koi parameters nahi** — ye ek **fixed function** hai
- **Filter count K aur padding P** yahan meaningless hain
- **Common settings:** F = 2, S = 2 ya F = 3, S = 2

### Average Pooling (slide 77)
Same input, 2×2 filter stride 2, **average** lo:
- (3+1+6+0)/4 = **2.5**, (3+5+7+9)/4 = **6**, (3+2+0+2)/4 = **1.75**, (1+4+4+3)/4 = **3**
- **Output = [[2.5, 6], [1.75, 3]]**
- **Typically network mein deeper use hota hai.**

![Average pooling](CNN_diagrams/conv_77.png)

### CNN Prototype (slide 78)
CONV → RELU → CONV → RELU → **POOL** → (repeat) → **FC** → class scores (car, truck, airplane, ship, horse)

![CNN prototype](CNN_diagrams/conv_78.png)

---

## PART 13 — Final FC Layer + Conv vs FC (conv 79–80)

### Final Fully-Connected Layer
- Ordinary neural networks jaisi hi
- Convolutions se nikle **features se final decision** leti hai
- Typically **ek ya do FC layers**

### Convolutions vs Fully-Connected
- FC ke muqable hum **degrees of freedom restrict** karna chahte hain
  - **FC = brute force**
  - **Convolutions = structured**
- **Same filter parameters ke saath sliding window** se image features nikalna
  - **Weight sharing** ka concept
  - **Location se independent same features** extract hote hain

---

## PART 14 — Receptive Field (conv 81–87)

- **Receptive field = convolutional filter ki connectivity ka spatial extent** (ek output pixel input ke kitne pixels "dekhta" hai)
- **5×5 input, 3×3 filter → 3×3 output**: **3×3 receptive field** = 1 output pixel **9 input pixels** se connected
- **7×7 input** par do 3×3 conv layers lagao (7×7 → 5×5 → 3×3): last layer ka 1 output pixel original input par **5×5 receptive field** rakhta hai = **25 input pixels** se connected.
- Matlab: **jitni deeper layer, utna bada receptive field.**

![Receptive field 3x3](CNN_diagrams/conv_84.png)
![Receptive field 5x5](CNN_diagrams/conv_87.png)

**References:** Goodfellow et al. "Deep Learning" (2016), Chapter 9; cs231n.github.io/convolutional-networks/

---
---

# DECK 2 — CNN ARCHITECTURES

## PART 15 — Recap (arch 2–8)
Slides 2–8 Deck 1 ka recap hain: RGB par conv (32×32×3 * 5×5×3 → 28×28×1), multiple filters → conv layer, output formula (N−F)/S + 1, padding P = (F−1)/2, valid vs same, learned filters, CNN prototype. (Upar Parts 6–12 dekho.)

---

## PART 16 — LeNet (arch 9–16)  [LeCun et al. '98]

- **Digit recognition: 10 classes**
- **Input: 32×32 grayscale images** (32×32×1); example class "7"

**Architecture:**

| Layer | Operation | Output |
|---|---|---|
| Input | — | 32 × 32 × 1 |
| Conv | 5×5, s = 1 (**6 filters**) | **28 × 28 × 6** |
| Avg pool | f = 2, s = 2 | **14 × 14 × 6** |
| Conv | 5×5, s = 1 (**16 filters**) | **10 × 10 × 16** |
| Avg pool | f = 2, s = 2 | **5 × 5 × 16** |
| FC | — | **120** |
| FC | — | **84** |
| Output | — | **ŷ** (10 classes) |

Slides ke points:
- **Valid convolution:** size shrinks (32 → 28)
- "Pehli layer mein kitne conv filters?" → **6** (output depth 6)
- **Us waqt average pooling** use hoti thi, **ab max pooling** zyada common hai
- "Dusri conv mein kitne filters?" → **16** (again valid conv)
- **tanh/sigmoid activations** use hue → **ab common nahi!**
- **Conv → Pool → Conv → Pool → Conv → FC**
- **Jaise deeper jao: Width, Height ⬇, Number of Filters ⬆**
- **60k parameters**

![LeNet](CNN_diagrams/arch_10.png)
![LeNet full](CNN_diagrams/arch_16.png)

### Deep Neural Clustering (slide 17)
- Aaj **MNIST easy classification problem** mana jata hai.
- Isay **bina supervision ke (almost perfectly)** **clustering problem** ki tarah solve kar sakte hain — clustering **input space (a)** mein nahi, balke deep network ke **latent space (b, c)** mein.
- (a) k-Means, (b) Autoencoder + k-Means, (c) Proposed.

![Deep clustering](CNN_diagrams/arch_17.png)

---

## PART 17 — Benchmarks + Metrics (arch 18–19)

### Test Benchmark: ImageNet
- **ImageNet Large Scale Visual Recognition Competition (ILSVRC)** [Russakovsky et al., IJCV'15]

![ImageNet](CNN_diagrams/arch_18.png)

### Common Performance Metrics
- **Top-1 score:** check karo sample ki **top class** (highest probability) target label ke barabar hai ya nahi
- **Top-5 score:** check karo label tumhari **pehli 5 predictions** (5 highest probabilities) mein hai ya nahi
- **Top-5 error:** test samples ka **percentage** jin ke liye **sahi class top 5 predicted classes mein nahi** thi

---

## PART 18 — AlexNet (arch 20–26)  [Krizhevsky et al. NIPS'12]

- **ImageNet error aadha kar diya** (2012 mein pehla CNN; pehle Non-CNN methods)

![AlexNet error](CNN_diagrams/arch_20.png)

**Architecture:**

| Step | Operation | Output |
|---|---|---|
| Input | — | 227 × 227 × 3 |
| Conv | **11×11, s = 4**, **96 filters** | 55 × 55 × 96 |
| Max-pool | 3×3, s = 2 | 27 × 27 × 96 |
| Conv | 5×5, **same** | 27 × 27 × 256 |
| Max-pool | 3×3, s = 2 | 13 × 13 × 256 |
| Conv | 3×3, same | 13 × 13 × 384 |
| Conv | 3×3 | 13 × 13 × 384 |
| Conv | 3×3 | 13 × 13 × 256 |
| Max-pool | 3×3, s = 2 | 6 × 6 × 256 |
| FC | flatten | **9216** |
| FC | — | **4096** |
| FC | — | **4096** |
| Softmax | — | **1000 classes** |

Slides ke points:
- **Pehla filter stride 4** se size bahut kam karta hai; **96 filters**
- **Same convolutions** ka use
- LeNet jaisa: **Width, Height ⬇, Number of Filters ⬆**
- **Softmax for 1000 classes**
- **LeNet jaisa lekin bahut bada (~1000 times)**
- **tanh/sigmoid ki jagah ReLU**
- **60M parameters**

Check: 227 → (227 − 11)/4 + 1 = **55** ✓; 55 → (55 − 3)/2 + 1 = **27** ✓

![AlexNet](CNN_diagrams/arch_25.png)

---

## PART 19 — VGGNet (arch 27–34)  [Simonyan and Zisserman ICLR'15]

- **Striving for simplicity**
- **CONV = 3×3 filters, stride 1, same convolutions**
- **MAXPOOL = 2×2 filters, stride 2**

**Example (slide 28):** Input 224×224×3 → [CONV 64] × 2 (do consecutive conv layers, har ek 64 filters) → output size? → **224 × 224 × 64** (same conv). Phir maxpool → 112 × 112 × 64.

![VGG start](CNN_diagrams/arch_28.png)

- **Har stage par number of filters × 2** (64 → 128 → 256 → 512)
- **Conv → Pool → Conv → Pool → Conv → FC**
- **Jaise deeper jao: Width, Height ⬇, Number of Filters ⬆**
- **VGG-16** kehte hain: **16 layers jin mein weights** hain
- **138M parameters**
- **Bada hai lekin simplicity** usay appealing banati hai

![VGG summary](CNN_diagrams/arch_33.png)

- **Bahut saari architectures analyze ki gayin** (configurations A, A-LRN, B, C, D, E: 11 se 19 weight layers; D = VGG-16)

![VGG configs](CNN_diagrams/arch_34.png)

---

## PART 20 — Skip Connections / ResNet (arch 35–48)

### The Problem of Depth (slide 36)
- Jaise jaise layers add karo, **training mushkil** hoti hai
- **Vanishing and exploding gradients**
- Bahut deep nets kaise train karein?

### Residual Block (slides 37–40)
**Normal do layers:**
- x^L = f(W^L x^{L−1} + b^L) (Linear → Non-linearity)
- x^{L+1} = f(W^{L+1} x^L + b^{L+1})

![Residual normal](CNN_diagrams/arch_37.png)

**Skip connection ke saath** (input x^{L−1} ko seedha aage add karo):

$$ x^{L+1} = f\left(W^{L+1} x^L + b^{L+1} + x^{L-1}\right) $$

- **Main path** (Linear → Linear) + **Skip connection**

![Residual skip](CNN_diagrams/arch_39.png)

- **Usually same convolution** use hoti hai kyunke **dimensions same** chahiye (add karne ke liye)
- Warna dimensions convert karne padte hain: **learned weights ki matrix** ya **zero padding** se

### ResNet Block (slide 41)  [He et al. CVPR'16]

| Plain Net | Residual Net |
|---|---|
| x → Weight Layer → ReLU → Weight Layer → ReLU → **H(x)** | x → Weight Layer → ReLU → Weight Layer → **F(x)**, phir **F(x) + x** (identity skip) → ReLU |

![ResNet block](CNN_diagrams/arch_41.png)

### ResNet training settings (slide 42)
- **Xavier/2 initialization**
- **SGD + Momentum (0.9)**
- **Learning rate 0.1**, plateau par **10 se divide**
- **Mini-batch size 256**
- **Weight decay 1e-5**
- **No dropout**
- **ResNet-152: 60M parameters**

### ResNet results (slides 43–44)
- **ResNet ke bagair:** network deeper karo to ek point par **performance degrade** hoti hai (plain-56 ka error plain-20 se **zyada**)
- **Residual blocks ke saath:** **deeper network = better performance** (ResNet-110 < ResNet-56 < … error)

![Without ResNet](CNN_diagrams/arch_43.png)
![With ResNet](CNN_diagrams/arch_44.png)

### Why do ResNets Work? (slides 45–48)
- Agar block ke weights aur bias **~zero** ho jayein:
  - x^{L+1} = f(W^{L+1}x^L + b^{L+1} + x^{L−1}) → **x^{L+1} = f(x^{L−1})**
- Yaani **same values rakhi aur ek non-linearity add ki**
- **Identity residual block ke liye seekhna aasaan hai**
- **Guarantee: performance hurt nahi karega, sirf improve kar sakta hai**

![Why ResNet works](CNN_diagrams/arch_46.png)
![Identity easy](CNN_diagrams/arch_48.png)

---

## PART 21 — 1×1 Convolutions (arch 49–57)

- Recall: 5×5 image * 3×3 kernel → 3×3 output
- **1×1 kernel** (value **2**) 5×5 image par: output size? → **5 × 5** (same)
  - −5 × 2 = −10, … , −1 × 2 = −2 → har value **×2**
- **1×1 kernel: dimensions same rakhta hai aur input ko scale karta hai** (1 channel par)

![1x1 conv](CNN_diagrams/arch_53.png)

- 32×32×3 input par 1×1 conv = **3 neuron fully connected layer jaisa** (har pixel ke 3 channels ka weighted sum → 1 output)

![1x1 as FC](CNN_diagrams/arch_55.png)

- Hamesha ki tarah **zyada filters**: 32×32×3 + **5 filters 1×1×3** → **32×32×5** [Li et al. 2013]

![1x1 multiple](CNN_diagrams/arch_56.png)

### Using 1×1 Convolutions (slide 57)
- **Number of channels shrink** karne ke liye: 32×32×**200** → **32 Conv 1×1×200 + ReLU** → 32×32×**32**
- **Non-linearity bhi add** karta hai → zyada complex functions learn ho sakte hain

![Using 1x1](CNN_diagrams/arch_57.png)

---

## PART 22 — Inception Layer / GoogLeNet (arch 58–65)  [Szegedy et al CVPR'15]

### Idea (slide 59)
- **Filter sizes choose karte thak gaye? Sab use karo!**
- Previous layer par parallel: **1×1 conv, 3×3 conv, 5×5 conv, 3×3 max pooling** → **filter concatenation**
- **Sab same convolutions**
- **3×3 max pooling stride 1** ke saath (taa ke size same rahe)

![Inception idea](CNN_diagrams/arch_59.png)

### Naive version ka output (slide 60)
Previous layer 28×28×192:
- 1×1 conv → 28×28×64
- 3×3 conv → 28×28×128
- 5×5 conv → 28×28×32
- 3×3 max pool → 28×28×**192** (pooling depth change nahi karti)
- Concatenate → **28 × 28 × 416** → **Not sustainable!** (depth har layer par barhti jayegi)

![Inception naive](CNN_diagrams/arch_60.png)

### Computational Cost (slides 61–62)
**Direct:** 32×32×200 → **92 Conv 5×5×200 + ReLU** → 32×32×92
- Output ki **1 value** ke liye: 5×5×200 multiplications
- Total = **5×5×200 × 32×32×92 ≈ 470 million**

![Cost direct](CNN_diagrams/arch_61.png)

**1×1 bottleneck ke saath:** 32×32×200 → **16 Conv 1×1 + ReLU** → 32×32×16 → **92 Conv 5×5 + ReLU** → 32×32×92
- 1×1×200 × 32×32×16 ≈ 3.3 million
- 5×5×16 × 32×32×92 ≈ 37.7 million
- Total **≈ 40 million** → **Multiplications 1/10 kam!**

![Cost with 1x1](CNN_diagrams/arch_62.png)

### (a) Naive vs (b) Dimensionality reduction (slide 63)
- (b) mein 3×3 aur 5×5 se **pehle 1×1 conv**, aur max pooling ke **baad 1×1 conv**

![Inception versions](CNN_diagrams/arch_63.png)

### Inception Layer: Dimensions (slide 64)
Previous 28×28×192:
- 1×1 conv → **28×28×64**
- 1×1 (→28×28×96) → 3×3 conv → **28×28×128**
- 1×1 (→28×28×16) → 5×5 conv → **28×28×32**
- 3×3 max pool (→28×28×192) → 1×1 conv → **28×28×32**
- Concatenation → **28 × 28 × 256** (64+128+32+32)
- Pooling ke baad 1×1 isliye: **hum nahi chahte ke max pool ka result output ka almost saara hissa le le**

![Inception dims](CNN_diagrams/arch_64.png)

### GoogLeNet (slide 65)
- Bahut saare **Inception blocks** stack kiye
- **Extra max pool layers** dimensionality kam karne ke liye

![GoogLeNet](CNN_diagrams/arch_65.png)

---

## PART 23 — Xception Net + Depthwise Separable Conv (arch 66–72)

### Xception Net [Chollet CVPR'17]
- **"Extreme version of Inception"**: normal convolutions ki jagah **(modified) Depthwise Separable Convolutions**
- **36 conv layers**, kai **modules** mein, **skip connections** ke saath
- **Inception Net V3 se behtar**

### Depth-wise separable convolutions
- **Normal convolutions saare channels par act karti hain** (12×12×3 input, 5×5×3 filter → 8×8 output; 256 filters → 8×8×256)

![Normal conv](CNN_diagrams/arch_67.png)

- **Depth-wise:** filters sirf **certain depths** par apply hote hain. Normal conv mein **groups = 1**, yahan **groups = 3** (har channel ka apna 5×5×1 filter → 8×8×3)
  - `torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, groups=3)`
  - `torch.nn.ConvTranspose2d(..., groups=3)`
- **Problem:** depth size **hamesha same** rehta hai (3 in → 3 out)

![Depthwise](CNN_diagrams/arch_68.png)

- **Solution: 1×1 convs!** (8×8×3 par 1×1×3 filters → depth jitni chahiye, e.g. 256)

![Depthwise + 1x1](CNN_diagrams/arch_70.png)

### But why? — Computation (slides 71–72)

| Method | Kernels | Multiplications |
|---|---|---|
| **Original convolution** | 256 kernels 5×5×3 | 256×5×5×3 × (8×8 locations) = **1,228,800** |
| **Depth-wise conv** | 3 kernels 5×5×1 | 5×5×3 × (8×8) = **4,800** |
| **1×1 convolution** | 256 kernels 1×1×3 | 256×1×1×3 × (8×8) = **49,152** |

Depthwise separable total = 4,800 + 49,152 = **53,952** vs 1,228,800 → **Less computation!**

![But why](CNN_diagrams/arch_72.png)

---

## PART 24 — ImageNet Benchmark Summary (arch 73)

ImageNet Classification **top-5 error (%)**:

| Model | Year | Layers | Top-5 error |
|---|---|---|---|
| ILSVRC 2010 | 2010 | Shallow | 28.2 |
| ILSVRC 2011 | 2011 | Shallow | 25.8 |
| **AlexNet** | 2012 | 8 | 16.4 |
| ZF | 2013 | 8 | 11.7 |
| **VGG** | 2014 | 19 | 7.3 |
| **GoogLeNet** | 2014 | 22 | 6.66 |
| **Xception** | 2016 | 36 | 5.5 |
| **ResNet** | 2015 | **152** | 3.57 |
| Trimps-Soushen | 2016 | — | 2.99 |
| SENet | 2017 | — | 2.25 |

→ **"Revolution of Depth"** — layers barhte gaye, error girta gaya.

![ImageNet benchmark](CNN_diagrams/arch_73.png)

---

## PART 25 — Fully Convolutional Network (FCN) (arch 74–79)

### Classification Network (slide 75)
- 227×227 → 55×55 → 27×27 → 13×13 (**convolution**) → **fully connected** → "tabby cat"

![Classification net](CNN_diagrams/arch_75.png)

### Becoming Fully Convolutional (slides 76–77)
- **Fully connected layers ko convolutional layers mein convert karo!** → last mein **1×1** output
- Ab koi bhi size H × W input: H/4×W/4 → H/8×W/8 → H/16×W/16 → **H/32 × W/32**

![FCN 1](CNN_diagrams/arch_76.png)
![FCN 2](CNN_diagrams/arch_77.png)

### Upsampling Output (slides 78–79)  [Long and Shelhamer '15]
- H/32 × W/32 se wapas **H × W** tak upsample karo → **Semantic Segmentation** (har pixel ki class)
- Sawal: **input size par wapas kaise jayein?**

![FCN upsampling](CNN_diagrams/arch_78.png)

---

## PART 26 — Types of Upsampling (arch 80–84)

### 1. Interpolation
- Chhoti grid ko badi grid mein → beech ki values kaise bharein? ("?")
- **Nearest neighbor**, **Bilinear**, **Bicubic** interpolation (original image × 10)
- **Few artifacts**

![Upsampling question](CNN_diagrams/arch_80.png)
![Interpolation](CNN_diagrams/arch_81.png)

### 2. Transposed conv
- Values ko spread karo (beech mein khali/zero) **+ CONVS** → ✅ **efficient**

![Transposed conv](CNN_diagrams/arch_83.png)

- **Transposed convolution** = **Unpooling + Convolution filter (learned)**
- **Input 3×3 → Output 5×5**
- Isay **up-convolution** bhi kehte hain (**never "deconvolution"**)

![Transposed conv 3x3 to 5x5](CNN_diagrams/arch_84.png)

---

## PART 27 — Refined Outputs + U-Net (arch 85–88)  [Ronneberger et al. MICCAI'15]

### Refined Outputs
- **Unpooling + conv** operations ka cascade → **encoder-decoder architecture**
- Aur refined: **skip connections wale autoencoders (aka U-Net)**

### U-Net architecture
- Har **blue box = multichannel feature map**; channels box ke upar, dimensions side par
- **White boxes = copied feature maps** (skip connection se)
- Arrows: conv 3×3 + ReLU, copy and crop, max pool 2×2, up-conv 2×2, conv 1×1

![U-Net](CNN_diagrams/arch_86.png)

### U-Net: Encoder — Left side, Contraction Path
- **Image ka context capture** karta hai
- Typical CNN architecture follow karta hai:
  - **2 unpadded 3×3 convolutions** baar baar
  - Har ek ke baad **ReLU**
  - **2×2 maxpooling, stride 2** se downsampling
  - **Har downsampling step par # channels double**
- → **Height, Width ⬇, Depth ⬆**

![U-Net encoder](CNN_diagrams/arch_87.png)

### U-Net: Decoder — Right side, Expansion Path
- **Upsampling** taa ke spatial locations recover hon aur **har pixel ko class label** mile
  - **2×2 up-convolution** jo input channels **aadhe** karti hai
  - **Skip Connections:** up-convolutions ke outputs encoder ke feature maps ke saath **concatenate**
  - Phir **2 ordinary 3×3 convs**
  - **Final layer: 1×1 conv** jo **64 channels ko # classes** par map karti hai
- → **Height, Width ⬆, Depth ⬇**

![U-Net decoder](CNN_diagrams/arch_88.png)

**References:** AlexNet [Krizhevsky 2012], VGGNet [Simonyan & Zisserman 2014], ResNet [He 2015], GoogLeNet [Szegedy 2014], Xception [Chollet 2016], Fast R-CNN [Girshick 2015], U-Net [Ronneberger 2015], EfficientNet [Tan & Le 2019]

---

# QUICK REVISION — Exam ke liye yaad rakho

| Concept | Ek line |
|---|---|
| FC on images | 1000×1000×3 + 1000 neurons = **3 billion weights** → impractical |
| Weight sharing | Same filter poori image par → kam params, location-independent features |
| Conv output | **⌊(N + 2P − F)/S⌋ + 1** |
| Same conv padding | **P = (F − 1)/2** |
| Valid conv | No padding, size shrinks |
| Conv params | (F×F×D_in + 1) × K → e.g. 5×5×3+1 = 76 × 10 = **760** |
| Weight tensor | (in_ch, #filters, F, F) as in slide → **(3, 4, 5, 5)** |
| Pooling | No params, **D_out = D_in**, common F=2,S=2 |
| Conv vs Pool | Feature **extraction** vs feature **selection** |
| Receptive field | Do 3×3 convs → **5×5** (25 pixels) |
| LeNet | 32×32×1, 6 & 16 filters, avg pool, tanh/sigmoid, **60k** params |
| AlexNet | 227×227×3, 11×11 s4 96 filters, ReLU, **60M** params, 1000-class softmax |
| VGG-16 | 3×3 s1 same + 2×2 maxpool s2, filters ×2, **138M** params |
| ResNet | **x^{L+1} = f(W x^L + b + x^{L−1})**, identity easy, ResNet-152 **60M** |
| 1×1 conv | Channels shrink + non-linearity; = FC per pixel |
| Inception | 1×1, 3×3, 5×5, maxpool parallel + concat; 1×1 bottleneck: **470M → 40M** |
| Depthwise sep. | groups = channels + 1×1 conv: **1,228,800 → 4,800 + 49,152** |
| FCN | FC → conv, upsample for segmentation |
| Transposed conv | Unpooling + learned conv, "up-convolution", **never deconvolution** |
| U-Net | Encoder (H,W ⬇ depth ⬆) + decoder (H,W ⬆ depth ⬇) + skip concat, final 1×1 → #classes |
