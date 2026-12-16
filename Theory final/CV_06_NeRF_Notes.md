# Computer Vision — Part 6: NeRF (Neural Radiance Fields) — Learning Notes

> Do decks ek saath:
> - **"Neural Radiance Fields"** — Ben Mildenhall (CS294-158, Spring 2024, 145 slides) → `nb_XXX`
> - **"Introduction to Neural Radiance Fields"** — Syed Bilal Ahsan (52 slides) → `ns_XXX`
>
> Pehli dafa seekhne ke liye: har concept mein **"Samjho"** wala hissa **kyun / kaise** batata hai. Sirf slides ka content (ek jagah chhota sa apna number example hai — wahan likha hai).
> Diagrams `NeRF_diagrams` folder mein hain — wo folder is file ke saath rakhein.

---

## 0. Pehle background — 3D kis kaam ka? (nb 3–11, ns 2–11)

**3D ke teen bade use:**

| Use | Example |
|---|---|
| **Measurement** | Self-driving car ka LiDAR (3D points + boxes), phone se kamre ki naap |
| **Simulation** | Ghar ka 3D design, movies ke VFX (building girna) |
| **Interface** | Games (Fortnite), VR/AR headsets |

![Measurement](NeRF_diagrams/nb_004.png)
![Simulation](NeRF_diagrams/nb_006.png)
![Interface](NeRF_diagrams/nb_008.png)

**Perspective for 3D:**
- **Computer Graphics: 3D → 2D** (3D scene se image banao)
- **Computer Vision: 2D → 3D** (images se 3D samjho)
- **Novel View Synthesis: 2D collection → 2D** (kai photos se **nayi jagah se** ek nayi photo banao)

![Perspective](NeRF_diagrams/ns_009.png)
![Novel view synthesis](NeRF_diagrams/ns_010.png)

**Reconstruction vs Generation:**
- **Reconstruction:** bahut saari observations/measurements lo, unhein **invert** karke asal signal wapas nikalo (e.g. 100 photos → 3D scene)
- **Generation:** kuch **high-level inputs** lo (e.g. text), aur bade dataset se seekhi **conditional distribution** se sample karo
- 3D ka faida: **Consistency and Controllability** — har angle se scene **same (consistent)** dikhe aur camera ko hum **control** kar sakein

![Consistency](NeRF_diagrams/nb_011.png)

---

## 1. NeRF kya hai? (nb 12–18, ns 16–20)

> **NeRF (neural radiance fields) ek method hai novel view synthesis ke liye.**

### Forward vs Inverse rendering
- **"Forward" rendering:** scene (geometry, materials, light) pata hai → **image banao** (graphics; photo aur computer rendering lagbhag same)
- **Inverse rendering:** **images capture karo** → **scene reconstruct karo** aur **naye views render** karo

![Forward rendering](NeRF_diagrams/nb_014.png)
![Inverse rendering](NeRF_diagrams/nb_015.png)

### Subproblem: view synthesis
- Path tracing se hum camera bhi hila sakte aur scene ki **har cheez edit** (geometry, materials, lighting) kar sakte
- NeRF zyada tar **aasaan masla** dekhta hai: **sirf camera hilana** ho to?

![View synthesis](NeRF_diagrams/nb_017.png)

> **Samjho:** Motorcycle ki 50 photos alag angles se lo. NeRF unse scene "seekh" leta hai, phir aap **kisi bhi naye angle** se photo bana sakte ho jo kabhi li hi nahi gayi.

Paper: **"NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis"**, ECCV 2020 — Mildenhall, Srinivasan, Tancik, Barron, Ramamoorthi, Ng.

---

## 2. 3D ko represent kaise karein? (ns 12–21)

**3D Reconstruction from Images** — input: images with **known calibrations and poses** (camera kahan tha, kis taraf dekh raha tha)

![3D recon input](NeRF_diagrams/ns_012.png)

### Explicit representations
- **Point clouds** (3D points ka dher), **Meshes** (triangles ki surface)

![Explicit](NeRF_diagrams/ns_013.png)

### Implicit representations — Signed Distance Function (SDF)
- Har point ki **surface se doori**: andar negative, bahar positive, **surface = 0**
- Values **voxel grid** mein store; surface = jahan distance 0
- **Masle:** **memory intensive** (poora grid), aur **Lambertian surfaces assume** karta hai (har taraf se same rang — chamak/reflection nahi)

![SDF](NeRF_diagrams/ns_014.png)
![SDF problems](NeRF_diagrams/ns_015.png)

> **Samjho:** "Lambertian" = matte surface, har angle se ek jaisa rang (jaise kaghaz). Asal duniya mein shisha, chamakti gaadi angle ke saath rang badalti hai — ye **non-Lambertian** hai.

### NeRF ka faida
- **High-quality 3D geometry**
- **Non-Lambertian surfaces** (chamak, reflections) handle karta hai
- **Compact representation** (e.g. iMAP mein **~1MB**)

---

## 3. NeRF ka poora pipeline — 4 steps (nb 19–27)

1. **Input images aur unke camera poses** lo (images se camera poses nikalna ab **"solved"** mana jata hai)
2. Har pixel se ek **ray** nikalo aur ray par **3D points sample** karo
3. Har point par **scene representation F_Ω (ek MLP) se color + opacity** poocho
4. **Volumetric rendering** se un points ko jod kar **ray ka color** nikalo
5. **Rendering loss optimize** karo (input image ke pixel colors ke muqable):

$$ \min_{\Omega} \sum_i \left\| \text{render}^{(i)}(F_\Omega) - I^{(i)}_{gt} \right\|^2 $$

![Sample points](NeRF_diagrams/nb_022.png)
![Query MLP](NeRF_diagrams/nb_023.png)
![Volume render](NeRF_diagrams/nb_024.png)
![Loss](NeRF_diagrams/nb_025.png)

> **Samjho:** Network ko koi 3D ground truth nahi diya jata — sirf photos. Wo scene ka andaza lagata hai, us andaze se photo **render** karta hai, asli photo se **compare** karta hai, aur galti ke hisaab se khud ko theek karta hai. Kyunke rendering **differentiable** hai, gradient seedha network tak jata hai.

---

## 4. Volume Rendering (nb 29–91, ns 22–28) — sab se important hissa

### 4.1 Surface vs Volume rendering
- **Neural Volumetric Rendering:** continuous, **differentiable** rendering model — **bina exact ray/surface intersection** ke
- **Surface rendering:** geometry par loop karo, dekho **ray kahan surface se takrati** hai (hit/no hit — ye "jump" differentiable nahi)
- **Volume rendering:** **ray ke points par loop** karo, har point par geometry **query** karo

![Volumetric](NeRF_diagrams/nb_030.png)
![Surface rendering](NeRF_diagrams/nb_032.png)
![Volume rendering](NeRF_diagrams/nb_033.png)

### 4.2 History (short)
- Theory **physics** se 1980s mein li gayi: **absorption, emission, out-scattering / in-scattering** (Chandrasekhar 1950, Kajiya 1984)
- **Alpha compositing** VFX movies ke liye bana (Porter & Duff 1984)
- **Medical data visualize** karne ke liye adapt hua (Levoy 1988, Max 1995)
- Geometry/materials **per-voxel** store bhi ho sakte (sparse voxel octrees, voxel hashing)
- NeRF ke liye **simplify**: sirf **absorption + emission**, scattering nahi

### 4.3 Scene = tiny colored particles ka badal
- **Scene ek cloud hai chhote rangeen particles ka**
- Ray: **r(t) = o + t·d** (o = camera origin, d = direction, t = doori)
- Agar ray **t** doori par kisi particle se takraye → us ka color **c(t)** return

![Particles](NeRF_diagrams/nb_043.png)

### 4.4 Ray "hit" ka matlab — probability
- **P[hit at t] = σ(t) dt** — chhote interval dt mein particle se takrane ka chance
- **σ = "volume density"** (us jagah kitna "maal" bhara hai)

![Density](NeRF_diagrams/nb_044.png)

- **T(t) = "transmittance"** = **P[t se pehle koi hit nahi]** = ray kitni "zinda" bach ke t tak pahunchi
- **P[first hit at t] = P[no hit before t] × P[hit at t] = T(t) σ(t) dt**

![First hit](NeRF_diagrams/nb_046.png)

> **Samjho:** Dhund (fog) mein torch ki roshni socho. Agar beech mein ghana dhuan (σ zyada) hai to roshni wahin ruk jati hai aur peeche ki cheez nahi dikhti. **T** batata hai kitni roshni ab tak bachi hai; **σ** batata hai is jagah kitni ruk rahi hai. Dono ka product = is point ka **image mein hissa**.

### 4.5 T ka formula (derivation)
Probability fact: **P[no hit before t+dt] = P[no hit before t] × P[no hit at t]**

$$ T(t+dt) = T(t)\,(1 - \sigma(t)dt) $$

- Taylor expansion: T(t) + T′(t)dt = T(t) − T(t)σ(t)dt
- Rearrange: T′(t)/T(t) dt = −σ(t) dt
- Integrate: log T(t) = −∫ σ(s) ds
- Exponentiate:

$$ T(t) = \exp\left(-\int_{t_0}^{t} \sigma(s)\, ds\right) $$

- Interesting: **σ(t) = −d/dt log T(t)** — density ek **"score function"** hai, isliye isay **normalize karne ki zaroorat nahi**

**PDF for ray termination:** P[first hit at t] = exp(−∫σ ds) σ(t) dt = **T(t) σ(t) dt** (sirf σ par depend)

![PDF](NeRF_diagrams/nb_057.png)

**Ray ka expected color** (nested integral — T ke andar bhi integral hai):

$$ C = \int_{t_0}^{t_1} T(t)\,\sigma(t)\,c(t)\, dt $$

### 4.6 Computer par kaise nikalein — Quadrature (nb 59–75)
- Ray ko **n segments** mein todo: endpoints **{t₁, …, t_{n+1}}**, lengths **δᵢ = t_{i+1} − tᵢ**
- Har segment mein **σᵢ aur cᵢ constant** maan lo

![Segments](NeRF_diagrams/nb_062.png)

- **Caveat:** density/color constant hone se **transmittance constant nahi** hoti — jab σᵢ zyada ho, segment ka **pehla hissa baad wale hisse ko block** karta hai
- T ko do hisson mein:
  - **Tᵢ = exp(−Σ_{j<i} σⱼδⱼ)** → **"Pichhle saare segments ne kitni roshni roki?"**
  - **exp(−σᵢ(t − tᵢ))** → **"Current segment ke andar kitni roki?"**

![T piecewise](NeRF_diagrams/nb_068.png)
![T inside segment](NeRF_diagrams/nb_069.png)

- Substitute + integrate → σᵢ cancel ho jata hai:

$$ C \approx \sum_{i=1}^{n} T_i\,\big(1 - \exp(-\sigma_i \delta_i)\big)\, c_i $$

### 4.7 Alpha compositing se connection — FINAL formula

$$ \alpha_i = 1 - \exp(-\sigma_i \delta_i) \qquad T_i = \prod_{j=1}^{i-1}(1 - \alpha_j) \qquad C \approx \sum_{i=1}^{n} T_i\, \alpha_i\, c_i $$

| Term | Matlab |
|---|---|
| **αᵢ** | Segment i ki **opacity** — **"is segment ne kitni roshni di/roki"** (0 = khaali, 1 = bilkul thos) |
| **Tᵢ** | **"Pichhle segments ne kitni roshni block ki"** — kitni roshni yahan tak pahunchi |
| **Tᵢαᵢ** | Segment i ka **weight** (image mein hissa) |
| **cᵢ** | Segment i ka color |

![Summary formula](NeRF_diagrams/nb_076.png)
![Visibility formula](NeRF_diagrams/ns_026.png)
![Weights graph](NeRF_diagrams/ns_028.png)

> **Samjho — chhota example (apna, slides ka nahi):** Ray par 3 points: pehla khaali (α₁ = 0), doosra laal deewar (α₂ = 0.9), teesra neela (α₃ = 1).
> T₁ = 1, T₂ = (1−0) = 1, T₃ = (1−0)(1−0.9) = 0.1.
> Weights: 1·0 = 0, 1·0.9 = **0.9**, 0.1·1 = **0.1** → pixel **90% laal + 10% neela**. Deewar ke peeche wali cheez sirf thodi si "chhan" kar aati hai — bilkul real duniya jaisa.

- **Volume rendering trivially differentiable** hai — **c aur σ dono** ke respect mein. Isi liye gradient descent se seekh sakte hain. ✔ **Fully differentiable!**

### 4.8 Rendering weights ka faida (nb 78–91)
- **Tᵢαᵢ** = ray ke along ek **probability distribution** (kahan ray "ruki")
- **Alpha mattes / compositing:** object ko background se alag kar ke jodna (NeRF, DreamFusion waghera)
- **Weights 3D function nahi** — **ray par depend** karte hain (transmittance ki wajah se): same point ek ray par dikhe, doosri par chhupa ho

![Weights depend on ray](NeRF_diagrams/nb_084.png)

- **Expected depth:** **t̄ = Σ Tᵢαᵢtᵢ** — NeRF depth maps aise banti hain (**mean** ya **median** depth bhi)

![Depth](NeRF_diagrams/nb_087.png)

- Kisi bhi 3D quantity **v** ko 2D image mein render: **Σ Tᵢαᵢvᵢ** — e.g. **semantic feature maps** (Feature Field Distillation, Neural Feature Fusion Fields)
- **Density as geometry:** density ke **gradient** se **normal vectors**

![Other quantities](NeRF_diagrams/nb_090.png)
![Normals](NeRF_diagrams/nb_091.png)

---

## 5. NeRF ka Network — Scene Representation (nb 92–95, ns 29–32, 40–43)

### Coordinate-based Neural Network
- **MLP:** input = **coordinate**, output = **us coordinate par value**
- Pehle bhi use hua: DeepSDF (x,y,z → distance), Occupancy Networks (→ occupancy), Scene Representation Networks, Differentiable Volumetric Rendering

![Coordinate MLP](NeRF_diagrams/nb_094.png)

### NeRF ka F_Θ
- **Input:** 3D point **(x, y, z)** + ray direction **(θ, φ)** → **5D**
- **Output:** color **(RGB)** + density **σ**
- **Continuous** scene representation (discrete voxel volumes ke bajaye) — kisi bhi point par poochh sakte ho

![F theta](NeRF_diagrams/ns_031.png)

### Architecture (Important Details)
- **γ(x, y, z)** → MLP layers → **volume density σ** + **256D feature**
- 256D feature + **γ(θ, φ)** → chhoti MLP → **color c**
- **Density viewing direction par depend nahi karti** (cheez wahan hai ya nahi, ye angle se nahi badalta) — lekin **color direction par depend** karta hai (chamak/reflection)

![Architecture](NeRF_diagrams/ns_043.png)

> **Samjho:** Isi design se NeRF **non-Lambertian** effects (chamak) seekh leta hai. Example: jahaz ke side wale point ka rang alag directions se alag (outgoing radiance distribution), paani ki surface ka bhi.

![View dependence](NeRF_diagrams/nb_139.png)

---

## 6. Positional Encoding (nb 96–109, ns 42–44)

### Masla
- **Challenge:** MLPs **high-frequency functions** (tez badalne wali detail) represent karne mein kamzor hain (Rahaman 2019, Basri 2020)
- Example: image ko MLP se represent karo — (x, y) → (R, G, B). Iteration 1000 par **MLP output dhundla**, supervision image sharp

![Blurry MLP](NeRF_diagrams/nb_098.png)

### Solution: Fourier features / Positional encoding
- Seedha x dene ke bajaye **sin(2^ω x)** jaisi kai frequencies do:

$$ \gamma(p) = \big(\sin(2^0\pi p), \cos(2^0\pi p), \dots, \sin(2^{L-1}\pi p), \cos(2^{L-1}\pi p)\big) $$

- **Network ko high-frequency variations preserve** karne mein madad — **transformers ke positional encoding** jaisa idea

![Encoded input](NeRF_diagrams/nb_100.png)
![Standard vs Fourier](NeRF_diagrams/nb_101.png)

### Kyun madad karta hai? — A/B example (nb 102–106)
- Do points **A = (0.36, 0.5)** aur **B = (0.38, 0.5)** — bilkul **paas paas**, lekin A ka target **safed**, B ka **laal** (triangle ka kinara beech mein hai)
- Bina encoding: inputs lagbhag same → MLP ke liye **alag output dena mushkil** (wo smooth function seekhta hai)
- **Positional encoding ke saath:** high-frequency sin/cos mein A aur B ke inputs **kaafi alag** dikhte hain → MLP aasaani se alag outputs de deta hai

![A B problem](NeRF_diagrams/nb_103.png)
![With PE](NeRF_diagrams/nb_106.png)

> **Samjho:** Positional encoding **chhote farq ko bada** kar deta hai — jaise magnifying glass. Taa ke network sharp edges aur barik texture bana sake.

- **Performance max encoding frequency par depend** karti hai (bahut kam → dhundla, bahut zyada → noise)
- Coordinate MLPs kisi bhi **low-dimensional array** ki jagah le sakte hain: **3D shape, 3D MRI, 3D NeRF** — encoding ke saath sab sharp

![PE everywhere](NeRF_diagrams/nb_108.png)
![NeRF with/without PE](NeRF_diagrams/nb_109.png)

- ns deck: **Pure 5D coordinates** → dhundla gargoyle; **Input encoding** → sharp

![Gargoyle](NeRF_diagrams/ns_044.png)

---

## 7. NeRF Training — Volume Sampling + Loss (ns 33–39)

### Volume Sampling
- Ray ko **near plane** se **far plane** tak **barabar intervals** mein todo
- Har interval ke andar **uniform random** point (har iteration alag) → **continuous sampling of the volume** (sirf fixed points nahi)

![Volume sampling](NeRF_diagrams/ns_034.png)

### Hierarchical Volume Sampling
- **Coarse sampling (coarse network):** barabar intervals mein uniform sampling
- **"Fine" sampling ("fine" network):** **observed densities ke hisaab se** sample — jahan σ zyada (object hai) wahan **zyada points**
- **Saare samples** (coarse + fine) volume rendering mein use

![Hierarchical](NeRF_diagrams/ns_036.png)
![Fine samples](NeRF_diagrams/ns_038.png)

> **Samjho:** Khaali hawa mein points waste karne ka faida nahi. Pehle mota andaza lagao (coarse) ke object kahan hai, phir **wahin zyada dhyan** do (fine). Kam computation, zyada detail.

### Loss

$$ \mathcal{L} = \sum_{r \in \mathcal{R}} \Big[ \big\|\hat C_c(r) - C(r)\big\|_2^2 + \big\|\hat C_f(r) - C(r)\big\|_2^2 \Big] $$

- **Ĉ_c(r)** = coarse network ka predicted color, **Ĉ_f(r)** = fine network ka, **C(r)** = asli image ka (**ground truth**) color; **R** = batch ki rays

![Loss](NeRF_diagrams/ns_039.png)

### Results
- NeRF ka comparison **SRN (Sitzmann 2019)** aur **Neural Volumes (Lombardi 2019)** se — NeRF bahut **sharp** (ship, drums)

![Results vs SRN](NeRF_diagrams/ns_046.png)

---

## 8. Behtar Scene Representations (nb 110–127)

### Encoding ko learn kar sakte hain?
- Phase/frequency optimize karo taa ke A sahi ho → lekin **B bhi badal jata hai** (sin wave poori jagah phaili hai — **global**) → optimization mushkil
- Chahiye: **local extent wali learnable encoding**
- **Solution: Feature Grids (voxels)** — har grid point par learnable features
- **Challenge: Resolution** (zyada detail = bahut bada grid)

### Interpolation se continuous
- Point grid ke 4 corners A, B, C, D ke beech → **bilinear interpolation**:

$$ \beta(\alpha A + (1-\alpha)B) + (1-\beta)(\alpha C + (1-\alpha)D) $$

![Interpolation](NeRF_diagrams/nb_117.png)

- **Feature grids effective** hain (DVGO — Direct Voxel Grid Optimization, super-fast convergence)

![Feature grids](NeRF_diagrams/nb_118.png)

### Compression techniques (bade grid ko chhota karna)

| Technique | Idea | Examples |
|---|---|---|
| **Sparsity** | Optimize → khaali voxels hatao (sparsify) → upsample → repeat | NSVF, **Plenoxels**, DVGO |
| **Low Rank** | 3D grid ko **vectors/matrices ke product** se banao (v₁×v₂×v₃, v₁×M₁) | **TensoRF**, EG3D |
| **Dictionary** | Bada feature grid → chhoti **dictionary** (hash table), collisions allowed | **Instant NGP** (multiresolution hash encoding) |

![Sparsity](NeRF_diagrams/nb_120.png)
![Low rank](NeRF_diagrams/nb_121.png)
![Dictionary](NeRF_diagrams/nb_122.png)

- **Feature grids as MLP encodings:** position → feature grid → MLP

### Geometry representations dobara
| Mesh | Voxel |
|---|---|
| ✔ Small memory footprint | ✔ Easy to optimize |
| ✘ Hard to optimize | ✘ Large memory footprint |

![Mesh vs voxel](NeRF_diagrams/nb_124.png)

### MLPs required nahi… (Plenoxels)
- **Sparse voxel grid** + **trilinear interpolation** + **spherical harmonics** (color) + **volumetric rendering** + optimization (reconstruction loss + TV) — **bina neural network ke**

![Plenoxels](NeRF_diagrams/nb_125.png)

- **Lekin MLPs convenient hain:** feature grid ke saath extra inputs aasaani se: **view direction, appearance embedding, time**

---

## 9. Takeaways (nb 132–144)

Chaar cheezein jo NeRF mein hain — **(in mein se koi bhi NeRF ne khud propose nahi ki thi!)**:

| Takeaway | Verdict |
|---|---|
| 1. **MLP for 3D shape** | **Not great** (lekin compression ki taraf zaroori qadam) |
| 2. **MLP for view-dependent appearance** | **Pretty good** |
| 3. **Single scene 3D reconstruction** | **Good** |
| 4. **Differentiable volume rendering** | **Very good** |

![Takeaways](NeRF_diagrams/nb_132.png)

- **MLPs surprisingly achhe regularizers** hain (DynIBaR, Tracking Everything Everywhere) — **Deep Image Prior** se pehle se pata tha
- **MLPs as compression:**
  - Weights itne chhote karna mushkil ke **JPEG / MP4** se compete karein
  - Lekin wo codecs **differentiable / optimization-friendly nahi**
  - **Sparse signals** ko **inverse problem** mein recover karne mein MLPs ko faida hai
- **View-dependent appearance** ke tareeqe: **small MLP**, **spherical harmonics**, **spherical Gaussians**
  - Spherical Gaussians: **C = c_d + Σᵢ cᵢ exp(λᵢ(μᵢ·d − 1))** (diffuse + kuch "chamak ke lobes")

![Spherical Gaussians](NeRF_diagrams/nb_140.png)

- **Differentiable volume rendering** optimization **bahut tezi se converge** hoti hai (Instant NGP — seconds mein)

---

## 10. NeRF Extensions (ns 50)
- **pixelNeRF:** ek ya kuch images se NeRF
- **Light Field Networks:** single-evaluation rendering
- **Editable Free-Viewpoint Video** (layered neural representation, SIGGRAPH 2021)
- **Gear-NeRF** (CVPR 2024): free-viewpoint rendering + tracking, motion-aware sampling

---

# QUICK REVISION — Exam ke liye

| Concept | Ek line |
|---|---|
| NeRF | **Novel view synthesis** method; images + poses → naye views |
| Graphics / Vision / NVS | 3D→2D / 2D→3D / 2D collection→2D |
| Recon vs Gen | Many observations → invert / few inputs → sample learned distribution |
| Explicit vs implicit | Point clouds, meshes vs **SDF** (memory heavy, Lambertian) |
| Pipeline | Rays → sample points → **F_Ω (MLP)** → color + density → **volume render** → **‖render − I_gt‖²** |
| Ray | **r(t) = o + t d** |
| Density | **P[hit at t] = σ(t)dt** |
| Transmittance | **T(t) = exp(−∫σ ds)** = P[no hit before t] |
| First hit | **T(t)σ(t)dt**; color = **∫ T σ c dt** |
| Discrete | **αᵢ = 1 − exp(−σᵢδᵢ)**, **Tᵢ = Π(1−αⱼ)**, **C ≈ Σ Tᵢαᵢcᵢ** |
| Weights | Tᵢαᵢ = PDF along ray (ray-dependent); **depth = Σ Tᵢαᵢtᵢ** |
| Surface vs volume | Loop over geometry (hit check) vs loop over ray points (query); volume = **differentiable** |
| Network input/output | **(x,y,z,θ,φ) → (RGB, σ)**; σ from position only, color also uses direction |
| Architecture | γ(x) → MLP → σ + 256D feature; + γ(θ,φ) → color |
| Positional encoding | **γ(p) = (sin(2⁰πp), cos(2⁰πp), …, sin(2^{L−1}πp), cos(2^{L−1}πp))** → high frequency detail |
| Why PE | Nazdeek points (A, B) ko alag inputs bana deta hai |
| Sampling | Stratified (uniform in equal bins) → **coarse**; **fine** = density ke hisaab se |
| Loss | **‖Ĉ_c − C‖² + ‖Ĉ_f − C‖²** |
| Feature grids | Local learnable encoding; bilinear/trilinear interp; resolution challenge |
| Compression | Sparsity (Plenoxels), Low rank (TensoRF), Dictionary/hash (Instant NGP) |
| Takeaways | MLP shape not great; view-dependent pretty good; single-scene recon good; **diff. volume rendering very good** |
