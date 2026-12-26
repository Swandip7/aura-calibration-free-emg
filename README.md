# Aura Calibration-Free EMG: Riemannian Tangent-Space Models and Congruence Augmentation

**5th place in the live test on the PiEEG Aura wristband (macro-F1 0.234, 89/330 correct; chance 0.167).**

## Competition Statistics

- **930** Entrants
- **474** Participants
- **458** Teams
- **5,560** Submissions
- **14** Models tested in the live hardware evaluation

Single-window, EMG-only, CPU model with no calibration, built for the Kaggle competition
[Aura: Calibration-Free EMG Challenge](https://www.kaggle.com/competitions/vr-calibration-free-emg-challenge-pieeg).

Author: Swandip Singha

![Pipeline](pipeline.png)

## 1. Summary

The task is to recognise six hand gestures (rest, fist, open, pinch, point, thumb-up) from 1.4 s windows of 8-channel
surface EMG, on people the model has never seen, with no calibration.

This repository contains two models:

| | Notebook 1: leaderboard model | Notebook 2: live model (submitted) |
|---|---|---|
| Inputs | 8 EMG + 6 IMU channels | **8 EMG channels only** |
| Statistics | **per test file** (allowed for the leaderboard) | **none, fixed reference, one window at a time** |
| External models | TabICL, NVIDIA Kumo Tabular (no fine-tuning) | **none** |
| Offline score | CV macro-F1 0.758 (0.794 with refinement) | CV macro-F1 ≈ 0.65 (class-balanced, participant-grouped) |
| Inference | GPU, internet, whole test file | CPU, offline, ~8 ms per window, NumPy + SciPy + LightGBM |

**Findings**
1. Mapping each window to the Riemannian tangent space with a **fixed population reference**, and training with
   **simulated users (congruence augmentation)**, was the only change that gave a consistent gain.
2. Offline scores of about 0.65 to 0.7 fell to about 0.23 to 0.27 for every live entrant. The gap is the main result.
   See section 6.

## 2. Compliance statement

- Only the v2 train and v2 test files were used. No v1 data and no external datasets.
- No class counts, proportions, quotas, priors, equal-count or Hungarian assignment, action order or IDs. Predictions are plain `argmax`.
- The `test_3` / `train_23` overlap was not used.
- **Notebook 1:** uses per-file statistics from each test file's own unlabelled inputs (permitted by the host for the leaderboard),
  IMU features, and two pretrained in-context models, TabICL (`tabicl==2.2.0`, BSD-3-Clause) and NVIDIA Kumo Tabular large
  (`structured-data-models==0.3.0`, OpenMDW-1.1). Neither was fine-tuned.
- **Notebook 2 (live):** each window is classified independently. No per-file statistics, calibration, warm-up or state.
  EMG only. No external models or data. No per-class bias. References are fixed from the 28 training recordings.

## 3. Notation

A window is resampled to $N=328$ samples over 1.4 s ($f_s\approx234.3$ Hz) and mean-centred per channel, giving $\mathbf{X}\in\mathbb{R}^{N\times8}$. For the three frequency bands $[20,45]$, $[45,75]$, and $[75,105]$ Hz, let $\mathbf{X}_b$ denote the zero-phase, fourth-order Butterworth band-passed signal.

The sample covariance and its shrinkage-regularised version are

$$
\mathbf{S}_b=\frac{1}{N}\mathbf{X}_b^\top\mathbf{X}_b,
$$

$$
\mathbf{C}_b=
\mathbf{S}_b+
\epsilon\frac{\mathrm{tr}(\mathbf{S}_b)}{8}\mathbf{I},
\qquad
\epsilon=10^{-3}.
$$

For a reference matrix $\bar{\mathbf{L}}_b$, defined as the mean of matrix logarithms, the tangent-space feature is

$$
\boldsymbol{\phi}_b(\mathbf{C}_b)=
\mathrm{vech}_{\sqrt{2}}
\left(
\log\left(
e^{-\bar{\mathbf{L}}_b/2}
\mathbf{C}_b
e^{-\bar{\mathbf{L}}_b/2}
\right)
\right)
\in\mathbb{R}^{36}.
$$

The three band-specific feature vectors are concatenated:

$$
\boldsymbol{\phi}=
[\boldsymbol{\phi}_1^\top,
\boldsymbol{\phi}_2^\top,
\boldsymbol{\phi}_3^\top]^\top
\in\mathbb{R}^{108}.
$$

Here, $\mathrm{vech}_{\sqrt{2}}$ retains the upper-triangular entries of a symmetric matrix and multiplies off-diagonal entries by $\sqrt{2}$, preserving the Frobenius norm.

**Congruence augmentation.** Filtering is linear, so channel mixing, $\mathbf{x}\mapsto\mathbf{A}\mathbf{x}$, transforms the covariance according to

$$
\mathbf{C}_b\mapsto
\mathbf{A}\mathbf{C}_b\mathbf{A}^{\top}.
$$

Variations in electrode placement and skin impedance are simulated using

$$
\mathbf{A}=
\mathrm{diag}\left(e^{\sigma_g\boldsymbol{\varepsilon}}\right)
\left(\mathbf{I}+\sigma_m\mathbf{R}\odot\mathbf{E}\right),
$$

where

$$
\varepsilon_c,E_{cd}\sim\mathcal{N}(0,1),
$$

with $\sigma_g=0.5$, $\sigma_m=0.15$, and $\mathbf{R}$ denoting the adjacency matrix of the eight-electrode ring.
## 4. Algorithms

### Algorithm 1. Training of the Live Model (Notebook 2)

**Input:** Training windows $\{\mathbf{X}_i\}$, labels $y_i$, recording IDs $p(i)$; hyperparameters $\sigma_g,\sigma_m$.

**Output:** References $\mathbf{L}_{\mathrm{pop}},\mathbf{L}_{\mathrm{pop}}^d$; four trained members $f_1,\ldots,f_4$.

---

**1:** **for** each window $i$ **do**

**2:** $\mathbf{C}_i^{(b)} \leftarrow$ shrinkage covariance of band $b$ over the whole window, $b=1,\ldots,3$.

**3:** $\mathbf{C}_{i}^{d}[s][b] \leftarrow$ shrinkage covariance of temporal sub-window $s$, band $b$, $s=1,\ldots,3$.

**4:** $\mathbf{C}_{i}^{d} \leftarrow \mathbf{C}_{i}^{d}/\sum_{s,b}\operatorname{tr}(\mathbf{C}_{i}^{d}[s][b])$.

**5:** **end for**

**6:** **for** each recording $p$ **do**

**7:** $\mathbf{L}_{p}^{(b)} \leftarrow$ mean over windows $i\in p$ of $\log \mathbf{C}_i^{(b)}$ (no labels).

**8:** $\mathbf{L}_{p}^{d} \leftarrow$ mean over windows $i\in p$ of $\log \mathbf{C}_i^{d}$.

**9:** **end for**

**10:** $\mathbf{L}_{\mathrm{pop}}\leftarrow$ mean over $p$ of $\mathbf{L}_p$; $\quad \mathbf{L}_{\mathrm{pop}}^d\leftarrow$ mean over $p$ of $\mathbf{L}_p^d$ (fixed population references).

**11:** **Define** $\operatorname{FEAT}(\mathbf{C},\mathbf{L})=\operatorname{vech}_{\sqrt{2}}\left(\log\left(e^{-\mathbf{L}/2}\mathbf{C}e^{-\mathbf{L}/2}\right)\right)$ for each band.

**12:** **Reference dropout:** every window is used with both references.

**13:** $\mathcal{D}_{\mathrm{pop}}\leftarrow\{(\operatorname{FEAT}(\mathbf{C}_i,\mathbf{L}_{\mathrm{pop}}),y_i),(\operatorname{FEAT}(\mathbf{C}_i,\mathbf{L}_{p(i)}),y_i)\}$.

**14:** $\mathcal{D}_{d}\leftarrow\{(\operatorname{FEAT}(\mathbf{C}_i^{d},\mathbf{L}_{\mathrm{pop}}^{d}),y_i),(\operatorname{FEAT}(\mathbf{C}_i^{d},\mathbf{L}_{p(i)}^{d}),y_i)\}$.

**15:** **Congruence augmentation:** fresh $\mathbf{A}$ per window and per copy.

**16:** **for** $n_a$ augmentation copies **do**

**17:** &emsp;**for** each window $i$ **do**

**18:** &emsp;&emsp;Draw $\boldsymbol{\varepsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I}_8)$, $\mathbf{E}\sim\mathcal{N}(\mathbf{0},\mathbf{I}_{8\times8})$.

**19:** &emsp;&emsp;$\mathbf{A}\leftarrow\operatorname{diag}(\exp(\sigma_g\boldsymbol{\varepsilon}))(\mathbf{I}+\sigma_m(\mathbf{R}\odot\mathbf{E}))$.

**20:** &emsp;&emsp;$\mathcal{D}_{\mathrm{pop}}\leftarrow\mathcal{D}_{\mathrm{pop}}\cup\{(\operatorname{FEAT}(\mathbf{A}\mathbf{C}_i\mathbf{A}^{\top},\mathbf{L}_{\mathrm{pop}}),y_i)\}$.

**21:** &emsp;&emsp;$\mathcal{D}_{d}\leftarrow\mathcal{D}_{d}\cup\{(\operatorname{FEAT}(\operatorname{normalise}(\mathbf{A}\mathbf{C}_i^{d}\mathbf{A}^{\top}),\mathbf{L}_{\mathrm{pop}}^{d}),y_i)\}$.

**22:** &emsp;**end for**

**23:** **end for**

**24:** Train $f_1$: class-balanced LightGBM on $\mathcal{D}_{\mathrm{pop}}$, $n_a=4$.

**25:** Train $f_2$: MLP $108$–$256$–$128$–$6$, mixup $\lambda\sim\operatorname{Beta}(0.4,0.4)$, three seeds on $\mathcal{D}_{\mathrm{pop}}$, $n_a=2$.

**26:** Train $f_3$: MLP $108$–$256$–$128$–$6$, dropout, three seeds on $\mathcal{D}_{\mathrm{pop}}$, $n_a=2$.

**27:** Train $f_4$: class-balanced LightGBM on $\mathcal{D}_{d}$, $n_a=2$.

**28:** Export weights as NumPy arrays and LightGBM models as text files.

---

### Algorithm 2: Live model, inference (Notebook 2)

```
Input : one window (n x 8), fixed L_pop, L_pop^d, members f1..f4
Output: gesture label

 1  X  <- resample to 328 samples ; subtract per-channel mean
 2  C  <- band covariances of X ;  Cd <- normalised sub-window covariances of X
 3  x_pop <- FEAT(C, L_pop) ;  x_d <- FEAT(Cd, L_pop^d)
 4  l1 <- log f1(x_pop) ; l2 <- log f2(x_pop) ; l3 <- log f3(x_pop) ; l4 <- log f4(x_d)
 5  l  <- (l1 + l2 + l3 + l4) / 4
 6  return argmax_k l_k
```
Nothing depends on any other window. Latency is about 8 ms on CPU.

### Algorithm 3: Leaderboard model (Notebook 1, per-file statistics)

```
Input : training windows with labels and recording ids ; test files {f}
Output: label for every test window

 1  for each window: compute band covariances C_i[b] and 14 IMU features z_i
 2  training reference  L_p[b] <- mean over windows in recording p of log C_i[b]          (no labels)
 3  test reference      L_f[b] <- mean over the windows of test file f of log C_i[b]      (unlabelled, per file)
 4  x_i <- [ FEAT(C_i, L_ref), z_i ]                          # L_ref = L_p (train) or L_f (test)   -> 122 features
 5  CNN : 14-channel input = 8 EMG channels whitened by the broadband covariance of the recording/file (own
          statistics) + 6 scaled IMU channels ; random crops, channel-gain jitter,
          random orthogonal rotation Q = exp(S - S^T) of the EMG channels ; 10 seeds, 3-crop test average
 6  TabICL : 6000 random training rows as context ; Kumo Tabular large : 3000 rows as context ; no fine-tuning
 7  l_i <- mean of the log-probabilities of CNN, TabICL, Kumo            # equal weights from nested hill-climbing
 8  [variant B only] per-file soft refinement:
        u_i <- 12 PCA axes of the standardised features of file f
        q_i <- softmax(l_i)
        repeat 3 times:
            mu_k <- sum_i q_ik u_i / sum_i q_ik ;  Sigma <- shrunk weighted covariance of (u_i - mu_k)
            q_i  <- softmax( l_i - (beta/2) (u_i - mu_k)^T Sigma^-1 (u_i - mu_k) ),  beta = 0.5
        l_i <- log q_i
 9  return argmax_k l_ik
```
Submitted file: `[A: blend only  /  B: with refinement]`. Participant-grouped 7-fold CV macro-F1: A = 0.758, B = 0.794.
This model needs a whole test file, a GPU and internet access, so it could not be used in the live test.

## 5. Results

### Offline (participant-grouped 7-fold CV, 28 recordings, class-balanced macro-F1)

| Setting | Macro-F1 |
|---|---|
| LightGBM, tangent features, fixed reference | 0.59 |
| + congruence augmentation (4 copies) | **0.63 to 0.64** |
| Mixup MLP, with and without augmentation | 0.63 → 0.65 |
| Final 4-member mean blend | ≈ 0.65 to 0.66 |

Augmentation strength sweep for LightGBM ($\sigma_g$ / $\sigma_m$ and copies): 0.35/0.10 → 0.631, 0.5/0.15 → 0.634 (0.643 with 4 copies),
0.7/0.20 → 0.635, 0.9/0.30 → 0.619. Run-to-run seed noise was about ±0.015, so I treated smaller differences as unproven.

### Live test (host protocol: 2 unseen testers, 11 sessions, 330 trials, no calibration)

| Rank | Participant | Macro-F1 | Correct / 330 |
|---|---|---|---|
| 1 | Anthoneo | 0.273 | 95 |
| 4 | Omer | 0.238 | 95 |
| **5** | **Swandip (this repository)** | **0.234** | **89** |
| 14 models were tested live; chance = 0.167 | | | |

With 330 trials the standard error of accuracy near 27% is about 2.4 percentage points (95% interval about ±4.8), and the
trials come from only two people. Ranks 3 to 7 (macro-F1 0.211 to 0.240) are therefore **statistically indistinguishable**.

## 6. The offline-to-live gap

Offline scores of 0.65 to 0.7 became 0.23 to 0.27 live for the top models. My reading:
- **Only two testers.** The live score mostly reflects how those two people wear the band.
- **A fixed reference cannot absorb a new arm shape.** Per-file re-centring gained about +0.10 offline, but it needs the whole recording
  and is impossible when each window arrives alone.
- **Weak classes.** The host reports pinch (6%) and fist (16%) as hardest and rest (60%) as easiest, averaged over all models.
- **Mismatch with the CV protocol.** The CV scored class-balanced draws from guided segments, while the live test scores a different set of people and hardware conditions.

## 7. Negative results (about 60 experiments, same CV and paired bootstrap)

| Idea | Result |
|---|---|
| Hand-crafted time, frequency and time-frequency features (≈550 dims) | 0.30 to 0.47 alone, no gain in any stack |
| Gain-invariant correlation features | 0.49 to 0.56 |
| Invariance-based feature selection / nuisance-subspace removal | 0.56 to 0.59 / 0.37 to 0.45 |
| Learned (instead of random) congruence shifts | 0.57 vs 0.64, although one congruence per user explains ~77% of between-user class-mean dispersion |
| Raw-waveform CNNs (EEGNet, U-Net, TCN, transformer, SE-BioNet) | 0.30 to 0.44 |
| Pretrained TabICL on single windows | 0.58 vs 0.64, ~33 s per window on 4 CPU cores |
| Optical hand pose as auxiliary target | pose predictable across users (r ≈ 0.5 to 0.7) but no classification gain |
| Optical-agreement label cleaning | −0.02 (the tracker is least reliable for pinch) |
| All-position training windows, extra rest windows, electrode roll, per-class bias | no gain or small loss |
| XGBoost, CatBoost, more than four members | no gain over the four-member blend |

A five-family stack gained about +0.02 on the folds used to choose it. A confirmation on a fresh participant split was not
completed, so it was not shipped.

## 8. Repository structure

```
.
├── README.md
├── pipeline.png
├── notebook1_leaderboard.ipynb     # IMU + per-file statistics (not usable live)
├── notebook2_live_model.ipynb      # single-window EMG-only model
└── live_model/
    ├── aura_single_window.py       # predict(window) -> gesture
    ├── aura_weights.npz
    ├── aura_meta.json
    ├── aura_Tpop_lgb.txt
    ├── aura_Td_lgb.txt
    └── requirements.txt
```

## 9. Usage (live model)

```bash
pip install -r live_model/requirements.txt     # numpy==2.1.3, scipy==1.16.3, lightgbm==4.6.0 (Python 3.11+)
```
```python
import numpy as np
from aura_single_window import predict
window = np.load("window.npy")                 # (n, 8) or (8, n): one 1.4 s window, 8 EMG channels, mean-centred
print(predict(window))                         # rest | fist | open | pinch | point | thumb-up
```
The package uses CPU only, needs no internet and no pickle, and a window of any length is resampled to 328 samples.
It assumes the competition's v2 sampling rate and electrode order.



## References

1. A. Barachant, S. Bonnet, M. Congedo, C. Jutten. Multiclass brain–computer interface classification by Riemannian geometry. *IEEE Trans. Biomed. Eng.* 59(4), 2012.
2. V. Arsigny, P. Fillard, X. Pennec, N. Ayache. Geometric means in a novel vector space structure on symmetric positive-definite matrices. *SIAM J. Matrix Anal. Appl.* 29(1), 2007.
3. H. Zhang, M. Cissé, Y. Dauphin, D. Lopez-Paz. mixup: Beyond empirical risk minimization. *ICLR*, 2018.
4. G. Ke et al. LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*, 2017.
