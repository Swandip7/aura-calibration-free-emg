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

### Algorithm 1: Live model, training (Notebook 2)

```text
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 Algorithm 1  Live model: training (Notebook 2)
────────────────────────────────────────────────────────────────────────────────
 Require: training windows {Xᵢ}, labels yᵢ, recording id p(i);
          hyper-parameters σ_g, σ_m
 Ensure:  references L_pop, L_popᵈ; four trained members f₁, …, f₄

  1: for each window i do
  2:     Cᵢ[b] ← shrinkage covariance of band b over the whole window   ▷ b = 1..3
  3:     Cᵈᵢ[s,b] ← shrinkage covariance of temporal sub-window s, band b ▷ s = 1..3
  4:     Cᵈᵢ ← Cᵈᵢ / Σ_{s,b} tr(Cᵈᵢ[s,b])
  5: for each recording p do
  6:     Lₚ[b] ← mean_{i ∈ p} log Cᵢ[b]                                ▷ no labels
  7:     Lᵈₚ ← mean_{i ∈ p} log Cᵈᵢ
  8: L_pop ← meanₚ Lₚ ;  L_popᵈ ← meanₚ Lᵈₚ        ▷ fixed population references
  9: function Φ(C, L): return vech_√2( log( e^(−L/2) C e^(−L/2) ) ) for each band
 10: ▷ reference dropout: every window is used with BOTH references
 11: 𝒟_pop ← { (Φ(Cᵢ, L_pop), yᵢ), (Φ(Cᵢ, L_p(i)), yᵢ) }
 12: 𝒟_d ← { (Φ(Cᵈᵢ, L_popᵈ), yᵢ), (Φ(Cᵈᵢ, Lᵈ_p(i)), yᵢ) }
 13: ▷ congruence augmentation (simulated users): fresh A per window and per copy
 14: repeat n_a times
 15:     for each window i do
 16:         draw ε ~ 𝒩(0, I₈), E ~ 𝒩(0, I₈ₓ₈)
 17:         A ← diag(exp(σ_g ε)) (I + σ_m (R ⊙ E))
 18:         𝒟_pop ← 𝒟_pop ∪ { (Φ(A Cᵢ Aᵀ, L_pop), yᵢ) }
 19:         𝒟_d ← 𝒟_d ∪ { (Φ(normalise(A Cᵈᵢ Aᵀ), L_popᵈ), yᵢ) }
 20: f₁ ← LightGBM (class-balanced) on 𝒟_pop                              ▷ n_a = 4
 21: f₂ ← MLP 108-256-128-6, mixup λ ~ Beta(0.4, 0.4), 3 seeds on 𝒟_pop   ▷ n_a = 2
 22: f₃ ← MLP 108-256-128-6, dropout, 3 seeds on 𝒟_pop                    ▷ n_a = 2
 23: f₄ ← LightGBM (class-balanced) on 𝒟_d                                ▷ n_a = 2
 24: export weights as NumPy arrays and LightGBM text files
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```
### Algorithm 2: Live model, inference (Notebook 2)

```text
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 Algorithm 2  Live model: inference (Notebook 2)
────────────────────────────────────────────────────────────────────────────────
 Require: one window X ∈ ℝⁿˣ⁸; fixed L_pop, L_popᵈ; members f₁, …, f₄
 Ensure:  gesture label

  1: X ← resample to 328 samples; subtract per-channel mean
  2: C ← band covariances of X ;  Cᵈ ← normalised sub-window covariances of X
  3: x_pop ← Φ(C, L_pop) ;  x_d ← Φ(Cᵈ, L_popᵈ)
  4: ℓ₁ ← log f₁(x_pop) ;  ℓ₂ ← log f₂(x_pop) ;
     ℓ₃ ← log f₃(x_pop) ;  ℓ₄ ← log f₄(x_d)
  5: ℓ ← (ℓ₁ + ℓ₂ + ℓ₃ + ℓ₄) / 4
  6: return argmaxₖ ℓₖ
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

Nothing depends on any other window. Latency is about 8 ms on CPU.

### Algorithm 3: Leaderboard model (Notebook 1, per-file statistics)

```text
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 Algorithm 3  Leaderboard model (Notebook 1, per-file statistics)
────────────────────────────────────────────────────────────────────────────────
 Require: training windows with labels and recording ids; test files {f}
 Ensure:  label for every test window

  1: for each window i: compute band covariances Cᵢ[b] and 14 IMU features zᵢ
  2: Lₚ[b] ← mean_{i ∈ p} log Cᵢ[b]           ▷ training reference (no labels)
  3: L_f[b] ← mean_{i ∈ f} log Cᵢ[b]          ▷ test reference (unlabelled, per file)
  4: xᵢ ← [ Φ(Cᵢ, L_ref), zᵢ ]               ▷ 122 features
         ▷ L_ref = Lₚ (train) or L_f (test)
  5: CNN: 14-channel input = 8 EMG channels whitened by the broadband
         covariance of the recording/file (own statistics) + 6 scaled
         IMU channels; random crops, channel-gain jitter,
         random orthogonal rotation Q = exp(S − Sᵀ) of the EMG channels;
         10 seeds, 3-crop test average
  6: TabICL: 6000 random training rows as context;
     Kumo Tabular large: 3000 rows as context        ▷ no fine-tuning
  7: ℓᵢ ← mean of the log-probabilities of CNN, TabICL, Kumo
         ▷ equal weights from nested hill-climbing
  8: [variant B only] per-file soft refinement:
         uᵢ ← 12 PCA axes of the standardised features of file f
         qᵢ ← softmax(ℓᵢ)
         repeat 3 times
             μₖ ← Σᵢ qᵢₖ uᵢ / Σᵢ qᵢₖ
             Σ ← shrunk weighted covariance of (uᵢ − μₖ)
             qᵢ ← softmax( ℓᵢ − (β/2) (uᵢ − μₖ)ᵀ Σ⁻¹ (uᵢ − μₖ) ),  β = 0.5
         ℓᵢ ← log qᵢ
  9: return argmaxₖ ℓᵢₖ
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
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
