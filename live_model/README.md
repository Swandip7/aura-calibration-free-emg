Aura single-window EMG model
Usage: from aura_single_window import predict; predict(window)   (keep all files in the same folder)

Input: ONE 1.4 s window, 8 EMG channels, mean-centred, shape (n,8) or (8,n), same sampling rate/format as the v2 data (resampled internally to 328 samples). IMU is NOT used.

Output: one of ['fist', 'open', 'pinch', 'point', 'rest', 'thumb-up']

Runs on CPU, no internet, no retraining, no pickle. Needs only: pip install -r requirements.txt   (built and tested with Python 3.13.18).

Files: aura_single_window.py, aura_weights.npz, aura_meta.json, aura_Tpop_lgb.txt, aura_Td_lgb.txt, requirements.txt

Model: equal-weight mean of log-probabilities of 4 members: LightGBM, mixup-MLP and MLP on tangent-space (Riemannian) covariance features of 3 EMG bands with a fixed population reference, plus LightGBM on 3 temporal sub-windows. Trained with synthetic per-window channel-gain and neighbour-electrode-mixing augmentation.
Per-window only: no other windows, no per-file/test statistics, no class priors, counts or proportions, no per-class bias, no external pretrained models or data.
