"""Aura single-window EMG gesture model. predict(window) -> gesture. 8 EMG channels only, CPU, no internet, no retraining."""

import numpy as np
from scipy import signal as sps
NS, WIN = 328, 1.4; FS = NS / WIN
SOS = [sps.butter(4, b, btype="band", fs=FS, output="sos") for b in ((20, 45), (45, 75), (75, 105))]
IU = np.triu_indices(8); SCL = np.where(IU[0] == IU[1], 1.0, np.sqrt(2.0)); EYE = np.eye(8)
def to_window(a):
    a = np.asarray(a, float)
    if a.ndim != 2: raise ValueError("window must be 2-D (samples x 8 EMG channels)")
    if a.shape[0] == 8 and a.shape[1] != 8: a = a.T          # channels-first input -> (samples, 8)
    if a.shape[1] < 8: raise ValueError("window needs 8 EMG channels")
    a = a[:, :8]; n = len(a); xo = np.linspace(0, n - 1, NS); xi = np.arange(n)
    e = np.stack([np.interp(xo, xi, a[:, j]) for j in range(8)], 1); return (e - e.mean(0)).astype(np.float32)
def cov_gen(W, nsub=1, shrink=1e-3):
    E0 = W.astype(np.float64); E0 = E0 - E0.mean(1, keepdims=True); edges = np.linspace(0, NS, nsub + 1).astype(int)
    out = np.empty((len(W), nsub, len(SOS), 8, 8))
    for b, sos in enumerate(SOS):
        E = sps.sosfiltfilt(sos, E0, axis=1)
        for s in range(nsub):
            Es = E[:, edges[s]:edges[s + 1]]; C = np.einsum("nti,ntj->nij", Es, Es) / Es.shape[1]
            out[:, s, b] = C + shrink * (np.trace(C, axis1=1, axis2=2)[:, None, None] / 8) * EYE
    return out
def logm(C): w, v = np.linalg.eigh(C); return np.einsum("...ij,...j,...kj->...ik", v, np.log(np.maximum(w, 1e-12)), v)
def inv_sqrt(L): w, v = np.linalg.eigh(L); return np.einsum("...ij,...j,...kj->...ik", v, np.exp(-0.5 * w), v)
def tang(C, Lref):
    M = inv_sqrt(Lref); A_ = M @ C @ M; A_ = 0.5 * (A_ + np.swapaxes(A_, -1, -2)); return (logm(A_)[..., IU[0], IU[1]] * SCL).reshape(len(C), -1)
def covs_tpop(W): return cov_gen(W, 1)[:, 0]                                          # (N,3 bands,8,8)
def covs_td(W): Ct = cov_gen(W, 3); return Ct / np.trace(Ct, axis1=-2, axis2=-1).sum((1, 2))[:, None, None, None, None]   # (N,3 sub,3 bands,8,8)
def features(W, ref): return {"Tpop": tang(covs_tpop(W), ref["Tpop"]), "Td": tang(covs_td(W), ref["Td"])}
def mlp_proba(nets, mu, sd, X):
    P = 0
    for layers in nets:
        h = (X - mu) / sd
        for i, (Wt, b) in enumerate(layers):
            h = h @ Wt.T + b
            if i < len(layers) - 1: h = np.maximum(h, 0)
        e = np.exp(h - h.max(1, keepdims=True)); P = P + e / e.sum(1, keepdims=True)
    return P / len(nets)

import os, json
import lightgbm as lgb
_D = os.path.dirname(os.path.abspath(__file__))
lg_ = lambda P: np.log(np.clip(P / P.sum(1, keepdims=True), 1e-6, 1))
class AuraModel:
    def __init__(self, folder=_D):
        self.meta = json.load(open(os.path.join(folder, "aura_meta.json"))); z = np.load(os.path.join(folder, "aura_weights.npz")); self.classes = self.meta["classes"]; self.ref = {"Tpop": z["ref_Tpop"], "Td": z["ref_Td"]}; self.m = []
        for d in self.meta["members"]:
            n = d["name"]
            if d["kind"] == "lgb": self.m.append((d, lgb.Booster(model_file=os.path.join(folder, f"aura_{n}.txt"))))
            else: self.m.append((d, (z[f"{n}_mu"], z[f"{n}_sd"], [[(z[f"{n}_s{s}_l{l}_W"], z[f"{n}_s{s}_l{l}_b"]) for l in range(d["nlayers"])] for s in range(d["nseed"])])))
    def log_probs(self, window):
        F = features(to_window(window)[None], self.ref); L = 0
        for d, mod in self.m:
            P = mod.predict(F[d["feat"]]) if d["kind"] == "lgb" else mlp_proba(mod[2], mod[0], mod[1], F[d["feat"]])
            L = L + lg_(np.asarray(P).reshape(1, -1))
        return (L / len(self.m))[0]
    def predict_window(self, window): return self.classes[int(np.argmax(self.log_probs(window)))]
_M = None
def predict(window):
    """window: one 1.4 s window, 8 EMG channels, mean-centred, shape (n,8) or (8,n), v2 sampling rate -> one of rest/fist/open/pinch/point/thumb-up"""
    global _M
    if _M is None: _M = AuraModel()
    return _M.predict_window(window)
