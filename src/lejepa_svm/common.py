"""
Shared code for Rotor Shaft Health Assessment: Self-Supervised LeJEPA and SVM.
Data loading, colour palette, LeJEPA model (encoder, projector, SIGReg), embedding,
and the SVM kernel settings (parameter set of Wang et al. 2009).
"""
import glob, os
import numpy as np
import torch, torch.nn as nn
from sklearn.svm import SVC
from sklearn.decomposition import PCA

# ---------------------------------------------------------------- paths
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))                      # package root (repo folder)
DATA_ROOT = os.environ.get("LEJEPA_DATA", os.path.join(ROOT, "data"))       # contains Training/ and Testing/
RES = os.environ.get("LEJEPA_RESULTS", os.path.join(ROOT, "results"))
FIG = os.environ.get("LEJEPA_FIGURES", os.path.join(ROOT, "figures"))
MODELS, LOGS = os.path.join(ROOT, "models"), os.path.join(ROOT, "logs")
FIG_GROUPS = {"01_data": [1], "02_method": [2], "03_training": [3], "04_embeddings": [4, 14],
              "05_classification": [5, 6, 8, 9, 12], "06_interpretability": [10, 11, 13]}
CMDIR = os.path.join(FIG, "05_classification", "confusion_matrices")
for d in [RES, CMDIR, MODELS, LOGS] + [os.path.join(FIG, g) for g in FIG_GROUPS]: os.makedirs(d, exist_ok=True)

def figpath(name):
    """figures/<group>/<name> - group chosen from the figure number (figNN_...)."""
    n = int(name[3:5])
    for g, nums in FIG_GROUPS.items():
        if n in nums: return os.path.join(FIG, g, name)
    return os.path.join(FIG, name)

# ---------------------------------------------------------------- palette (green = healthy, red / maroon = faulty)
CLASS_NAMES = ["Healthy", "Unbalance L1", "Unbalance L2"]
SHORT = ["H", "L1", "L2"]
CLASS_COLORS = ["#1E8449", "#E31A1C", "#800000"]       # green, red, maroon
NEUTRAL = {"ink": "#1A1A1A", "grey": "#7F8C8D", "light": "#D0D3D4", "navy": "#1B2631",
           "steel": "#34495E", "slate": "#5D6D7E", "purple": "#5B2C6F", "gold": "#B7950B"}
CM_CMAP = "Greys"                                        # confusion matrices: grey scale, errors in red text

# ---------------------------------------------------------------- constants
FS, WIN, HOP = 2560, 2560, 1280            # 1 s windows, 50 % overlap
G_CROP, L_CROP, NG, NL = 1920, 640, 2, 4   # 2 global (0.75 s) + 4 local (0.25 s) views
EMB, PROJ = 128, 64
EPOCHS, BS, LR, LAMBDA = int(os.environ.get("EPOCHS", 100)), 64, 1e-3, 0.05
SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2").split(",")]
N_PC = 6                                   # PCA dimension of record embeddings (matches 6 hand-crafted features)
TOP6 = ["1X amp", "1X/RMS", "Spec centroid", "E 0-100Hz", "2X amp", "E 100-300Hz"]

# ---------------------------------------------------------------- data
def _key(s): return int(s.rsplit("-", 1)[1][:-4])
def _files(p): return sorted(glob.glob(os.path.join(DATA_ROOT, p)), key=_key)

def file_lists():
    tr = _files("Training/Healthy/*.txt") + _files("Training/Faulty/Unbalance 1/*.txt") + _files("Training/Faulty/Unbalance 2/*.txt")
    te_h = _files("Testing/Data*.txt")
    rest = [f for f in glob.glob(os.path.join(DATA_ROOT, "Testing/*.txt")) if f not in te_h]
    te_u1 = sorted([f for f in rest if " 155" in f or " 1549" in f], key=_key)
    te_u2 = sorted([f for f in rest if f not in te_u1], key=_key)
    te = te_h + te_u1 + te_u2
    assert len(tr) == 60 and len(te) == 30, f"expected 60/30 files under {DATA_ROOT}, found {len(tr)}/{len(te)}"
    return tr, te

def load_signals():
    tr, te = file_lists()
    sig_tr = np.stack([np.loadtxt(f, skiprows=5) for f in tr])
    sig_te = np.stack([np.loadtxt(f, skiprows=5) for f in te])
    return tr, te, sig_tr, sig_te, np.repeat([1, 2, 3], 20), np.repeat([1, 2, 3], 10)

def windows(sig):
    n = (sig.shape[1] - WIN) // HOP + 1
    return np.stack([sig[:, i * HOP:i * HOP + WIN] for i in range(n)], 1)    # (records, n_win, WIN)

def prepare_windows():
    tr, te, sig_tr, sig_te, y_tr, y_te = load_signals()
    scale = sig_tr.std()                   # one global constant from TRAINING data -> amplitude preserved
    return tr, te, windows(sig_tr / scale), windows(sig_te / scale), y_tr, y_te, sig_tr, sig_te

# ---------------------------------------------------------------- LeJEPA model
class Encoder(nn.Module):
    """1D-CNN: 4 x (Conv1d -> BatchNorm -> GELU) + global average pooling -> EMB-d embedding."""
    def __init__(s):
        super().__init__()
        def blk(i, o, k, st): return nn.Sequential(nn.Conv1d(i, o, k, st, k // 2), nn.BatchNorm1d(o), nn.GELU())
        s.net = nn.Sequential(blk(1, 32, 64, 8), blk(32, 64, 9, 2), blk(64, 128, 9, 2), blk(128, EMB, 5, 2))
    def forward(s, x): return s.net(x.unsqueeze(1)).mean(-1)

class LeJEPA(nn.Module):
    """Encoder + projector MLP (projector only used for the training loss)."""
    def __init__(s):
        super().__init__()
        s.enc = Encoder()
        s.proj = nn.Sequential(nn.Linear(EMB, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Linear(256, PROJ))
    def forward(s, x): return s.proj(s.enc(x))

def sigreg(z, n_dirs=256, knots=17):
    """SIGReg (Balestriero & LeCun 2025): Epps-Pulley statistic between the empirical characteristic
    function of random 1-D projections of z and the N(0,1) characteristic function, averaged over directions."""
    N, D = z.shape
    A = torch.randn(D, n_dirs, device=z.device); A = A / A.norm(dim=0, keepdim=True)
    t = torch.linspace(-5, 5, knots, device=z.device)
    xt = (z @ A).unsqueeze(-1) * t
    ecf_re, ecf_im = torch.cos(xt).mean(0), torch.sin(xt).mean(0)
    phi = torch.exp(-0.5 * t ** 2)
    err = ((ecf_re - phi) ** 2 + ecf_im ** 2) * phi
    return (torch.trapezoid(err, t, dim=-1) * N).mean()

def load_encoder(seed):
    m = LeJEPA(); m.load_state_dict(torch.load(os.path.join(MODELS, f"lejepa_encoder_seed{seed}.pt"), map_location="cpu"))
    return m.enc.eval()

def random_encoder(seed):
    torch.manual_seed(seed); return Encoder().eval()

@torch.no_grad()
def embed(enc, W):
    """W: (records, n_win, WIN) -> window embeddings (records, n_win, EMB), record embeddings (records, EMB)."""
    enc.eval()
    e = enc(torch.tensor(W.reshape(-1, W.shape[-1]), dtype=torch.float32)).numpy().reshape(W.shape[0], W.shape[1], -1)
    return e, e.mean(1)

# ---------------------------------------------------------------- SVM
KERNELS = {"RBF": dict(kernel="rbf", C=100, gamma=2.0), "Linear": dict(kernel="linear", C=100),
           "Polynomial": dict(kernel="poly", C=100, gamma=1.0, degree=2, coef0=1.0),
           "Sigmoid": dict(kernel="sigmoid", C=100, gamma=0.333)}

def minmax(a, b):
    lo, hi = a.min(0), a.max(0); return (a - lo) / (hi - lo + 1e-12), (b - lo) / (hi - lo + 1e-12)

def reduce(Etr, Ete):
    p = PCA(N_PC, random_state=0).fit(Etr); return minmax(p.transform(Etr), p.transform(Ete))
