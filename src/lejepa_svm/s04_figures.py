"""
Step 4 - All report figures (green = healthy, red = unbalance L1, maroon = unbalance L2).
Reads results/* from step 3 and the raw signals; writes figures/*.png.
"""
import os, re, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from .common import (figpath, load_signals, FS, RES, FIG, CMDIR, LOGS, CLASS_NAMES, SHORT, CLASS_COLORS, NEUTRAL, CM_CMAP,
                    KERNELS, SEEDS)

plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False})
LABEL = ["Healthy", "Unbalance L1 (1 screw)", "Unbalance L2 (2 screws)"]
tr, te, sig_tr, sig_te, y_tr, y_te = load_signals()
N = sig_tr.shape[1]; t = np.arange(N) / FS; freq = np.fft.rfftfreq(N, 1 / FS)
summ = pd.read_csv(f"{RES}/table_svm_summary.csv")
lab = pd.read_csv(f"{RES}/table_test_labels.csv"); emb = np.load(f"{RES}/embeddings.npz")
cmap_lab = {c: i + 1 for i, c in enumerate(CLASS_NAMES)}

def save(fig, name): fig.savefig(figpath(name)); plt.close(fig); print("  ", name)

def draw_cm(ax, cm, title, fs=9):
    ax.imshow(cm, cmap=CM_CMAP, vmin=0, vmax=12)
    for i in range(3):
        for j in range(3):
            c = "white" if cm[i, j] > 6 else (CLASS_COLORS[1] if (i != j and cm[i, j]) else NEUTRAL["ink"])
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=fs + 2, color=c, fontweight="bold")
    ax.set_xticks(range(3), SHORT, fontsize=fs); ax.set_yticks(range(3), SHORT, fontsize=fs)
    for k, tl in enumerate(ax.get_yticklabels()): tl.set_color(CLASS_COLORS[k])
    for k, tl in enumerate(ax.get_xticklabels()): tl.set_color(CLASS_COLORS[k])
    ax.set_title(title, fontsize=fs); ax.spines[:].set_visible(True)

# 01 raw signals + spectra --------------------------------------------------------------
fig, ax = plt.subplots(3, 2, figsize=(10, 6.5))
for i, k in enumerate([0, 20, 40]):
    ax[i, 0].plot(t, sig_tr[k], lw=0.3, color=CLASS_COLORS[i]); ax[i, 0].set_xlim(0, 15)
    ax[i, 0].set_ylabel("Accel."); ax[i, 0].set_title(f"{LABEL[i]} - time signal", fontsize=9)
    X = 2 * np.abs(np.fft.rfft(sig_tr[k] - sig_tr[k].mean())) / N
    ax[i, 1].plot(freq, X, lw=0.4, color=CLASS_COLORS[i]); ax[i, 1].set_xlim(0, FS / 2)
    ax[i, 1].set_title(f"{LABEL[i]} - amplitude spectrum", fontsize=9); ax[i, 1].set_ylabel("|X|")
ax[2, 0].set_xlabel("Time (s)"); ax[2, 1].set_xlabel("Frequency (Hz)"); fig.tight_layout(); save(fig, "fig01_raw_signals_fft.png")

# 02 method flowchart --------------------------------------------------------------------
steps = [("1 s vibration windows (2560 samples, 50% overlap) - training records only, no labels", "pre"),
         ("Views: 2 global crops (0.75 s) + 4 local crops (0.25 s) + light noise", "pre"),
         ("1D-CNN encoder (4 conv blocks + average pooling) -> 128-d embedding", "pre"),
         ("Projector MLP 128 -> 256 -> 64", "pre"),
         ("Loss = 0.95 x JEPA prediction (views -> mean global embedding)\n+ 0.05 x SIGReg (isotropic Gaussian regulariser)", "pre"),
         ("Freeze encoder -> average window embeddings per record -> PCA (6-D) -> min-max", "svm"),
         ("Multi-class SVM (one-against-one): RBF / Linear / Polynomial / Sigmoid kernels", "svm"),
         ("Health label of each test file + confusion matrix", "svm")]
fig, ax = plt.subplots(figsize=(7, 7.6)); ax.axis("off"); n = len(steps); h = 0.085
for i, (s, kind) in enumerate(steps):
    y = 1 - (i + 0.5) / n
    ax.add_patch(plt.Rectangle((0.02, y - h / 2), 0.96, h, transform=ax.transAxes, lw=1.2,
                               fc="#EAECEE" if kind == "pre" else "#F5EEF8", ec=NEUTRAL["steel"] if kind == "pre" else NEUTRAL["purple"]))
    ax.text(0.5, y, s, ha="center", va="center", fontsize=7.4, transform=ax.transAxes, color=NEUTRAL["ink"])
    if i < n - 1:
        ax.annotate("", xy=(0.5, y - 1 / n + h / 2), xytext=(0.5, y - h / 2), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", lw=1.2, color=NEUTRAL["ink"]))
ax.text(0.0, 1.02, "LeJEPA self-supervised pre-training (grey)  ->  supervised SVM classification (lilac)",
        transform=ax.transAxes, fontsize=9, fontweight="bold")
save(fig, "fig02_method_flowchart.png")

# 03 training loss -----------------------------------------------------------------------
hp = os.path.join(LOGS, "loss_history.csv")
if os.path.exists(hp): H = pd.read_csv(hp); note = ""
else:
    pat = re.compile(r"seed (\d+) ep\s+(\d+) loss ([\d.]+) pred ([\d.]+) sigreg ([\d.]+)")
    H = pd.DataFrame([dict(seed=int(a), epoch=int(b), total=float(c), pred=float(d), sigreg=float(e))
                      for a, b, c, d, e in pat.findall(open(os.path.join(LOGS, "lejepa_training.log")).read())])
    note = " (logged every 10 epochs)"
fig, ax = plt.subplots(1, 3, figsize=(12, 3.2)); sc = [NEUTRAL["navy"], NEUTRAL["slate"], NEUTRAL["gold"]]
for (s, g), c in zip(H.groupby("seed"), sc):
    for j, (col, ttl) in enumerate([("total", "Total loss"), ("pred", "JEPA prediction loss"), ("sigreg", "SIGReg")]):
        ax[j].plot(g.epoch, g[col], marker="o", ms=3, color=c, label=f"seed {s}"); ax[j].set_title(ttl + note); ax[j].set_xlabel("Epoch")
ax[2].set_yscale("log"); ax[0].legend(); fig.tight_layout(); save(fig, "fig03_training_loss.png")

# 04 embeddings: random vs LeJEPA ---------------------------------------------------------
s0 = SEEDS[0]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
for a, (ttl, key) in zip(axs, [("Random-weight encoder (no pre-training)", "Random-weight encoder"), ("LeJEPA pre-trained encoder", "LeJEPA")]):
    Etr, Ete = emb[f"{key}_s{s0}_tr"], emb[f"{key}_s{s0}_te"]
    p = PCA(2).fit(Etr); P, Q = p.transform(Etr), p.transform(Ete)
    for i, c in enumerate(CLASS_COLORS):
        a.scatter(*P[y_tr == i + 1].T, c=c, s=24, edgecolor="white", lw=0.4, label=f"Train {LABEL[i]}")
        a.scatter(*Q[y_te == i + 1].T, c=c, s=55, marker="X", edgecolor="k", lw=0.5, label=f"Test {LABEL[i]}")
    a.set_title(ttl); a.set_xlabel("PC1"); a.set_ylabel("PC2")
axs[0].legend(fontsize=6); fig.suptitle("Record-level embeddings, PCA 2-D (labels used only for colouring)")
fig.tight_layout(); save(fig, "fig04_embedding_pca.png")

# 05 accuracy comparison -----------------------------------------------------------------
order = [("Hand-crafted top-6", NEUTRAL["grey"]), ("Random-weight encoder", NEUTRAL["light"]),
         ("LeJEPA", NEUTRAL["navy"]), ("Hybrid (top-6 + LeJEPA)", NEUTRAL["purple"])]
fig, ax = plt.subplots(figsize=(9, 3.8)); w = 0.2
for i, (fsn, c) in enumerate(order):
    d = summ[(summ.Features == fsn) & summ.Model.str.startswith("SVM")].set_index("Model").reindex([f"SVM {k}" for k in KERNELS])
    b = ax.bar(np.arange(4) + (i - 1.5) * w, d["mean"], w, yerr=d["std"].fillna(0), capsize=2, label=fsn, color=c, ec=NEUTRAL["ink"], lw=0.4)
    ax.bar_label(b, fmt="%.1f", fontsize=6, padding=2)
ax.set_xticks(range(4), list(KERNELS)); ax.set_ylabel("Test accuracy (%)"); ax.set_ylim(0, 114)
ax.set_title(f"SVM on hand-crafted vs learned features (6-D each; mean ± std over {len(SEEDS)} pre-training seeds)")
ax.legend(fontsize=7, ncol=2, loc="lower right"); fig.tight_layout(); save(fig, "fig05_accuracy_comparison.png")

# confusion matrices from majority labels --------------------------------------------------
models = [c for c in lab.columns[2:]]
CM = {m: confusion_matrix(y_te, lab[m].map(cmap_lab).values, labels=[1, 2, 3]) for m in models}
acc = {m: np.trace(c) / 30 * 100 for m, c in CM.items()}
for m, c in CM.items():
    fig, ax = plt.subplots(figsize=(3.6, 3.4)); draw_cm(ax, c, f"{m}\nacc {acc[m]:.1f}%", fs=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); fig.tight_layout()
    fig.savefig(os.path.join(CMDIR, re.sub(r"[^A-Za-z0-9]+", "_", m).strip("_") + ".png")); plt.close(fig)

key = ["LeJEPA | SVM RBF", "LeJEPA | SVM Linear", "LeJEPA | SVM Polynomial", "LeJEPA | SVM Sigmoid",
       "LeJEPA | Window SVM RBF + vote", "Hybrid (top-6 + LeJEPA) | SVM RBF", "Hand-crafted top-6 | SVM RBF", "Random-weight encoder | SVM RBF"]
fig, axs = plt.subplots(2, 4, figsize=(12, 6.2))
for a, m in zip(axs.ravel(), key): draw_cm(a, CM[m], f"{m}\n{acc[m]:.1f}%", fs=8)
for a in axs[1]: a.set_xlabel("Predicted")
for a in axs[:, 0]: a.set_ylabel("True")
fig.suptitle("Key confusion matrices - LeJEPA + SVM (bottom row: window vote, hybrid, hand-crafted and random-weight baselines)"); fig.tight_layout()
save(fig, "fig06_confusion_key_models.png")

show = [m for m in models if not m.startswith("Hand-crafted")]
nc = 4; nr = int(np.ceil(len(show) / nc))
fig, axs = plt.subplots(nr, nc, figsize=(nc * 2.9, nr * 2.8))
for a in axs.ravel(): a.axis("off")
for a, m in zip(axs.ravel(), show): a.axis("on"); draw_cm(a, CM[m], f"{m}\n{acc[m]:.1f}%", fs=7)
fig.suptitle("All LeJEPA-pipeline confusion matrices (rows = true, cols = predicted; red = errors)"); fig.tight_layout()
save(fig, "fig09_confusion_all_models.png")

# 08 predicted label of every test file -----------------------------------------------------
M = lab[show].apply(lambda c: c.map(cmap_lab)).values
fig, ax = plt.subplots(figsize=(9, 8.5))
ax.imshow(M, cmap=ListedColormap(CLASS_COLORS), aspect="auto", vmin=1, vmax=3)
wr = np.argwhere(M != y_te[:, None]); ax.scatter(wr[:, 1], wr[:, 0], marker="x", c="white", s=36, lw=1.6)
ax.set_yticks(range(30), [f"{f}  [{SHORT[k-1]}]" for f, k in zip(lab["Test file"], y_te)], fontsize=6.5)
ax.set_xticks(range(len(show)), [f"{m}  ({acc[m]:.0f}%)" for m in show], rotation=90, fontsize=7)
for yb in (9.5, 19.5): ax.axhline(yb, c="white", lw=2)
hd = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in CLASS_COLORS] + [plt.Line2D([], [], marker="x", c="k", ls="")]
ax.legend(hd, ["Pred. Healthy", "Pred. L1 (1 screw)", "Pred. L2 (2 screws)", "Misclassified"], loc="upper center",
          bbox_to_anchor=(0.5, 1.07), ncol=4, fontsize=7)
ax.set_title("Predicted label of every test file (majority over 3 seeds)", pad=28); ax.spines[:].set_visible(True)
fig.tight_layout(); save(fig, "fig08_test_labels.png")
print("figures saved to", FIG)
