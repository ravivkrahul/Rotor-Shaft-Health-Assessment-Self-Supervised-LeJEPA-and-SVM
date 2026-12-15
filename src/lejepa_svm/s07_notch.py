"""
Step 7 (causal test) - Does the LeJEPA + SVM classifier really rely on the 1X component?
A narrow notch filter removes one frequency component from the TEST signals only; the encoder, PCA and SVM stay
exactly as trained on clean data. If accuracy collapses only when 1X is removed, the classifier depends on 1X.
Controls: 2X, 3X, and the strongest spectral peak (~484 Hz), plus no filtering.
Output: figures/fig13_notch_test.png, results/table_notch_test.csv
"""
import numpy as np, pandas as pd
from scipy.signal import iirnotch, filtfilt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix
from .common import (figpath, load_signals, windows, load_encoder, embed, reduce, KERNELS, SEEDS, FS, RES, FIG,
                    CLASS_COLORS, NEUTRAL, CM_CMAP, SHORT)

plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
F1X = 21.07
tr, te, sig_tr, sig_te, y_tr, y_te = load_signals()
scale = sig_tr.std(); W_tr = windows(sig_tr / scale)

# strongest spectral peak of the training data above 100 Hz (control frequency)
f = np.fft.rfftfreq(sig_tr.shape[1], 1 / FS); A = np.abs(np.fft.rfft(sig_tr - sig_tr.mean(1, keepdims=True), axis=1)).mean(0)
F_PEAK = f[(f > 100)][np.argmax(A[f > 100])]
CONDS = {"None (clean)": None, "1X (21 Hz)": F1X, "2X (42 Hz)": 2 * F1X, "3X (63 Hz)": 3 * F1X,
         f"Largest peak ({F_PEAK:.0f} Hz)": F_PEAK}

def notch(sig, f0, Q=30.0):
    if f0 is None: return sig
    b, a = iirnotch(f0, Q, fs=FS); return filtfilt(b, a, sig, axis=1)

rows, cms = [], {}
for s in SEEDS:
    enc = load_encoder(s); _, er_tr = embed(enc, W_tr)
    for cname, f0 in CONDS.items():
        _, er_te = embed(enc, windows(notch(sig_te, f0) / scale))
        J_tr, J_te = reduce(er_tr, er_te)                      # PCA + scaling fitted on CLEAN training data only
        for kn in ["RBF", "Linear"]:
            p = SVC(**KERNELS[kn]).fit(J_tr, y_tr).predict(J_te)
            rows.append(dict(Seed=s, Removed=cname, Kernel=kn, TestAcc=(p == y_te).mean() * 100))
            if s == SEEDS[0] and kn == "RBF": cms[cname] = confusion_matrix(y_te, p, labels=[1, 2, 3])
res = pd.DataFrame(rows); res.to_csv(f"{RES}/table_notch_test.csv", index=False)
summ = res.groupby(["Removed", "Kernel"], sort=False).TestAcc.agg(["mean", "std"]).round(1).reset_index()
print(summ.to_string(index=False))

fig = plt.figure(figsize=(13, 3.8)); gs = fig.add_gridspec(1, 3, width_ratios=[2.2, 1, 1])
a = fig.add_subplot(gs[0]); names = list(CONDS); x = np.arange(len(names))
for j, (kn, c) in enumerate([("RBF", NEUTRAL["navy"]), ("Linear", NEUTRAL["slate"])]):
    d = summ[summ.Kernel == kn].set_index("Removed").reindex(names)
    b = a.bar(x + (j - 0.5) * 0.38, d["mean"], 0.38, yerr=d["std"], capsize=3, color=c, label=f"{kn} SVM", ec=NEUTRAL["ink"], lw=0.4)
    a.bar_label(b, fmt="%.0f", fontsize=7, padding=2)
a.axhline(100 / 3, ls=":", c=NEUTRAL["grey"], lw=1); a.text(-0.45, 100 / 3 + 2, "chance (33%)", ha="left", fontsize=7, color=NEUTRAL["grey"])
a.set_xticks(x, ["no filter" if n.startswith("None") else "remove\n" + n for n in names], fontsize=8)
a.set_ylim(0, 128); a.set_ylabel("Test accuracy (%)"); a.legend(fontsize=8, loc="upper center", ncol=2, frameon=False)
a.set_title("Notch filter applied to TEST signals only (model trained on clean data; mean ± std, 3 seeds)", fontsize=9)
for k, cname in enumerate(["None (clean)", "1X (21 Hz)"]):
    ax = fig.add_subplot(gs[1 + k]); cm = cms[cname]; ax.imshow(cm, cmap=CM_CMAP, vmin=0, vmax=12)
    for i in range(3):
        for jj in range(3):
            ax.text(jj, i, cm[i, jj], ha="center", va="center", fontsize=11, fontweight="bold",
                    color="white" if cm[i, jj] > 6 else (CLASS_COLORS[1] if i != jj and cm[i, jj] else NEUTRAL["ink"]))
    ax.set_xticks(range(3), SHORT); ax.set_yticks(range(3), SHORT); ax.spines[:].set_visible(True)
    for t, tl in enumerate(ax.get_xticklabels()): tl.set_color(CLASS_COLORS[t])
    for t, tl in enumerate(ax.get_yticklabels()): tl.set_color(CLASS_COLORS[t])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(("No filter" if k == 0 else "1X removed") + f" (RBF, seed {SEEDS[0]}): {np.trace(cm)/30*100:.0f}%", fontsize=9)
fig.tight_layout(); fig.savefig(figpath("fig13_notch_test.png")); plt.close(fig)
print("largest peak:", round(F_PEAK, 1), "Hz; saved fig13")
