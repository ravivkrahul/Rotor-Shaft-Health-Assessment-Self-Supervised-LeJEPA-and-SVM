"""
Step 6 (visualisation) - SVM decision boundaries in the LeJEPA feature space.
The real classifier works in 6-D (PCA-6 of the record embeddings), which cannot be drawn. Here the same SVMs
(linear and RBF, same parameters) are trained on the first 2 PCA components only, so their boundaries can be plotted.
Panel 3 shows a 2-D slice through the actual 6-D RBF SVM (PC3-PC6 fixed at the training median).
Output: figures/fig12_svm_decision_boundary.png, results/table_svm_boundary.csv
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from .common import figpath, KERNELS, RES, FIG, CLASS_COLORS, NEUTRAL, CLASS_NAMES

plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
SEED = 0
J = np.load(f"{RES}/J_seed{SEED}.npy"); J_tr, J_te = J[:60], J[60:]                # min-max scaled PCA-6 features
y_tr, y_te = np.repeat([1, 2, 3], 20), np.repeat([1, 2, 3], 10)
emb = np.load(f"{RES}/embeddings.npz"); evr = PCA(6, random_state=0).fit(emb[f"LeJEPA_s{SEED}_tr"]).explained_variance_ratio_
LABEL = ["Healthy", "Unbalance L1 (1 screw)", "Unbalance L2 (2 screws)"]
REGION = ListedColormap(["#D4EFDF", "#FDE3E3", "#C8A2A2"])                         # light green / light red / light maroon

lo, hi = np.vstack([J_tr, J_te]).min(0) - 0.08, np.vstack([J_tr, J_te]).max(0) + 0.08
xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], 400), np.linspace(lo[1], hi[1], 400))
grid2 = np.c_[xx.ravel(), yy.ravel()]

rows = []; panels = []
for kn in ["Linear", "RBF"]:
    m = SVC(**KERNELS[kn], decision_function_shape="ovo").fit(J_tr[:, :2], y_tr)
    acc2 = (m.predict(J_te[:, :2]) == y_te).mean() * 100
    acc6 = (SVC(**KERNELS[kn]).fit(J_tr, y_tr).predict(J_te) == y_te).mean() * 100
    rows.append(dict(Kernel=kn, Space="PC1-PC2 (2-D)", TestAcc=acc2, nSV=int(m.n_support_.sum())))
    rows.append(dict(Kernel=kn, Space="PCA-6 (used in pipeline)", TestAcc=acc6))
    panels.append((f"{kn} SVM trained on PC1-PC2\n2-D test acc {acc2:.0f}%  (6-D model: {acc6:.0f}%)", m, m.predict(grid2), True))
# slice through the real 6-D RBF SVM
m6 = SVC(**KERNELS["RBF"], decision_function_shape="ovo").fit(J_tr, y_tr)
med = np.median(J_tr, 0); grid6 = np.tile(med, (len(grid2), 1)); grid6[:, :2] = grid2
acc6 = (m6.predict(J_te) == y_te).mean() * 100
panels.append((f"Real 6-D RBF SVM, slice at PC3-PC6 = training median\ntest acc {acc6:.0f}% (all 6 components)", m6, m6.predict(grid6), False))
pd.DataFrame(rows).round(2).to_csv(f"{RES}/table_svm_boundary.csv", index=False)

fig, axs = plt.subplots(1, 3, figsize=(16, 5))
for a, (title, m, Z, is2d) in zip(axs, panels):
    Z = Z.reshape(xx.shape)
    a.contourf(xx, yy, Z, levels=[0.5, 1.5, 2.5, 3.5], cmap=REGION)
    a.contour(xx, yy, Z, levels=[1.5, 2.5], colors=NEUTRAL["ink"], linewidths=1.2)
    if is2d:                                                                         # pairwise one-vs-one margins (dashed)
        D = m.decision_function(grid2)                                               # columns: (1v2, 1v3, 2v3)
        for k in range(D.shape[1]):
            a.contour(xx, yy, D[:, k].reshape(xx.shape), levels=[-1, 1], colors=NEUTRAL["grey"], linewidths=0.5, linestyles="--", alpha=0.6)
        sv = m.support_vectors_; a.scatter(sv[:, 0], sv[:, 1], s=130, facecolors="none", edgecolors=NEUTRAL["ink"], lw=0.9, label="support vectors")
    pred = m.predict(J_te[:, :2] if is2d else J_te)
    for c in range(3):
        a.scatter(*J_tr[y_tr == c + 1, :2].T, c=CLASS_COLORS[c], s=28, edgecolor="white", lw=0.5, label=f"train {LABEL[c]}")
        a.scatter(*J_te[y_te == c + 1, :2].T, c=CLASS_COLORS[c], s=70, marker="X", edgecolor="k", lw=0.6, label=f"test {LABEL[c]}")
    wrong = pred != y_te
    if wrong.any(): a.scatter(*J_te[wrong, :2].T, s=260, facecolors="none", edgecolors="#E31A1C", lw=2, label="misclassified")
    a.set_xlim(lo[0], hi[0]); a.set_ylim(lo[1], hi[1]); a.set_title(title, fontsize=9)
    a.set_xlabel(f"PC1 ({evr[0]*100:.0f}% of variance, min-max scaled)"); a.set_ylabel(f"PC2 ({evr[1]*100:.0f}%)")
axs[0].legend(fontsize=6.5, loc="best", framealpha=0.9)
fig.suptitle(f"SVM decision boundaries in LeJEPA feature space (seed {SEED}); solid = class boundary, dashed = one-vs-one margins",
             fontsize=10)
fig.tight_layout(); fig.savefig(figpath("fig12_svm_decision_boundary.png")); plt.close(fig)
print(pd.DataFrame(rows).round(1).to_string(index=False)); print("PC1+PC2 explained variance:", round((evr[0] + evr[1]) * 100, 1), "%")
