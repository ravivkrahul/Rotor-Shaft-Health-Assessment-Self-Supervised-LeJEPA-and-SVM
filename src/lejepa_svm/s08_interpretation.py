"""
Step 8 (interpretation) - What do the 6 PCA components of the LeJEPA embedding represent?
For each component: variance share, correlation with the 20 hand-crafted features, class means, and
tone sensitivity (low 15-28 Hz vs high >300 Hz). Seed 0, 60 training records.
Output: figures/fig14_embedding_interpretation.png, results/table_pc_interpretation.csv
"""
import numpy as np, pandas as pd, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from .common import figpath, prepare_windows, load_encoder, embed, RES, FIG, FS, WIN, NEUTRAL, CLASS_COLORS

plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9})
tr, te, W_tr, W_te, y_tr, y_te, _, _ = prepare_windows()
F = pd.read_csv(f"{RES}/features_train.csv"); F.pop("Label"); feats = list(F.columns)
enc = load_encoder(0); _, er = embed(enc, W_tr)
pca = PCA(6, random_state=0).fit(er); P = pca.transform(er); evr = pca.explained_variance_ratio_; sd = P.std(0)
C = np.array([[np.corrcoef(P[:, k], F[f])[0, 1] for f in feats] for k in range(6)])

# tone sensitivity per component (tones added to 10 healthy windows)
base = torch.tensor(W_tr[y_tr == 1][:10, 0, :], dtype=torch.float32); t = torch.arange(WIN) / FS
ph = np.linspace(0, 2 * np.pi, 4, endpoint=False); freqs = np.r_[np.arange(2, 300, 2.0), np.arange(300, 1281, 20.0)]
with torch.no_grad():
    h0 = pca.transform(enc(base).numpy()) / sd; S = []
    for fr in freqs:
        X = (base[:, None, :] + torch.stack([0.2 * torch.sin(2 * np.pi * fr * t + p) for p in ph])[None]).reshape(-1, WIN)
        S.append(np.abs(pca.transform(enc(X).numpy()).reshape(10, 4, 6) / sd - h0[:, None]).mean((0, 1)))
S = np.array(S)
rows = []
for k in range(6):
    o = np.argsort(-np.abs(C[k])); cm = [P[y_tr == c, k].mean() / sd[k] for c in (1, 2, 3)]
    lo, hi = S[(freqs > 15) & (freqs < 28), k].mean(), S[freqs > 300, k].mean()
    rows.append(dict(PC=k + 1, VarPct=evr[k] * 100, TopFeature=feats[o[0]], r1=C[k, o[0]], SecondFeature=feats[o[1]], r2=C[k, o[1]],
                     MeanH=cm[0], MeanL1=cm[1], MeanL2=cm[2], PeakToneHz=freqs[S[:, k].argmax()], LowHighRatio=lo / hi))
T = pd.DataFrame(rows).round(2); T.to_csv(f"{RES}/table_pc_interpretation.csv", index=False); print(T.to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw=dict(width_ratios=[1.6, 1]))
im = ax[0].imshow(C, cmap="RdGy_r", vmin=-1, vmax=1, aspect="auto")
ax[0].set_xticks(range(len(feats)), feats, rotation=60, ha="right", fontsize=7)
ax[0].set_yticks(range(6), [f"PC{k+1} ({evr[k]*100:.0f}%)" for k in range(6)])
for k in range(6):
    for j in range(len(feats)):
        if abs(C[k, j]) >= 0.5: ax[0].text(j, k, f"{C[k,j]:.2f}", ha="center", va="center", fontsize=6, color="white")
fig.colorbar(im, ax=ax[0], fraction=0.03, label="correlation")
ax[0].set_title("Correlation of LeJEPA PCA components with hand-crafted features (|r| >= 0.5 printed)")
x = np.arange(6); w = 0.27
for c in range(3):
    ax[1].bar(x + (c - 1) * w, [T.loc[k, ["MeanH", "MeanL1", "MeanL2"][c]] for k in range(6)], w, color=CLASS_COLORS[c],
              label=["Healthy", "Unbalance L1", "Unbalance L2"][c])
ax[1].axhline(0, c=NEUTRAL["ink"], lw=0.6); ax[1].set_xticks(x, [f"PC{k+1}" for k in range(6)])
ax[1].set_ylabel("Class mean (in std units of the component)"); ax[1].legend(fontsize=7)
ax[1].set_title("Which classes does each component separate?"); ax[1].spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(figpath("fig14_embedding_interpretation.png")); plt.close(fig)
print("saved fig14")
