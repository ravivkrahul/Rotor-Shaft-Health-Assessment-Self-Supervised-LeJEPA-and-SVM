"""
Step 5 (analysis) - What frequencies did the time-domain LeJEPA encoder learn?
(a) Frequency response |H(f)| of the 32 first-layer Conv1d filters (64 taps = 25 ms), learned vs random weights.
(b) Whole-encoder frequency sensitivity: add a pure tone of frequency f to healthy windows and measure how far the
    embedding moves (in whitened PCA-6 space, the space the SVM uses). Learned vs random encoder.
Outputs: figures/fig10_filter_frequency_response.png, fig11_encoder_frequency_sensitivity.png,
         results/table_filter_peaks.csv, table_frequency_sensitivity.csv
"""
import numpy as np, pandas as pd, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from .common import (figpath, prepare_windows, load_encoder, random_encoder, embed, SEEDS, FS, WIN, FIG, RES,
                    CLASS_COLORS, NEUTRAL)

plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
F1X = 21.07
tr, te, W_tr, W_te, y_tr, y_te, sig_tr, sig_te = prepare_windows()
NFFT = 8192; f = np.fft.rfftfreq(NFFT, 1 / FS)
LEJ_C, RND_C = NEUTRAL["navy"], NEUTRAL["grey"]

# ---------------------------------------------------------------- (a) first-layer filter responses
resp, peaks = {}, []
for s in SEEDS:
    for nm, enc in [("LeJEPA", load_encoder(s)), ("Random", random_encoder(s))]:
        w = enc.net[0][0].weight.detach().numpy()[:, 0, :]                 # (32, 64)
        H = np.abs(np.fft.rfft(w, NFFT, axis=1)); H /= H.max(1, keepdims=True)
        resp[(nm, s)] = H
        for k, p in enumerate(f[H.argmax(1)]): peaks.append(dict(Encoder=nm, Seed=s, Filter=k, PeakHz=p))
pk = pd.DataFrame(peaks); pk.to_csv(f"{RES}/table_filter_peaks.csv", index=False)
frac = pk.assign(low=pk.PeakHz < 100).groupby(["Encoder", "Seed"]).low.sum().unstack(0)
print("filters with peak < 100 Hz (out of 32):\n", frac)

# class-mean amplitude spectra of the training windows (normalised signals)
Wn = W_tr                                                                # (60, 29, 2560), already scaled
spec = np.abs(np.fft.rfft(Wn - Wn.mean(-1, keepdims=True), axis=-1)) * 2 / WIN
fw = np.fft.rfftfreq(WIN, 1 / FS)
cls_spec = [spec[y_tr == c].mean((0, 1)) for c in (1, 2, 3)]

fig = plt.figure(figsize=(12, 7.2)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
for j, nm in enumerate(["LeJEPA", "Random"]):
    a = fig.add_subplot(gs[0, j]); H = resp[(nm, SEEDS[0])]; order = np.argsort(f[H.argmax(1)])
    im = a.imshow(20 * np.log10(H[order] + 1e-6), aspect="auto", origin="lower", cmap="Greys_r", vmin=-30, vmax=0,
                  extent=[0, FS / 2, 0, 32])
    for k in (1, 2, 3): a.axvline(k * F1X, c=CLASS_COLORS[1], lw=0.8, ls="--")
    a.set_xlim(0, FS / 2); a.set_xlabel("Frequency (Hz)"); a.set_ylabel("Filter (sorted by peak)")
    a.set_title(f"{'LeJEPA-trained' if nm=='LeJEPA' else 'Random-weight'} first-layer filters, |H(f)| in dB (seed {SEEDS[0]})")
    fig.colorbar(im, ax=a, fraction=0.04, label="dB")
a = fig.add_subplot(gs[1, 0]); bins = np.arange(0, FS / 2 + 40, 40)
for nm, c in [("LeJEPA", LEJ_C), ("Random", RND_C)]:
    a.hist(pk[pk.Encoder == nm].PeakHz, bins=bins, color=c, alpha=0.75 if nm == "LeJEPA" else 0.5,
           label=f"{nm}: {frac[nm].mean():.1f}/32 filters below 100 Hz", ec="white", lw=0.4)
for k in (1, 2, 3): a.axvline(k * F1X, c=CLASS_COLORS[1], lw=0.8, ls="--")
a.set_xlabel("Peak frequency of filter (Hz)"); a.set_ylabel("Number of filters (3 seeds x 32)")
a.set_title("Where do the filters peak?  (red dashed: 1X, 2X, 3X)"); a.legend(fontsize=8)
a = fig.add_subplot(gs[1, 1])
for nm, c in [("LeJEPA", LEJ_C), ("Random", RND_C)]:
    m = np.mean([resp[(nm, s)].mean(0) for s in SEEDS], 0); a.plot(f, m, c=c, lw=1.4, label=f"{nm}: mean |H(f)| of 32 filters")
a.set_xlim(0, FS / 2); a.set_ylim(0, 1.0); a.set_xlabel("Frequency (Hz)"); a.set_ylabel("Mean normalised |H(f)|")
a2 = a.twinx()
for c, sp, lab in zip(CLASS_COLORS, cls_spec, ["Healthy", "L1", "L2"]): a2.plot(fw, sp, c=c, lw=0.6, alpha=0.8, label=f"{lab} spectrum")
a2.set_ylabel("Mean data amplitude spectrum"); a2.spines["right"].set_visible(True)
h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels(); a.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right")
a.set_title("Average filter response vs data spectra")
fig.tight_layout(); fig.savefig(figpath("fig10_filter_frequency_response.png")); plt.close(fig)

# ---------------------------------------------------------------- (b) whole-encoder frequency sensitivity
freqs = np.r_[np.arange(2, 300, 1.0), np.arange(300, 1281, 10.0)]
base = torch.tensor(W_tr[y_tr == 1][:10, 0, :], dtype=torch.float32)        # 10 healthy windows (1 per record)
t = torch.arange(WIN) / FS; AMP = 0.2; phases = np.linspace(0, 2 * np.pi, 4, endpoint=False)
rows = []
for s in SEEDS:
    for nm, enc in [("LeJEPA", load_encoder(s)), ("Random", random_encoder(s))]:
        ew, _ = embed(enc, W_tr); E = ew.reshape(-1, ew.shape[-1])
        pca = PCA(6, random_state=0).fit(E); sd = np.sqrt(pca.explained_variance_)        # whitened PCA-6 space
        P = lambda X: pca.transform(X) / sd
        with torch.no_grad():
            h0 = P(enc(base).numpy())
            for fr in freqs:
                tone = torch.stack([AMP * torch.sin(2 * np.pi * fr * t + ph) for ph in phases])     # (4, WIN)
                X = (base[:, None, :] + tone[None]).reshape(-1, WIN)
                h1 = P(enc(X).numpy()).reshape(len(base), len(phases), -1)
                rows.append(dict(Encoder=nm, Seed=s, Hz=fr, Shift=np.linalg.norm(h1 - h0[:, None], axis=-1).mean()))
    print("seed", s, "done")
sens = pd.DataFrame(rows); sens.to_csv(f"{RES}/table_frequency_sensitivity.csv", index=False)
g = sens.groupby(["Encoder", "Hz"]).Shift.agg(["mean", "std"]).reset_index()
for nm in ["LeJEPA", "Random"]:
    d = g[g.Encoder == nm]; top = d.nlargest(5, "mean")
    near = d[(d.Hz > 15) & (d.Hz < 28)]["mean"].mean(); hi = d[d.Hz > 300]["mean"].mean()
    print(f"{nm}: top-5 sensitive freqs {top.Hz.tolist()}, mean shift 15-28 Hz = {near:.3f}, >300 Hz = {hi:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw=dict(width_ratios=[1.4, 1]))
for a, xmax in zip(ax, [FS / 2, 150]):
    for nm, c in [("LeJEPA", LEJ_C), ("Random", RND_C)]:
        d = g[g.Encoder == nm]; a.plot(d.Hz, d["mean"], c=c, lw=1.3, label=f"{nm} encoder")
        a.fill_between(d.Hz, d["mean"] - d["std"], d["mean"] + d["std"], color=c, alpha=0.18, lw=0)
    for k in (1, 2, 3, 4, 5, 6): a.axvline(k * F1X, c=CLASS_COLORS[1], lw=0.7, ls="--", alpha=0.8 if k == 1 else 0.4)
    a.set_xlim(0, xmax); a.set_xlabel("Frequency of injected tone (Hz)"); a.set_ylabel("Embedding shift (whitened PCA-6 units)")
ax[0].set_title(f"Encoder sensitivity to a pure tone (amplitude {AMP}) added to healthy windows")
ax[1].set_title("Zoom 0-150 Hz (red dashed: 1X ... 6X)"); ax[0].legend()
fig.tight_layout(); fig.savefig(figpath("fig11_encoder_frequency_sensitivity.png")); plt.close(fig)
print("saved figures")
