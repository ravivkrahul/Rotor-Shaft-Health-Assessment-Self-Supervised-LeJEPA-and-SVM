"""
Step 1 - Hand-crafted features (used only for the baseline / hybrid comparison in step 3).
11 time-domain + 9 frequency-domain features per 15 s record -> outputs/results/features_{train,test}.csv
"""
import numpy as np, pandas as pd
from scipy.stats import skew, kurtosis
from .common import load_signals, FS, RES

tr, te, sig_tr, sig_te, y_tr, y_te = load_signals()
N = sig_tr.shape[1]; freq = np.fft.rfftfreq(N, 1 / FS)
avg = np.mean([np.abs(np.fft.rfft(s - s.mean())) for s in sig_tr[40:]], axis=0)     # mean Unbalance-L2 spectrum
b = (freq > 5) & (freq < 60); F1X = freq[b][np.argmax(avg[b])]
print(f"1X shaft frequency: {F1X:.2f} Hz ({F1X*60:.0f} rpm)")

def harm(X, k, bw=1.0): return X[(freq > k * F1X - bw) & (freq < k * F1X + bw)].max()

def features(x):
    rms = np.sqrt(np.mean(x ** 2)); pk = np.max(np.abs(x)); ma = np.mean(np.abs(x))
    X = 2 * np.abs(np.fft.rfft(x - x.mean())) / N; P = X ** 2
    return {"Mean": x.mean(), "Std": x.std(), "RMS": rms, "Peak2Peak": x.max() - x.min(), "Peak": pk,
            "Skewness": skew(x), "Kurtosis": kurtosis(x, fisher=False), "Crest": pk / rms, "Shape": rms / ma,
            "Impulse": pk / ma, "Clearance": pk / np.mean(np.sqrt(np.abs(x))) ** 2,
            "1X amp": harm(X, 1), "2X amp": harm(X, 2), "3X amp": harm(X, 3), "1X/RMS": harm(X, 1) / rms,
            "Spec centroid": np.sum(freq * P) / np.sum(P),
            "E 0-100Hz": P[freq < 100].sum() / P.sum(), "E 100-300Hz": P[(freq >= 100) & (freq < 300)].sum() / P.sum(),
            "E 300-600Hz": P[(freq >= 300) & (freq < 600)].sum() / P.sum(), "E 600-1280Hz": P[freq >= 600].sum() / P.sum()}

pd.DataFrame([features(s) for s in sig_tr]).assign(Label=y_tr).to_csv(f"{RES}/features_train.csv", index=False)
pd.DataFrame([features(s) for s in sig_te]).assign(TrueLabel=y_te).to_csv(f"{RES}/features_test.csv", index=False)
print("saved features to", RES)
