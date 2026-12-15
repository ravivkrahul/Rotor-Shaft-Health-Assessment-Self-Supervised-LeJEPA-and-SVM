"""Inference API: classify any 15 s vibration record with the trained LeJEPA encoders + SVM.

    from lejepa_svm.inference import LeJEPASVM, read_record
    clf = LeJEPASVM(kernel="RBF")            # fits PCA + SVM on the 60 training records (seconds)
    out = clf.predict(read_record("data/Testing/Mar-26-14 Time 1549-12.txt"))
    print(out["label"], out["votes"])
"""
import numpy as np
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from .common import (load_signals, windows, load_encoder, embed, KERNELS, SEEDS, N_PC, CLASS_NAMES, WIN, HOP)


def read_record(path_or_buffer):
    """Read one record (5 header lines, then one acceleration value per line)."""
    return np.loadtxt(path_or_buffer, skiprows=5)


class LeJEPASVM:
    """One frozen LeJEPA encoder + PCA(6) + min-max + SVM per seed; final label = majority vote over seeds."""

    def __init__(self, kernel="RBF", seeds=None):
        self.kernel, self.seeds = kernel, list(seeds or SEEDS)
        _, _, sig_tr, _, y_tr, _ = load_signals()
        self.n_samples, self.scale = sig_tr.shape[1], sig_tr.std()
        W_tr = windows(sig_tr / self.scale)
        self.models = []
        for s in self.seeds:
            enc = load_encoder(s); _, er = embed(enc, W_tr)
            pca = PCA(N_PC, random_state=0).fit(er); P = pca.transform(er)
            lo, hi = P.min(0), P.max(0)
            svm = SVC(**KERNELS[kernel]).fit((P - lo) / (hi - lo + 1e-12), y_tr)
            self.models.append((enc, pca, lo, hi, svm))

    def features(self, sig, seed_idx=0):
        """6-D min-max scaled LeJEPA features of one record (the SVM input space)."""
        enc, pca, lo, hi, _ = self.models[seed_idx]
        _, er = embed(enc, windows((np.asarray(sig, float)[None] / self.scale)))
        return (pca.transform(er) - lo) / (hi - lo + 1e-12)

    def predict(self, sig):
        sig = np.asarray(sig, float)
        if sig.size < WIN + HOP:
            raise ValueError(f"record too short: {sig.size} samples (need >= {WIN + HOP})")
        votes = []
        for k, (*_, svm) in enumerate(self.models):
            votes.append(int(svm.predict(self.features(sig, k))[0]))
        lab = np.bincount(votes, minlength=4).argmax()
        return {"label": CLASS_NAMES[lab - 1], "class_id": int(lab),
                "votes": {f"seed {s}": CLASS_NAMES[v - 1] for s, v in zip(self.seeds, votes)},
                "agreement": votes.count(lab) / len(votes)}
