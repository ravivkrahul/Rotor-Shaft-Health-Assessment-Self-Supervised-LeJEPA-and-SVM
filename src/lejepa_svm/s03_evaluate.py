"""
Step 3 - Frozen LeJEPA encoder -> record embeddings -> PCA(6) -> single SVM, evaluated on 30 test files.
Also: random-weight encoder control, hybrid (hand-crafted top-6 + LeJEPA), window-level SVM + majority vote.
Writes all result tables, per-file labels and confusion matrices to outputs/results/.
"""
import os, numpy as np, pandas as pd
from collections import defaultdict
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix
from .common import (prepare_windows, load_encoder, random_encoder, embed, reduce, minmax, KERNELS,
                    SEEDS, N_PC, EMB, TOP6, CLASS_NAMES, SHORT, RES)

tr, te, W_tr, W_te, y_tr, y_te, _, _ = prepare_windows(); NW = W_tr.shape[1]
hc_tr, hc_te = pd.read_csv(f"{RES}/features_train.csv"), pd.read_csv(f"{RES}/features_test.csv")
H_tr, H_te = minmax(hc_tr[TOP6].values, hc_te[TOP6].values)

rows, preds, emb_store = [], defaultdict(list), {}
for seed in SEEDS:
    for name, enc in [("LeJEPA", load_encoder(seed)), ("Random-weight encoder", random_encoder(seed))]:
        ew_tr, er_tr = embed(enc, W_tr); ew_te, er_te = embed(enc, W_te)
        J_tr, J_te = reduce(er_tr, er_te)
        emb_store[f"{name}_s{seed}_tr"], emb_store[f"{name}_s{seed}_te"] = er_tr, er_te
        sets = {name: (J_tr, J_te)}
        if name == "LeJEPA":
            sets["Hybrid (top-6 + LeJEPA)"] = (np.hstack([H_tr, J_tr]), np.hstack([H_te, J_te]))
            np.save(f"{RES}/J_seed{seed}.npy", np.vstack([J_tr, J_te]))
        for sn, (A, B) in sets.items():
            for kn, kp in KERNELS.items():
                m = SVC(**kp).fit(A, y_tr); p = m.predict(B)
                rows.append(dict(Seed=seed, Features=sn, Model=f"SVM {kn}", TestAcc=accuracy_score(y_te, p) * 100,
                                 TrainAcc=accuracy_score(y_tr, m.predict(A)) * 100, nSV=int(m.n_support_.sum())))
                preds[f"{sn} | SVM {kn}"].append(p)
        if name == "LeJEPA":
            # window-level RBF SVM + majority vote per file
            p = PCA(N_PC, random_state=0).fit(ew_tr.reshape(-1, EMB))
            a, b = minmax(p.transform(ew_tr.reshape(-1, EMB)), p.transform(ew_te.reshape(-1, EMB)))
            pw = SVC(**KERNELS["RBF"]).fit(a, np.repeat(y_tr, NW)).predict(b).reshape(30, NW)
            prec = np.array([np.bincount(r, minlength=4).argmax() for r in pw])
            rows.append(dict(Seed=seed, Features="LeJEPA", Model="Window SVM RBF + vote", TestAcc=accuracy_score(y_te, prec) * 100,
                             TrainAcc=np.nan, nSV=np.nan, WindowAcc=accuracy_score(np.repeat(y_te, NW), pw.ravel()) * 100))
            preds["LeJEPA | Window SVM RBF + vote"].append(prec)
    print(f"seed {seed} evaluated")

# hand-crafted baseline (no seed dependence)
for kn, kp in KERNELS.items():
    p = SVC(**kp).fit(H_tr, y_tr).predict(H_te)
    rows.append(dict(Seed=-1, Features="Hand-crafted top-6", Model=f"SVM {kn}", TestAcc=accuracy_score(y_te, p) * 100))
    preds[f"Hand-crafted top-6 | SVM {kn}"].append(p)

res = pd.DataFrame(rows)
res.round(3).to_csv(f"{RES}/table_svm_per_seed.csv", index=False)
summ = res.groupby(["Features", "Model"]).TestAcc.agg(["mean", "std"]).round(2).reset_index()
summ.to_csv(f"{RES}/table_svm_summary.csv", index=False)
np.savez(f"{RES}/embeddings.npz", **emb_store)

# per-file majority labels + agreement, confusion matrices
files = [os.path.basename(f)[:-4] for f in te]
lab = pd.DataFrame({"Test file": files, "True": [CLASS_NAMES[i - 1] for i in y_te]})
cmrows = []
for k, v in preds.items():
    V = np.stack(v); maj = np.array([np.bincount(c, minlength=4).argmax() for c in V.T])
    lab[k] = [CLASS_NAMES[i - 1] for i in maj]
    cm = confusion_matrix(y_te, maj, labels=[1, 2, 3])
    cmrows.append({"Model": k, "Accuracy %": round(np.trace(cm) / 30 * 100, 1),
                   "Seed agreement %": round((V == maj).mean() * 100, 1),
                   **{f"True {SHORT[i]} -> Pred {SHORT[j]}": cm[i, j] for i in range(3) for j in range(3)}})
lab.to_csv(f"{RES}/table_test_labels.csv", index=False)
pd.DataFrame(cmrows).to_csv(f"{RES}/table_confusion_matrices.csv", index=False)
print(summ.to_string())
print("window-level accuracy:", res["WindowAcc"].dropna().round(1).tolist() if "WindowAcc" in res else "-")
