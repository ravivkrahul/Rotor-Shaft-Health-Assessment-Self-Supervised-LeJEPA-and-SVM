"""Streamlit dashboard - Rotor Shaft Health Assessment: Self-Supervised LeJEPA and SVM.
Run from the package root:   streamlit run dashboard/app.py
"""
import os, sys, glob
import numpy as np, pandas as pd, altair as alt, streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from lejepa_svm.common import (RES, FIG, CMDIR, FS, CLASS_NAMES, CLASS_COLORS, KERNELS, load_signals, FIG_GROUPS)
from lejepa_svm.inference import LeJEPASVM, read_record

st.set_page_config(page_title="Rotor Shaft Health Assessment | LeJEPA + SVM", layout="wide")
CSCALE = alt.Scale(domain=CLASS_NAMES, range=CLASS_COLORS)


# ------------------------------------------------------------------ cached loaders
@st.cache_data
def signals():
    tr, te, s_tr, s_te, y_tr, y_te = load_signals()
    return ([os.path.basename(f)[:-4] for f in tr], [os.path.basename(f)[:-4] for f in te], s_tr, s_te, y_tr, y_te)


@st.cache_resource(show_spinner="Loading encoders and fitting SVM...")
def classifier(kernel):
    return LeJEPASVM(kernel=kernel)


def table(name):
    p = os.path.join(RES, name)
    return pd.read_csv(p) if os.path.exists(p) else None


if table("table_svm_summary.csv") is None:
    st.error("No results found. Run the pipeline first:  `lejepa-svm`  (or `python -m lejepa_svm`).")
    st.stop()

summ, per_seed = table("table_svm_summary.csv"), table("table_svm_per_seed.csv")
labels, cms = table("table_test_labels.csv"), table("table_confusion_matrices.csv")
notch, pcs = table("table_notch_test.csv"), table("table_pc_interpretation.csv")

# ------------------------------------------------------------------ sidebar
st.sidebar.title("Rotor Shaft Health Assessment")
st.sidebar.caption("Self-supervised LeJEPA 1D-CNN encoder + multi-class SVM for rotor shaft unbalance diagnosis.")
page = st.sidebar.radio("Page", ["Overview", "Data explorer", "Results", "Confusion matrices",
                                 "Live prediction", "Interpretability", "Figure gallery"])
st.sidebar.markdown("---")
st.sidebar.markdown("**Classes**  \n🟢 Healthy  \n🔴 Unbalance L1 (1 screw)  \n🟤 Unbalance L2 (2 screws)")

# ------------------------------------------------------------------ pages
if page == "Overview":
    st.title("Rotor Shaft Health Assessment: Self-Supervised LeJEPA and SVM")
    lej = summ[summ.Features == "LeJEPA"].set_index("Model")
    c = st.columns(4)
    c[0].metric("LeJEPA + RBF SVM", f"{lej.loc['SVM RBF', 'mean']:.1f} %")
    c[1].metric("Window SVM + vote", f"{lej.loc['Window SVM RBF + vote', 'mean']:.1f} %")
    c[2].metric("Random-weight encoder (RBF)", f"{summ.query('Features==\"Random-weight encoder\" and Model==\"SVM RBF\"')['mean'].iloc[0]:.1f} %")
    c[3].metric("Hand-crafted top-6 (RBF)", f"{summ.query('Features==\"Hand-crafted top-6\" and Model==\"SVM RBF\"')['mean'].iloc[0]:.1f} %")
    st.caption("Test accuracy on 30 held-out records, mean over 3 pre-training seeds.")
    l, r = st.columns([1, 1.2])
    with l:
        st.subheader("Method")
        st.markdown("""
1. **Data** – 60 training + 30 test records, 15 s at 2560 Hz → 1 s windows (50 % overlap).
2. **LeJEPA pre-training (no labels)** – 2 global (0.75 s) + 4 local (0.25 s) crops per window;
   loss = 0.95 × JEPA prediction + 0.05 × SIGReg (isotropic-Gaussian regulariser).
3. **Freeze encoder** → mean window embedding per record (128-d) → PCA(6) → min-max.
4. **SVM** (one-vs-one, C = 100): RBF / Linear / Polynomial / Sigmoid.
5. **Controls** – random-weight encoder, hand-crafted features, hybrid.
""")
    with r:
        f = os.path.join(FIG, "02_method", "fig02_method_flowchart.png")
        if os.path.exists(f): st.image(f, width="stretch")

elif page == "Data explorer":
    st.title("Data explorer")
    ftr, fte, s_tr, s_te, y_tr, y_te = signals()
    split = st.radio("Split", ["Training", "Testing"], horizontal=True)
    names, sig, y = (ftr, s_tr, y_tr) if split == "Training" else (fte, s_te, y_te)
    i = st.selectbox("Record", range(len(names)), format_func=lambda k: f"{names[k]}  [{CLASS_NAMES[y[k]-1]}]")
    x = sig[i]; cls = CLASS_NAMES[y[i] - 1]; color = CLASS_COLORS[y[i] - 1]
    tmax = st.slider("Time window (s)", 0.5, 15.0, 2.0, 0.5)
    n = int(tmax * FS)
    td = pd.DataFrame({"t (s)": np.arange(n) / FS, "acceleration": x[:n]})
    st.altair_chart(alt.Chart(td).mark_line(strokeWidth=0.6, color=color).encode(x="t (s)", y="acceleration")
                    .properties(height=220, title=f"{cls} – time signal"), width="stretch")
    fmax = st.slider("Max frequency (Hz)", 50, FS // 2, 200, 50)
    fr = np.fft.rfftfreq(x.size, 1 / FS); X = 2 * np.abs(np.fft.rfft(x - x.mean())) / x.size
    fd = pd.DataFrame({"f (Hz)": fr, "|X|": X})[fr <= fmax]
    st.altair_chart(alt.Chart(fd).mark_line(strokeWidth=0.8, color=color).encode(x="f (Hz)", y="|X|", tooltip=["f (Hz)", "|X|"])
                    .properties(height=240, title="Amplitude spectrum (1X ≈ 21 Hz)").interactive(), width="stretch")
    st.subheader("Class-mean spectra (training)")
    rows = []
    for c in (1, 2, 3):
        m = np.mean([2 * np.abs(np.fft.rfft(s - s.mean())) / s.size for s in s_tr[y_tr == c]], 0)
        rows.append(pd.DataFrame({"f (Hz)": fr, "|X|": m, "class": CLASS_NAMES[c - 1]})[fr <= fmax])
    st.altair_chart(alt.Chart(pd.concat(rows)).mark_line(strokeWidth=1).encode(
        x="f (Hz)", y="|X|", color=alt.Color("class", scale=CSCALE)).properties(height=260).interactive(), width="stretch")

elif page == "Results":
    st.title("Classification results")
    feats = st.multiselect("Feature sets", summ.Features.unique().tolist(), default=summ.Features.unique().tolist())
    d = summ[summ.Features.isin(feats) & summ.Model.str.startswith("SVM")]
    st.altair_chart(alt.Chart(d).mark_bar().encode(
        x=alt.X("Model:N", title=None), xOffset="Features:N", y=alt.Y("mean:Q", title="Test accuracy (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Features:N", scale=alt.Scale(scheme="greys")), tooltip=["Features", "Model", "mean", "std"])
        .properties(height=340), width="stretch")
    st.subheader("Summary (mean ± std over seeds)"); st.dataframe(summ, width="stretch", hide_index=True)
    with st.expander("Per-seed results"): st.dataframe(per_seed, width="stretch", hide_index=True)
    st.subheader("Predicted label of every test file (majority over seeds)")
    model = st.selectbox("Model", labels.columns[2:].tolist())
    v = labels[["Test file", "True", model]].rename(columns={model: "Predicted"})
    v["Correct"] = np.where(v["True"] == v["Predicted"], "✅", "❌")
    st.dataframe(v, width="stretch", hide_index=True, height=420)
    st.download_button("Download all test labels (CSV)", labels.to_csv(index=False), "test_labels.csv")

elif page == "Confusion matrices":
    st.title("Confusion matrices")
    model = st.selectbox("Model", cms.Model.tolist())
    r = cms.set_index("Model").loc[model]; S = ["H", "L1", "L2"]
    M = np.array([[r[f"True {a} -> Pred {b}"] for b in S] for a in S])
    c1, c2 = st.columns([1, 1])
    with c1:
        cd = pd.DataFrame([(CLASS_NAMES[i], CLASS_NAMES[j], int(M[i, j])) for i in range(3) for j in range(3)],
                          columns=["True", "Predicted", "Count"])
        base = alt.Chart(cd).encode(x=alt.X("Predicted:N", sort=CLASS_NAMES), y=alt.Y("True:N", sort=CLASS_NAMES))
        st.altair_chart((base.mark_rect().encode(color=alt.Color("Count:Q", scale=alt.Scale(scheme="greys"), legend=None))
                         + base.mark_text(fontSize=22, fontWeight="bold").encode(
                             text="Count:Q", color=alt.condition("datum.Count > 6", alt.value("white"), alt.value("black"))))
                        .properties(height=330), width="stretch")
    with c2:
        st.metric("Accuracy", f"{r['Accuracy %']:.1f} %"); st.metric("Seed agreement", f"{r['Seed agreement %']:.1f} %")
    st.dataframe(cms, width="stretch", hide_index=True)

elif page == "Live prediction":
    st.title("Live prediction")
    st.caption("Frozen LeJEPA encoders (3 seeds) → PCA(6) → SVM; the label is the majority vote over seeds.")
    kernel = st.selectbox("SVM kernel", list(KERNELS), index=0)
    clf = classifier(kernel)
    src = st.radio("Input", ["Pick a test record", "Upload a record (.txt)"], horizontal=True)
    _, fte, _, s_te, _, y_te = signals()
    sig, truth = None, None
    if src.startswith("Pick"):
        i = st.selectbox("Test record", range(len(fte)), format_func=lambda k: fte[k])
        sig, truth = s_te[i], CLASS_NAMES[y_te[i] - 1]
    else:
        up = st.file_uploader("Same format as data/ (5 header lines, one acceleration value per line, 2560 Hz)", type=["txt"])
        if up is not None:
            try: sig = read_record(up)
            except Exception as e: st.error(f"Could not read file: {e}")
    if sig is not None:
        try:
            out = clf.predict(sig)
            i = out["class_id"] - 1
            st.markdown(f"<div style='padding:18px;border-radius:8px;background:{CLASS_COLORS[i]};color:white;"
                        f"font-size:26px;font-weight:700;text-align:center'>{out['label']}</div>", unsafe_allow_html=True)
            c = st.columns(3)
            c[0].metric("Seed agreement", f"{out['agreement']*100:.0f} %")
            if truth: c[1].metric("Ground truth", truth, "correct" if truth == out["label"] else "wrong",
                                  delta_color="normal" if truth == out["label"] else "inverse")
            c[2].write(out["votes"])
            st.subheader("Position in the SVM feature space (seed 0, PC1–PC2)")
            J = np.load(os.path.join(RES, "J_seed0.npy"))[:60]
            pts = pd.DataFrame({"PC1": J[:, 0], "PC2": J[:, 1], "class": np.repeat(CLASS_NAMES, 20), "kind": "train"})
            q = clf.features(sig, 0)[0]
            pts = pd.concat([pts, pd.DataFrame({"PC1": [q[0]], "PC2": [q[1]], "class": [out["label"]], "kind": ["this record"]})])
            st.altair_chart(alt.Chart(pts).mark_point(filled=True).encode(
                x="PC1", y="PC2", color=alt.Color("class", scale=CSCALE),
                shape=alt.Shape("kind", scale=alt.Scale(domain=["train", "this record"], range=["circle", "diamond"])),
                size=alt.condition("datum.kind == 'this record'", alt.value(400), alt.value(60)),
                stroke=alt.condition("datum.kind == 'this record'", alt.value("black"), alt.value(None)))
                .properties(height=380), width="stretch")
        except ValueError as e:
            st.error(str(e))

elif page == "Interpretability":
    st.title("What did the encoder learn?")
    st.markdown("- Learned first-layer filters shift toward low frequencies; the whole encoder is most sensitive near the **1X shaft frequency (~21 Hz)**.\n"
                "- **Causal test:** notching out 1X from the test signals collapses accuracy to chance; removing 2X, 3X or the largest peak barely matters.")
    if notch is not None:
        g = notch.groupby(["Removed", "Kernel"], sort=False).TestAcc.mean().reset_index()
        st.altair_chart(alt.Chart(g).mark_bar().encode(
            x=alt.X("Removed:N", sort=None, title="Component removed from test signals"), xOffset="Kernel:N",
            y=alt.Y("TestAcc:Q", title="Test accuracy (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("Kernel:N", scale=alt.Scale(range=["#1B2631", "#7F8C8D"])), tooltip=["Removed", "Kernel", "TestAcc"])
            .properties(height=300), width="stretch")
    for f in ["fig11_encoder_frequency_sensitivity.png", "fig10_filter_frequency_response.png"]:
        p = os.path.join(FIG, "06_interpretability", f)
        if os.path.exists(p): st.image(p, width="stretch")
    if pcs is not None: st.subheader("Meaning of the 6 PCA components"); st.dataframe(pcs, width="stretch", hide_index=True)

elif page == "Figure gallery":
    st.title("Figure gallery")
    groups = list(FIG_GROUPS) + ["05_classification/confusion_matrices"]
    g = st.selectbox("Folder", groups)
    files = sorted(glob.glob(os.path.join(FIG, g, "*.png")))
    if not files: st.info("No figures here yet – run the pipeline.")
    if "confusion" in g:
        for r in range(0, len(files), 3):
            for c, f in zip(st.columns(3), files[r:r + 3]):
                c.image(f, caption=os.path.basename(f), width="stretch")
    else:
        for f in files: st.image(f, caption=os.path.basename(f), width="stretch")
