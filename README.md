# Rotor Shaft Health Assessment: Self-Supervised LeJEPA and SVM

Repository: `Rotor-Shaft-Health-Assessment-Self-Supervised-LeJEPA-and-SVM`

Self-supervised **LeJEPA** pre-training of a 1D-CNN encoder on raw vibration windows (no labels), followed by a
**single multi-class SVM** on the frozen embeddings. Classes: **Healthy**, **Unbalance L1** (1 screw), **Unbalance L2** (2 screws).

Self-contained: data, trained encoders, results, figures and a Streamlit dashboard are all included.

---

## 1. Quick start

```bash
git clone https://github.com/<your-username>/Rotor-Shaft-Health-Assessment-Self-Supervised-LeJEPA-and-SVM.git
cd Rotor-Shaft-Health-Assessment-Self-Supervised-LeJEPA-and-SVM

# Linux / macOS
bash setup_venv.sh            # add --cpu for the smaller CPU-only PyTorch
source .venv/bin/activate

# Windows
setup_venv.bat
.venv\Scripts\activate
```

```bash
lejepa-svm                        # regenerate all results + figures (~1 min, uses saved encoders)
streamlit run dashboard/app.py    # open http://localhost:8501
```

Requires Python ≥ 3.9.

<details>
<summary>Manual setup (no script)</summary>

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```
</details>

---

## 2. Folder layout

```
Rotor-Shaft-Health-Assessment-Self-Supervised-LeJEPA-and-SVM/
├── data/                          raw vibration records (2560 Hz, 15 s each)
│   ├── Training/Healthy/                    20 records
│   ├── Training/Faulty/Unbalance 1/         20 records
│   ├── Training/Faulty/Unbalance 2/         20 records
│   └── Testing/                             30 records (10 per class)
├── models/                        pre-trained LeJEPA encoders (seeds 0, 1, 2)
├── logs/                          pre-training log
├── src/lejepa_svm/                Python package
│   ├── common.py                  paths, data loading, LeJEPA model, SIGReg, SVM settings
│   ├── s01_features.py            hand-crafted features (baseline / hybrid only)
│   ├── s02_pretrain.py            LeJEPA self-supervised pre-training
│   ├── s03_evaluate.py            frozen encoder → PCA(6) → SVM; tables, labels, confusion matrices
│   ├── s04_figures.py             main figures
│   ├── s05_frequency.py           learned filter responses + encoder tone sensitivity
│   ├── s06_boundary.py            SVM decision boundaries
│   ├── s07_notch.py               causal notch-filter test (remove 1X / 2X / 3X / 484 Hz)
│   ├── s08_interpretation.py      meaning of the 6 PCA components
│   ├── inference.py               LeJEPASVM class – classify any new record
│   ├── pipeline.py                CLI entry point (`lejepa-svm`)
│   └── __init__.py                import name: `lejepa_svm`
├── dashboard/app.py               Streamlit dashboard
├── results/                       CSV tables + embeddings (generated)
├── figures/                       PNG figures (generated)
│   ├── 01_data/                   raw signals + spectra
│   ├── 02_method/                 method flowchart
│   ├── 03_training/               LeJEPA loss curves
│   ├── 04_embeddings/             embedding PCA, component interpretation
│   ├── 05_classification/         accuracy, confusion matrices, test labels, SVM boundaries
│   │   └── confusion_matrices/    one PNG per model
│   └── 06_interpretability/       filter responses, frequency sensitivity, notch test
├── requirements.txt
├── pyproject.toml
├── setup_venv.sh / setup_venv.bat
└── README.md
```

---

## 3. Running the pipeline

| Command | What it does |
|---|---|
| `lejepa-svm` | All 8 steps (step 2 is skipped because `models/*.pt` already exist) |
| `lejepa-svm --steps 3 4` | Only selected steps |
| `lejepa-svm --retrain` | Retrain all LeJEPA encoders (~6 min/seed on CPU) |
| `lejepa-svm --retrain --epochs 20 --seeds 0` | Quick retrain of one seed |
| `lejepa-svm --data /path/to/data` | Use another data folder (must contain `Training/` and `Testing/`) |
| `python -m lejepa_svm ...` | Same as `lejepa-svm` |

Steps: `1` features → `2` pre-train → `3` SVM evaluation → `4` figures → `5` frequency analysis → `6` decision boundaries → `7` notch test → `8` PCA interpretation.
Steps 4–8 need step 3's outputs; steps 3 and 8 need step 1's features.

Optional environment variables: `LEJEPA_DATA`, `LEJEPA_RESULTS`, `LEJEPA_FIGURES`.

### Use from Python

```python
from lejepa_svm.inference import LeJEPASVM, read_record

clf = LeJEPASVM(kernel="RBF")                       # RBF | Linear | Polynomial | Sigmoid
out = clf.predict(read_record("data/Testing/Mar-26-14 Time 1549-12.txt"))
print(out["label"], out["agreement"], out["votes"])
```

Input format: 5 header lines, then one acceleration value per line, sampled at 2560 Hz (≥ 1.5 s of signal).

---

## 4. Dashboard

`streamlit run dashboard/app.py`

| Page | Content |
|---|---|
| Overview | Headline accuracies, method summary |
| Data explorer | Time signal + spectrum of any record, class-mean spectra |
| Results | Accuracy by feature set and kernel, per-seed table, per-file predictions (CSV download) |
| Confusion matrices | Any model, with accuracy and seed agreement |
| Live prediction | Classify a test record or an uploaded `.txt`; shows its position in SVM feature space |
| Interpretability | Notch test, frequency sensitivity, PCA component meaning |
| Figure gallery | Every generated figure, by folder |

---

## 5. Method

1. **Windows** – each 15 s record → 29 windows of 1 s (2560 samples, 50 % overlap); one global scale from training data.
2. **LeJEPA pre-training (labels never used)** – 1,740 training windows; per window 2 global (0.75 s) + 4 local (0.25 s) random crops with light noise.
   Loss = 0.95 × JEPA prediction loss (every view → mean global-view embedding) + 0.05 × **SIGReg** (Epps–Pulley test against an isotropic Gaussian on 256 random projections).
   Encoder: 4 × (Conv1d → BatchNorm → GELU) + global average pooling → 128-d; projector 128 → 256 → 64. AdamW, one-cycle LR, 100 epochs, batch 64, 3 seeds.
3. **Features** – freeze encoder, average window embeddings per record → PCA(6) fit on training → min-max scaling.
4. **SVM** – one-against-one, C = 100; RBF γ = 2, polynomial degree 2, sigmoid γ = 0.333. Final file label = majority over the 3 seeds.
5. **Controls** – identical encoder with random weights; hand-crafted top-6 features; hybrid (top-6 + LeJEPA); window-level SVM + majority vote.

Test data are never used for pre-training, scaling, PCA or SVM fitting.

---

## 6. Results (30 test records, mean over 3 seeds)

| Features | RBF | Linear | Polynomial | Sigmoid |
|---|---|---|---|---|
| **LeJEPA** | **100** | **100** | 98.9 | **100** |
| Hybrid (top-6 + LeJEPA) | 97.8 | 98.9 | 98.9 | 96.7 |
| Hand-crafted top-6 | 96.7 | 96.7 | 96.7 | 93.3 |
| Random-weight encoder | 71.1 | 73.3 | 74.4 | 73.3 |

- Window-level RBF SVM + majority vote: **100 %** per file (99.2–99.5 % of individual windows).
- **What the encoder learned:** after pre-training it is most sensitive to tones near **21 Hz = 1X shaft frequency** (random encoder: 400–800 Hz).
- **Causal check:** notching 1X out of the test signals drops accuracy to **33 % (chance)**; removing 2X, 3X or the 484 Hz peak has little or no effect.

Full tables: `results/table_svm_summary.csv`, `table_svm_per_seed.csv`, `table_test_labels.csv`, `table_confusion_matrices.csv`, `table_notch_test.csv`, `table_pc_interpretation.csv`.

---

## 7. References

- R. Balestriero, Y. LeCun, *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics*, arXiv:2511.08544, 2025.
- S. Wang et al., *Empirical analysis of support vector machine ensemble classifiers*, Expert Systems with Applications 36 (2009) 6466–6476 (SVM parameters).
