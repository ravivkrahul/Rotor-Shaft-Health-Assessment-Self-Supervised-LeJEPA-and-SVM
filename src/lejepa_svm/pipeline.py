"""Rotor Shaft Health Assessment: Self-Supervised LeJEPA and SVM - command-line entry point: run the pipeline (all steps or a subset).

    lejepa-svm                     # all 8 steps (uses saved encoders in models/)
    lejepa-svm --steps 1 3 4       # only some steps
    lejepa-svm --retrain           # retrain the LeJEPA encoders (~6 min/seed on CPU)
    lejepa-svm --epochs 20 --seeds 0   # quick retrain
"""
import argparse, os, runpy, time

STEPS = {1: ("s01_features", "Hand-crafted features (baseline / hybrid)"),
         2: ("s02_pretrain", "LeJEPA self-supervised pre-training"),
         3: ("s03_evaluate", "Frozen encoder -> PCA(6) -> SVM evaluation"),
         4: ("s04_figures", "Main figures + confusion matrices"),
         5: ("s05_frequency", "Learned filter / frequency sensitivity analysis"),
         6: ("s06_boundary", "SVM decision boundaries"),
         7: ("s07_notch", "Notch-filter causal test"),
         8: ("s08_interpretation", "PCA component interpretation")}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lejepa-svm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, nargs="+", default=list(STEPS), choices=list(STEPS), help="steps to run (default: all)")
    ap.add_argument("--retrain", action="store_true", help="retrain encoders even if models/*.pt exist")
    ap.add_argument("--epochs", type=int, help="pre-training epochs (default 100)")
    ap.add_argument("--seeds", help="comma-separated seeds (default 0,1,2)")
    ap.add_argument("--data", help="folder containing Training/ and Testing/ (default: ./data)")
    a = ap.parse_args(argv)
    if a.retrain: os.environ["RETRAIN"] = "1"
    if a.epochs: os.environ["EPOCHS"] = str(a.epochs)
    if a.seeds: os.environ["SEEDS"] = a.seeds
    if a.data: os.environ["LEJEPA_DATA"] = os.path.abspath(a.data)
    t0 = time.time()
    for s in sorted(a.steps):
        mod, desc = STEPS[s]; print(f"\n=== Step {s}: {desc} ===", flush=True); t = time.time()
        runpy.run_module(f"lejepa_svm.{mod}", run_name="__main__")
        print(f"--- step {s} done ({time.time() - t:.0f}s)")
    print(f"\nPipeline finished in {time.time() - t0:.0f}s. Results -> results/, figures -> figures/")


if __name__ == "__main__":
    main()
