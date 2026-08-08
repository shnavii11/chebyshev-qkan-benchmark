"""
Multi-seed harness → confidence intervals for the Chebyshev-vs-SineKAN gap.

Runs chebyshev_qkan_benchmark.py once per seed (via the QKAN_SEED env var it
now reads), parses the printed results table, and reports mean ± std across
seeds. This turns the headline from "small but consistent" into a proper
"mean ± CI" statement — the single most convincing methodological upgrade
to talk through in an interview.

Usage:
    python run_seeds.py                 # seeds 0..4 (5 runs, ~65 min on CPU)
    python run_seeds.py 0 1 2 3 4 5 6   # custom seeds

Outputs:
    seed_results.json   raw per-seed metrics
    seed_ci.png         AUC per model with error bars across seeds
    prints a mean ± std table and the Chebyshev−SineKAN AUC delta
"""

import json
import os
import re
import subprocess
import sys

import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(DIR, "chebyshev_qkan_benchmark.py")
MODELS = ["cheb", "sine", "mlp"]
# a results line looks like:  cheb            0.6452     0.6016       0.8580
ROW = re.compile(r"^(cheb|sine|mlp)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", re.M)


def run_one(seed):
    env = dict(os.environ, QKAN_SEED=str(seed))
    print(f"\n=== seed {seed} : training (this takes ~13 min on CPU) ===")
    out = subprocess.run(
        [sys.executable, SCRIPT], env=env, cwd=DIR,
        capture_output=True, text=True,
    )
    if out.returncode != 0:
        print(out.stdout[-2000:]); print(out.stderr[-2000:])
        raise SystemExit(f"seed {seed} failed")
    metrics = {}
    for m, auc, acc, bgr in ROW.findall(out.stdout):
        metrics[m] = {"auc": float(auc), "accuracy": float(acc), "bg_rej": float(bgr)}
    if set(metrics) != set(MODELS):
        raise SystemExit(f"could not parse results for seed {seed}; got {list(metrics)}")
    print(f"    cheb {metrics['cheb']['auc']:.4f} | sine {metrics['sine']['auc']:.4f} "
          f"| mlp {metrics['mlp']['auc']:.4f}")
    return metrics


def main():
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2, 3, 4]
    runs = {s: run_one(s) for s in seeds}
    json.dump(runs, open(os.path.join(DIR, "seed_results.json"), "w"), indent=2)

    def col(model, key):
        return np.array([runs[s][model][key] for s in seeds])

    print("\n" + "=" * 58)
    print(f"Aggregate over {len(seeds)} seeds  (mean ± std)")
    print("=" * 58)
    print(f"{'Model':<10}{'AUC':>18}{'Accuracy':>16}")
    for m in MODELS:
        a, ac = col(m, "auc"), col(m, "accuracy")
        print(f"{m:<10}{a.mean():>10.4f} ± {a.std():.4f}{ac.mean():>10.4f} ± {ac.std():.4f}")

    delta = col("cheb", "auc") - col("sine", "auc")
    print("-" * 58)
    print(f"Chebyshev − SineKAN AUC:  {delta.mean():+.4f} ± {delta.std():.4f}  "
          f"(min {delta.min():+.4f}, max {delta.max():+.4f})")
    print(f"Chebyshev wins in {int((delta > 0).sum())}/{len(seeds)} seeds")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        colors = {"cheb": "#37e0c8", "sine": "#b57bff", "mlp": "#f4a340"}
        labels = {"cheb": "Chebyshev", "sine": "SineKAN", "mlp": "MLP"}
        fig, ax = plt.subplots(figsize=(7, 5))
        for i, m in enumerate(MODELS):
            a = col(m, "auc")
            ax.bar(i, a.mean(), yerr=a.std(), capsize=6, color=colors[m], alpha=.85, label=labels[m])
            ax.scatter([i] * len(a), a, color="black", s=14, zorder=5, alpha=.6)
        ax.set_xticks(range(3)); ax.set_xticklabels([labels[m] for m in MODELS])
        ax.set_ylabel("Test AUC"); ax.set_ylim(0.60, 0.66)
        ax.set_title(f"AUC across {len(seeds)} seeds (mean ± std, dots = individual runs)")
        ax.grid(True, axis="y", alpha=.3)
        plt.tight_layout(); plt.savefig(os.path.join(DIR, "seed_ci.png"), dpi=150)
        print("\nSaved seed_ci.png")
    except Exception as e:  # plotting is optional
        print(f"(skipped plot: {e})")


if __name__ == "__main__":
    main()
