"""
Paired comparison between configurations (same fold and run, n = 100).

paired, holm and classify are copied unchanged from ablation_table.py of the Washington
study, so that the decision rules are identical.

    delta = metric of the variant - metric of the reference   (positive = variant worse)

Classes (fixed before any result):
    important    delta > 0.5 and Holm p < 0.05
    harmful      delta < -0.5 and Holm p < 0.05
    dispensable  otherwise

Usage:
    python compare_seoul.py s01_B s01_A
    python compare_seoul.py s01_B s02_no_demand s02_no_recent_demand ...   (Holm across the variants)
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def paired(d: np.ndarray) -> tuple[float, float, float, float]:
    """(mean, lower and upper limit of the 95% CI, two-sided p) -- normal approximation."""
    se = d.std(ddof=1) / math.sqrt(len(d))
    z = d.mean() / se if se > 0 else 0.0
    return float(d.mean()), float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se), \
        math.erfc(abs(z) / math.sqrt(2))


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adjusted, largest = [0.0] * len(ps), 0.0
    for pos, i in enumerate(order):
        largest = max(largest, min(1.0, (len(ps) - pos) * ps[i]))
        adjusted[i] = largest
    return adjusted


def classify(delta: float, p_holm: float) -> str:
    if p_holm < 0.05 and delta > 0.5:
        return "important"
    if p_holm < 0.05 and delta < -0.5:
        return "harmful"
    return "dispensable"


def runs(name: str) -> dict:
    with (ROOT / f"results_{name}" / "runs.csv").open(encoding="utf-8") as f:
        return {(int(r["fold"]), int(r["run"])): r for r in csv.DictReader(f)}


def test(name: str) -> dict:
    with (ROOT / f"results_{name}" / "test_predictions.csv").open(encoding="utf-8") as f:
        L = list(csv.DictReader(f))
    actual = np.array([float(r["actual"]) for r in L])
    pred = np.array([float(r["predicted"]) for r in L])
    e = pred - actual
    ind = np.array([[float(r[f"model_{i}"]) for i in range(1, 11)] for r in L]) - actual[:, None]
    return {"rmse": float(np.sqrt((e ** 2).mean())), "mae": float(np.abs(e).mean()),
            "r2": float(1 - (e ** 2).sum() / ((actual - actual.mean()) ** 2).sum()),
            "bias": float(e.mean()), "ind": np.sqrt((ind ** 2).mean(axis=0)),
            "ref_mean": float(np.sqrt(((np.array([float(r["ref_hour_mean"]) for r in L]) - actual) ** 2).mean())),
            "ref_yest": float(np.sqrt(((np.array([float(r["ref_yesterday"]) for r in L]) - actual) ** 2).mean()))}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ref, variants = sys.argv[1], sys.argv[2:]
    R = runs(ref)
    keys = sorted(R)
    r_rmse = np.array([float(R[c]["rmse"]) for c in keys])
    t = test(ref)
    print(f"Reference {ref}: validation RMSE {r_rmse.mean():.2f} ± {r_rmse.std(ddof=1):.2f}, "
          f"MAE {np.mean([float(R[c]['mae']) for c in keys]):.2f} | final test RMSE {t['rmse']:.2f}, "
          f"MAE {t['mae']:.2f}, R² {t['r2']:.3f}, bias {t['bias']:+.1f} "
          f"(individual {t['ind'].mean():.2f} ± {t['ind'].std(ddof=1):.2f})")
    print(f"  naive on the final test: hour x working-day mean {t['ref_mean']:.2f}, "
          f"same hour yesterday {t['ref_yest']:.2f}")
    rows = []
    for v in variants:
        V = runs(v)
        if sorted(V) != keys:
            sys.exit(f"{v}: (fold, run) pairs different from the reference")
        for c in keys:
            if V[c]["seed"] != R[c]["seed"]:
                sys.exit(f"{v}: different seed in pair {c}")
        v_rmse = np.array([float(V[c]["rmse"]) for c in keys])
        v_mae = np.array([float(V[c]["mae"]) for c in keys])
        d = v_rmse - r_rmse
        mean, lo, hi, p = paired(d)
        folds = np.array([c[0] for c in keys])
        worse = sum(d[folds == f].mean() > 0 for f in sorted(set(folds)))
        tv = test(v)
        rows.append(dict(name=v, val=v_rmse.mean(), sd=v_rmse.std(ddof=1), mae=v_mae.mean(),
                         d=mean, lo=lo, hi=hi, pct=100 * mean / r_rmse.mean(), p=p, worse=worse, t=tv))
    ps = holm([r["p"] for r in rows]) if len(rows) > 1 else [r["p"] for r in rows]
    print(f"\n{'variant':<30}{'val. RMSE':>16}{'Δ':>8}{'95% CI':>18}{'Δ%':>8}{'p':>9}{'Holm p':>9}"
          f"{'folds worse':>12}{'test RMSE':>10}{'MAE':>8}  class")
    for r, ph in zip(rows, ps):
        print(f"{r['name']:<30}{r['val']:>9.2f} ± {r['sd']:>5.2f}{r['d']:>+8.2f}"
              f"   [{r['lo']:+.2f}; {r['hi']:+.2f}]{r['pct']:>+7.1f}%{r['p']:>9.4f}{ph:>9.4f}"
              f"{r['worse']:>9}/10{r['t']['rmse']:>10.2f}{r['t']['mae']:>8.2f}  {classify(r['d'], ph)}")


if __name__ == "__main__":
    main()
