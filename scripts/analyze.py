"""Pre-registered analysis: results/final (ssm) and results/baseline (gru and desn of E000018-r2, same tasks and data seeds) -> results/summary.{json,md}.
Metric: test nRMSE per seed (lower is better), analysed on the log scale; ratio = ssm / gru (geometric).
Confirmatory (Holm over 3, one-sided Welch-Satterthwaite tests on log ratio, margin ln 1.15):
  C1 Mackey-Glass: ssm is at most 15% worse than gru (H0: ratio >= 1.15);   C2 Lorenz: same;
  C3 NARMA-10: ssm is not better than gru by more than 15% (H0: ratio <= 1/1.15).
H1 = C1, C2 and C3 all shown. Exploratory (uncorrected): ssm against desn on every task, ssm against gru on memory30, parameters, seconds, divergences."""
import json, math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TASKS = ["narma10", "mackey_glass", "lorenz", "memory30"]
M = math.log(1.15)


def load(task, arm, key="test_nrmse"):
    d = RES / ("final" if arm == "ssm" else "baseline")
    return np.array([json.loads(p.read_text(encoding="utf-8"))[key] for p in sorted(d.glob(f"{task}_{arm}_seed*.json"))], dtype=float)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i]); adj[i] = min(1.0, run)
    return adj


def logdiff(a, b):
    la, lb = np.log(a), np.log(b)
    est = la.mean() - lb.mean()
    va, vb = la.var(ddof=1) / len(la), lb.var(ddof=1) / len(lb)
    se = math.sqrt(va + vb); df = (va + vb) ** 2 / (va ** 2 / (len(la) - 1) + vb ** 2 / (len(lb) - 1))
    t = stats.t.ppf(0.975, df)
    return {"est": est, "se": se, "df": df, "ratio": math.exp(est), "ratio_ci95": [math.exp(est - t * se), math.exp(est + t * se)]}


def fmt(c):
    return f"{c['ratio']:.2f} [{c['ratio_ci95'][0]:.2f}, {c['ratio_ci95'][1]:.2f}]"


def main():
    out = {"cells": {}, "confirmatory": {}, "exploratory": {}}
    L = ["Test nRMSE (lower is better), 10 seeds, median (std) [trained parameters, mean seconds, diverged]", "", "| Task | ssm | gru | desn |", "|---|---|---|---|"]
    for t in TASKS:
        cells = []
        for a in ("ssm", "gru", "desn"):
            x = load(t, a)
            out["cells"][f"{t}_{a}"] = {"median": float(np.median(x)), "std": float(x.std(ddof=1)), "params": int(load(t, a, "params")[0]),
                                        "sec": float(load(t, a, "train_seconds").mean()), "diverged": int(load(t, a, "diverged").sum())}
            c = out["cells"][f"{t}_{a}"]
            cells.append(f"{c['median']:.4f} ({c['std']:.4f}) [{c['params']}, {c['sec']:.0f} s, {c['diverged']}]")
        L.append(f"| {t} | " + " | ".join(cells) + " |")
    spec = [("C1", "mackey_glass", "upper"), ("C2", "lorenz", "upper"), ("C3", "narma10", "lower")]
    cs = {n: logdiff(load(t, "ssm"), load(t, "gru")) for n, t, _ in spec}
    ps = np.array([stats.t.cdf((cs[n]["est"] - M) / cs[n]["se"], cs[n]["df"]) if kind == "upper" else stats.t.sf((cs[n]["est"] + M) / cs[n]["se"], cs[n]["df"]) for n, t, kind in spec])   # H0 upper: est >= M, H0 lower: est <= -M (corrected at results time, see README 3.4)
    adj = holm(ps)
    out["confirmatory"] = {n: {**cs[n], "p": float(ps[i]), "p_holm": float(adj[i]), "shown": bool(adj[i] < 0.05)} for i, (n, t, k) in enumerate(spec)}
    h1 = bool(all(adj < 0.05)); out["h1"] = h1
    L += ["", "Confirmatory contrasts: ratio = test nRMSE ssm / gru (geometric mean ratio [95% CI]), Holm over 3, margin 15%", "",
          "| Contrast | Task | Ratio [95% CI] | One-sided p | p (Holm) | Shown? |", "|---|---|---|---|---|---|"]
    for i, (n, t, k) in enumerate(spec):
        what = "ssm at most 15% worse than gru (ratio < 1.15)" if k == "upper" else "ssm not more than 15% better than gru (ratio > 0.87)"
        L.append(f"| {n}: {what} | {t} | {fmt(cs[n])} | {ps[i]:.3g} | {adj[i]:.3g} | {'yes' if adj[i] < 0.05 else 'no'} |")
    L += ["", "H1 (C1, C2 and C3 all shown): " + ("**supported**" if h1 else "**not supported**"), "", "Exploratory (uncorrected): ratio ssm / baseline, geometric mean [95% CI]", "",
          "| Task | ssm / gru | ssm / desn |", "|---|---|---|"]
    for t in TASKS:
        a, b = logdiff(load(t, "ssm"), load(t, "gru")), logdiff(load(t, "ssm"), load(t, "desn"))
        out["exploratory"][t] = {"ssm_gru": a, "ssm_desn": b}
        L.append(f"| {t} | {fmt(a)} | {fmt(b)} |")
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
