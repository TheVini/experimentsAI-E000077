"""E000077 training entry point: diagonal SSM arm (the gru and desn baselines are copied from E000018-r2, see configs/search_space.yaml).

python -m src.main --stage tune  [--task T]
python -m src.main --stage final [--task T]
python -m src.main --stage smoke
"""
import argparse, json, math, time, zlib
from pathlib import Path

import numpy as np
import torch
import yaml

from . import runlog, tasks
from .models import SSMNet, match_hidden, ssm_params

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SPACE = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))
DEV = "cuda"
SPL = (tasks.TRAIN, tasks.VAL)
ARM = "ssm"


def _q(spec, u):
    lo, hi = spec["low"], spec["high"]
    return float(math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))))


def sample_trials(task):
    """INDEPENDENT draws: every task has its own random stream."""
    names = SPACE["hyper"][ARM]
    u = np.random.default_rng([SPACE["sampler_seed"], zlib.crc32(f"{task}|{ARM}".encode())]).uniform(size=(SPACE["n_trials"], len(names)))
    return [{k: _q(SPACE["ranges"][k], row[i]) for i, k in enumerate(names)} for row in u]


def run_arm(task, cfg, seed, data_seed=None, steps=None):
    u, y = tasks.load(task, data_seed)
    t0 = time.monotonic()
    torch.manual_seed(seed)
    h = match_hidden(u.shape[1], SPACE["ssm_modes"], SPACE["ssm_layers"])
    net = SSMNet(u.shape[1], h, SPACE["ssm_modes"], cfg["dt_scale"], SPACE["ssm_layers"]).to(DEV)
    n_params = sum(p.numel() for p in net.parameters())
    assert n_params == ssm_params(u.shape[1], h, SPACE["ssm_modes"], SPACE["ssm_layers"]), (n_params, ssm_params(u.shape[1], h))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = steps or SPACE["ssm_steps"]
    bs, W = SPACE["ssm_batch"], SPACE["ssm_window"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    ut = torch.tensor(u, dtype=torch.float32, device=DEV)
    yt = torch.tensor(y, dtype=torch.float32, device=DEV)
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    for _ in range(steps):
        st = torch.randint(0, SPL[0] - W, (bs,), device=DEV, generator=g)
        idx = st[:, None] + torch.arange(W, device=DEV)[None]
        loss = ((net(ut[idx]) - yt[idx])[:, 20:] ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), cfg["clip"])
        opt.step(); sched.step()
    with torch.no_grad():
        pred = net(ut[None])[0].cpu().numpy().astype(np.float64)
    dt = time.monotonic() - t0
    val = tasks.nrmse(pred[SPL[0]:SPL[1]], y[SPL[0]:SPL[1]])
    test = tasks.nrmse(pred[SPL[1]:], y[SPL[1]:])
    diverged = not (math.isfinite(val) and math.isfinite(test))
    if diverged:
        val, test = 1.0, 1.0
    return {"val_nrmse": val, "test_nrmse": test, "train_seconds": dt, "params": int(n_params), "channels": h, "diverged": diverged}


def tune_trial(task, cfg):
    rs = [run_arm(task, cfg, sd) for sd in SPACE["tune_seeds"]]
    return {"val_nrmse": float(np.mean([r["val_nrmse"] for r in rs])), "val_nrmse_by_seed": [r["val_nrmse"] for r in rs],
            "test_nrmse": float(np.mean([r["test_nrmse"] for r in rs])), "train_seconds": float(sum(r["train_seconds"] for r in rs)),
            "params": rs[0]["params"], "diverged": any(r["diverged"] for r in rs)}


def run_logged(name, fn):
    info = runlog.start_info()
    t0 = time.monotonic()
    status, result = 0, {}
    try:
        result = fn()
    except Exception as exc:
        status, result = 1, {"error": repr(exc)}
        raise
    finally:
        runlog.write({"name": name, **info, "duration_s": round(time.monotonic() - t0, 3), "status": status,
                      **{k: v for k, v in result.items() if k in ("test_nrmse", "diverged", "error")}})
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "final", "smoke"], required=True)
    ap.add_argument("--task", choices=list(tasks.TASKS))
    args = ap.parse_args()
    task_list = [args.task] if args.task else list(tasks.TASKS)
    (RES / "tune").mkdir(parents=True, exist_ok=True)
    (RES / "final").mkdir(parents=True, exist_ok=True)
    if args.stage == "smoke":
        for task in task_list:
            cfg = sample_trials(task)[0]
            r = run_logged(f"smoke-{task}", lambda: run_arm(task, cfg, 0, steps=150))
            print(task, cfg, r, flush=True)
    elif args.stage == "tune":
        for task in task_list:
            for i, cfg in enumerate(sample_trials(task)):
                out = RES / "tune" / f"{task}_{ARM}_trial{i:02d}.json"
                if out.exists():
                    continue
                r = run_logged(f"tune-{task}-t{i}", lambda: tune_trial(task, cfg))
                out.write_text(json.dumps({"task": task, "arm": ARM, "trial": i, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                print(task, i, cfg, r, flush=True)
    else:
        for task in task_list:
            trials = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "tune").glob(f"{task}_{ARM}_trial*.json"))]
            best = min(trials, key=lambda t: t["val_nrmse"])
            cfg = best["cfg"]
            (ROOT / "configs" / f"best_{task}_{ARM}.yaml").write_text(yaml.safe_dump({"task": task, "arm": ARM, "val_nrmse": best["val_nrmse"], **cfg}), encoding="utf-8")
            for seed in SPACE["final_seeds"]:
                out = RES / "final" / f"{task}_{ARM}_seed{seed}.json"
                if out.exists():
                    continue
                ds = SPACE["final_data_seed_base"] + seed
                r = run_logged(f"final-{task}-s{seed}", lambda: run_arm(task, cfg, seed, ds))
                out.write_text(json.dumps({"task": task, "arm": ARM, "seed": seed, "data_seed": ds, "cfg": cfg, **r}, indent=1), encoding="utf-8")
                print(task, seed, r, flush=True)


if __name__ == "__main__":
    main()
