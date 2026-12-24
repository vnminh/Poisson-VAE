"""Single entry point for every experiment.

  python run.py --dataset nslkdd --method negbin --beta 1e-5 --seeds 4          one configuration
  python run.py --dataset nslkdd unswnb15 --method mse log1p negbin iforest     several at once
  python run.py --preset controls                                               a whole experiment of the paper
  python run.py --report runs/controls                                          tables and statistical tests

--dataset and --method also restrict a preset; --seeds, --epochs and --beta override it. Finished configurations are
skipped, so an interrupted run can simply be started again. The β-VAE weights are saved next to the result file (.pt);
--rescore scores them again without training."""
import argparse
import json
import os
import time
import numpy as np
import torch
from poisson_vae.baselines import BASELINES, DETERMINISTIC, fit_score
from poisson_vae.data import DATASETS, encoder_input, load_dataset
from poisson_vae.report import report
from poisson_vae.scoring import metrics, summarise
from poisson_vae.vae import VAE_METHODS, load_model, save_model, score, train

BETAS = [0, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 0.5]
TWO, CIC = ["nslkdd", "unswnb15"], ["cicids2017", "cicddos2019"]
PRESETS = {     # blocks of (datasets, methods, betas, seeds)
    "grid": [(list(DATASETS), ["mse", "poisson", "negbin"], BETAS, 4)],
    "controls": [(TWO, list(VAE_METHODS), [1e-5], 10), (TWO, ["mse", "log1p", "negbin", "log1p_in", "negbin_in"], [0.1], 10)],
    "baselines": [(TWO, ["iforest", "ocsvm", "ae", "dsvdd", "dagmm", "ecod", "copod"], [None], 10),
                  (TWO, ["dif", "neutral", "icl"], [None], 3), (CIC, ["iforest", "ocsvm", "ae", "dsvdd"], [None], 4)],
}


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=PRESETS)
    p.add_argument("--dataset", nargs="+", choices=DATASETS)
    p.add_argument("--method", nargs="+", choices=[*VAE_METHODS, *BASELINES], metavar="METHOD",
                   help=f"β-VAE: {', '.join(VAE_METHODS)}; baselines: {', '.join(BASELINES)}")
    p.add_argument("--beta", nargs="+", type=float, help="β-VAE only (default 1e-5)")
    p.add_argument("--seeds", type=int, help="number of seeds 0..n-1 (default 4)")
    p.add_argument("--epochs", type=int, help="default 200 (neutral 20, icl 5)")
    p.add_argument("--log1p-input", action="store_true", help="baselines on log1p counts (β-VAE: use log1p_in / negbin_in)")
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    p.add_argument("--threads", type=int, help="CPU threads used by PyTorch")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", help="output folder (default runs/<preset>, or runs/custom)")
    p.add_argument("--rescore", action="store_true", help="β-VAE: recompute the results from the saved weights, no training")
    p.add_argument("--dry-run", action="store_true", help="only list the configurations")
    p.add_argument("--report", nargs="+", metavar="DIR", help="print tables and tests for result folders, then exit")
    a = p.parse_args()
    if not a.report and not a.preset and not (a.dataset and a.method):
        p.error("give --preset, or both --dataset and --method, or --report")
    return a


def plan(a):
    """-> [(dataset, method, beta or None, number of seeds)]"""
    blocks = PRESETS[a.preset] if a.preset else [(a.dataset, a.method, [1e-5], 4)]
    jobs = []
    for datasets, methods, betas, seeds in blocks:
        for ds in datasets:
            for m in methods:
                if (a.dataset and ds not in a.dataset) or (a.method and m not in a.method):
                    continue
                n = 1 if m in DETERMINISTIC else a.seeds or seeds
                for b in (a.beta or betas) if m in VAE_METHODS else [None]:
                    if (ds, m, b, n) not in jobs:
                        jobs.append((ds, m, b, n))
    return sorted(jobs, key=lambda j: DATASETS.index(j[0]))           # one dataset in memory at a time


def save(res, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(path + ".tmp", path)


def main():
    a = parse()
    if a.report:
        for folder in a.report:
            report(folder)
        return
    if a.threads:
        torch.set_num_threads(a.threads)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    out = a.out or os.path.join("runs", a.preset or "custom")
    loaded, D = None, None
    for ds, method, beta, n in plan(a):
        name = method + (f"_b{beta:g}" if beta is not None else "_log1p" if a.log1p_input else "")
        if a.epochs and (method in VAE_METHODS or BASELINES[method]) and a.epochs != BASELINES.get(method, 200):
            name += f"_e{a.epochs}"                                   # never mixed up with a full-length run
        path = os.path.join(out, ds, name + ".json")
        weights, seeds = path[:-5] + ".pt", list(range(n))
        if a.rescore and not (method in VAE_METHODS and os.path.exists(weights)):
            print(f"no saved weights: {weights}")
            continue
        res = json.load(open(path)) if os.path.exists(path) else {}
        if not a.rescore and all(str(s) in res for s in seeds):
            print(f"skip {path}")
            continue
        print(f"{ds} {name}  seeds 0-{n - 1}  {device}", flush=True)
        if a.dry_run:
            continue
        if loaded != ds:
            loaded, D = ds, load_dataset(ds, a.data_dir)
        t = time.time()
        if method in VAE_METHODS:                                     # all seeds are trained together
            if a.rescore:
                m, config = load_model(D, weights, device)
                seeds = config["seeds"]
            else:
                m = train(D, method, beta, seeds, a.epochs or 200, device=device, log=lambda s: print(s, flush=True))
                os.makedirs(os.path.dirname(weights), exist_ok=True)
                save_model(m, weights, dataset=ds, method=method, beta=beta, seeds=seeds, epochs=a.epochs or 200)
            res = summarise(D, *score(m, D, method, device), seeds)
            save(res, path)
        else:
            x, y = encoder_input(D, a.log1p_input), D["part"][D["part"] != "train"] == "attack"
            for s in seeds:
                if str(s) not in res:
                    res[str(s)] = {"raw": metrics(y, fit_score(method, D, x, s, a.epochs, device))}
                    save(res, path)
        v = 100 * np.array([res[str(s)]["raw"]["auroc"] for s in seeds])
        print(f"  AUROC {v.mean():.2f}" + (f" ± {v.std(ddof=1):.2f}" if len(v) > 1 else "") + f"  ({time.time() - t:.0f}s)  -> {path}", flush=True)


if __name__ == "__main__":
    main()
