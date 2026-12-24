"""Tables and statistical tests from the result files <dir>/<dataset>/<method>[_b<beta>].json."""
import glob
import itertools
import json
import os
import re
import numpy as np
from scipy import stats
from .data import DATASETS

CONTROLS = [("negbin", "mse"), ("negbin", "log1p"), ("negbin", "huber"), ("negbin", "gauss"), ("negbin_in", "log1p_in")]
FUSION = [(m, s) for m in ("mse", "log1p", "negbin", "log1p_in") for s in ("znorm", "ecdf")]


def read(folder):
    """{dataset: {(method, beta or None): {seed: {score: metrics}}}}"""
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, "*", "*.json"))):
        ds, name = f.split(os.sep)[-2], os.path.basename(f)[:-5]
        m = re.fullmatch(r"(.+?)_b([\d.e+-]+)", name)
        if ds in DATASETS:
            out.setdefault(ds, {})[(m[1], float(m[2])) if m else (name, None)] = json.load(open(f))
    return out


def values(r, score="raw", metric="auroc"):
    return 100 * np.array([r[s][score][metric] for s in sorted(r, key=int)])


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty_like(p), 0
    for i, j in enumerate(np.argsort(p)):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(run, 1)
    return adj


def paired(a, b, margin=0.5):
    """Runs paired by seed: mean difference, 95% CI, exact Wilcoxon p and TOST p for equivalence within ± margin."""
    d = a - b
    n, se = len(d), d.std(ddof=1) / np.sqrt(len(d))
    lo, hi = stats.t.interval(0.95, n - 1, d.mean(), se)
    tost = max(stats.t.sf((d.mean() + margin) / se, n - 1), stats.t.cdf((d.mean() - margin) / se, n - 1))
    return dict(diff=d.mean(), lo=lo, hi=hi, p=stats.wilcoxon(a, b, method="exact").pvalue, tost=tost)


def permutation(a, b, n=200_000):
    """a, b [betas, seeds]: two-sided permutation test of the mean difference, labels permuted within each beta."""
    k = a.shape[1]
    X, obs, rng = np.c_[a, b], a.mean() - b.mean(), np.random.RandomState(0)
    C = np.array([[i in c for i in range(2 * k)] for c in itertools.combinations(range(2 * k), k)])
    diff = np.zeros(n)
    for x in X:
        diff += np.where(C[rng.randint(len(C), size=n)], x, -x).sum(1) / k / len(X)
    return obs, (np.sum(np.abs(diff) >= abs(obs) - 1e-12) + 1) / (n + 1)


def report(folder):
    R = read(folder)
    if not R:
        raise SystemExit(f"no results under {folder}")
    print(f"##### {folder}: AUROC (%), mean ± std over seeds")
    for ds in R:
        print(f"\n## {ds}")
        for (m, b), r in sorted(R[ds].items(), key=lambda x: (x[0][1] is not None, x[0][1] or 0)):
            first = r[min(r, key=int)]
            cells = []
            for s in ("raw", "nll", "znorm", "ecdf", "no_count", "count_only"):
                if s in first:
                    v = values(r, s)
                    cells.append(f"{s} {v.mean():.2f}" + (f"±{v.std(ddof=1):.2f}" if len(v) > 1 else ""))
            cells += [f"{k} {values(r, 'raw', k).mean():.2f}" for k in ("auprc", "tpr1", "tpr5") if k in first["raw"]]
            print(f"{m:<10}{'' if b is None else f'b={b:g}':<9}n={len(r):<3}" + "  ".join(cells))
    _grid_tests(R)
    _paired_tests(R)


def _grid_tests(R):
    for ds, r in R.items():
        betas = sorted({b for m, b in r if m == "mse" and b is not None})
        done = [m for m in ("mse", "poisson", "negbin") if all((m, b) in r for b in betas)]
        sizes = {len(r[(m, b)]) for m in done for b in betas}
        if len(betas) < 3 or len(done) < 3 or len(sizes) != 1 or not 2 <= min(sizes) <= 6:
            continue
        g = lambda m, s, k: np.array([values(r[(m, b)], s, k) for b in betas])
        print(f"\n## {ds}: permutation tests over the {len(betas)}-beta grid")
        for (m1, s1), (m2, s2) in ((("negbin", "raw"), ("mse", "raw")), (("poisson", "raw"), ("mse", "raw")),
                                   (("negbin", "raw"), ("poisson", "raw")), (("negbin", "raw"), ("negbin", "nll"))):
            res = [(k, *permutation(g(m1, s1, k), g(m2, s2, k))) for k in ("auroc", "auprc", "tpr5")]
            print(f"{m1} {s1} - {m2} {s2}: " + "  ".join(f"{k} {d:+.2f} (p={p:.2g})" for k, d, p in res))


def _paired_tests(R, beta=1e-5):
    get = lambda ds, m: R.get(ds, {}).get((m, beta))
    ok = lambda *r: all(x is not None and len(x) >= 6 for x in r) and len({tuple(sorted(x)) for x in r}) == 1
    fam1 = [(ds, f"{a} - {b}", paired(values(get(ds, a)), values(get(ds, b)))) for ds in R for a, b in CONTROLS
            if ok(get(ds, a), get(ds, b))]
    fam2 = [(ds, f"{m}: {s} - raw", paired(values(get(ds, m), s), values(get(ds, m)))) for ds in R for m, s in FUSION
            if ok(get(ds, m))]
    for title, fam in (("count-column losses", fam1), ("score fusion", fam2)):
        if not fam:
            continue
        print(f"\n## paired tests at beta = {beta:g}, {title} (Holm over the {len(fam)} rows)")
        for (ds, name, c), h in zip(fam, holm([f[2]["p"] for f in fam])):
            print(f"{ds:<10}{name:<24}{c['diff']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]  Wilcoxon p={c['p']:.4f}  "
                  f"Holm p={h:.4f}  TOST p={c['tost']:.4f}")
