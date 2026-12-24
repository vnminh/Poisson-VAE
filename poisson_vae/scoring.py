"""Anomaly scores built from the per-group reconstruction errors, and their detection metrics."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def metrics(y, s):
    s = np.nan_to_num(np.asarray(s, np.float64), posinf=1e300)
    f, t, _ = roc_curve(y, s, drop_intermediate=False)
    return dict(auroc=float(roc_auc_score(y, s)), auprc=float(average_precision_score(y, s)),
                tpr1=float(np.interp(.01, f, t)), tpr5=float(np.interp(.05, f, t)))


def tail_score(train, s):
    """-log of the smoothed share of training values >= s."""
    r = np.sort(train)
    return -np.log((len(r) - np.searchsorted(r, s, "left") + 1) / (len(r) + 1))


def scores(S, train, nll=None):
    """S [N, 4] -> named scores: raw (plain sum), znorm / ecdf (groups normalised with the training rows only), no_count,
    count_only and, for count likelihoods, nll (count columns scored by the NLL instead of the deviance)."""
    s = S.astype(np.float64)
    mu, sd = s[train].mean(0), s[train].std(0)
    out = {"raw": s.sum(1), "znorm": ((s - mu) / np.where(sd > 1e-12, sd, 1)).sum(1),
           "ecdf": sum(tail_score(s[train, g], s[:, g]) for g in range(s.shape[1])),
           "no_count": s[:, :3].sum(1), "count_only": s[:, 3]}
    if nll is not None:
        out["nll"] = nll.astype(np.float64)
    return out


def summarise(D, S, NLL, seeds):
    """Metrics per seed on the held-out normal rows and all attack rows."""
    part, cat = D["part"], D["category"]
    ev = part != "train"
    y, normal, cat = part[ev] == "attack", part[ev] == "test", cat[ev]
    res = {}
    for k, seed in enumerate(seeds):
        sc = {n: v[ev] for n, v in scores(S[k], ~ev, None if NLL is None else NLL[k]).items()}
        r = {n: metrics(y, v) for n, v in sc.items()}
        for n in ("raw", "znorm", "nll"):
            if n in sc:
                r[n]["per_cat"] = {c: float(roc_auc_score(y[normal | (cat == c)], sc[n][normal | (cat == c)]))
                                   for c in sorted(set(cat[y]))}
        if NLL is not None:                                  # median [noise floor = NLL - deviance, deviance] per group
            groups = {"normal": normal, **{c: cat == c for c in sorted(set(cat[y]))}}
            r["floor"] = {c: [float(np.median((sc["nll"] - sc["raw"])[i])), float(np.median(sc["raw"][i]))]
                          for c, i in groups.items()}
        res[str(seed)] = r
    return res
