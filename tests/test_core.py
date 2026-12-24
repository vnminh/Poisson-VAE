"""Quick checks without any dataset:  python tests/test_core.py   (or pytest)"""
import os
import sys
import tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from poisson_vae.baselines import fit_score
from poisson_vae.data import count_index, encoder_input, log1p_counts
from poisson_vae.losses import half_deviance, negbin_nll, poisson_nll
from poisson_vae.report import holm, permutation
from poisson_vae.scoring import metrics, scores, summarise
from poisson_vae.vae import VAE_METHODS, load_model, save_model, score, train


def toy(n=600, seed=0):
    r = np.random.RandomState(seed)
    part = np.repeat(["train", "test", "attack"], n // 3)
    counts = r.poisson(np.where(part == "attack", 30, 3)[:, None], (n, 3)).astype(np.float32)
    raw = np.c_[r.normal(size=(n, 2)), counts]
    tr = part == "train"
    num = ((raw - raw[tr].mean(0)) / raw[tr].std(0)).astype(np.float32)
    cat, boo = r.randint(0, 3, (n, 1)), r.randint(0, 2, (n, 2)).astype(np.float32)
    return dict(x=np.c_[np.eye(3, dtype=np.float32)[cat[:, 0]], boo, num], cat=cat, boo=boo, num=num, counts=counts, part=part,
                label=part, category=np.where(part == "attack", "A", "normal"), cat_sizes=[3],
                num_cols=["a", "b", "c1", "c2", "c3"], count_cols=["c1", "c2", "c3"])


def test_deviance():
    x = torch.tensor([0., 1., 7., 500.])
    eta, log_r = torch.tensor([-1., .5, 2., 5.]), torch.full((4,), 1.5)
    sat = torch.log(x.clamp(min=1e-12))
    for nll, lr in ((lambda e: poisson_nll(x.double(), e.double()), None), (lambda e: negbin_nll(x.double(), e.double(), log_r.double()), log_r)):
        d = half_deviance(x, eta, lr)
        assert torch.allclose(d, (nll(eta) - nll(sat)).float(), atol=1e-3) and (d >= 0).all()
        assert half_deviance(x, sat, lr).abs().max() < 1e-3


def test_log1p():
    D = toy()
    z, tr = log1p_counts(D), D["part"] == "train"
    assert np.allclose(z[tr].mean(0), 0, atol=1e-5) and np.allclose(z[tr].std(0), 1, atol=1e-4)
    changed = np.where((encoder_input(D, True) != D["x"]).any(0))[0]
    assert list(changed) == [5 + i for i in count_index(D)]


def test_ecdf():
    r = np.random.RandomState(0)
    S, train = r.gamma(1, 1, (200, 4)), np.arange(200) < 120
    want = [sum(-np.log((1 + (S[train, g] >= S[i, g]).sum()) / 121) for g in range(4)) for i in range(200)]
    assert np.allclose(scores(S, train)["ecdf"], want)


def test_vae():
    D = toy()
    for m in VAE_METHODS:
        model = train(D, m, 1e-5, [0, 1], epochs=30, batch_size=64, log=lambda s: None)
        S, nll = score(model, D, m)
        with tempfile.TemporaryDirectory() as d:
            save_model(model, os.path.join(d, "m.pt"), method=m, seeds=[0, 1])
            loaded, _ = load_model(D, os.path.join(d, "m.pt"))
        assert np.array_equal(score(loaded, D, m)[0], S), m
        assert S.shape == (2, 600, 4) and (nll is not None) == m.startswith(("poisson", "negbin"))
        assert min(r["raw"]["auroc"] for r in summarise(D, S, nll, [0, 1]).values()) > 0.9, m


def test_baselines():
    D = toy()
    y = D["part"][D["part"] != "train"] == "attack"
    for m in ("iforest", "ocsvm", "ae", "dsvdd", "dagmm"):
        s = fit_score(m, D, D["x"], 0, epochs=3)
        assert s.shape == y.shape and np.isfinite(s).all() and 0 <= metrics(y, s)["auroc"] <= 1


def test_statistics():
    assert np.allclose(holm([.01, .04, .03]), [.03, .06, .06])
    a = np.arange(28.).reshape(7, 4)
    assert permutation(a, a, 2000)[1] == 1 and permutation(a + 100, a, 2000)[1] < .01


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name)
