"""β-VAE of Baptiste et al. (encoder 64-32-16, 8 latent dimensions, mirrored decoder) with a selectable loss for the
count columns. The K models of a run (one per seed) are trained together in one batched pass: each has its own weights,
initialisation and row order, so they stay independent."""
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .data import count_index, encoder_input, log1p_counts
from .losses import half_deviance, negbin_nll, poisson_nll

# method: (loss of the count columns, log1p counts at the encoder input)
VAE_METHODS = {"mse": ("mse", False), "log1p": ("log1p", False), "huber": ("huber", False), "gauss": ("gauss", False),
               "poisson": ("poisson", False), "negbin": ("negbin", False),
               "log1p_in": ("log1p", True), "negbin_in": ("negbin", True)}
GROUPS = ("categorical", "boolean", "continuous", "count")


def mlp(sizes):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers)


def tensors(D, log1p_input=False):
    """[encoder input, categories, booleans, continuous targets, z-scored counts, raw counts, z-scored log1p counts]"""
    idx = count_index(D)
    keep = [i for i in range(len(D["num_cols"])) if i not in idx]
    arrays = [encoder_input(D, log1p_input), D["cat"], D["boo"], D["num"][:, keep], D["num"][:, idx], D["counts"],
              log1p_counts(D)]
    return [torch.from_numpy(np.ascontiguousarray(a)) for a in arrays]


class BetaVAEs(nn.Module):
    def __init__(self, seeds, d_in, cat_sizes, n_bool, n_cont, n_count, loss):
        super().__init__()
        self.K, self.cat_sizes, self.n_bool, self.n_cont, self.loss = len(seeds), list(cat_sizes), n_bool, n_cont, loss
        sets = []
        for s in seeds:
            torch.manual_seed(s)
            enc = mlp([d_in, 64, 32, 16])
            mu, logvar = nn.Linear(16, 8), nn.Linear(16, 8)
            dec = mlp([8, 16, 32, 64])
            out = nn.Linear(64, sum(cat_sizes) + n_bool + n_cont + n_count)
            sets.append([enc[0], enc[2], enc[4], mu, logvar, dec[0], dec[2], dec[4], out])
        stack = lambda f: nn.ParameterList([nn.Parameter(torch.stack([f(s[i]) for s in sets])) for i in range(9)])
        self.W, self.b = stack(lambda l: l.weight.T.detach()), stack(lambda l: l.bias.detach()[None])
        if loss == "negbin":
            self.log_r = nn.Parameter(torch.full((self.K, n_count), 2.0))      # one dispersion per count column
        if loss == "gauss":
            self.log_v = nn.Parameter(torch.zeros(self.K, n_count))            # one variance per count column

    def lin(self, i, h):
        return torch.baddbmm(self.b[i], h, self.W[i])

    def forward(self, x, eps):
        """x [K, B, d], eps [K, B, 8] -> (decoder outputs, KL per row)"""
        h = x
        for i in range(3):
            h = F.relu(self.lin(i, h))
        mu, lv = self.lin(3, h), self.lin(4, h).clamp(-30, 30)
        h = mu + eps * (0.5 * lv).exp()
        for i in (5, 6, 7):
            h = F.relu(self.lin(i, h))
        return self.lin(8, h), 0.5 * (mu ** 2 + lv.exp() - 1 - lv).sum(-1)

    def terms(self, o, cat, boo, cont, cz, counts, lz):
        """-> (training loss [K, B], anomaly score per column group [K, B, 4]). For Poisson / NegBin the training loss
        holds the NLL and the score the half-deviance; both have the same gradient for the network weights."""
        K, B = o.shape[:2]
        p, c = 0, 0
        for i, n in enumerate(self.cat_sizes):
            c = c + F.cross_entropy(o[..., p:p + n].reshape(K * B, n), cat[..., i].reshape(K * B), reduction="none").view(K, B)
            p += n
        bo = F.binary_cross_entropy_with_logits(o[..., p:p + self.n_bool], boo, reduction="none").sum(-1); p += self.n_bool
        co = ((o[..., p:p + self.n_cont] - cont) ** 2).sum(-1); p += self.n_cont
        y = o[..., p:]
        if self.loss == "mse":
            train = score = ((y - cz) ** 2).sum(-1)
        elif self.loss == "log1p":
            train = score = ((y - lz) ** 2).sum(-1)
        elif self.loss == "huber":                          # x2: equals the squared error in the quadratic zone
            train = score = 2 * F.huber_loss(y, cz, reduction="none", delta=1.0).sum(-1)
        elif self.loss == "gauss":
            lv = self.log_v.clamp(-10, 10)[:, None]
            q = (y - cz) ** 2 * torch.exp(-lv)
            train, score = 0.5 * (q + lv).sum(-1), 0.5 * q.sum(-1)
        else:
            eta = y.clamp(-10, 12)
            log_r = self.log_r.clamp(-5, 12)[:, None].expand_as(eta) if self.loss == "negbin" else None
            train = (negbin_nll(counts, eta, log_r) if self.loss == "negbin" else poisson_nll(counts, eta)).sum(-1)
            score = torch.zeros_like(train) if torch.is_grad_enabled() else half_deviance(counts, eta, log_r).sum(-1)
        return c + bo + co + train, torch.stack([c, bo, co, score], -1)


def build(D, method, seeds):
    n_cont, n_count = D["num"].shape[1] - len(D["count_cols"]), len(D["count_cols"])
    return BetaVAEs(seeds, D["x"].shape[1], D["cat_sizes"], D["boo"].shape[1], n_cont, n_count, VAE_METHODS[method][0])


def train(D, method, beta, seeds, epochs=200, batch_size=2048, lr=1e-3, device="cpu", log=print):
    """Train one model per seed on the normal training rows. Random numbers are always drawn on the CPU, so a run does not depend on the device beyond floating-point rounding. The sampling noise is shared by
    the whole seed list: the same list gives the same numbers, a different list gives slightly different ones."""
    A, K = tensors(D, VAE_METHODS[method][1]), len(seeds)
    tr = torch.from_numpy(np.where(D["part"] == "train")[0])
    X = [a[tr].to(device) for a in A]
    m = build(D, method, seeds).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    orders = [torch.Generator().manual_seed(s) for s in seeds]
    g = torch.Generator().manual_seed(777)
    t0 = time.time()
    for ep in range(epochs):
        perm = torch.stack([torch.randperm(len(tr), generator=o) for o in orders]).to(device)
        for b in range(0, len(tr), batch_size):
            ix = perm[:, b:b + batch_size]
            x, *targets = [a.index_select(0, ix.reshape(-1)).view(K, ix.shape[1], *a.shape[1:]) for a in X]
            o, kl = m(x, torch.randn(K, ix.shape[1], 8, generator=g).to(device))
            l = (m.terms(o, *targets)[0] + beta * kl).mean(1).sum()
            opt.zero_grad(); l.backward(); opt.step()
        if ep % 20 == 0 or ep == epochs - 1:
            log(f"  epoch {ep + 1}/{epochs}  loss {float(l.detach()) / K:.3f}  ({time.time() - t0:.0f}s)")
    if not torch.isfinite(l):
        raise RuntimeError("non-finite loss")
    return m


def score(m, D, method, device="cpu"):
    """-> (S [K, N, 4] score per column group, NLL [K, N] total NLL score or None) for every row of D"""
    A, K, N = tensors(D, VAE_METHODS[method][1]), m.K, len(D["part"])
    g = torch.Generator().manual_seed(10_000)                                  # one latent sample per row
    S = np.zeros((K, N, 4), np.float32)
    NLL = np.zeros((K, N), np.float32) if m.loss in ("poisson", "negbin") else None
    with torch.no_grad():
        for b in range(0, N, 4096):
            x, *targets = [a[b:b + 4096].to(device)[None].expand(K, *a[b:b + 4096].shape) for a in A]
            o, _ = m(x, torch.randn(K, x.shape[1], 8, generator=g).to(device))
            total, s = m.terms(o, *targets)
            S[:, b:b + 4096] = s.cpu().numpy()
            if NLL is not None:
                NLL[:, b:b + 4096] = total.cpu().numpy()
    return S, NLL


def save_model(m, path, **config):
    """One file per configuration: the first axis of every weight is the seed, in the order of config["seeds"]."""
    torch.save({"config": config, "state": {k: v.cpu() for k, v in m.state_dict().items()}}, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_model(D, path, device="cpu"):
    """-> (model, config)"""
    c = torch.load(path, map_location="cpu", weights_only=True)
    m = build(D, c["config"]["method"], c["config"]["seeds"])
    m.load_state_dict(c["state"])
    return m.to(device), c["config"]
