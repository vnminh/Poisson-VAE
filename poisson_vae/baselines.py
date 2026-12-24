"""Unsupervised baselines on the same encoder input and the same train / evaluation rows as the β-VAE. Hyperparameters
are fixed in advance; labels are used for the metrics only. ecod, copod and dif need pyod; neutral and icl need deepod."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .vae import mlp

# method: default number of epochs (None = not trained by epochs)
BASELINES = {"iforest": None, "ocsvm": None, "ae": 200, "dsvdd": 200, "dagmm": 200, "ecod": None, "copod": None,
             "dif": None, "neutral": 20, "icl": 5}
DETERMINISTIC = ("ecod", "copod")


def fit_score(method, D, x, seed, epochs=None, device="cpu"):
    """Fit on the training rows of x and return the anomaly score of the other rows."""
    epochs = epochs or BASELINES[method]
    tr = D["part"] == "train"
    if method in ("ae", "dsvdd"):
        return _neural(method, D, x, seed, epochs, device)
    a, b = x[tr], x[~tr]
    if method == "iforest":
        from sklearn.ensemble import IsolationForest
        return -IsolationForest(n_estimators=100, max_samples=256, random_state=seed).fit(a).score_samples(b)
    if method == "ocsvm":
        from sklearn.svm import OneClassSVM
        sub = np.random.RandomState(seed).choice(len(a), min(10_000, len(a)), replace=False)
        m = OneClassSVM(kernel="rbf", gamma="scale", nu=0.01).fit(a[sub])
        return -np.concatenate([m.decision_function(b[i:i + 20_000]) for i in range(0, len(b), 20_000)])
    if method == "dagmm":
        return _dagmm(torch.from_numpy(a).to(device), torch.from_numpy(b).to(device), seed, epochs)
    if method == "ecod":
        from pyod.models.ecod import ECOD
        return ECOD().fit(a).decision_function(b)
    if method == "copod":
        from pyod.models.copod import COPOD
        return COPOD().fit(a).decision_function(b)
    if method == "dif":
        from pyod.models.dif import DIF
        torch.manual_seed(seed)
        return DIF(random_state=seed, device=torch.device(device)).fit(a).decision_function(b)
    from deepod.models import ICL, NeuTraL
    kw = dict(epochs=epochs, batch_size=2048, device=str(device), verbose=0, prt_steps=1000, random_state=seed)
    m = ICL(n_ensemble=1, **kw) if method == "icl" else NeuTraL(**kw)
    m.fit(a)
    return m.decision_function(b)


class AutoEncoder(nn.Module):
    """β-VAE layers without sampling; MSE on every numeric column."""
    def __init__(self, d_in, cat_sizes, n_bool, n_num):
        super().__init__()
        self.cat_sizes, self.n_bool = cat_sizes, n_bool
        self.enc, self.mu = mlp([d_in, 64, 32, 16]), nn.Linear(16, 8)
        nn.Linear(16, 8)                                     # unused variance head: keeps the initialisation of the β-VAE
        self.dec, self.out = mlp([8, 16, 32, 64]), nn.Linear(64, sum(cat_sizes) + n_bool + n_num)

    def forward(self, x, cat, boo, num):
        o, p, e = self.out(self.dec(self.mu(self.enc(x)))), 0, 0
        for i, n in enumerate(self.cat_sizes):
            e = e + F.cross_entropy(o[:, p:p + n], cat[:, i], reduction="none"); p += n
        e = e + F.binary_cross_entropy_with_logits(o[:, p:p + self.n_bool], boo, reduction="none").sum(1)
        return e + ((o[:, p + self.n_bool:] - num) ** 2).sum(1)


def _neural(kind, D, x, seed, epochs, device, batch_size=2048):
    torch.manual_seed(seed)
    arrays = [torch.from_numpy(np.ascontiguousarray(v)) for v in (x, D["cat"], D["boo"], D["num"])]
    tr, ev = [torch.from_numpy(np.where(i)[0]) for i in (D["part"] == "train", D["part"] != "train")]
    T = [v[tr].to(device) for v in arrays]
    if kind == "ae":
        m = AutoEncoder(x.shape[1], D["cat_sizes"], D["boo"].shape[1], D["num"].shape[1]).to(device)
        loss = lambda b: m(*b)
    else:                                                    # Deep SVDD: same encoder, no bias
        size, layers = [x.shape[1], 64, 32, 16, 8], []
        for i in range(4):
            layers += [nn.Linear(size[i], size[i + 1], bias=False)] + ([nn.LeakyReLU(0.1)] if i < 3 else [])
        m = nn.Sequential(*layers).to(device)
        with torch.no_grad():                                # centre = mean initial embedding, kept away from 0
            c = m(T[0]).mean(0)
            c = torch.where(c.abs() < 0.1, torch.where(c < 0, -0.1, 0.1), c)
        loss = lambda b: ((m(b[0]) - c) ** 2).sum(1)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=0 if kind == "ae" else 1e-6)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(tr), generator=g).to(device)
        for i in range(0, len(tr), batch_size):
            l = loss([v[perm[i:i + batch_size]] for v in T]).mean()
            opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad():
        return np.concatenate([loss([v[ev[i:i + 16384]].to(device) for v in arrays]).cpu().numpy()
                               for i in range(0, len(ev), 16384)])


def _dagmm(Xtr, Xev, seed, epochs, batch_size=2048, K=4):
    torch.manual_seed(seed)
    dev, d = Xtr.device, Xtr.shape[1]
    enc = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 1))
    dec = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 32), nn.Tanh(), nn.Linear(32, 64), nn.Tanh(), nn.Linear(64, d))
    est = nn.Sequential(nn.Linear(3, 10), nn.Tanh(), nn.Dropout(0.5), nn.Linear(10, K), nn.Softmax(1))
    net = nn.ModuleList([enc, dec, est]).to(dev)
    params = list(net.parameters())
    opt = torch.optim.Adam(params, lr=1e-4)

    def latent(x):
        z = enc(x); r = dec(z)
        eu = (x - r).norm(dim=1) / (x.norm(dim=1) + 1e-12)
        return torch.cat([z, eu[:, None], F.cosine_similarity(x, r, dim=1)[:, None]], 1), r

    def mixture(z, g):
        nk = g.sum(0) + 1e-8
        phi = nk / len(z)
        mu = (g.T @ z) / nk[:, None]
        dz = z[:, None] - mu[None]
        cov = torch.einsum("nk,nki,nkj->kij", g, dz, dz) / nk[:, None, None] + 1e-3 * torch.eye(z.shape[1], device=dev)
        return phi, mu, cov

    def energy(z, phi, mu, cov):
        L = torch.linalg.cholesky(cov)
        dz = (z[:, None] - mu[None]).transpose(0, 1).transpose(1, 2)
        maha = torch.linalg.solve_triangular(L, dz, upper=False).pow(2).sum(1).T
        logdet = 2 * torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1)
        e = -torch.logsumexp(torch.log(phi + 1e-12) - 0.5 * (maha + logdet + z.shape[1] * np.log(2 * np.pi)), 1)
        return e, (1 / torch.diagonal(cov, dim1=1, dim2=2)).sum()

    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(Xtr), generator=g).to(dev)
        for i in range(0, len(Xtr), batch_size):
            x = Xtr[perm[i:i + batch_size]]
            z, r = latent(x)
            e, diag = energy(z, *mixture(z, est(z)))
            l = ((x - r) ** 2).sum(1).mean() + 0.1 * e.mean() + 0.005 * diag
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
    net.eval()
    with torch.no_grad():
        z = latent(Xtr)[0]
        p = mixture(z, est(z))
        return np.concatenate([energy(latent(Xev[i:i + 8192])[0], *p)[0].cpu().numpy() for i in range(0, len(Xev), 8192)])
