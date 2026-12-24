"""Dataset loaders. Each returns a dict with the same keys:

  x        float32 [n, d_in]   encoder input (one-hot | booleans | z-scored numeric columns)
  cat      int64   [n, n_cat]  categorical targets (class index per column)
  boo      float32 [n, n_bool] boolean targets
  num      float32 [n, n_num]  all numeric columns, z-scored (MSE targets)
  counts   float32 [n, n_cnt]  raw values of the count columns (Poisson / NegBin targets)
  part     str     [n]         "train" (normal, for training) | "test" (normal, held out) | "attack"
  label, category  str [n]     attack name and attack group ("normal" for benign rows)
  cat_sizes, num_cols, count_cols   metadata
"""
import os
import zipfile
from importlib import import_module
import numpy as np

DATASETS = ("nslkdd", "cicids2017", "unswnb15", "cicddos2019")


def ensure_extracted(data_dir, name):
    """Return data_dir/<name>, extracting data_dir/<name>.zip on first use."""
    out, z = os.path.join(data_dir, name), os.path.join(data_dir, name + ".zip")
    if not os.path.isdir(out):
        if not os.path.exists(z):
            raise FileNotFoundError(f"{z} not found; run `bash scripts/download_data.sh` first")
        with zipfile.ZipFile(z) as f:
            f.extractall(out)
    return out


def load_dataset(name, data_dir="data"):
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")
    return import_module(f".{name}", __package__).load(data_dir)


def log1p_counts(D):
    """log(1 + count) of the count columns, z-scored with the statistics of the training rows."""
    t = np.log1p(D["counts"].astype(np.float64))
    tr = D["part"] == "train"
    mu, sd = t[tr].mean(0), t[tr].std(0)
    return ((t - mu) / np.where(sd > 0, sd, 1)).astype(np.float32)


def count_index(D):
    """Positions of the count columns inside D["num"]."""
    return [D["num_cols"].index(c) for c in D["count_cols"]]


def encoder_input(D, log1p=False):
    """D["x"], optionally with log1p_counts in place of the z-scored raw counts. x = [one-hot | booleans | numeric]."""
    if not log1p:
        return D["x"]
    x, first = D["x"].copy(), D["x"].shape[1] - D["num"].shape[1]
    x[:, [first + i for i in count_index(D)]] = log1p_counts(D)
    return x
