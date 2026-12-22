"""UNSW-NB15 (partitioned training/testing CSVs of UNSW Canberra).
train = normal rows of the training partition; test = normal rows of the testing partition; attack = attack rows of
both. The training partition is the file with 175,341 rows (56,000 normal), the testing partition the one with 82,332
rows (37,000 normal), as documented by UNSW; the distributed file names are swapped, so files are told apart by size.
Preprocessing uses statistics of the training normals only."""
import glob
import os
import numpy as np
import pandas as pd
from . import ensure_extracted

CAT_COLS = ["proto", "service", "state"]
BOOL_COLS = ["is_ftp_login", "is_sm_ips_ports"]
DROP = ["id", "attack_cat", "label"]
# integer event counts (packets, lost packets, HTTP transactions, connection counts over the last 100 connections)
COUNT_COLS = ["spkts", "dpkts", "sloss", "dloss", "trans_depth", "ct_srv_src", "ct_dst_ltm", "ct_src_dport_ltm",
              "ct_dst_sport_ltm", "ct_dst_src_ltm", "ct_ftp_cmd", "ct_flw_http_mthd", "ct_src_ltm", "ct_srv_dst"]
EXPECTED = dict(train=56000, test=37000, attack=164673)
N_TRAIN, N_TEST = 175341, 82332


def _read(root):
    files = sorted(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True))
    dfs = {len(d): d for d in (pd.read_csv(f, encoding="utf-8-sig") for f in files)}
    assert set(dfs) == {N_TRAIN, N_TEST}, f"unexpected UNSW-NB15 files under {root}: {sorted(dfs)}"
    tr, te = dfs[N_TRAIN], dfs[N_TEST]
    tr["src"], te["src"] = "train", "test"
    df = pd.concat([tr, te], ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    for c in CAT_COLS + ["attack_cat"]:
        df[c] = df[c].astype(str).str.strip()
    return df


def load(data_dir="data"):
    df = _read(ensure_extracted(data_dir, "unsw-nb15"))
    attack = (df.label == 1).to_numpy()
    part = np.where(~attack & (df.src == "train"), "train", np.where(~attack, "test", "attack"))
    assert {k: int((part == k).sum()) for k in EXPECTED} == EXPECTED
    category = np.where(attack, df.attack_cat.to_numpy(), "normal")
    label = category.copy()
    tr = part == "train"

    vocab = {c: sorted(df[c].unique()) for c in CAT_COLS}                    # union of both files, label-free
    cat = np.stack([df[c].map({v: i for i, v in enumerate(vocab[c])}).to_numpy() for c in CAT_COLS], 1)
    cat_sizes = [len(vocab[c]) for c in CAT_COLS]
    onehot = np.concatenate([np.eye(s, dtype=np.float32)[cat[:, i]] for i, s in enumerate(cat_sizes)], 1)
    boo = (df[BOOL_COLS].to_numpy() > 0).astype(np.float32)
    num_cols = [c for c in df.columns if c not in CAT_COLS + BOOL_COLS + DROP + ["src"]]
    raw = df[num_cols].to_numpy(np.float64)
    mu, sd = raw[tr].mean(0), raw[tr].std(0)
    num = ((raw - mu) / np.where(sd > 0, sd, 1.0)).astype(np.float32)
    assert all(c in num_cols for c in COUNT_COLS)
    return dict(x=np.concatenate([onehot, boo, num], 1), cat=cat.astype(np.int64), boo=boo, num=num,
                counts=df[COUNT_COLS].to_numpy(np.float32), part=part, label=label, category=category,
                cat_sizes=cat_sizes, num_cols=num_cols, count_cols=COUNT_COLS)
