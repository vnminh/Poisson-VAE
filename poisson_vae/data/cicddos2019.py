"""CIC-DDoS2019 (CICFlowMeter CSVs of UNB, archives CSV-01-12.zip and CSV-03-11.zip).
train = benign flows of the training day (01-12); test = benign flows of the testing day (03-11); attack = a uniform
random sample of at most CAP flows of every attack type on each day (the full data hold about 70 million attack flows).
Same feature handling as CIC-IDS2017 (same CICFlowMeter features). Preprocessing uses the training benign flows only.
The CSVs are streamed from the zip archives in chunks; the processed arrays are cached in
<data_dir>/cic-ddos2019/cache_z.npz (with per-type totals of the full data in cache_z.npz.json)."""
import json
import os
import re
import zipfile
import numpy as np
import pandas as pd

DAYS = {"01-12": "CSV-01-12.zip", "03-11": "CSV-03-11.zip"}
DROP = ["Unnamed: 0", "Flow ID", "Source IP", "Source Port", "Destination IP", "Timestamp", "SimillarHTTP", "Label"]
CAT_COLS = ["Protocol", "Destination Port"]
BOOL_COLS = ["Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags", "FIN Flag Count", "SYN Flag Count",
             "RST Flag Count", "PSH Flag Count", "ACK Flag Count", "URG Flag Count", "CWE Flag Count", "ECE Flag Count",
             "Inbound"]
COUNT_CANDIDATES = ["Total Fwd Packets", "Total Backward Packets", "Subflow Fwd Packets", "Subflow Bwd Packets",
                    "act_data_pkt_fwd"]
NAMES = {"dns": "DNS", "ldap": "LDAP", "mssql": "MSSQL", "netbios": "NetBIOS", "ntp": "NTP", "snmp": "SNMP",
         "ssdp": "SSDP", "udp": "UDP", "syn": "Syn", "tftp": "TFTP", "udplag": "UDPLag", "webddos": "WebDDoS",
         "portmap": "Portmap"}
CAP = 50_000                        # attack flows kept per (day, attack type)
PORT_MIN = 10                       # destination ports with fewer training flows are grouped as "other"
CHUNK = 1_000_000
ARRAYS = ["x", "cat", "boo", "num", "counts", "part", "label", "category", "day"]


def attack_type(label):
    s = re.sub(r"^DrDoS_", "", label.strip())
    return NAMES.get(s.lower().replace("-", "").replace("_", ""), s)


def _scan(path, day, rng, log):
    """Stream one day's archive: every benign flow, and per attack type the CAP flows with the smallest random key
    (a uniform sample without replacement). Returns (benign frame, sampled attack frame, totals per type)."""
    benign, keep, totals, cols = [], {}, {}, None
    with zipfile.ZipFile(path) as z:
        members = sorted(n for n in z.namelist() if n.lower().endswith(".csv"))
        assert members, f"no CSV in {path}"
        for name in members:
            n_file = 0
            with z.open(name) as f:
                for ch in pd.read_csv(f, chunksize=CHUNK, low_memory=False, encoding_errors="replace"):
                    ch.columns = [c.strip() for c in ch.columns]
                    lab = ch["Label"].astype(str).str.strip()
                    feats = ch.drop(columns=[c for c in DROP if c in ch.columns])
                    cols = cols or list(feats.columns)
                    assert list(feats.columns) == cols, f"column mismatch in {name}"
                    feats = feats.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0)
                    feats["_label"] = lab.to_numpy()
                    ben = (lab == "BENIGN").to_numpy()
                    benign.append(feats[ben])
                    att = feats[~ben].copy()
                    att["_type"] = [attack_type(l) for l in att["_label"]]
                    att["_key"] = rng.random(len(att))
                    for t, g in att.groupby("_type"):
                        totals[t] = totals.get(t, 0) + len(g)
                        keep[t] = pd.concat([keep[t], g]).nsmallest(CAP, "_key") if t in keep else g.nsmallest(CAP, "_key")
                    n_file += len(ch)
            log(f"  {day} {name}: {n_file:,} flows")
    ben = pd.concat(benign, ignore_index=True)
    att = pd.concat(keep.values(), ignore_index=True)
    return ben, att, totals


def _build(root, log=print):
    rng = np.random.RandomState(0)
    rows, totals, n_benign = [], {}, {}
    for day, fname in DAYS.items():
        ben, att, tot = _scan(os.path.join(root, fname), day, rng, log)
        n_benign[day] = len(ben)
        totals[day] = tot
        ben["_part"] = "train" if day == "01-12" else "test"
        ben["_type"] = "normal"
        att["_part"] = "attack"
        ben["_day"], att["_day"] = day, day
        rows += [ben, att.drop(columns=["_key"])]
        log(f"{day}: benign {len(ben):,}; attack totals {tot}")
    df = pd.concat(rows, ignore_index=True)
    part, category, day = (df.pop(c).to_numpy().astype(str) for c in ("_part", "_type", "_day"))
    label = df.pop("_label").to_numpy().astype(str)
    tr = part == "train"

    num_cols = []                                                # drop columns identical to an earlier one on train
    for c in df.columns:
        if c in CAT_COLS or c in BOOL_COLS:
            continue
        v = df[c].to_numpy()[tr]
        if not any(np.array_equal(v, df[k].to_numpy()[tr]) for k in num_cols):
            num_cols.append(c)
    count_cols = [c for c in COUNT_CANDIDATES if c in num_cols]

    cats, cat_sizes = [], []
    port_n = df.loc[tr, "Destination Port"].astype(np.int64).value_counts()
    vocabs = {"Protocol": sorted(df.loc[tr, "Protocol"].astype(np.int64).unique().tolist()),
              "Destination Port": sorted(port_n[port_n >= PORT_MIN].index.tolist())}
    for c in CAT_COLS:
        m = {v: i for i, v in enumerate(vocabs[c])}
        cats.append(df[c].astype(np.int64).map(m).fillna(len(m)).to_numpy(np.int64))     # last index = "other"
        cat_sizes.append(len(m) + 1)
    cat = np.stack(cats, 1)
    onehot = np.concatenate([np.eye(s, dtype=np.float32)[cat[:, i]] for i, s in enumerate(cat_sizes)], 1)
    bool_cols = [c for c in BOOL_COLS if c in df.columns]
    boo = (df[bool_cols].to_numpy() > 0).astype(np.float32)
    raw = df[num_cols].to_numpy(np.float64)
    mu, sd = raw[tr].mean(0), raw[tr].std(0)
    num = ((raw - mu) / np.where(sd > 0, sd, 1.0)).astype(np.float32)
    counts = np.clip(df[count_cols].to_numpy(np.float64), 0, None).astype(np.float32)
    meta = dict(cat_sizes=cat_sizes, num_cols=num_cols, count_cols=count_cols, bool_cols=bool_cols, cap=CAP, n_benign=n_benign,
                attack_totals=totals)
    return dict(x=np.concatenate([onehot, boo, num], 1), cat=cat, boo=boo, num=num, counts=counts, part=part,
                label=label, category=category, day=day, **meta)


def load(data_dir="data", log=print):
    root = os.path.join(data_dir, "cic-ddos2019")
    cache = os.path.join(root, "cache_z.npz")
    if not os.path.exists(cache):
        D = _build(root, log)
        np.savez(cache, **{k: D[k] for k in ARRAYS})
        json.dump({k: v for k, v in D.items() if k not in ARRAYS}, open(cache + ".json", "w"), indent=1)
        return D
    Z = np.load(cache, allow_pickle=True)
    return {**{k: Z[k] for k in ARRAYS}, **json.load(open(cache + ".json"))}
