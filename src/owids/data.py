"""Dataset loading, cleaning, family mapping and seeded splits.

Sources (verified 2026-12-19):
  cic2017 : improved CIC-IDS2017 (Engelen et al. 2021; Liu et al. 2022), fixed CICFlowMeter,
            https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip
  cic2018 : improved CSE-CIC-IDS2018 (Liu et al. 2022), same source, CSECICIDS2018_improved.zip (10.4 GB)
  unsw    : UNSW-NB15 official partitions (Moustafa and Slay 2015) via the Hugging Face mirror
            Mireu-Lab/UNSW-NB15 (file names swapped relative to the official release; mapped back).
Cleaning: '... - Attempted' flows (no malicious payload reached the target) are removed; inf/NaN rows
removed; exact duplicates (features + label) removed so that no identical row can appear in two splits.
Families with fewer than MIN_FAMILY flows after cleaning are removed.
"""
from __future__ import annotations

import glob
import os
import re
import zipfile

import numpy as np
import pandas as pd

DATA_DIR = os.environ.get("DATA_DIR", os.path.expanduser("~/owids_data"))
MIN_FAMILY = 100
BASE = "https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/"

CIC_FEATURES = [
    'Dst Port', 'Protocol', 'Flow Duration', 'Total Fwd Packet', 'Total Bwd packets',
    'Total Length of Fwd Packet', 'Total Length of Bwd Packet', 'Fwd Packet Length Max',
    'Fwd Packet Length Min', 'Fwd Packet Length Mean', 'Fwd Packet Length Std',
    'Bwd Packet Length Max', 'Bwd Packet Length Min', 'Bwd Packet Length Mean',
    'Bwd Packet Length Std', 'Flow Bytes/s', 'Flow Packets/s', 'Flow IAT Mean', 'Flow IAT Std',
    'Flow IAT Max', 'Flow IAT Min', 'Fwd IAT Total', 'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max',
    'Fwd IAT Min', 'Bwd IAT Total', 'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max', 'Bwd IAT Min',
    'Fwd PSH Flags', 'Bwd PSH Flags', 'Fwd URG Flags', 'Bwd URG Flags', 'Fwd RST Flags',
    'Bwd RST Flags', 'Fwd Header Length', 'Bwd Header Length', 'Fwd Packets/s', 'Bwd Packets/s',
    'Packet Length Min', 'Packet Length Max', 'Packet Length Mean', 'Packet Length Std',
    'Packet Length Variance', 'FIN Flag Count', 'SYN Flag Count', 'RST Flag Count',
    'PSH Flag Count', 'ACK Flag Count', 'URG Flag Count', 'CWR Flag Count', 'ECE Flag Count',
    'Down/Up Ratio', 'Average Packet Size', 'Fwd Segment Size Avg', 'Bwd Segment Size Avg',
    'Fwd Bytes/Bulk Avg', 'Fwd Packet/Bulk Avg', 'Fwd Bulk Rate Avg', 'Bwd Bytes/Bulk Avg',
    'Bwd Packet/Bulk Avg', 'Bwd Bulk Rate Avg', 'Subflow Fwd Packets', 'Subflow Fwd Bytes',
    'Subflow Bwd Packets', 'Subflow Bwd Bytes', 'FWD Init Win Bytes', 'Bwd Init Win Bytes',
    'Fwd Act Data Pkts', 'Fwd Seg Size Min', 'Active Mean', 'Active Std', 'Active Max',
    'Active Min', 'Idle Mean', 'Idle Std', 'Idle Max', 'Idle Min', 'ICMP Code', 'ICMP Type',
    'Total TCP Flow Time',
]
UNSW_FEATURES = ['dur', 'proto', 'service', 'state', 'spkts', 'dpkts', 'sbytes', 'dbytes', 'rate',
                 'sttl', 'dttl', 'sload', 'dload', 'sloss', 'dloss', 'sinpkt', 'dinpkt', 'sjit', 'djit',
                 'swin', 'stcpb', 'dtcpb', 'dwin', 'tcprtt', 'synack', 'ackdat', 'smean', 'dmean',
                 'trans_depth', 'response_body_len', 'ct_srv_src', 'ct_state_ttl', 'ct_dst_ltm',
                 'ct_src_dport_ltm', 'ct_dst_sport_ltm', 'ct_dst_src_ltm', 'is_ftp_login', 'ct_ftp_cmd',
                 'ct_flw_http_mthd', 'ct_src_ltm', 'ct_srv_dst', 'is_sm_ips_ports']
UNSW_CATEGORICAL = ['proto', 'service', 'state']
CIC_CATEGORICAL = ['Protocol']


def cic_family(label: str) -> str | None:
    s = label.strip().lower()
    if "attempted" in s:
        return None
    if s == "benign":
        return "Benign"
    if "heartbleed" in s:
        return None
    if "ddos" in s:
        return "DDoS"
    if s.startswith("dos"):
        return "DoS"
    if "web attack" in s or "sql" in s or "xss" in s:
        return "WebAttack"
    if "patator" in s or "bruteforce" in s or "brute force" in s:
        return "BruteForce"
    if "bot" in s:
        return "Botnet"
    if "portscan" in s or "port scan" in s:
        return "PortScan"
    if "infiltration" in s or "infilteration" in s:
        return "Infiltration"
    return "Other:" + label


def _finish(df: pd.DataFrame, feats, name: str) -> pd.DataFrame:
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=feats)
    n0 = len(df)
    df = df.drop_duplicates(subset=feats + ["family"])
    vc = df["family"].value_counts()
    keep = vc[vc >= MIN_FAMILY].index
    dropped = {k: int(v) for k, v in vc.items() if v < MIN_FAMILY}
    df = df[df["family"].isin(keep)].reset_index(drop=True)
    df.attrs["dedup_removed"] = int(n0 - len(df))
    df.attrs["small_families_dropped"] = dropped
    print(f"[data] {name}: {len(df)} rows after cleaning; families {df['family'].value_counts().to_dict()}; "
          f"dropped small {dropped}", flush=True)
    return df


def _download(url, path):
    if os.path.exists(path):
        return
    import requests
    tmp = path + ".part"
    with requests.get(url, stream=True, timeout=1800) as r:
        r.raise_for_status()
        with open(tmp, "wb") as fh:
            for ch in r.iter_content(1 << 22):
                fh.write(ch)
    os.replace(tmp, path)


def load_cic2017() -> pd.DataFrame:
    cache = os.path.join(DATA_DIR, "cic2017.parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    os.makedirs(DATA_DIR, exist_ok=True)
    z = os.path.join(DATA_DIR, "CICIDS2017_improved.zip")
    _download(BASE + "CICIDS2017_improved.zip", z)
    days = ["monday", "tuesday", "wednesday", "thursday", "friday"]
    parts = []
    with zipfile.ZipFile(z) as zf:
        names = {os.path.basename(n).lower().replace(".csv", ""): n for n in zf.namelist() if n.endswith(".csv")}
        for di, d in enumerate(days):
            x = pd.read_csv(zf.open(names[d]), usecols=CIC_FEATURES + ["Label", "Timestamp"], low_memory=False)
            x["day"] = di
            parts.append(x)
    df = pd.concat(parts, ignore_index=True)
    df["family"] = df["Label"].astype(str).map(cic_family)
    df = df[df["family"].notna()]
    df["ts"] = pd.to_datetime(df["Timestamp"], errors="coerce", format="mixed")
    df[CIC_FEATURES] = df[CIC_FEATURES].astype(np.float32)
    df = df.rename(columns={"Label": "label"}).drop(columns=["Timestamp"])
    df = _finish(df, CIC_FEATURES, "cic2017")
    df.to_parquet(cache)
    return df


def load_cic2018(benign_frac=0.03, cap_per_label=60000, seed=0) -> pd.DataFrame:
    """Improved CSE-CIC-IDS2018 read member-by-member from the zip in chunks; benign flows are
    sampled uniformly at benign_frac and each attack label is capped at cap_per_label by uniform
    sampling (temporal order preserved; sampling fixed by seed 0 for all experiments)."""
    cache = os.path.join(DATA_DIR, "cic2018.parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    os.makedirs(DATA_DIR, exist_ok=True)
    z = os.path.join(DATA_DIR, "CSECICIDS2018_improved.zip")
    _download(BASE + "CSECICIDS2018_improved.zip", z)
    rng = np.random.default_rng(seed)
    parts, counts = [], {}
    with zipfile.ZipFile(z) as zf:
        members = sorted(n for n in zf.namelist() if n.lower().endswith(".csv"))
        print("[data] cic2018 members", members, flush=True)
        for m in members:
            for ch in pd.read_csv(zf.open(m), usecols=lambda c: c in set(CIC_FEATURES) | {"Label", "Timestamp"},
                                  chunksize=500_000, low_memory=False):
                lab = ch["Label"].astype(str)
                fam = lab.map(cic_family)
                keep = fam.notna().to_numpy().copy()
                ben = (fam == "Benign").to_numpy()
                keep &= ~ben | (rng.random(len(ch)) < benign_frac)
                ch = ch[keep].copy()
                ch["family"] = fam[keep].to_numpy()
                for l, n in ch.loc[ch["family"] != "Benign", "Label"].value_counts().items():
                    counts[l] = counts.get(l, 0) + int(n)
                ch["member"] = os.path.basename(m)
                parts.append(ch)
            print("[data] read", m, flush=True)
    df = pd.concat(parts, ignore_index=True)
    # uniform per-label cap for attacks (keeps order)
    keep = np.ones(len(df), bool)
    for l, n in counts.items():
        if n > cap_per_label:
            idx = np.flatnonzero((df["Label"] == l).to_numpy())
            drop = rng.choice(idx, n - cap_per_label, replace=False)
            keep[drop] = False
    df = df[keep]
    df["ts"] = pd.to_datetime(df["Timestamp"], errors="coerce", format="mixed")
    df = df[df["ts"].notna()]
    for c in CIC_FEATURES:
        if c not in df:
            df[c] = 0.0
    df[CIC_FEATURES] = df[CIC_FEATURES].apply(pd.to_numeric, errors="coerce").astype(np.float32)
    days = sorted(df["ts"].dt.normalize().unique())
    df["day"] = df["ts"].dt.normalize().map({d: i for i, d in enumerate(days)}).astype(int)
    df = df.rename(columns={"Label": "label"}).drop(columns=["Timestamp"])
    df = _finish(df, CIC_FEATURES, "cic2018")
    df.attrs["raw_attack_label_counts"] = counts
    df.to_parquet(cache)
    return df


def load_unsw() -> pd.DataFrame:
    cache = os.path.join(DATA_DIR, "unsw.parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    os.makedirs(DATA_DIR, exist_ok=True)
    from huggingface_hub import hf_hub_download
    tr = pd.read_csv(hf_hub_download("Mireu-Lab/UNSW-NB15", "test.csv", repo_type="dataset"))   # official train
    te = pd.read_csv(hf_hub_download("Mireu-Lab/UNSW-NB15", "train.csv", repo_type="dataset"))  # official test
    assert len(tr) == 175341 and len(te) == 82332, (len(tr), len(te))
    tr["official_test"], te["official_test"] = False, True
    df = pd.concat([tr, te], ignore_index=True)
    for c in UNSW_CATEGORICAL:
        df[c] = df[c].astype(str)
    num = [f for f in UNSW_FEATURES if f not in UNSW_CATEGORICAL]
    df[num] = df[num].astype(np.float32)
    df["label"] = df["attack_cat"].astype(str).str.strip()
    df["family"] = df["label"].replace({"Normal": "Benign", "Backdoors": "Backdoor"})
    df = _finish(df[UNSW_FEATURES + ["label", "family", "official_test"]], UNSW_FEATURES, "unsw")
    df.to_parquet(cache)
    return df


def load_synthetic(n=30000, seed=0, kind="cic") -> pd.DataFrame:
    """Synthetic stand-in with the real schema, for CPU smoke tests only (never reported)."""
    rng = np.random.default_rng(seed)
    feats = CIC_FEATURES if kind == "cic" else UNSW_FEATURES
    fams = ["Benign", "DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Botnet"]
    probs = np.array([0.6, 0.1, 0.08, 0.08, 0.06, 0.04, 0.04])
    fam = rng.choice(fams, n, p=probs)
    centers = {f: rng.normal(0, 2, len(feats)) for f in fams}
    X = np.stack([centers[f] for f in fam]) + rng.normal(0, 1, (n, len(feats)))
    X = np.abs(X * 100).astype(np.float32)
    df = pd.DataFrame(X, columns=feats)
    if kind == "unsw":
        for c in UNSW_CATEGORICAL:
            df[c] = rng.choice(["a", "b", "c", "d"], n)
    df["family"] = fam
    df["label"] = fam
    day_of = {"Benign": None, "BruteForce": 1, "DoS": 2, "WebAttack": 3, "Botnet": 4, "PortScan": 4, "DDoS": 4}
    day = np.array([rng.integers(0, 5) if day_of[f] is None else day_of[f] for f in fam])
    df["day"] = day
    df["ts"] = pd.Timestamp("2017-07-03") + pd.to_timedelta(day, "D") + pd.to_timedelta(rng.random(n) * 8, "h")
    return df


def load(name: str) -> pd.DataFrame:
    if name.startswith("synth"):
        return load_synthetic(kind="unsw" if "unsw" in name else "cic")
    return {"cic2017": load_cic2017, "cic2018": load_cic2018, "unsw": load_unsw}[name]()


def schema(name: str):
    if "unsw" in name:
        return UNSW_FEATURES, UNSW_CATEGORICAL
    return CIC_FEATURES, CIC_CATEGORICAL


# ---------------------------------------------------------------------------
def cap_by_family(df: pd.DataFrame, caps: dict, default_cap: int, rng) -> pd.DataFrame:
    idx = []
    for f, g in df.groupby("family").groups.items():
        g = np.asarray(g)
        c = caps.get(f, default_cap)
        idx.append(rng.choice(g, c, replace=False) if len(g) > c else g)
    return df.loc[np.sort(np.concatenate(idx))]


def open_world_split(df, heldout, seed, benign_cap=200_000, family_cap=30_000, unknown_cap=20_000,
                     fr=(0.6, 0.2, 0.2)):
    """Known pool (families not held out) -> stratified train/cal/test; held-out families -> unknown test."""
    from sklearn.model_selection import train_test_split
    rng = np.random.default_rng(seed)
    known = df[~df["family"].isin(heldout)]
    known = cap_by_family(known, {"Benign": benign_cap}, family_cap, rng)
    unk = df[df["family"].isin(heldout)]
    unk = cap_by_family(unk, {}, unknown_cap, rng)
    idx = known.index.to_numpy()
    y = known["family"].to_numpy()
    tr, rest = train_test_split(idx, train_size=fr[0], random_state=seed, stratify=y)
    yr = known.loc[rest, "family"].to_numpy()
    cal, te = train_test_split(rest, test_size=fr[2] / (fr[1] + fr[2]), random_state=seed, stratify=yr)
    return tr, cal, te, unk.index.to_numpy()
