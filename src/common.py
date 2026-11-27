"""Shared data loading / preprocessing for the NSL-KDD capstone.

Every script imports from here so preprocessing is defined exactly once.
Primary task: binary (normal vs attack). The official NSL-KDD split is kept
because KDDTest+ contains attack types absent from KDDTrain+, which is how we
measure detection of *previously unseen* threats.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
ART = ROOT / "artifacts"
FIG = ROOT / "figures"
RES = ROOT / "results"
for d in (ART, FIG, RES):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42

# 41 NSL-KDD features + label + difficulty level (per "Field Names.csv")
COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]

CATEGORICAL = ["protocol_type", "service", "flag"]

# Standard NSL-KDD attack -> category mapping (KDD Cup '99 taxonomy).
ATTACK_CATEGORY = {
    "normal": "Normal",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "mailbomb": "DoS",
    "apache2": "DoS", "processtable": "DoS", "udpstorm": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "satan": "Probe", "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L",
    "multihop": "R2L", "phf": "R2L", "spy": "R2L",
    "warezclient": "R2L", "warezmaster": "R2L", "sendmail": "R2L",
    "named": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "worm": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "httptunnel": "U2R", "ps": "U2R",
    "sqlattack": "U2R", "xterm": "U2R",
}


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the two official NSL-KDD files, add category + binary targets."""
    def rd(name: str) -> pd.DataFrame:
        df = pd.read_csv(RAW / name, names=COLUMNS, header=None)
        df["category"] = df["label"].map(ATTACK_CATEGORY)
        unknown = df.loc[df["category"].isna(), "label"].unique()
        if len(unknown):
            raise ValueError(f"unmapped attack labels in {name}: {unknown}")
        df["target"] = (df["label"] != "normal").astype(int)
        return df

    return rd("KDDTrain+.txt"), rd("KDDTest+.txt")


def preprocess(train: pd.DataFrame, test: pd.DataFrame, scale: bool = True):
    """Clean -> encode -> scale. Returns (X_tr, y_tr, X_te, y_te, meta).

    - `difficulty` is dropped: it is dataset metadata, not a network feature,
      and leaks how hard the record was for the original KDD'99 classifiers.
    - Zero-variance columns are dropped using TRAIN statistics only.
    - One-hot encoding is fitted on train+test categories together so the two
      matrices stay aligned; this uses only the *vocabulary* of the categorical
      columns, never the test labels.
    - Scaling (standardisation) is fitted on train only.
    """
    from sklearn.preprocessing import StandardScaler

    tr = train.drop(columns=["difficulty"]).copy()
    te = test.drop(columns=["difficulty"]).copy()

    # --- duplicates (within train only; dropping test rows would change the
    # official benchmark) ---
    feat_cols = [c for c in tr.columns if c not in ("label", "category", "target")]
    n_before = len(tr)
    tr = tr.drop_duplicates(subset=feat_cols + ["label"]).reset_index(drop=True)
    n_dupes = n_before - len(tr)

    # --- missing values ---
    n_missing = int(tr[feat_cols].isna().sum().sum() + te[feat_cols].isna().sum().sum())

    y_tr = tr["target"].to_numpy()
    y_te = te["target"].to_numpy()
    cat_tr, cat_te = tr["category"].to_numpy(), te["category"].to_numpy()
    lab_tr, lab_te = tr["label"].to_numpy(), te["label"].to_numpy()

    Xtr = tr[feat_cols]
    Xte = te[feat_cols]

    # --- zero-variance numeric columns (train-based decision) ---
    num_cols = [c for c in feat_cols if c not in CATEGORICAL]
    dropped_zv = [c for c in num_cols if Xtr[c].std() == 0]
    Xtr = Xtr.drop(columns=dropped_zv)
    Xte = Xte.drop(columns=dropped_zv)

    # --- one-hot encode the 3 symbolic columns ---
    combined = pd.concat([Xtr, Xte], axis=0, keys=["tr", "te"])
    combined = pd.get_dummies(combined, columns=CATEGORICAL, dtype=np.float64)
    Xtr = combined.loc["tr"].reset_index(drop=True)
    Xte = combined.loc["te"].reset_index(drop=True)

    names = list(Xtr.columns)
    Xtr_v = Xtr.to_numpy(dtype=np.float64)
    Xte_v = Xte.to_numpy(dtype=np.float64)

    scaler = None
    if scale:
        scaler = StandardScaler().fit(Xtr_v)
        Xtr_v = scaler.transform(Xtr_v)
        Xte_v = scaler.transform(Xte_v)

    meta = dict(
        feature_names=names,
        n_features=len(names),
        n_duplicates_dropped=int(n_dupes),
        n_missing=n_missing,
        dropped_zero_variance=dropped_zv,
        category_train=cat_tr, category_test=cat_te,
        label_train=lab_tr, label_test=lab_te,
        scaler=scaler,
    )
    return Xtr_v, y_tr, Xte_v, y_te, meta


def get_data(scale: bool = True):
    tr, te = load_raw()
    return preprocess(tr, te, scale=scale)


def train_val_split(X, y, val_size: float = 0.2):
    """Stratified split of the training set, used for tuning / early stopping."""
    from sklearn.model_selection import train_test_split
    return train_test_split(X, y, test_size=val_size, random_state=SEED, stratify=y)


# ---------------------------------------------------------------- metrics ----
def evaluate(y_true, y_pred, y_score=None) -> dict:
    """The metric set the guidelines require, including FPR and FNR."""
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                 f1_score, confusion_matrix, roc_auc_score)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "fnr": float(fn / (fn + tp)) if (fn + tp) else 0.0,
    }
    if y_score is not None:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return out


def save_json(name: str, obj) -> None:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    (RES / name).write_text(json.dumps(obj, indent=2, default=default))
    print(f"  -> results/{name}")


def load_json(name: str):
    return json.loads((RES / name).read_text())


class timer:
    """`with timer() as t: ...` then read t.secs."""
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.secs = time.perf_counter() - self.t0


def savefig(fig, name: str) -> None:
    import matplotlib.pyplot as plt
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> figures/{name}")


def quiet_tf() -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
