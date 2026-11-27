"""Activity 8 (part 1): traditional threat detection baselines.

Two detectors are implemented, standing for the two classical IDS families:

A. SIGNATURE-BASED  — a signature database built from KDDTrain+. Every attack
   record is reduced to a fingerprint (protocol, service, flag, and coarsely
   binned traffic counters). A test record is flagged iff its fingerprint
   appears in the attack signature set and never in the normal set. This is the
   Snort / antivirus model: exact pattern matching against known-bad.

B. RULE-BASED (expert heuristics) — twelve hand-written rules expressing
   well-known attack behaviour (SYN floods, ICMP floods, port sweeps, malformed
   fragments, brute-force logins, privilege escalation). The rules are written
   from domain knowledge of the attack taxonomy, NOT fitted to the data; no
   parameter is optimised against the labels.

Both run on the ORIGINAL, unscaled, un-encoded features — being readable by a
human analyst is the whole point of these methods.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import common as C

sns.set_theme(style="whitegrid", palette="deep")


# ----------------------------------------------------------- A. signatures --
def fingerprint(df: pd.DataFrame) -> pd.Series:
    """Coarse behavioural fingerprint of a connection record."""
    def logbin(s, base=4):
        return np.floor(np.log1p(s.clip(lower=0)) / np.log(base)).astype(int)

    return (df["protocol_type"].astype(str) + "|" +
            df["service"].astype(str) + "|" +
            df["flag"].astype(str) + "|" +
            logbin(df["src_bytes"]).astype(str) + "|" +
            logbin(df["dst_bytes"]).astype(str) + "|" +
            (df["serror_rate"] > 0.5).astype(int).astype(str) +
            (df["rerror_rate"] > 0.5).astype(int).astype(str) +
            (df["same_srv_rate"] > 0.5).astype(int).astype(str) +
            (df["logged_in"]).astype(int).astype(str))


def signature_detector(train: pd.DataFrame, test: pd.DataFrame):
    fp_tr = fingerprint(train)
    attack_fps = set(fp_tr[train.target == 1])
    normal_fps = set(fp_tr[train.target == 0])
    clean = attack_fps - normal_fps          # unambiguous malicious signatures
    pred_tr = fp_tr.isin(clean).astype(int).to_numpy()
    pred_te = fingerprint(test).isin(clean).astype(int).to_numpy()
    info = {"n_attack_signatures": len(attack_fps),
            "n_normal_signatures": len(normal_fps),
            "n_unambiguous_attack_signatures": len(clean),
            "n_discarded_ambiguous": len(attack_fps & normal_fps)}
    return pred_tr, pred_te, info


# ------------------------------------------------------- B. expert rules ----
# Each entry: (id, human-readable description, predicate over the raw dataframe)
RULES = [
    ("R01-syn-flood",
     "TCP half-open flood: connection state S0/S1/S2/S3 with >80% SYN errors "
     "on the host and a burst of >=20 connections in the 2-second window "
     "(neptune / SYN flood).",
     lambda d: d.flag.isin(["S0", "S1", "S2", "S3"]) & (d.serror_rate > 0.8)
               & (d["count"] >= 20)),

    ("R02-icmp-flood",
     "ICMP echo-reply flood: protocol icmp on service ecr_i with a large, "
     "uniform payload and a saturated connection window (smurf).",
     lambda d: (d.protocol_type == "icmp") & (d.service == "ecr_i")
               & (d.src_bytes >= 1000) & (d["count"] >= 100)),

    ("R03-malformed-fragment",
     "Malformed IP fragmentation — any non-zero wrong_fragment counter "
     "(teardrop, ping-of-death).",
     lambda d: d.wrong_fragment > 0),

    ("R04-land",
     "LAND attack: source address and port identical to destination.",
     lambda d: d.land == 1),

    ("R05-port-sweep",
     "Horizontal/vertical scan: >70% of the host's recent connections hit "
     "different services while few hit the same one (satan, portsweep, nmap).",
     lambda d: (d.dst_host_diff_srv_rate > 0.7) & (d.dst_host_srv_count < 5)),

    ("R06-rejected-scan",
     "Rejected-connection sweep: REJ/RSTO state with >80% rejection rate "
     "across the host window.",
     lambda d: d.flag.isin(["REJ", "RSTO", "RSTOS0", "RSTR"])
               & (d.rerror_rate > 0.8)),

    ("R07-service-sweep",
     "Single-service sweep across many hosts: >70% of connections to the same "
     "service land on different destination hosts (ipsweep).",
     lambda d: (d.srv_diff_host_rate > 0.7) & (d.srv_count >= 5)),

    ("R08-brute-force-login",
     "Credential brute force: one or more failed logins on the connection "
     "(guess_passwd, ftp brute force).",
     lambda d: d.num_failed_logins >= 1),

    ("R09-privilege-escalation",
     "Privilege escalation: a root shell was obtained or su was attempted "
     "(buffer_overflow, rootkit, loadmodule).",
     lambda d: (d.root_shell == 1) | (d.su_attempted > 0)),

    ("R10-shell-spawn",
     "Shell spawned or many root operations inside a session (U2R follow-up).",
     lambda d: (d.num_shells > 0) | (d.num_root > 5)),

    ("R11-suspicious-file-activity",
     "Unusual file activity: file creations plus accesses to sensitive files "
     "within a single session (warezmaster, multihop).",
     lambda d: (d.num_file_creations > 2) | (d.num_access_files > 2)),

    ("R12-guest-and-hot",
     "Anonymous/guest login combined with >2 'hot' indicators "
     "(warezclient, anonymous FTP abuse).",
     lambda d: (d.is_guest_login == 1) & (d.hot > 2)),
]


def rule_detector(df: pd.DataFrame):
    fired = pd.DataFrame({rid: fn(df).to_numpy() for rid, _, fn in RULES})
    pred = fired.any(axis=1).astype(int).to_numpy()
    return pred, fired


def per_rule_stats(fired: pd.DataFrame, y: np.ndarray) -> list[dict]:
    out = []
    for rid, desc, _ in RULES:
        f = fired[rid].to_numpy()
        n = int(f.sum())
        tp = int((f & (y == 1)).sum())
        fp = int((f & (y == 0)).sum())
        out.append({"rule": rid, "description": desc, "fired": n,
                    "true_positives": tp, "false_positives": fp,
                    "precision": round(tp / n, 4) if n else None,
                    "share_of_attacks_caught": round(tp / int((y == 1).sum()), 4)})
    return out


def main():
    train, test = C.load_raw()
    ytr, yte = train.target.to_numpy(), test.target.to_numpy()
    unseen = set(C.load_json("eda_stats.json")["unseen_attack_types_in_test"])
    is_unseen = test.label.isin(unseen).to_numpy()
    cats = test.category.to_numpy()

    results = []

    def add(name, pred_tr, pred_te, extra=None):
        with_cat = {c: round(float((pred_te[cats == c] == 1).mean()), 4)
                    for c in ["DoS", "Probe", "R2L", "U2R"]}
        row = {"model": name,
               "train_metrics": C.evaluate(ytr, pred_tr),
               **C.evaluate(yte, pred_te),
               "recall_by_category": with_cat,
               "recall_unseen_attacks": round(float((pred_te[is_unseen] == 1).mean()), 4),
               "recall_known_attacks": round(
                   float((pred_te[(yte == 1) & ~is_unseen] == 1).mean()), 4)}
        if extra:
            row.update(extra)
        results.append(row)
        m = row
        print(f"[{name}] test acc={m['accuracy']:.4f} f1={m['f1']:.4f} "
              f"recall={m['recall']:.4f} fpr={m['fpr']:.4f} fnr={m['fnr']:.4f}")
        print(f"         known-attack recall={m['recall_known_attacks']:.4f}  "
              f"UNSEEN-attack recall={m['recall_unseen_attacks']:.4f}")

    # A. signature database
    with C.timer() as t:
        s_tr, s_te, sinfo = signature_detector(train, test)
    add("Signature-based", s_tr, s_te,
        {"build_seconds": round(t.secs, 2), **sinfo})

    # B. expert rules
    with C.timer() as t:
        r_tr, fired_tr = rule_detector(train)
    with C.timer() as tp:
        r_te, fired_te = rule_detector(test)
    add("Rule-based", r_tr, r_te,
        {"n_rules": len(RULES),
         "apply_seconds_train": round(t.secs, 2),
         "apply_seconds_test": round(tp.secs, 2),
         "predict_us_per_record": round(tp.secs / len(test) * 1e6, 1)})

    # C. the union of both — the realistic "traditional IDS" configuration
    add("Signature+Rules", ((s_tr | r_tr) > 0).astype(int),
        ((s_te | r_te) > 0).astype(int))

    rule_stats_test = per_rule_stats(fired_te, yte)
    rule_stats_train = per_rule_stats(fired_tr, ytr)
    C.save_json("baseline_results.json", {
        "results": results,
        "rules": [{"rule": r, "description": d} for r, d, _ in RULES],
        "per_rule_test": rule_stats_test,
        "per_rule_train": rule_stats_train,
        "signature_fingerprint": ("protocol|service|flag|log4(src_bytes)|"
                                  "log4(dst_bytes)|serror>0.5|rerror>0.5|"
                                  "same_srv>0.5|logged_in"),
    })

    print("\nPer-rule behaviour on KDDTest+:")
    for r in rule_stats_test:
        print(f"  {r['rule']:<28} fired={r['fired']:>6}  "
              f"precision={r['precision']}  catches={r['share_of_attacks_caught']:.3f}")

    # ---------------------------------------------------------------- plots --
    df = pd.DataFrame(rule_stats_test).set_index("rule")[
        ["true_positives", "false_positives"]][::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    df.plot(kind="barh", stacked=True, ax=ax,
            color=["#55a868", "#c44e52"])
    ax.set_xscale("symlog")
    ax.set_xlabel("records matched on KDDTest+ (symlog scale)")
    ax.set_title("Expert rule set: what each rule fires on")
    ax.tick_params(labelsize=8)
    C.savefig(fig, "fig18_rule_firings.png")

    from sklearn.metrics import ConfusionMatrixDisplay
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, r in zip(axes, results):
        cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        ConfusionMatrixDisplay(cm, display_labels=["Normal", "Attack"]).plot(
            ax=ax, colorbar=False, cmap="Reds", values_format="d")
        ax.set_title(f"{r['model']}\nF1={r['f1']:.3f}", fontsize=10)
    fig.suptitle("Confusion matrices on KDDTest+ (traditional detectors)", y=1.05)
    C.savefig(fig, "fig19_baseline_confusion.png")

    # known vs unseen recall — the core weakness of signature matching
    fig, ax = plt.subplots(figsize=(7, 4.2))
    d = pd.DataFrame({
        "Known attack types": [r["recall_known_attacks"] for r in results],
        "Unseen attack types": [r["recall_unseen_attacks"] for r in results],
    }, index=[r["model"] for r in results])
    d.plot(kind="bar", ax=ax, rot=12, color=["#4c72b0", "#c44e52"])
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.3f", fontsize=8)
    ax.set_ylabel("Detection rate (recall)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Traditional detectors: known vs previously unseen attacks")
    C.savefig(fig, "fig20_known_vs_unseen.png")

    print("\nBaseline stage complete.")


if __name__ == "__main__":
    main()
