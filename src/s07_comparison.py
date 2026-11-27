"""Activity 8 (part 2): the master comparison across all three paradigms.

Reads every result file produced by the earlier stages and emits
`results/master_comparison.csv` plus the summary figures used in the report.
No model is trained here.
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

INTERPRETABILITY = {       # qualitative, justified in the report text
    "Signature-based": "High (exact, auditable pattern list)",
    "Rule-based": "High (12 human-written rules)",
    "Signature+Rules": "High",
    "LogisticRegression": "High (signed linear coefficients)",
    "DecisionTree": "High (readable decision path)",
    "KNN": "Low (no model; depends on stored neighbours)",
    "RandomForest": "Medium (needs SHAP / importances)",
    "XGBoost": "Medium (needs SHAP / importances)",
    "ANN_MLP": "Low (needs post-hoc XAI)",
    "CNN_1D": "Low (needs post-hoc XAI)",
    "LSTM": "Low (needs post-hoc XAI)",
    "Autoencoder": "Low-Medium (error is a score, per-feature error is inspectable)",
}
ADAPTIVITY = {
    "Signature-based": "None - a new signature must be authored per threat",
    "Rule-based": "None - rules are hand-maintained",
    "Signature+Rules": "None",
    "LogisticRegression": "Retrain on new labelled data",
    "DecisionTree": "Retrain on new labelled data",
    "KNN": "Add labelled records; no retraining",
    "RandomForest": "Retrain on new labelled data",
    "XGBoost": "Retrain / continue boosting",
    "ANN_MLP": "Retrain or fine-tune",
    "CNN_1D": "Retrain or fine-tune",
    "LSTM": "Retrain or fine-tune",
    "Autoencoder": "Unsupervised - needs only normal traffic",
}
FAMILY = {
    "Signature-based": "Traditional", "Rule-based": "Traditional",
    "Signature+Rules": "Traditional",
    "LogisticRegression": "ML", "DecisionTree": "ML", "KNN": "ML",
    "RandomForest": "ML", "XGBoost": "ML",
    "ANN_MLP": "DL", "CNN_1D": "DL", "LSTM": "DL", "Autoencoder": "DL",
}


def main():
    rows = []

    base = C.load_json("baseline_results.json")["results"]
    for r in base:
        rows.append({**r, "train_seconds": r.get("build_seconds", 0.0),
                     "predict_us_per_record": r.get("predict_us_per_record")})

    ml = C.load_json("ml_final.json")
    for r in ml["results"]:
        rows.append(r)

    dl = C.load_json("dl_results.json")
    for r in dl:
        rows.append(r)

    keep = ["model", "accuracy", "precision", "recall", "f1", "fpr", "fnr",
            "roc_auc", "tn", "fp", "fn", "tp", "train_seconds",
            "predict_us_per_record", "recall_unseen_attacks"]
    df = pd.DataFrame(rows)
    for c in keep:
        if c not in df.columns:
            df[c] = np.nan
    df["family"] = df.model.map(FAMILY)
    df["interpretability"] = df.model.map(INTERPRETABILITY)
    df["adaptability"] = df.model.map(ADAPTIVITY)

    # per-category recall flattened into columns
    for cat in ["DoS", "Probe", "R2L", "U2R"]:
        df[f"recall_{cat}"] = df.recall_by_category.apply(
            lambda d: d.get(cat) if isinstance(d, dict) else np.nan)

    cols = (["family"] + keep + ["recall_DoS", "recall_Probe", "recall_R2L",
                                 "recall_U2R", "interpretability", "adaptability"])
    df = df[cols].sort_values(["family", "f1"], ascending=[True, False])
    df.to_csv(C.RES / "master_comparison.csv", index=False)
    print(df[["family", "model", "accuracy", "f1", "fpr", "fnr",
              "recall_unseen_attacks"]].to_string(index=False))

    C.save_json("master_comparison.json", df.to_dict(orient="records"))

    # --------------------------------------------------------------- plots --
    palette = {"Traditional": "#c44e52", "ML": "#4c72b0", "DL": "#55a868"}
    d = df.sort_values("f1")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    ax = axes[0]
    ax.barh(d.model, d.f1, color=[palette[f] for f in d.family])
    ax.bar_label(ax.containers[0], fmt="%.4f", fontsize=8, padding=2)
    ax.set_xlim(0, 1.08); ax.set_xlabel("F1-score on KDDTest+")
    ax.set_title("Detection quality")
    ax = axes[1]
    ax.barh(d.model, d.recall_unseen_attacks,
            color=[palette[f] for f in d.family])
    ax.bar_label(ax.containers[0], fmt="%.4f", fontsize=8, padding=2)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Recall on the 17 attack types absent from training")
    ax.set_title("Generalisation to previously unseen threats")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in palette.values()]
    fig.legend(handles, palette.keys(), loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Traditional vs ML vs DL threat detection — NSL-KDD KDDTest+",
                 y=1.02)
    C.savefig(fig, "fig26_master_comparison.png")

    # error-type trade-off: FPR vs FNR
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for fam, g in df.groupby("family"):
        ax.scatter(g.fpr, g.fnr, s=90, label=fam, color=palette[fam],
                   edgecolor="k", linewidth=0.5, zorder=3)
        for _, r in g.iterrows():
            ax.annotate(r.model, (r.fpr, r.fnr), fontsize=7.5,
                        xytext=(5, 4), textcoords="offset points")
    ax.set_xlabel("False positive rate  (false alarms / analyst workload)")
    ax.set_ylabel("False negative rate  (missed attacks / breach risk)")
    ax.set_title("The operating point of each detector\n(bottom-left is better)")
    ax.legend()
    C.savefig(fig, "fig27_fpr_fnr_tradeoff.png")

    # per-category detection heatmap
    cat_cols = ["recall_DoS", "recall_Probe", "recall_R2L", "recall_U2R",
                "recall_unseen_attacks"]
    h = df.set_index("model")[cat_cols].astype(float)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(h, annot=True, fmt=".3f", cmap="RdYlGn", vmin=0, vmax=1, ax=ax,
                cbar_kws={"label": "detection rate"})
    ax.set_xticklabels(["DoS", "Probe", "R2L", "U2R", "Unseen types"], rotation=0)
    ax.set_title("Detection rate by attack category (KDDTest+)")
    C.savefig(fig, "fig28_category_heatmap.png")

    # cost of operation: training time vs F1
    fig, ax = plt.subplots(figsize=(8, 5.5))
    t = df[df.train_seconds > 0]
    for fam, g in t.groupby("family"):
        ax.scatter(g.train_seconds, g.f1, s=90, label=fam, color=palette[fam],
                   edgecolor="k", linewidth=0.5, zorder=3)
        for _, r in g.iterrows():
            ax.annotate(r.model, (r.train_seconds, r.f1), fontsize=7.5,
                        xytext=(5, -3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Training / build time (seconds, log scale)")
    ax.set_ylabel("F1 on KDDTest+")
    ax.set_title("Detection quality against the cost of building the detector")
    ax.legend()
    C.savefig(fig, "fig29_cost_vs_quality.png")

    # SVM scalability
    svm = pd.DataFrame(C.load_json("ml_svm_scaling.json"))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(svm.train_rows, svm.train_seconds, "o-", label="RBF-SVM fit time")
    ax.set_xlabel("training records"); ax.set_ylabel("seconds")
    ax2 = ax.twinx()
    ax2.plot(svm.train_rows, svm.f1, "s--", color="#c44e52", label="F1 on KDDTest+")
    ax2.set_ylabel("F1"); ax2.grid(False)
    ax.set_title("Kernel SVM: super-linear cost for a flat accuracy return")
    fig.legend(loc="upper left", bbox_to_anchor=(0.14, 0.88), fontsize=8)
    C.savefig(fig, "fig30_svm_scaling.png")

    # feature-subset efficiency trade-off
    sub = pd.read_csv(C.RES / "ml_subset_comparison.csv")
    agg = sub.groupby("subset").agg(f1=("f1", "mean"),
                                    train_s=("train_seconds", "mean"),
                                    n_features=("n_features", "first")).reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(agg.train_s, agg.f1, s=110, c=agg.n_features, cmap="viridis",
               edgecolor="k", zorder=3)
    for _, r in agg.iterrows():
        ax.annotate(f"{r['subset']} ({int(r.n_features)}f)", (r.train_s, r.f1),
                    fontsize=8, xytext=(6, -3), textcoords="offset points")
    ax.set_xlabel("mean training time across the 5 ML models (s)")
    ax.set_ylabel("mean validation F1")
    ax.set_title("Feature subsets: accuracy kept vs training cost saved")
    C.savefig(fig, "fig31_subset_tradeoff.png")

    print("\nComparison stage complete.")


if __name__ == "__main__":
    main()
