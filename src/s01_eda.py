"""Activity 3: preprocessing report + exploratory data analysis."""
import sys
from collections import Counter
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


def main():
    train, test = C.load_raw()
    Xtr, ytr, Xte, yte, meta = C.preprocess(train, test)

    stats = {
        "raw_train_rows": int(len(train)),
        "raw_test_rows": int(len(test)),
        "raw_columns": int(train.shape[1] - 3),  # minus category/target/difficulty
        "duplicates_dropped_train": meta["n_duplicates_dropped"],
        "missing_values": meta["n_missing"],
        "dropped_zero_variance": meta["dropped_zero_variance"],
        "features_after_encoding": meta["n_features"],
        "categorical_cardinality": {c: int(train[c].nunique()) for c in C.CATEGORICAL},
        "binary_train": {"normal": int((ytr == 0).sum()), "attack": int((ytr == 1).sum())},
        "binary_test": {"normal": int((yte == 0).sum()), "attack": int((yte == 1).sum())},
        "category_train": dict(Counter(meta["category_train"])),
        "category_test": dict(Counter(meta["category_test"])),
        "n_attack_types_train": int(train.loc[train.label != "normal", "label"].nunique()),
        "n_attack_types_test": int(test.loc[test.label != "normal", "label"].nunique()),
        "unseen_attack_types_in_test": sorted(set(test.label) - set(train.label)),
    }
    # per-category imbalance ratio vs the majority class
    ctr = stats["category_train"]
    stats["train_imbalance_ratio"] = {
        k: round(max(ctr.values()) / v, 1) for k, v in ctr.items()
    }
    # share of the test set made of attack types never seen in training
    unseen = set(stats["unseen_attack_types_in_test"])
    stats["test_rows_unseen_attacks"] = int(test.label.isin(unseen).sum())
    stats["test_unseen_share_of_attacks"] = round(
        float(test.label.isin(unseen).sum() / (test.label != "normal").sum()), 4)

    # top-20 attack labels
    stats["top_attack_labels_train"] = (
        train.loc[train.label != "normal", "label"].value_counts().head(20).to_dict())
    stats["top_attack_labels_test"] = (
        test.loc[test.label != "normal", "label"].value_counts().head(20).to_dict())

    C.save_json("eda_stats.json", stats)

    # ---------------------------------------------------------------- plots --
    # 1. binary class balance, train vs test
    fig, ax = plt.subplots(figsize=(7, 4))
    bal = pd.DataFrame({
        "Train": [stats["binary_train"]["normal"], stats["binary_train"]["attack"]],
        "Test": [stats["binary_test"]["normal"], stats["binary_test"]["attack"]],
    }, index=["Normal", "Attack"])
    bal.plot(kind="bar", ax=ax, rot=0)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%d", fontsize=8)
    ax.set_ylabel("Records")
    ax.set_title("Binary class distribution (NSL-KDD)")
    C.savefig(fig, "fig01_binary_balance.png")

    # 2. attack-category distribution (log scale shows the U2R problem)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    order = ["Normal", "DoS", "Probe", "R2L", "U2R"]
    cat = pd.DataFrame({
        "Train": [stats["category_train"].get(k, 0) for k in order],
        "Test": [stats["category_test"].get(k, 0) for k in order],
    }, index=order)
    cat.plot(kind="bar", ax=ax, rot=0, logy=True)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%d", fontsize=8)
    ax.set_ylabel("Records (log scale)")
    ax.set_title("Attack-category distribution — severe imbalance for R2L and U2R")
    C.savefig(fig, "fig02_category_balance.png")

    # 3. top attack labels in train
    fig, ax = plt.subplots(figsize=(8, 5))
    s = train.loc[train.label != "normal", "label"].value_counts().head(15)[::-1]
    ax.barh(s.index, s.values, color=sns.color_palette("deep")[3])
    ax.bar_label(ax.containers[0], fmt="%d", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Records (log scale)")
    ax.set_title("15 most frequent attack types in KDDTrain+")
    C.savefig(fig, "fig03_top_attacks.png")

    # 4. categorical features: protocol / flag by class
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, col in zip(axes, ["protocol_type", "flag"]):
        d = train.copy()
        d["class"] = np.where(d.target == 1, "Attack", "Normal")
        top = d[col].value_counts().head(8).index
        sns.countplot(data=d[d[col].isin(top)], x=col, hue="class",
                      order=top, ax=ax)
        ax.set_title(f"{col} by class")
        ax.tick_params(axis="x", rotation=45)
        ax.set_yscale("log")
    C.savefig(fig, "fig04_categorical_by_class.png")

    # 5. numeric feature distributions for a few discriminative features
    picks = ["src_bytes", "dst_bytes", "count", "srv_count",
             "same_srv_rate", "dst_host_srv_count"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    for ax, col in zip(axes.ravel(), picks):
        for lab, name in [(0, "Normal"), (1, "Attack")]:
            v = train.loc[train.target == lab, col]
            ax.hist(np.log1p(v), bins=40, alpha=0.55, label=name, density=True)
        ax.set_title(f"log1p({col})")
        ax.legend(fontsize=7)
    fig.suptitle("Distribution of selected numeric features by class", y=1.01)
    C.savefig(fig, "fig05_numeric_distributions.png")

    # 6. correlation heatmap of the 41 original numeric features
    num = [c for c in train.columns
           if c not in C.CATEGORICAL + ["label", "category", "difficulty"]]
    corr = train[num].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(corr, cmap="coolwarm", center=0, square=True,
                cbar_kws={"shrink": 0.6}, ax=ax,
                xticklabels=True, yticklabels=True)
    ax.tick_params(labelsize=6)
    ax.set_title("Pearson correlation — original numeric features + target")
    C.savefig(fig, "fig06_correlation_heatmap.png")

    # highly correlated feature pairs (redundancy -> motivates feature selection)
    cm = corr.drop(index=["target"], columns=["target"]).abs()
    iu = np.triu(np.ones(cm.shape), k=1).astype(bool)
    pairs = (cm.where(iu).stack().sort_values(ascending=False).head(15))
    redundant = [{"f1": a, "f2": b, "abs_corr": round(float(v), 3)}
                 for (a, b), v in pairs.items()]

    # strongest linear correlations with the target
    tcorr = corr["target"].drop("target").sort_values(key=abs, ascending=False)
    C.save_json("eda_correlations.json", {
        "redundant_pairs": redundant,
        "target_correlation_top20": {k: round(float(v), 4) for k, v in tcorr.head(20).items()},
    })

    fig, ax = plt.subplots(figsize=(8, 5))
    t = tcorr.head(20)[::-1]
    ax.barh(t.index, t.values, color=np.where(t.values > 0, "#c44e52", "#4c72b0"))
    ax.set_xlabel("Pearson correlation with attack label")
    ax.set_title("Top-20 features by linear correlation with the target")
    ax.tick_params(labelsize=8)
    C.savefig(fig, "fig07_target_correlation.png")

    # 7. PCA projection — shows classes are not linearly separable in 2D
    from sklearn.decomposition import PCA
    idx = np.random.default_rng(C.SEED).choice(len(Xtr), 6000, replace=False)
    p = PCA(n_components=2, random_state=C.SEED).fit(Xtr)
    Z = p.transform(Xtr[idx])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    cats = meta["category_train"][idx]
    for cat in order:
        m = cats == cat
        if m.sum():
            ax.scatter(Z[m, 0], Z[m, 1], s=6, alpha=0.5, label=f"{cat} (n={m.sum()})")
    ax.legend(markerscale=2, fontsize=8)
    ax.set_xlabel(f"PC1 ({p.explained_variance_ratio_[0]:.1%} var)")
    ax.set_ylabel(f"PC2 ({p.explained_variance_ratio_[1]:.1%} var)")
    ax.set_title("PCA projection of the encoded feature space (6,000 sampled rows)")
    C.savefig(fig, "fig08_pca.png")

    print("\nEDA complete.")
    print(f"  train {Xtr.shape}  test {Xte.shape}")
    print(f"  unseen attack types in test: {len(stats['unseen_attack_types_in_test'])}")
    print(f"  {stats['test_unseen_share_of_attacks']:.1%} of test attacks are novel types")


if __name__ == "__main__":
    main()
