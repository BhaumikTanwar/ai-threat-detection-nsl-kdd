"""Activity 4: feature selection — filter, wrapper and embedded methods.

Produces `results/feature_selection.json` holding, for every method, the names
of the selected features. `s03_ml_models.py` then trains the same models on
each subset so the subsets can be compared on equal terms.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C

K = 25  # features kept by each ranking method


def main():
    Xtr, ytr, Xte, yte, meta = C.get_data()
    names = np.array(meta["feature_names"])
    Xtr_raw, _, _, _, _ = C.get_data(scale=False)

    sel, scores = {}, {}

    # ---------------------------------------------------- FILTER: Chi-Square --
    # chi2 needs non-negative inputs -> min-max the *unscaled* matrix.
    from sklearn.feature_selection import chi2, mutual_info_classif, SelectKBest
    from sklearn.preprocessing import MinMaxScaler
    Xmm = MinMaxScaler().fit_transform(Xtr_raw)
    chi_stat, _ = chi2(Xmm, ytr)
    chi_stat = np.nan_to_num(chi_stat)
    sel["chi2"] = names[np.argsort(chi_stat)[::-1][:K]].tolist()
    scores["chi2"] = dict(zip(names, chi_stat.round(2)))
    print(f"chi2 done, top: {sel['chi2'][:5]}")

    # -------------------------------- FILTER: Mutual Information (Info Gain) --
    mi = mutual_info_classif(Xtr, ytr, random_state=C.SEED, n_neighbors=3)
    sel["mutual_info"] = names[np.argsort(mi)[::-1][:K]].tolist()
    scores["mutual_info"] = dict(zip(names, mi.round(5)))
    print(f"mutual_info done, top: {sel['mutual_info'][:5]}")

    # ------------------------------ FILTER: correlation-based redundancy cut --
    # Keep features correlated with the target, drop ones that duplicate a
    # better-correlated feature (|r| > 0.9).
    df = pd.DataFrame(Xtr_raw, columns=names)
    tcorr = df.corrwith(pd.Series(ytr)).abs().fillna(0).sort_values(ascending=False)
    kept = []
    cm = df[tcorr.index[:60]].corr().abs()
    for f in tcorr.index:
        if f not in cm.columns:
            continue
        if all(cm.loc[f, k] <= 0.90 for k in kept):
            kept.append(f)
        if len(kept) == K:
            break
    sel["correlation"] = kept
    print(f"correlation done, kept {len(kept)}")

    # ------------------------------------------------ WRAPPER: RFE (CART) ----
    # A decision tree is used as the RFE estimator: it is the cheapest
    # estimator that still captures the non-linear structure of the data.
    from sklearn.feature_selection import RFE
    from sklearn.tree import DecisionTreeClassifier
    with C.timer() as t:
        rfe = RFE(DecisionTreeClassifier(random_state=C.SEED, max_depth=12),
                  n_features_to_select=K, step=0.15).fit(Xtr, ytr)
    sel["rfe"] = names[rfe.support_].tolist()
    scores["rfe_ranking"] = dict(zip(names, rfe.ranking_))
    print(f"rfe done in {t.secs:.1f}s, top: {sel['rfe'][:5]}")

    # --------------------------------------- EMBEDDED: L1 logistic regression --
    from sklearn.linear_model import LogisticRegression
    # scikit-learn >=1.8 selects the penalty with `l1_ratio` (1.0 = pure L1).
    l1 = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=0.1,
                            max_iter=2000, random_state=C.SEED).fit(Xtr, ytr)
    coef = np.abs(l1.coef_[0])
    nz = int((coef > 1e-6).sum())
    sel["l1_logreg"] = names[np.argsort(coef)[::-1][:K]].tolist()
    scores["l1_coef"] = dict(zip(names, coef.round(4)))
    print(f"l1 done, {nz} non-zero coefficients, top: {sel['l1_logreg'][:5]}")

    # --------------------------- EMBEDDED: Random Forest feature importance ---
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=200, random_state=C.SEED,
                                n_jobs=-1).fit(Xtr, ytr)
    imp = rf.feature_importances_
    sel["rf_importance"] = names[np.argsort(imp)[::-1][:K]].tolist()
    scores["rf_importance"] = dict(zip(names, imp.round(5)))
    print(f"rf importance done, top: {sel['rf_importance'][:5]}")

    # ------------------------------------------------------------- consensus --
    from collections import Counter
    votes = Counter(f for s in sel.values() for f in s)
    consensus = [f for f, v in votes.most_common() if v >= 4]
    sel["consensus"] = consensus
    print(f"consensus (chosen by >=4 of 6 methods): {len(consensus)} features")

    C.save_json("feature_selection.json", {
        "k": K,
        "n_features_full": len(names),
        "selected": sel,
        "l1_nonzero": nz,
        "vote_counts": dict(votes.most_common()),
        "scores": {k: {kk: float(vv) for kk, vv in v.items()}
                   for k, v in scores.items()},
    })

    # ----------------------------------------------------------------- plots --
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    for ax, (key, title, s) in zip(axes, [
        ("chi2", "Chi-Square statistic", chi_stat),
        ("mutual_info", "Mutual information (information gain)", mi),
        ("rf_importance", "Random Forest Gini importance", imp),
    ]):
        o = np.argsort(s)[::-1][:20][::-1]
        ax.barh(names[o], s[o])
        ax.set_title(title, fontsize=10)
        ax.tick_params(labelsize=7)
        if key == "chi2":
            ax.set_xscale("log")
    fig.suptitle("Top-20 features by three feature-selection criteria", y=1.01)
    C.savefig(fig, "fig09_feature_scores.png")

    # overlap heatmap between methods
    keys = ["correlation", "chi2", "mutual_info", "rfe", "l1_logreg", "rf_importance"]
    M = np.zeros((len(keys), len(keys)))
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            M[i, j] = len(set(sel[a]) & set(sel[b]))
    import seaborn as sns
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(M, annot=True, fmt=".0f", xticklabels=keys, yticklabels=keys,
                cmap="Blues", ax=ax, cbar_kws={"label": "shared features"})
    ax.set_title(f"Overlap between the six selection methods (top-{K} each)")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    C.savefig(fig, "fig10_selection_overlap.png")

    print("\nFeature selection complete.")


if __name__ == "__main__":
    main()
