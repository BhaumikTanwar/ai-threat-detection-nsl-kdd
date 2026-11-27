"""Activity 5: machine-learning models, feature-subset comparison and tuning.

Protocol
--------
1. KDDTrain+ is split 80/20 (stratified) into a fitting set and a validation
   set. All feature-subset and hyper-parameter decisions are made on the
   validation set / cross-validation inside the fitting set.
2. The official KDDTest+ file is touched exactly once per model, at the end,
   after refitting on the whole of KDDTrain+. It contains 17 attack types that
   never occur in training, so it measures generalisation to unseen threats.
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import common as C

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

sns.set_theme(style="whitegrid", palette="deep")


def base_models():
    """Untuned reference configurations."""
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=C.SEED,
                                                 n_jobs=-1),
        "DecisionTree": DecisionTreeClassifier(random_state=C.SEED),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=C.SEED,
                                               n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.3,
                                 tree_method="hist", random_state=C.SEED,
                                 n_jobs=-1, eval_metric="logloss"),
    }


def tuning_grids():
    """(estimator, param grid, search type, cv folds, subsample) per model."""
    return {
        # liblinear + L1 at large C does not converge in reasonable time on this
        # 121-dimensional, 100k-row matrix, so the sweep uses the saga-free
        # lbfgs path for L2 and liblinear for L1 at small C only.
        "LogisticRegression": (
            LogisticRegression(max_iter=500, random_state=C.SEED),
            [{"C": [0.01, 0.1, 1.0, 10.0], "l1_ratio": [0.0],
              "solver": ["lbfgs"], "class_weight": [None, "balanced"]},
             {"C": [0.01, 0.1], "l1_ratio": [1.0],
              "solver": ["liblinear"], "class_weight": [None, "balanced"]}],
            "grid", 5, None),
        "DecisionTree": (
            DecisionTreeClassifier(random_state=C.SEED),
            {"max_depth": [8, 12, 20, None], "min_samples_leaf": [1, 5, 20],
             "criterion": ["gini", "entropy"], "class_weight": [None, "balanced"]},
            "grid", 5, None),
        "KNN": (
            KNeighborsClassifier(n_jobs=-1),
            {"n_neighbors": [1, 3, 5, 9, 15], "weights": ["uniform", "distance"],
             "p": [1, 2]},
            "grid", 3, 25000),   # subsampled: KNN CV is O(n^2) in the fold size
        "RandomForest": (
            RandomForestClassifier(random_state=C.SEED, n_jobs=-1),
            {"n_estimators": [100, 300], "max_depth": [None, 20],
             "max_features": ["sqrt", 0.3], "min_samples_leaf": [1, 3],
             "class_weight": [None, "balanced_subsample"]},
            "grid", 3, None),
        "XGBoost": (
            XGBClassifier(tree_method="hist", random_state=C.SEED, n_jobs=-1,
                          eval_metric="logloss"),
            {"n_estimators": [200, 400, 600], "max_depth": [4, 6, 8, 10],
             "learning_rate": [0.05, 0.1, 0.3], "subsample": [0.8, 1.0],
             "colsample_bytree": [0.6, 0.8, 1.0],
             "min_child_weight": [1, 5], "reg_lambda": [1.0, 5.0]},
            "random", 3, None),
    }


def main():
    Xtr_all, ytr_all, Xte, yte, meta = C.get_data()
    names = list(meta["feature_names"])
    fs = C.load_json("feature_selection.json")

    subsets = {"full": names}
    for k, v in fs["selected"].items():
        subsets[k] = v
    idx = {k: np.array([names.index(f) for f in v]) for k, v in subsets.items()}

    Xfit, Xval, yfit, yval = C.train_val_split(Xtr_all, ytr_all)
    print(f"fit {Xfit.shape}  val {Xval.shape}  test {Xte.shape}")

    # ================================================= 1. subset comparison ==
    # Cached: this stage is deterministic and takes several minutes, so a rerun
    # of the tuning stage does not repeat it. Delete the csv to force a redo.
    cache = C.RES / "ml_subset_comparison.csv"
    rows = pd.read_csv(cache).to_dict("records") if cache.exists() else []
    for sname, ix in ([] if rows else idx.items()):
        for mname, model in base_models().items():
            with C.timer() as t:
                model.fit(Xfit[:, ix], yfit)
            with C.timer() as tp:
                pred = model.predict(Xval[:, ix])
            m = C.evaluate(yval, pred)
            rows.append({"subset": sname, "n_features": len(ix), "model": mname,
                         "train_s": round(t.secs, 2), "pred_s": round(tp.secs, 2),
                         **m})
            print(f"  {sname:<14} {mname:<20} f1={m['f1']:.4f} "
                  f"acc={m['accuracy']:.4f} ({t.secs:.1f}s)")
    sub_df = pd.DataFrame(rows)
    sub_df.to_csv(C.RES / "ml_subset_comparison.csv", index=False)
    C.save_json("ml_subset_comparison.json", rows)

    piv = sub_df.pivot(index="model", columns="subset", values="f1")
    order = ["full", "correlation", "chi2", "mutual_info", "rfe", "l1_logreg",
             "rf_importance", "consensus"]
    piv = piv[[c for c in order if c in piv.columns]]
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(piv, annot=True, fmt=".4f", cmap="YlGnBu", ax=ax,
                cbar_kws={"label": "validation F1"})
    ax.set_title(f"Validation F1 by model and feature subset "
                 f"(full = {len(names)} features, subsets = {fs['k']})")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    C.savefig(fig, "fig11_subset_comparison.png")

    # Best subset per model, and the single subset that is best on average.
    best_subset_per_model = piv.idxmax(axis=1).to_dict()
    mean_f1 = piv.mean(axis=0).sort_values(ascending=False)
    print("\nmean validation F1 per subset:\n", mean_f1.round(5))
    print("best subset per model:", best_subset_per_model)

    # ==================================================== 2. tuning on best ==
    tuned, tune_log = {}, []
    for mname, (est, grid, kind, folds, subn) in tuning_grids().items():
        sname = best_subset_per_model[mname]
        ix = idx[sname]
        Xs, ys = Xfit[:, ix], yfit
        if subn and len(Xs) > subn:
            rs = np.random.default_rng(C.SEED)
            pick = rs.choice(len(Xs), subn, replace=False)
            Xs, ys = Xs[pick], ys[pick]
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=C.SEED)
        search = (GridSearchCV(est, grid, scoring="f1", cv=cv, n_jobs=-1, verbose=0)
                  if kind == "grid" else
                  RandomizedSearchCV(est, grid, n_iter=25, scoring="f1", cv=cv,
                                     n_jobs=-1, random_state=C.SEED, verbose=0))
        with C.timer() as t:
            search.fit(Xs, ys)
        n_cand = len(search.cv_results_["params"])
        tuned[mname] = (search.best_estimator_, sname)
        tune_log.append({
            "model": mname, "subset": sname, "n_features": len(ix),
            "search": kind, "cv_folds": folds,
            "tuning_rows": int(len(Xs)), "candidates": n_cand,
            "total_fits": n_cand * folds,
            "best_params": {k: (v if not isinstance(v, np.generic) else v.item())
                            for k, v in search.best_params_.items()},
            "best_cv_f1": round(float(search.best_score_), 5),
            "search_seconds": round(t.secs, 1),
        })
        print(f"\n[tuned] {mname} on '{sname}': cv_f1={search.best_score_:.5f} "
              f"({n_cand} candidates x {folds} folds, {t.secs:.0f}s)")
        print(f"        {search.best_params_}")
    C.save_json("ml_tuning.json", tune_log)

    # ======================= 3. refit on all of KDDTrain+, score on KDDTest+ ==
    final, roc_data = [], {}
    import joblib
    (C.ART / "models").mkdir(exist_ok=True)

    for mname, (est, sname) in tuned.items():
        ix = idx[sname]
        est = est.__class__(**est.get_params())
        with C.timer() as t:
            est.fit(Xtr_all[:, ix], ytr_all)
        with C.timer() as tp:
            pred = est.predict(Xte[:, ix])
        score = (est.predict_proba(Xte[:, ix])[:, 1]
                 if hasattr(est, "predict_proba") else None)
        m = C.evaluate(yte, pred, score)

        # untuned reference on the same subset, for a tuning-gain figure
        ref = base_models()[mname]
        ref.fit(Xtr_all[:, ix], ytr_all)
        m_ref = C.evaluate(yte, ref.predict(Xte[:, ix]))

        # per-attack-category recall on the test set
        cats = meta["category_test"]
        cat_recall = {c: round(float((pred[cats == c] == 1).mean()), 4)
                      for c in ["DoS", "Probe", "R2L", "U2R"]}
        unseen = set(C.load_json("eda_stats.json")["unseen_attack_types_in_test"])
        is_unseen = np.isin(meta["label_test"], list(unseen))
        unseen_recall = float((pred[is_unseen] == 1).mean())

        final.append({"model": mname, "subset": sname, "n_features": len(ix),
                      "train_seconds": round(t.secs, 2),
                      "predict_seconds": round(tp.secs, 3),
                      "predict_us_per_record": round(tp.secs / len(Xte) * 1e6, 1),
                      "model_size_kb": None,
                      **m,
                      "untuned_f1": round(m_ref["f1"], 5),
                      "untuned_accuracy": round(m_ref["accuracy"], 5),
                      "recall_by_category": cat_recall,
                      "recall_unseen_attacks": round(unseen_recall, 4)})
        if score is not None:
            roc_data[mname] = (yte, score)
        p = C.ART / "models" / f"{mname}.joblib"
        joblib.dump({"model": est, "subset": sname,
                     "feature_idx": ix, "feature_names": subsets[sname]}, p)
        final[-1]["model_size_kb"] = round(p.stat().st_size / 1024, 1)
        print(f"[TEST] {mname:<20} acc={m['accuracy']:.4f} f1={m['f1']:.4f} "
              f"fpr={m['fpr']:.4f} fnr={m['fnr']:.4f} "
              f"unseen_recall={unseen_recall:.4f}")

    # ================================ 4. SVM scalability probe (documented) ==
    # A kernel SVM is O(n^2)-O(n^3); it is timed on stratified subsamples to
    # quantify the cost rather than assumed to be infeasible.
    from sklearn.svm import SVC
    from sklearn.model_selection import train_test_split
    svm_rows = []
    ix = idx[best_subset_per_model["RandomForest"]]
    for n in [5000, 10000, 20000, 40000]:
        Xs, _, ys, _ = train_test_split(Xtr_all[:, ix], ytr_all, train_size=n,
                                        random_state=C.SEED, stratify=ytr_all)
        s = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=C.SEED)
        with C.timer() as t:
            s.fit(Xs, ys)
        with C.timer() as tp:
            pr = s.predict(Xte[:, ix])
        mm = C.evaluate(yte, pr)
        svm_rows.append({"train_rows": n, "train_seconds": round(t.secs, 1),
                         "predict_seconds": round(tp.secs, 1),
                         "n_support_vectors": int(s.n_support_.sum()), **mm})
        print(f"[SVM] n={n:<6} fit={t.secs:7.1f}s predict={tp.secs:6.1f}s "
              f"acc={mm['accuracy']:.4f} f1={mm['f1']:.4f}")
    C.save_json("ml_svm_scaling.json", svm_rows)

    # ======================================== 5. multi-class attack breakdown ==
    from sklearn.metrics import classification_report, confusion_matrix
    cat_tr = meta["category_train"]
    cat_te = meta["category_test"]
    classes = ["Normal", "DoS", "Probe", "R2L", "U2R"]
    cmap = {c: i for i, c in enumerate(classes)}
    ymtr = np.array([cmap[c] for c in cat_tr])
    ymte = np.array([cmap[c] for c in cat_te])
    ixb = idx[best_subset_per_model["XGBoost"]]
    mc = XGBClassifier(n_estimators=400, max_depth=8, learning_rate=0.1,
                       tree_method="hist", random_state=C.SEED, n_jobs=-1,
                       objective="multi:softmax", num_class=5)
    mc.fit(Xtr_all[:, ixb], ymtr)
    pm = mc.predict(Xte[:, ixb])
    rep = classification_report(ymte, pm, target_names=classes,
                                output_dict=True, zero_division=0)
    cmm = confusion_matrix(ymte, pm)
    C.save_json("ml_multiclass.json", {"report": rep, "confusion": cmm.tolist(),
                                       "classes": classes})
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(cmm, annot=True, fmt="d", cmap="Oranges", ax=ax,
                xticklabels=classes, yticklabels=classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("XGBoost 5-class attack-category confusion matrix (KDDTest+)")
    C.savefig(fig, "fig14_multiclass_confusion.png")
    print("\n5-class macro F1:", round(rep["macro avg"]["f1-score"], 4))

    C.save_json("ml_final.json", {
        "results": final,
        "best_subset_per_model": best_subset_per_model,
        "mean_val_f1_per_subset": {k: round(float(v), 5) for k, v in mean_f1.items()},
    })

    # ----------------------------------------------------------- ML figures --
    fig, axes = plt.subplots(1, 5, figsize=(21, 4))
    from sklearn.metrics import ConfusionMatrixDisplay
    for ax, r in zip(axes, final):
        cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        ConfusionMatrixDisplay(cm, display_labels=["Normal", "Attack"]).plot(
            ax=ax, colorbar=False, cmap="Blues", values_format="d")
        ax.set_title(f"{r['model']}\nF1={r['f1']:.3f}", fontsize=10)
    fig.suptitle("Confusion matrices on KDDTest+ (tuned ML models)", y=1.04)
    C.savefig(fig, "fig12_ml_confusion.png")

    from sklearn.metrics import roc_curve
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for mname, (yt, sc) in roc_data.items():
        fpr, tpr, _ = roc_curve(yt, sc)
        auc = [r for r in final if r["model"] == mname][0].get("roc_auc", float("nan"))
        ax.plot(fpr, tpr, lw=1.8, label=f"{mname} (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves on KDDTest+")
    ax.legend(fontsize=8, loc="lower right")
    C.savefig(fig, "fig13_ml_roc.png")

    print("\nML stage complete.")


if __name__ == "__main__":
    main()
