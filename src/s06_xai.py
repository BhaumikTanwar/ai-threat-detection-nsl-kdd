"""Activity 7: Explainable AI — SHAP and LIME.

SHAP gives a globally consistent attribution (Shapley values, exact for tree
ensembles); LIME gives a local surrogate explanation. They are applied to the
same model and the same instances so the two can be cross-checked: agreement
between a game-theoretic and a surrogate method is what gives an analyst
reason to trust an explanation.

Four instances are explained, chosen for their operational meaning:
  * a correctly detected attack (true positive),
  * a MISSED attack (false negative) - the costliest error in an IDS,
  * a false alarm (false positive) - the alert-fatigue driver,
  * a correctly detected attack of a type absent from training (novel threat).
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
import joblib
import shap

import common as C

shap.initjs = lambda *a, **k: None
MODEL_FOR_XAI = "XGBoost"
N_BACKGROUND = 2000


def main():
    Xtr, ytr, Xte, yte, meta = C.get_data()
    bundle = joblib.load(C.ART / "models" / f"{MODEL_FOR_XAI}.joblib")
    model, ix, fnames = bundle["model"], bundle["feature_idx"], bundle["feature_names"]
    Xtr_s, Xte_s = Xtr[:, ix], Xte[:, ix]
    pred = model.predict(Xte_s)
    proba = model.predict_proba(Xte_s)[:, 1]

    unseen = set(C.load_json("eda_stats.json")["unseen_attack_types_in_test"])
    is_unseen = np.isin(meta["label_test"], list(unseen))

    out = {"model": MODEL_FOR_XAI, "n_features": len(fnames)}

    # ===================================================== SHAP (global) =====
    rng = np.random.default_rng(C.SEED)
    bg = Xtr_s[rng.choice(len(Xtr_s), N_BACKGROUND, replace=False)]
    sample_idx = rng.choice(len(Xte_s), 3000, replace=False)
    Xs = Xte_s[sample_idx]

    with C.timer() as t:
        expl = shap.TreeExplainer(model, data=None,
                                  feature_perturbation="tree_path_dependent")
        sv = expl.shap_values(Xs)
    print(f"SHAP values computed for {Xs.shape} in {t.secs:.1f}s")
    out["shap_seconds"] = round(t.secs, 1)

    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    out["shap_global_top20"] = [
        {"feature": fnames[i], "mean_abs_shap": round(float(mean_abs[i]), 5)}
        for i in order[:20]]
    print("\nSHAP global importance (top 10):")
    for r in out["shap_global_top20"][:10]:
        print(f"  {r['feature']:<32} {r['mean_abs_shap']:.5f}")

    Xs_df = pd.DataFrame(Xs, columns=fnames)
    plt.figure()
    shap.summary_plot(sv, Xs_df, max_display=20, show=False, plot_size=(9, 7))
    plt.title("SHAP summary — XGBoost on KDDTest+ (3,000 sampled records)",
              fontsize=11)
    C.savefig(plt.gcf(), "fig21_shap_summary.png")

    plt.figure()
    shap.summary_plot(sv, Xs_df, plot_type="bar", max_display=20, show=False,
                      plot_size=(8, 6.5))
    plt.title("SHAP mean |value| — global feature importance", fontsize=11)
    C.savefig(plt.gcf(), "fig22_shap_bar.png")

    # dependence plots for the three strongest features
    top3 = [fnames[i] for i in order[:3]]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for ax, f in zip(axes, top3):
        shap.dependence_plot(f, sv, Xs_df, ax=ax, show=False,
                             interaction_index=None)
        ax.set_title(f, fontsize=10)
    fig.suptitle("SHAP dependence: how each feature's value moves the decision",
                 y=1.03)
    C.savefig(fig, "fig23_shap_dependence.png")

    # compare SHAP ranking against the model's own gain importance
    gain = model.feature_importances_
    comp = pd.DataFrame({"feature": fnames, "shap": mean_abs, "gain": gain})
    comp["shap_rank"] = comp.shap.rank(ascending=False)
    comp["gain_rank"] = comp.gain.rank(ascending=False)
    out["rank_correlation_shap_vs_gain"] = round(
        float(comp[["shap_rank", "gain_rank"]].corr(method="spearman").iloc[0, 1]), 4)
    print(f"\nSpearman rank corr (SHAP vs XGBoost gain): "
          f"{out['rank_correlation_shap_vs_gain']}")

    # ================================================ instance selection =====
    tp = np.where((pred == 1) & (yte == 1))[0]
    fn = np.where((pred == 0) & (yte == 1))[0]
    fp = np.where((pred == 1) & (yte == 0))[0]
    tp_novel = np.where((pred == 1) & (yte == 1) & is_unseen)[0]
    cases = {}
    for label, pool in [("true_positive", tp), ("false_negative", fn),
                        ("false_positive", fp), ("novel_attack_detected", tp_novel)]:
        if len(pool) == 0:
            print(f"  (no {label} instances)")
            continue
        # pick the most confident / most borderline example of each kind
        if label == "false_negative":
            i = int(pool[np.argmax(proba[pool])])      # the one it nearly caught
        elif label == "false_positive":
            i = int(pool[np.argmax(proba[pool])])      # the most confident alarm
        else:
            i = int(pool[np.argmax(proba[pool])])
        cases[label] = i
    out["instances"] = {k: {"test_row": int(v),
                            "true_label": str(meta["label_test"][v]),
                            "category": str(meta["category_test"][v]),
                            "predicted": int(pred[v]),
                            "attack_probability": round(float(proba[v]), 4),
                            "is_unseen_attack_type": bool(is_unseen[v])}
                        for k, v in cases.items()}

    # ---------------------------------------- SHAP local (waterfall plots) ---
    sv_cases = expl.shap_values(Xte_s[list(cases.values())])
    base = float(np.ravel(expl.expected_value)[0])
    for (label, i), row_sv in zip(cases.items(), sv_cases):
        e = shap.Explanation(values=row_sv, base_values=base,
                             data=Xte_s[i], feature_names=fnames)
        plt.figure()
        shap.plots.waterfall(e, max_display=14, show=False)
        info = out["instances"][label]
        plt.title(f"{label} — true='{info['true_label']}' "
                  f"p(attack)={info['attack_probability']}", fontsize=10)
        C.savefig(plt.gcf(), f"fig24_shap_waterfall_{label}.png")

        top = np.argsort(np.abs(row_sv))[::-1][:8]
        out["instances"][label]["shap_top_features"] = [
            {"feature": fnames[j], "shap": round(float(row_sv[j]), 4),
             "standardised_value": round(float(Xte_s[i, j]), 3)} for j in top]

    # ================================================== LIME (local) =========
    from lime.lime_tabular import LimeTabularExplainer
    lime_exp = LimeTabularExplainer(
        training_data=Xtr_s, feature_names=list(fnames),
        class_names=["Normal", "Attack"], discretize_continuous=True,
        random_state=C.SEED, mode="classification")

    with C.timer() as t:
        for label, i in cases.items():
            e = lime_exp.explain_instance(Xte_s[i], model.predict_proba,
                                          num_features=10, num_samples=5000)
            pairs = e.as_list()
            out["instances"][label]["lime_top_features"] = [
                {"condition": c, "weight": round(float(w), 4)} for c, w in pairs]
            fig = e.as_pyplot_figure()
            fig.set_size_inches(7.5, 4.5)
            info = out["instances"][label]
            fig.suptitle(f"LIME — {label}: true='{info['true_label']}', "
                         f"p(attack)={info['attack_probability']}", fontsize=10)
            C.savefig(fig, f"fig25_lime_{label}.png")
    out["lime_seconds"] = round(t.secs, 1)
    print(f"\nLIME explanations computed in {t.secs:.1f}s")

    # ------------------------- agreement between the two XAI methods ---------
    agree = {}
    for label in out["instances"]:
        s = {d["feature"] for d in out["instances"][label]["shap_top_features"]}
        l = set()
        for d in out["instances"][label]["lime_top_features"]:
            for f in fnames:                       # LIME conditions embed the name
                if f in d["condition"]:
                    l.add(f)
        agree[label] = {"shap_top8": sorted(s), "lime_features": sorted(l),
                        "overlap": sorted(s & l), "n_overlap": len(s & l)}
    out["xai_agreement"] = agree
    print("\nSHAP / LIME agreement per instance:")
    for k, v in agree.items():
        print(f"  {k:<24} {v['n_overlap']} shared features: {v['overlap'][:5]}")

    # --------- are the globally important features the ones rules use? -------
    out["shap_vs_rule_features"] = {
        "rule_based_features": ["flag", "serror_rate", "count", "protocol_type",
                                "service", "src_bytes", "wrong_fragment", "land",
                                "dst_host_diff_srv_rate", "rerror_rate",
                                "num_failed_logins", "root_shell"],
        "note": ("overlap is reported in the report: features the expert rules "
                 "key on versus the features SHAP shows the model actually uses"),
    }

    C.save_json("xai_results.json", out)
    print("\nXAI stage complete.")


if __name__ == "__main__":
    main()
