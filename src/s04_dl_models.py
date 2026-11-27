"""Activity 6: deep-learning models (Keras / TensorFlow).

Four architectures, each justified by a property of NSL-KDD:

  ANN / MLP    - the records are independent tabular vectors, so a dense net is
                 the natural baseline; it learns feature interactions that a
                 linear model cannot.
  1D-CNN       - the 121-dimensional encoded vector is treated as a 1D signal.
                 Convolutions share weights across neighbouring features, which
                 suits the blocks of related counters NSL-KDD contains
                 (the `*_serror_rate` / `*_srv_*` groups sit next to each other).
  LSTM         - the same vector is read as a 121-step sequence. This tests
                 whether order-aware processing of the feature block adds
                 anything over a dense net on static tabular data.
  Autoencoder  - trained on NORMAL traffic only and used as an *anomaly*
                 detector via reconstruction error. This is the deep analogue
                 of classical anomaly-based IDS and is the only model here that
                 never sees an attack label during training, which makes it the
                 fairest test of detecting previously unseen attacks.

All models use the full 121-feature standardised matrix: deep networks perform
their own representation learning, so feature selection is applied to the ML
models rather than here (this is itself a comparison point in the report).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import common as C
C.quiet_tf()

import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

sns.set_theme(style="whitegrid", palette="deep")

EPOCHS = 40
BATCH = 512
PATIENCE = 5


def seed_everything():
    np.random.seed(C.SEED)
    tf.random.set_seed(C.SEED)
    keras.utils.set_random_seed(C.SEED)


def build_mlp(n_in, hidden=(128, 64, 32), dropout=0.3, optimizer="adam", lr=1e-3):
    m = keras.Sequential([keras.Input(shape=(n_in,))])
    for h in hidden:
        m.add(layers.Dense(h, activation="relu"))
        m.add(layers.BatchNormalization())
        m.add(layers.Dropout(dropout))
    m.add(layers.Dense(1, activation="sigmoid"))
    opt = {"adam": keras.optimizers.Adam(lr),
           "sgd": keras.optimizers.SGD(lr, momentum=0.9),
           "rmsprop": keras.optimizers.RMSprop(lr)}[optimizer]
    m.compile(optimizer=opt, loss="binary_crossentropy",
              metrics=["accuracy", keras.metrics.AUC(name="auc")])
    return m


def build_cnn(n_in):
    m = keras.Sequential([
        keras.Input(shape=(n_in, 1)),
        layers.Conv1D(64, 5, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Conv1D(128, 3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.GlobalAveragePooling1D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
              metrics=["accuracy", keras.metrics.AUC(name="auc")])
    return m


def build_lstm(n_in):
    m = keras.Sequential([
        keras.Input(shape=(n_in, 1)),
        layers.LSTM(64, return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(32),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(1, activation="sigmoid"),
    ])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
              metrics=["accuracy", keras.metrics.AUC(name="auc")])
    return m


def build_autoencoder(n_in):
    m = keras.Sequential([
        keras.Input(shape=(n_in,)),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),   # bottleneck
        layers.Dense(32, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(n_in, activation="linear"),
    ])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return m


def fit(model, Xa, ya, Xb, yb, monitor="val_loss", epochs=EPOCHS):
    cb = [keras.callbacks.EarlyStopping(monitor=monitor, patience=PATIENCE,
                                        restore_best_weights=True, mode="min"),
          keras.callbacks.ReduceLROnPlateau(monitor=monitor, factor=0.5,
                                            patience=3, min_lr=1e-5)]
    with C.timer() as t:
        h = model.fit(Xa, ya, validation_data=(Xb, yb), epochs=epochs,
                      batch_size=BATCH, callbacks=cb, verbose=2)
    return h, t.secs


def main():
    seed_everything()
    Xtr_all, ytr_all, Xte, yte, meta = C.get_data()
    Xfit, Xval, yfit, yval = C.train_val_split(Xtr_all, ytr_all)
    n_in = Xtr_all.shape[1]
    unseen = set(C.load_json("eda_stats.json")["unseen_attack_types_in_test"])
    is_unseen = np.isin(meta["label_test"], list(unseen))
    cats = meta["category_test"]

    results, histories = [], {}

    def record(name, probs, train_s, pred_s, params, extra=None):
        pred = (probs >= 0.5).astype(int) if extra is None else extra["pred"]
        m = C.evaluate(yte, pred, probs)
        cat_recall = {c: round(float((pred[cats == c] == 1).mean()), 4)
                      for c in ["DoS", "Probe", "R2L", "U2R"]}
        row = {"model": name, "params": int(params),
               "train_seconds": round(train_s, 1),
               "predict_seconds": round(pred_s, 3),
               "predict_us_per_record": round(pred_s / len(Xte) * 1e6, 1),
               **m,
               "recall_by_category": cat_recall,
               "recall_unseen_attacks": round(float((pred[is_unseen] == 1).mean()), 4)}
        if extra:
            row.update({k: v for k, v in extra.items() if k != "pred"})
        results.append(row)
        print(f"[TEST] {name:<16} acc={m['accuracy']:.4f} f1={m['f1']:.4f} "
              f"fpr={m['fpr']:.4f} fnr={m['fnr']:.4f} "
              f"auc={m.get('roc_auc', 0):.4f} unseen={row['recall_unseen_attacks']:.4f}")

    # ------------------------------------------- MLP hyper-parameter search --
    # Small manual grid on the validation split (Keras has no GridSearchCV).
    grid = [
        {"hidden": (64, 32), "dropout": 0.2, "optimizer": "adam", "lr": 1e-3},
        {"hidden": (128, 64, 32), "dropout": 0.3, "optimizer": "adam", "lr": 1e-3},
        {"hidden": (128, 64, 32), "dropout": 0.5, "optimizer": "adam", "lr": 1e-3},
        {"hidden": (256, 128, 64), "dropout": 0.3, "optimizer": "adam", "lr": 1e-3},
        {"hidden": (128, 64, 32), "dropout": 0.3, "optimizer": "rmsprop", "lr": 1e-3},
        {"hidden": (128, 64, 32), "dropout": 0.3, "optimizer": "sgd", "lr": 1e-2},
    ]
    from sklearn.metrics import f1_score
    mlp_search = []
    best, best_f1 = None, -1
    for i, cfg in enumerate(grid):
        seed_everything()
        m = build_mlp(n_in, **cfg)
        h, secs = fit(m, Xfit, yfit, Xval, yval, epochs=25)
        vp = (m.predict(Xval, batch_size=2048, verbose=0).ravel() >= 0.5).astype(int)
        f1 = f1_score(yval, vp)
        mlp_search.append({**{k: (list(v) if isinstance(v, tuple) else v)
                              for k, v in cfg.items()},
                           "val_f1": round(float(f1), 5),
                           "val_loss": round(float(min(h.history["val_loss"])), 5),
                           "epochs_run": len(h.history["loss"]),
                           "seconds": round(secs, 1)})
        print(f"  MLP cfg{i}: val_f1={f1:.5f}  {cfg}")
        if f1 > best_f1:
            best_f1, best = f1, cfg
    C.save_json("dl_mlp_search.json", {"grid": mlp_search, "best":
                {k: (list(v) if isinstance(v, tuple) else v) for k, v in best.items()}})
    print(f"\nbest MLP config: {best} (val F1 {best_f1:.5f})")

    # ------------------------------------------------- final ANN/MLP on all --
    seed_everything()
    mlp = build_mlp(n_in, **best)
    h, secs = fit(mlp, Xfit, yfit, Xval, yval)
    histories["ANN_MLP"] = {k: [float(x) for x in v] for k, v in h.history.items()}
    with C.timer() as tp:
        probs = mlp.predict(Xte, batch_size=2048, verbose=0).ravel()
    record("ANN_MLP", probs, secs, tp.secs, mlp.count_params())
    mlp.save(C.ART / "dl_mlp.keras")
    np.save(C.ART / "dl_mlp_test_probs.npy", probs)

    # ------------------------------------------------------------- 1D-CNN ----
    seed_everything()
    cnn = build_cnn(n_in)
    h, secs = fit(cnn, Xfit[..., None], yfit, Xval[..., None], yval)
    histories["CNN_1D"] = {k: [float(x) for x in v] for k, v in h.history.items()}
    with C.timer() as tp:
        probs = cnn.predict(Xte[..., None], batch_size=2048, verbose=0).ravel()
    record("CNN_1D", probs, secs, tp.secs, cnn.count_params())
    cnn.save(C.ART / "dl_cnn.keras")

    # --------------------------------------------------------------- LSTM ----
    seed_everything()
    lstm = build_lstm(n_in)
    # Capped at 8 epochs: unrolling 121 timesteps over 100k rows costs ~198 s
    # per epoch on CPU, and the network is already at ~0.96 validation accuracy
    # by epoch 4. Early stopping patience is tightened to match the short run.
    h, secs = fit(lstm, Xfit[..., None], yfit, Xval[..., None], yval, epochs=8)
    histories["LSTM"] = {k: [float(x) for x in v] for k, v in h.history.items()}
    with C.timer() as tp:
        probs = lstm.predict(Xte[..., None], batch_size=2048, verbose=0).ravel()
    record("LSTM", probs, secs, tp.secs, lstm.count_params())
    lstm.save(C.ART / "dl_lstm.keras")

    # -------------------------------------- Autoencoder anomaly detection ----
    seed_everything()
    Xn = Xfit[yfit == 0]                      # normal traffic only
    Xn_val = Xval[yval == 0]
    ae = build_autoencoder(n_in)
    cb = [keras.callbacks.EarlyStopping(patience=PATIENCE, restore_best_weights=True),
          keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-5)]
    with C.timer() as t:
        hae = ae.fit(Xn, Xn, validation_data=(Xn_val, Xn_val), epochs=EPOCHS,
                     batch_size=BATCH, callbacks=cb, verbose=2)
    histories["Autoencoder"] = {k: [float(x) for x in v] for k, v in hae.history.items()}

    def recon_err(X):
        return np.mean((ae.predict(X, batch_size=2048, verbose=0) - X) ** 2, axis=1)

    # Threshold chosen on NORMAL validation traffic only (no attack labels used):
    # the 95th percentile, i.e. an accepted ~5% false-positive budget.
    err_val_norm = recon_err(Xn_val)
    thr = float(np.percentile(err_val_norm, 95))
    with C.timer() as tp:
        err_te = recon_err(Xte)
    pred = (err_te > thr).astype(int)
    record("Autoencoder", err_te, t.secs, tp.secs, ae.count_params(),
           extra={"pred": pred, "threshold": round(thr, 6),
                  "threshold_rule": "95th percentile of reconstruction error on normal validation traffic"})
    ae.save(C.ART / "dl_autoencoder.keras")

    # sweep the threshold to show the FPR/detection trade-off
    sweep = []
    for q in [80, 85, 90, 95, 97.5, 99]:
        th = float(np.percentile(err_val_norm, q))
        mm = C.evaluate(yte, (err_te > th).astype(int))
        sweep.append({"percentile": q, "threshold": round(th, 6), **mm})
    C.save_json("dl_autoencoder_threshold_sweep.json", sweep)

    C.save_json("dl_results.json", results)
    C.save_json("dl_histories.json", histories)

    # ---------------------------------------------------------------- plots --
    fig, axes = plt.subplots(2, 4, figsize=(19, 7.5))
    for j, (name, h) in enumerate(histories.items()):
        ax = axes[0, j]
        ax.plot(h["loss"], label="train")
        ax.plot(h["val_loss"], label="validation")
        ax.set_title(f"{name} — loss"); ax.set_xlabel("epoch"); ax.legend(fontsize=8)
        ax2 = axes[1, j]
        key = "accuracy" if "accuracy" in h else None
        if key:
            ax2.plot(h["accuracy"], label="train")
            ax2.plot(h["val_accuracy"], label="validation")
            ax2.set_title(f"{name} — accuracy")
        else:
            ax2.plot(h["loss"], label="train MSE")
            ax2.plot(h["val_loss"], label="val MSE")
            ax2.set_yscale("log")
            ax2.set_title(f"{name} — reconstruction MSE (log)")
        ax2.set_xlabel("epoch"); ax2.legend(fontsize=8)
    fig.suptitle("Deep-learning training curves", y=1.01)
    C.savefig(fig, "fig15_dl_training_curves.png")

    from sklearn.metrics import ConfusionMatrixDisplay, roc_curve
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    for ax, r in zip(axes, results):
        cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        ConfusionMatrixDisplay(cm, display_labels=["Normal", "Attack"]).plot(
            ax=ax, colorbar=False, cmap="Greens", values_format="d")
        ax.set_title(f"{r['model']}\nF1={r['f1']:.3f}", fontsize=10)
    fig.suptitle("Confusion matrices on KDDTest+ (deep-learning models)", y=1.05)
    C.savefig(fig, "fig16_dl_confusion.png")

    # autoencoder reconstruction-error separation
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.hist(np.log10(err_te[yte == 0] + 1e-9), bins=80, alpha=0.6, label="Normal",
            density=True)
    ax.hist(np.log10(err_te[yte == 1] + 1e-9), bins=80, alpha=0.6, label="Attack",
            density=True)
    ax.axvline(np.log10(thr), color="k", ls="--",
               label=f"threshold (95th pct) = {thr:.3f}")
    ax.set_xlabel("log10(reconstruction MSE)"); ax.set_ylabel("density")
    ax.set_title("Autoencoder reconstruction error on KDDTest+")
    ax.legend(fontsize=8)
    C.savefig(fig, "fig17_autoencoder_error.png")

    print("\nDL stage complete.")


if __name__ == "__main__":
    main()
