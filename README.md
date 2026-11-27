# Comparative Analysis of Traditional and AI-Driven Threat Detection

Capstone project — **AI in Cybersecurity**.

Twelve intrusion detectors are implemented and compared on the **NSL-KDD**
dataset: three traditional (signature / expert-rule), five machine-learning and
four deep-learning. Every number in `report/Capstone_Report.pdf` is produced by
the code in `src/`.

## The headline question

`KDDTest+` contains **17 attack types that never appear in `KDDTrain+`** (3,750
records, 29.2% of all test attacks). Because the official split is never
shuffled, every detector can be scored on *previously unseen threats* — which is
the one axis on which the traditional-vs-AI argument actually turns.

## Layout

```
src/
  common.py               shared loading / preprocessing / metrics (imported by all)
  s01_eda.py              preprocessing report + exploratory data analysis
  s02_feature_selection.py  6 methods: filter / wrapper / embedded
  s03_ml_models.py        5 ML models, subset comparison, tuning, test evaluation
  s04_dl_models.py        MLP, 1D-CNN, LSTM, Autoencoder (Keras)
  s05_baseline_rules.py   signature database + 12 expert rules
  s06_xai.py              SHAP + LIME, global and per-instance
  s07_comparison.py       master comparison table and summary figures
  build_pdf.py            report.md -> PDF via headless Edge/Chrome
data/raw/                 NSL-KDD files (downloaded, see below)
figures/                  all generated plots
results/                  all generated metrics as JSON/CSV
artifacts/                fitted models
report/report.md          the report source
report/Capstone_Report.pdf  the submission
```

## Dataset

**NSL-KDD** — Canadian Institute for Cybersecurity, University of New Brunswick.
<https://www.unb.ca/cic/datasets/nsl.html>

Files used: `KDDTrain+.txt` (125,973 records), `KDDTest+.txt` (22,544 records),
retrieved from the mirror at <https://github.com/defcom17/NSL_KDD>.

```powershell
mkdir data\raw; cd data\raw
curl.exe -LO https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.txt
curl.exe -LO https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest+.txt
```

## Reproducing

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install scikit-learn scipy matplotlib seaborn pandas numpy xgboost imbalanced-learn shap lime tensorflow markdown
```

Then run the stages in order (each writes to `results/` and `figures/`):

```powershell
.venv\Scripts\python.exe src\s01_eda.py
.venv\Scripts\python.exe src\s02_feature_selection.py
.venv\Scripts\python.exe src\s03_ml_models.py
.venv\Scripts\python.exe src\s04_dl_models.py
.venv\Scripts\python.exe src\s05_baseline_rules.py
.venv\Scripts\python.exe src\s06_xai.py
.venv\Scripts\python.exe src\s07_comparison.py
.venv\Scripts\python.exe src\build_pdf.py
```

`s06_xai.py` requires `s03` to have run (it loads the fitted XGBoost model);
`s07` requires everything else. The rest are independent.

Seeds are fixed at 42 for NumPy, scikit-learn, XGBoost and TensorFlow. Note that
the Keras results are reproducible only up to CPU thread-scheduling
non-determinism — expect the DL metrics to move in the fourth decimal place
between runs.

`s03_ml_models.py` caches the feature-subset comparison in
`results/ml_subset_comparison.csv`; delete that file to force the stage to
re-run.

## Runtime

About 45–60 minutes end to end on 8 cores with no GPU. The hyper-parameter
search in `s03` and the four Keras models in `s04` dominate.
