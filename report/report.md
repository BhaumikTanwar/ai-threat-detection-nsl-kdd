<div class="title-page" markdown="1">

# Comparative Analysis of Traditional and AI-Driven Threat Detection Techniques in Cybersecurity

<div class="sub" markdown="1">Capstone Project — AI in Cybersecurity</div>

<div class="team" markdown="1">

**Submitted by**

| Name | Roll Number |
|---|---|
| Bhaumik | 2301730058 |
| Prachi | 2301730028 |
| Aditya Pandey | 2301730041 |
| Sanyogita Sharma | 2301730014 |
| Jagdish Barik | 2301730063 |

</div>

<div class="meta" markdown="1">

**Dataset:** NSL-KDD (KDDTrain+ / KDDTest+)

**Detectors compared:** 3 traditional (signature / rule-based) · 5 machine-learning · 4 deep-learning

**Implementation:** Python 3.14 · scikit-learn 1.9 · XGBoost 3.4 · TensorFlow 2.22 · SHAP 0.54 · LIME

**Date:** 21 November 2026

</div>

<div class="small" markdown="1">
All results in this report were produced by the code in `src/`, executed on the
hardware described in Section 7.1. No number has been copied from literature or
estimated.
</div>

</div>

PLACEHOLDER_TOC

PLACEHOLDER_ABSTRACT

# 1. Introduction and Problem Statement

## 1.1 Context

An intrusion detection system (IDS) sits on a network or host and decides, for
every connection it observes, whether that connection is benign or hostile. For
roughly three decades this decision has been made by *matching*: the connection
is compared against a database of known-bad patterns, and anything that matches
raises an alert. Snort, Suricata and the signature engines inside commercial
antivirus products all work this way. The approach is fast, cheap, exact, and
completely auditable — an analyst can read the rule that fired and see
immediately why the alert exists.

It also has a structural blind spot. A signature can only describe an attack
that someone has already seen, reverse-engineered and written down. Between the
moment a new technique is deployed in the wild and the moment a signature for it
is published and distributed, every signature-based sensor on earth is blind to
it. Polymorphic malware, packed payloads, living-off-the-land techniques and
novel protocol abuse all exploit exactly this gap.

The promise of machine learning is that a model which has learned the
*statistical shape* of hostile behaviour, rather than its exact byte pattern,
should be able to flag a connection it has never seen before because it
*behaves* like an attack. That promise is widely asserted. The purpose of this
project is to measure it.

## 1.2 Problem statement

> Given an identical, realistic dataset of labelled network connections, how do
> traditional signature- and rule-based detectors compare against machine
> learning and deep learning detectors — not only in headline accuracy, but in
> detection of previously unseen attack types, false-alarm rate, missed-attack
> rate, computational cost, and the ability of a human analyst to understand and
> justify a given decision?

The question matters because the trade-off is not one-dimensional. A detector
that catches more attacks but floods a security operations centre (SOC) with
false alarms can be *operationally worse* than a weaker detector with a clean
alert stream, because analysts stop reading the alerts. Equally, a detector
nobody can explain cannot be used to justify blocking a customer's traffic or to
support an incident report. Any honest comparison therefore has to report
several axes at once, which is what this report does.

## 1.3 What makes this evaluation meaningful

The central methodological choice of this project is the use of the **official
NSL-KDD train/test split**, rather than a random split of a single file.

`KDDTest+` was deliberately constructed to contain **17 attack types that appear
nowhere in `KDDTrain+`**. In our data these account for **3,750 of the 12,833
test attacks (29.2%)**. A random shuffle of the two files would destroy this
property and produce the near-perfect, over-optimistic scores frequently
reported for NSL-KDD. By keeping the official split we can measure the one thing
the whole traditional-versus-AI argument turns on: *detection of threats the
detector was never trained on.* Every table in this report that reports a
"unseen attack" column is measuring precisely that.

# 2. Objectives and Scope of the Project

## 2.1 Objectives

1. Characterise traditional threat detection — signature-based, rule-based and
   anomaly-based — and identify its concrete failure modes.
2. Select and justify a public cybersecurity dataset suitable for a controlled
   comparison, and analyse it thoroughly.
3. Clean, encode, scale and explore the data; quantify its class imbalance.
4. Apply six feature-selection techniques spanning filter, wrapper and embedded
   families, and measure what each subset costs in accuracy and saves in time.
5. Implement and tune five supervised machine-learning detectors.
6. Implement four deep-learning architectures, including one that is trained
   **without any attack labels at all**.
7. Implement working traditional baselines on the same data, so the comparison
   rests on measurement rather than on citation.
8. Apply SHAP and LIME to explain both global model behaviour and individual
   alerts, including a missed attack and a false alarm.
9. Compare all twelve detectors on accuracy, precision, recall, F1, FPR, FNR,
   ROC-AUC, per-category detection, novel-threat detection, computational cost
   and interpretability.

## 2.2 Scope and deliberate limitations

**In scope.** Binary detection (normal vs. attack) is the primary task, since it
matches the operational question an IDS actually answers and makes FPR/FNR
directly interpretable. A five-class attack-category model is additionally
trained to expose per-category behaviour (Section 9.6).

**Out of scope, and why.**

* *Raw packet capture.* NSL-KDD provides pre-extracted connection records. Deep
  packet inspection and raw-byte models are a different problem class.
* *Online / streaming learning.* All models here are trained in batch. Concept
  drift is discussed (Section 13.5) but not simulated over time.
* *Adversarial robustness.* Evasion attacks against the ML models are a known and
  serious weakness; they are discussed in Section 13.6 but not implemented.
* *Kernel SVM at full scale.* An RBF-SVM was implemented and timed, but its
  super-linear cost makes a full-dataset fit impractical. Rather than drop it
  silently, Section 9.5 reports the measured scaling curve — that cost *is* a
  finding relevant to the comparison.

# 3. Overview of Traditional and AI-Driven Threat Detection

## 3.1 Signature-based detection

A signature-based detector holds a database of patterns extracted from known
malicious traffic — a byte sequence, a hash, a header combination — and raises an
alert on an exact match. Snort's rule language is the canonical example: a rule
specifies protocol, addresses, ports, and content to match within the payload.

*Strengths.* Near-zero false positives when a signature is specific; constant-time
lookup; trivially explainable (the rule *is* the explanation); no training data,
no model, no drift.

*Weaknesses.* Detects only what has already been catalogued. The database grows
without bound and must be distributed continuously. Trivial mutations —
re-encoding, padding, packing — break an exact match while leaving the attack
fully functional. There is, by construction, **no zero-day coverage**.

## 3.2 Rule-based / heuristic detection

A rule-based detector encodes an expert's description of *behaviour* rather than
of a specific payload: "more than 20 half-open TCP connections to one host within
two seconds" describes a SYN flood regardless of which tool produced it. This
generalises further than a signature because it captures a mechanism.

*Strengths.* Human-readable, auditable, able to catch variants of a known
technique, and able to encode organisation-specific policy.

*Weaknesses.* Every threshold is a hand-tuned compromise, and each one is a
false-positive source when legitimate traffic happens to look similar. Coverage
is bounded by the imagination and time of the analyst writing the rules, and the
rule set becomes a maintenance liability as it grows.

## 3.3 Anomaly-based detection

An anomaly detector builds a statistical profile of *normal* and alerts on
significant deviation. This is the only classical family with genuine zero-day
potential, because it never needs to describe the attack at all.

*Strengths.* Can flag genuinely novel behaviour; needs no attack labels.

*Weaknesses.* "Normal" in a real network is enormous, seasonal and constantly
changing, so false-positive rates are notoriously high; an alert says only
*"this is unusual"*, not *"this is an attack"*, leaving triage entirely to the
analyst; and the baseline can be poisoned if an attacker is present while it is
being learned.

## 3.4 What AI changes, and what it does not

Machine learning generalises the anomaly idea with supervision: instead of
hand-writing thresholds, the model *learns* a decision boundary from labelled
examples, in a space of 100+ interacting features that no analyst could tune by
hand. Deep learning extends this further by learning its own intermediate
representations rather than consuming engineered features.

This addresses the limitations of Sections 3.1–3.3 directly: coverage is learned
rather than enumerated, thresholds are optimised rather than guessed, and
feature interactions are captured automatically. The unsupervised autoencoder
implemented in Section 10.5 is the deep counterpart of Section 3.3 — it learns
"normal" from data and scores deviation — but with a learned, non-linear notion
of normality instead of a hand-chosen statistic.

What AI does **not** change: the model still only knows what its training
distribution taught it; it introduces a false-positive budget that must be
managed; it is opaque without additional tooling; and it adds an entirely new
attack surface (data poisoning, adversarial evasion, model theft). Sections 12
and 13 return to all four points with measurements.

| | Signature | Rule-based | Anomaly | ML | DL |
|---|---|---|---|---|---|
| Needs labelled attacks | Yes (per threat) | No (needs expertise) | No | Yes | Yes (except autoencoder) |
| Zero-day potential | None | Limited | Yes | Partial | Partial–Yes |
| Typical false-alarm rate | Very low | Low–medium | High | Low (tunable) | Low (tunable) |
| Explainability | Total | Total | Low | Medium | Low (needs XAI) |
| Maintenance | Continuous feed | Manual rules | Re-baselining | Retraining | Retraining |
| Compute at inference | Negligible | Negligible | Low | Low | Medium |

# 4. Dataset Description and Justification

## 4.1 Source

**NSL-KDD**, published by the Canadian Institute for Cybersecurity, University
of New Brunswick.

* Official page: <https://www.unb.ca/cic/datasets/nsl.html>
* Files used in this project (`KDDTrain+.txt`, `KDDTest+.txt`, `Field Names.csv`),
  retrieved from the mirrored distribution at
  <https://github.com/defcom17/NSL_KDD>
* Reference paper: Tavallaee, Bagheri, Lu & Ghorbani, *"A Detailed Analysis of
  the KDD CUP 99 Data Set"*, IEEE CISDA 2009.

## 4.2 Why this dataset

Four properties made NSL-KDD the right choice for a *comparative* study, which
is a different requirement from simply wanting a large dataset.

1. **It supports a genuine traditional baseline.** This is the decisive reason.
   NSL-KDD's features are *semantic* — `flag`, `serror_rate`, `num_failed_logins`,
   `root_shell`, `wrong_fragment`. An analyst can write a readable SYN-flood rule
   against them. On a dataset of anonymised PCA components (CICIDS-style
   embeddings, or the credit-card fraud benchmark) a signature or rule baseline
   cannot be expressed at all, and the central comparison of this project would
   be impossible.
2. **It has a built-in unseen-threat test.** The official test file contains 17
   attack types absent from training (Section 1.3). Almost no other public IDS
   dataset ships a split designed to measure zero-day generalisation.
3. **It fixed the known defects of KDD'99.** The original KDD Cup 1999 data
   contained massive duplication, which biased classifiers toward frequent
   attacks and inflated reported accuracy. NSL-KDD removes the redundant
   records — we confirmed this experimentally: **0 duplicate records were found**
   in `KDDTrain+` (Section 5.1). Results on it are therefore comparable across
   the literature.
4. **It is tractable.** 148,517 records across both files fit on a laptop, which
   allows the full factorial experiment this project needs (12 detectors × 8
   feature subsets × hyper-parameter search) rather than a single run.

*Acknowledged limitation.* NSL-KDD derives from 1998 DARPA traffic. The specific
attack signatures are dated and the traffic model does not reflect modern
encrypted, cloud-era networks. This does **not** invalidate the comparison: all
twelve detectors see exactly the same data, so the *relative* findings —
especially the unseen-attack gap — are sound. The absolute accuracies should not
be read as what these methods would achieve on a 2026 network. This is discussed
further in Section 13.4.

## 4.3 Structure

Each record describes one completed TCP/UDP/ICMP connection, summarised as 41
features plus a label and a difficulty score.

| Group | Count | Examples | What it captures |
|---|---|---|---|
| Basic connection | 9 | `duration`, `protocol_type`, `service`, `flag`, `src_bytes`, `dst_bytes`, `land`, `wrong_fragment` | Properties of the connection itself, derived from headers |
| Content | 13 | `hot`, `num_failed_logins`, `logged_in`, `root_shell`, `su_attempted`, `num_shells`, `num_access_files` | Payload-derived indicators of host-level misuse; the only features that can see R2L/U2R |
| Time-based traffic (2-second window) | 9 | `count`, `srv_count`, `serror_rate`, `rerror_rate`, `same_srv_rate`, `diff_srv_rate` | Burst behaviour — how DoS and fast scans reveal themselves |
| Host-based traffic (100-connection window) | 10 | `dst_host_count`, `dst_host_srv_count`, `dst_host_same_srv_rate`, `dst_host_serror_rate` | Slow, low-and-slow scan behaviour that the 2-second window misses |

Three features are symbolic: `protocol_type` (3 values), `flag` (11 TCP connection
states) and `service` (70 destination services). The remaining 38 are numeric.

## 4.4 Threats represented

Attacks fall into four families:

| Category | Mechanism | Train | Test | Example types |
|---|---|---|---|---|
| **DoS** | Exhaust a resource so legitimate users are denied service | 45,927 | 7,458 | `neptune` (SYN flood), `smurf`, `teardrop`, `pod`, `back` |
| **Probe** | Reconnaissance — map hosts, ports and services | 11,656 | 2,421 | `satan`, `ipsweep`, `portsweep`, `nmap` |
| **R2L** | Remote-to-Local: gain local access from a remote machine | 995 | 2,754 | `guess_passwd`, `warezmaster`, `ftp_write`, `phf` |
| **U2R** | User-to-Root: escalate from a local account to root | 52 | 200 | `buffer_overflow`, `rootkit`, `loadmodule`, `perl` |
| Normal | — | 67,343 | 9,711 | — |

**22 distinct attack types occur in training; 37 occur in the test set.**

## 4.5 Class distribution and imbalance

![Binary class distribution](../figures/fig01_binary_balance.png)
<div class="caption">Figure 1 — Binary class distribution. The binary task is close to balanced; the test set is deliberately attack-heavy.</div>

At the binary level the data is nearly balanced — 53.5% normal / 46.5% attack in
training. **This is itself a trap:** it makes raw accuracy look like a reasonable
metric, when at the category level the imbalance is extreme.

![Attack category distribution](../figures/fig02_category_balance.png)
<div class="caption">Figure 2 — Attack-category distribution (log scale). U2R is 1,295× rarer than Normal in training.</div>

| Category | Train records | Imbalance ratio vs. Normal |
|---|---|---|
| Normal | 67,343 | 1.0× |
| DoS | 45,927 | 1.5× |
| Probe | 11,656 | 5.8× |
| R2L | 995 | **67.7×** |
| U2R | 52 | **1,295.1×** |

Fifty-two U2R records is not enough to learn a privilege-escalation detector
from. This single fact explains most of the per-category results in Section 9.6,
and is the clearest example in this project of why accuracy alone is misleading:
a model that never predicts U2R at all loses only 0.04% of training accuracy.

Note also the **distribution shift between train and test**: R2L rises from 0.8%
of training to 12.2% of test, and U2R from 0.04% to 0.9%. The test set is
intentionally weighted toward the hard, rare categories. This is not a flaw; it
is the dataset forcing an honest evaluation.

![Top attacks](../figures/fig03_top_attacks.png)
<div class="caption">Figure 3 — The 15 most frequent attack types in KDDTrain+ (log scale). <code>neptune</code> alone is 70% of all training attacks.</div>

# 5. Data Preprocessing and Exploratory Data Analysis

## 5.1 Preprocessing operations

Every operation below is implemented once in `src/common.py::preprocess()` and
imported by every other script, so no stage can diverge from another.

| # | Operation | Decision and justification | Measured effect |
|---|---|---|---|
| 1 | **Drop `difficulty`** | It is dataset metadata recording how many of the original 21 KDD'99 classifiers got the record right. Keeping it leaks the answer. | 42 → 41 features |
| 2 | **Duplicate removal** | Applied to train only; removing test rows would break comparability with published NSL-KDD results. | **0 removed** — confirms NSL-KDD is already de-duplicated |
| 3 | **Missing values** | Checked across both files. | **0 found** — no imputation needed |
| 4 | **Drop zero-variance columns** | Decided on *training* statistics only, to avoid test leakage. | `num_outbound_cmds` dropped (constant 0 in every record) |
| 5 | **Categorical encoding** | One-hot for `protocol_type`, `flag`, `service`. | 3 columns → 84 columns; **121 features total** |
| 6 | **Feature scaling** | `StandardScaler`, **fitted on train only** and applied to test. | Required by LR, KNN and all neural networks; `src_bytes` spans 0–1.3×10⁹ while rate features span 0–1 |

**On encoding choice.** Label-encoding `service` (70 values) would impose a false
ordering — it would tell the model that `service=40` lies between `service=39`
and `service=41`. One-hot avoids this at the cost of width. Target encoding was
rejected because it uses the labels and would leak into the feature matrix.

**On the one-hot vocabulary.** The encoder is fitted over the union of train and
test *categories* so the two matrices have identical columns. This uses only the
set of service names, never a test label, and is the standard way to avoid a
column-alignment failure when a service appears in only one file.

```python
# src/common.py - the five preprocessing decisions, in order
tr = train.drop(columns=["difficulty"])                 # 1. no leakage column
tr = tr.drop_duplicates(subset=feat_cols + ["label"])   # 2. duplicates
dropped_zv = [c for c in num_cols if Xtr[c].std() == 0] # 4. zero variance (train only)
combined = pd.get_dummies(combined, columns=CATEGORICAL, dtype=np.float64)   # 5.
scaler = StandardScaler().fit(Xtr_v)                    # 6. fitted on TRAIN only
Xtr_v, Xte_v = scaler.transform(Xtr_v), scaler.transform(Xte_v)
```

Final matrices: **train (125,973 × 121)**, **test (22,544 × 121)**.

## 5.2 Feature distributions

![Categorical features by class](../figures/fig04_categorical_by_class.png)
<div class="caption">Figure 4 — Protocol and TCP flag by class (log scale). <code>flag=S0</code> — connection attempted, no reply — is almost exclusively hostile.</div>

The `flag` panel is the single most informative plot in the EDA. `S0` (SYN sent,
nothing back) is overwhelmingly attack traffic: it is the fingerprint of a SYN
flood or a stealth scan. `SF` (normal establish-and-finish) is overwhelmingly
benign. A human could write a usable detector from this one chart — and in
Section 11 we do exactly that, as rule `R01`.

![Numeric distributions](../figures/fig05_numeric_distributions.png)
<div class="caption">Figure 5 — Six numeric features by class (log1p-transformed). Normal traffic shows broad, multi-modal byte-count distributions; attacks concentrate in narrow spikes.</div>

The `src_bytes`/`dst_bytes` panels show why normalisation matters and why tree
models do well here: attack traffic occupies narrow, sharply-defined bands
(a `smurf` flood is always the same payload size), which axis-aligned splits
capture almost perfectly.

## 5.3 Correlation structure

![Correlation heatmap](../figures/fig06_correlation_heatmap.png)
<div class="caption">Figure 6 — Pearson correlation across the 38 original numeric features plus the target. The bright blocks are the redundant counter families.</div>

Two large blocks of near-duplicate features are visible, and they are the
strongest argument for feature selection:

| Feature A | Feature B | &#124;r&#124; |
|---|---|---|
| `num_compromised` | `num_root` | **0.999** |
| `serror_rate` | `srv_serror_rate` | 0.993 |
| `rerror_rate` | `srv_rerror_rate` | 0.989 |
| `srv_serror_rate` | `dst_host_srv_serror_rate` | 0.986 |
| `dst_host_serror_rate` | `dst_host_srv_serror_rate` | 0.985 |
| `dst_host_srv_count` | `dst_host_same_srv_rate` | 0.897 |
| `hot` | `is_guest_login` | 0.860 |

The four `*serror_rate*` variants carry essentially one signal measured four
ways; likewise the `*rerror_rate*` family. Roughly eight of the 38 numeric
features are near-duplicates of another.

![Target correlation](../figures/fig07_target_correlation.png)
<div class="caption">Figure 7 — Top 20 features by linear correlation with the attack label.</div>

The strongest *linear* relationships are `same_srv_rate` (r = −0.752),
`dst_host_srv_count` (−0.723), `dst_host_same_srv_rate` (−0.694) and
`logged_in` (−0.690) on the benign side, against the `serror_rate` family
(r ≈ +0.65) and `count` (+0.576) on the hostile side. The negative signs are
intuitive: a successfully logged-in session serving a consistent service is
normal; a burst of connections with high SYN-error rates is not.

But note the ceiling — **no single feature exceeds |r| = 0.76**. No linear rule
on one variable can separate these classes, which is precisely why the problem
needs either a multi-condition expert rule set or a learned model.

![PCA projection](../figures/fig08_pca.png)
<div class="caption">Figure 8 — PCA projection (6,000 sampled training records). DoS separates cleanly; R2L and U2R sit inside the normal cloud.</div>

The PCA plot forecasts every per-category result that follows. DoS forms its own
distinct lobes. Probe is partially separable. **R2L and U2R are buried inside the
Normal distribution** — they are rare *and* they look like legitimate traffic,
because that is what they are designed to do. A user logging in with a guessed
password produces a connection record that is, at the network level, a normal
login.

# 6. Feature Selection and Feature Engineering

## 6.1 Methods applied

Six techniques spanning all three families were implemented
(`src/s02_feature_selection.py`), each selecting the top **k = 25** of 121
features so the subsets are directly comparable.

| Family | Method | How it ranks | Top features found |
|---|---|---|---|
| **Filter** | Pearson correlation + redundancy cut | Rank by \|r\| with target, then greedily drop any feature with \|r\| > 0.90 against an already-kept feature | `flag_SF`, `same_srv_rate`, `dst_host_srv_count` |
| **Filter** | Chi-Square | χ² statistic between min-max scaled feature and label | `dst_host_srv_serror_rate`, `flag_S0`, `srv_serror_rate` |
| **Filter** | Mutual Information (Information Gain) | Non-parametric MI estimate; captures non-linear dependence | `src_bytes`, `dst_bytes`, `diff_srv_rate` |
| **Wrapper** | RFE | Recursively fit a depth-12 CART and eliminate the weakest 15% each round | `duration`, `src_bytes`, `dst_bytes`, `hot` |
| **Embedded** | L1 logistic regression | \|coefficient\| under an L1 penalty (C = 0.1, liblinear) | `num_root`, `num_compromised`, `srv_serror_rate` |
| **Embedded** | Random Forest importance | Mean Gini impurity decrease over 200 trees | `dst_bytes`, `src_bytes`, `flag_SF`, `same_srv_rate` |

A seventh **consensus** subset was formed from the 19 features chosen by at least
four of the six methods.

> **Note on the L1 result.** At C = 0.1 the L1 penalty drove only 19 of 121
> coefficients to exactly zero, leaving 102 non-zero. Because that is more than
> k = 25, the subset was formed by ranking the surviving coefficients by
> magnitude rather than by taking the sparse support directly. This is reported
> because it matters: L1 on one-hot encoded, standardised data with 121 largely
> informative columns is a much weaker sparsifier than textbook descriptions
> suggest.

![Feature scores](../figures/fig09_feature_scores.png)
<div class="caption">Figure 9 — Top-20 rankings under three different criteria. The three methods disagree substantially, because they measure different things.</div>

## 6.2 The methods disagree — and that is informative

![Selection overlap](../figures/fig10_selection_overlap.png)
<div class="caption">Figure 10 — Pairwise overlap between the six methods (out of 25 features each).</div>

Chi-Square and mutual information — both filters — select markedly different
sets. The reason is structural: **χ² measures deviation from independence and is
dominated by high-cardinality binary indicators** such as `flag_S0`, while
**MI measures shared information on a continuous scale** and promotes
high-entropy numeric features such as `src_bytes` and `dst_bytes`. Neither is
wrong; they answer different questions. The embedded RF importance, which
measures *predictive contribution inside an actual model*, sits between them —
which is why it produces the best-performing subset (Section 6.3).

The 19 **consensus** features are the ones every family agrees on:
`dst_host_srv_serror_rate`, `dst_host_srv_count`, `service_http`,
`dst_host_same_srv_rate`, `service_private`, `count`, `dst_host_count`,
`logged_in`, `same_srv_rate`, `dst_host_diff_srv_rate`,
`dst_host_same_src_port_rate`, `flag_S0`, `srv_serror_rate`, `serror_rate`,
`flag_SF`, `service_domain_u`, `dst_host_rerror_rate`, `service_smtp`,
`dst_bytes`.

## 6.3 Experimental comparison: full set vs. selected subsets

Each of the five ML models was trained on all eight feature sets and scored on
the held-out validation split (25,195 records). **40 model fits in total.**

![Subset comparison](../figures/fig11_subset_comparison.png)
<div class="caption">Figure 11 — Validation F1 for every model × feature-subset combination.</div>

| Subset | Features | Mean val. F1 | Mean val. accuracy | Mean fit time (s) |
|---|---|---|---|---|
| **full** | 121 | **0.9926** | 0.9932 | 1.44 |
| rf_importance | 25 | 0.9906 | 0.9913 | 0.60 |
| rfe | 25 | 0.9904 | 0.9912 | 0.55 |
| l1_logreg | 25 | 0.9892 | 0.9900 | 0.55 |
| mutual_info | 25 | 0.9887 | 0.9895 | 0.60 |
| consensus | 19 | 0.9866 | 0.9876 | 0.45 |
| correlation | 25 | 0.9863 | 0.9874 | 0.52 |
| chi2 | 25 | 0.9859 | 0.9870 | 0.51 |

Per-model F1 (validation):

| Model | full (121) | rf_imp (25) | rfe (25) | l1 (25) | MI (25) | consensus (19) | corr (25) | chi2 (25) |
|---|---|---|---|---|---|---|---|---|
| XGBoost | **0.99923** | 0.99876 | 0.99919 | 0.99723 | 0.99872 | 0.99676 | 0.99347 | 0.99398 |
| RandomForest | **0.99898** | 0.99868 | 0.99893 | 0.99689 | 0.99825 | 0.99641 | 0.99308 | 0.99334 |
| DecisionTree | **0.99829** | 0.99795 | 0.99812 | 0.99527 | 0.99714 | 0.99548 | 0.99111 | 0.99249 |
| KNN | **0.99654** | 0.99301 | 0.99561 | 0.99574 | 0.98961 | 0.99034 | 0.99130 | 0.99127 |
| LogisticRegression | **0.97000** | 0.96454 | 0.96021 | 0.96106 | 0.95956 | 0.95424 | 0.96266 | 0.95840 |

![Subset trade-off](../figures/fig31_subset_tradeoff.png)
<div class="caption">Figure 31 — What each subset costs in accuracy and saves in time.</div>

**Findings.**

1. **The full feature set wins for every one of the five models.** No subset beat
   it. The honest conclusion is that on NSL-KDD, feature selection does not
   improve accuracy — the 121 features are largely informative, tree ensembles
   already ignore what they do not need, and the dataset is large enough
   relative to its width that the curse of dimensionality does not bite.
2. **But the cost/benefit strongly favours selection.** The `rf_importance`
   subset retains **99.80% of the full-set F1 using 20.7% of the features**, and
   cuts mean fit time from 1.44 s to 0.60 s (**2.4× faster**) and mean inference
   time from 1.09 s to 0.56 s (**1.9× faster**). For a sensor processing live
   traffic, halving per-record latency for a 0.002 F1 loss is clearly the right
   trade.
3. **Embedded methods beat filter methods.** `rf_importance` and `rfe` — the two
   methods that evaluate features *inside a model* — rank first and second among
   the subsets. The pure univariate filters (`chi2`, `correlation`) rank last.
   Univariate ranking cannot see that two features are individually weak but
   jointly decisive.
4. **Logistic regression is hurt most by selection** (−0.0055 F1 from full to
   rf_importance, versus −0.0005 for XGBoost). A linear model has no capacity to
   compensate for a removed feature; a boosted ensemble simply re-routes through
   a correlated one.

## 6.4 Feature engineering

Beyond selection, three engineering steps were applied and are worth stating
explicitly, because each was a decision that could have gone otherwise:

* **One-hot expansion** of `service` into 70 indicator columns. This is feature
  engineering, not just encoding — it converts a nominal variable into 70
  independently-weightable binary predicates, and `service_http`,
  `service_private`, `service_smtp` and `service_domain_u` all end up in the
  consensus subset, which is direct evidence the expansion paid for itself.
* **Log transformation for visual analysis** (`log1p` in Figures 3, 5). Applied
  for EDA only, *not* to the model input: tree models are invariant to monotone
  transforms, so applying it would add no information while making SHAP values
  harder for an analyst to read in natural units.
* **Redundancy-aware filtering** in the `correlation` subset, which drops a
  feature whose |r| exceeds 0.90 against one already kept. This is the only one
  of the six methods that explicitly models *inter-feature* redundancy rather
  than ranking each feature alone.

No synthetic ratio or interaction features were constructed. The dataset's
authors already engineered the time-window and host-window aggregates
(`same_srv_rate`, `dst_host_serror_rate`, …) from raw connections, and these are
exactly the interaction terms a practitioner would otherwise build by hand.
Adding further hand-made ratios would have duplicated existing columns — and
Section 6.3 shows that redundancy does not help.

# 7. Experimental Setup and Evaluation Methodology

## 7.1 Environment

| Item | Value |
|---|---|
| CPU | AMD Ryzen 7 5800H — 8 cores / 16 threads |
| RAM | 15.3 GB |
| GPU used | None — all training on CPU |
| OS | Windows 11 (build 10.0.26300) |
| Python | 3.14.6 |
| Core libraries | scikit-learn 1.9.1, XGBoost 3.4.1, TensorFlow 2.22.0, SHAP 0.54.1, LIME 0.2.0.1, pandas 3.0.5, NumPy 2.5.2, imbalanced-learn 0.14.2 |
| Random seed | 42, fixed for NumPy, scikit-learn, XGBoost and TensorFlow |

All timings quoted in this report were measured on this machine with
`time.perf_counter()` around the exact fit/predict call, and are therefore
directly comparable with one another.

## 7.2 Data split strategy

```
KDDTrain+  (125,973)                                 KDDTest+  (22,544)
      |                                                     |
      +-- 80% fitting set   (100,778)  <- model fitting     |
      |                                                     |
      +-- 20% validation    ( 25,195)  <- feature-subset    |
                                          choice, hyper-    |
                                          parameter choice, |
                                          NN early stopping |
                                                            |
      ALL of KDDTrain+ --> refit the chosen configuration -->+
                                                             |
                                                      final metrics
                                                   (touched ONCE per model)
```

Three guarantees follow from this design:

1. **No test leakage.** The scaler, every feature-selection ranking, every
   hyper-parameter and every early-stopping decision is computed from training
   data only. `KDDTest+` is read exactly once per model, after all choices are
   frozen.
2. **Cross-validation where it matters.** Hyper-parameter search uses stratified
   k-fold CV *inside* the fitting set (5-fold for the cheap models, 3-fold for
   RF/KNN/XGBoost), not a single validation pass, so the chosen configuration is
   not an artefact of one split.
3. **The unseen-attack property is preserved.** Because the official split is
   never shuffled, the 3,750 test records belonging to the 17 novel attack types
   remain genuinely unseen.

## 7.3 Metrics, and why accuracy is not enough here

With TP = attacks correctly flagged, FP = benign traffic wrongly flagged,
FN = attacks missed, TN = benign traffic correctly passed:

| Metric | Definition | What it means to a SOC |
|---|---|---|
| Accuracy | (TP+TN)/(TP+TN+FP+FN) | Overall correctness. **Misleading under imbalance.** |
| Precision | TP/(TP+FP) | Of the alerts raised, how many were real. Drives analyst trust. |
| **Recall / Detection Rate** | TP/(TP+FN) | Of the attacks present, how many were caught. Drives breach risk. |
| F1 | harmonic mean of the two | Single balanced figure when both errors matter. |
| **FPR** | FP/(FP+TN) | False-alarm rate. Drives **alert fatigue** and staffing cost. |
| **FNR** | FN/(FN+TP) | Miss rate. Drives **undetected compromise**. |
| ROC-AUC | area under TPR-vs-FPR | Threshold-independent ranking quality. |

**Why high accuracy can be worthless in cybersecurity.** Two concrete
demonstrations from this project:

* *The U2R case.* U2R is 0.04% of training records. A model that classified every
  record as "not U2R" would be **99.96% accurate on that class while catching
  zero privilege-escalation attacks.** Section 9.6 shows the measured per-category
  recall precisely because the aggregate number hides this.
* *The asymmetric-cost case.* The two errors are not interchangeable. A false
  negative means an adversary is operating inside the network undetected —
  potentially for months, with data exfiltration and lateral movement
  compounding. A false positive costs an analyst a few minutes of triage. But FPs
  dominate by sheer volume: at a realistic 10,000,000 benign connections per day,
  an FPR of just **0.5% produces 50,000 false alerts per day** — far beyond any
  team's capacity, and the practical result is that the alert queue is ignored,
  which converts the whole system's output into noise.

This is why every results table in this report carries FPR and FNR as separate
columns rather than folding them into one score, and why Section 12.3 plots the
two against each other.

# 8. Machine Learning Models and Implementation

## 8.1 Why these five algorithms

Five supervised algorithms were implemented (`src/s03_ml_models.py`), chosen so
that the set spans genuinely different inductive biases rather than five
variations on one idea. Each is included for a specific reason relevant to the
comparison.

| Model | Inductive bias | Why it is in this study |
|---|---|---|
| **Logistic Regression** | Linear decision boundary in the 121-dim space | The *interpretable* ML baseline. Its coefficients are directly readable, so it is the fairest ML counterpart to a rule set. Its performance gap also quantifies how much of this problem is genuinely non-linear. |
| **Decision Tree** | Axis-aligned recursive partitioning | The bridge between the two paradigms: a fitted tree **is** a rule set, automatically induced instead of hand-written. Directly comparable to Section 11's rules. |
| **K-Nearest Neighbours** | Non-parametric, local, instance-based | The ML analogue of signature matching — it classifies by similarity to stored examples. Its behaviour on *unseen* attack types is therefore especially diagnostic. |
| **Random Forest** | Bagged ensemble of decorrelated trees | The standard strong baseline for tabular data; variance reduction over a single tree. |
| **XGBoost** | Gradient-boosted trees with regularisation | Typically state of the art on tabular problems; sequential error-correction rather than averaging. |

**Why no kernel SVM in the main comparison.** An RBF-SVM was implemented, but
kernel SVM training is O(n²)–O(n³) in the number of samples and its prediction
cost grows with the number of support vectors. Rather than assert that it is
impractical at 125,973 records, Section 8.6 *measures* the scaling curve on
subsamples and reports the result — computational requirements being one of the
axes the comparison is required to cover.

## 8.2 Implementation and protocol

Each model was first trained on all eight feature sets (Section 6.3), then
hyper-parameter tuned on its best subset, then **refitted on the whole of
`KDDTrain+`** and evaluated once on `KDDTest+`.

```python
# src/s03_ml_models.py - refit on all of KDDTrain+, then touch the test set once
est.fit(Xtr_all[:, ix], ytr_all)
pred  = est.predict(Xte[:, ix])
score = est.predict_proba(Xte[:, ix])[:, 1]
m = C.evaluate(yte, pred, score)        # accuracy, P, R, F1, FPR, FNR, ROC-AUC

# recall restricted to the 17 attack types absent from training
unseen_recall = float((pred[is_unseen] == 1).mean())
```

All five models selected the **full 121-feature set** as their best subset
(Section 6.3), so the tuning and final evaluation below use it.

## 8.3 Results on KDDTest+

All five tuned models, refitted on the full 125,973-record training set and
evaluated once on the official test file:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FPR | FNR |
|---|---|---|---|---|---|---|---|
| **Decision Tree** | **0.8117** | 0.9665 | **0.6932** | **0.8074** | 0.8309 | 0.0317 | **0.3068** |
| KNN (k=1) | 0.7940 | 0.9598 | 0.6660 | 0.7864 | 0.8146 | 0.0369 | 0.3340 |
| XGBoost | 0.7914 | 0.9678 | 0.6554 | 0.7815 | **0.9648** | 0.0288 | 0.3446 |
| Random Forest | 0.7881 | **0.9691** | 0.6485 | 0.7770 | 0.9607 | **0.0273** | 0.3515 |
| Logistic Regression | 0.7546 | 0.9169 | 0.6256 | 0.7437 | 0.7765 | 0.0750 | 0.3744 |

Confusion matrices (Normal = 9,711, Attack = 12,833):

| Model | TN | FP | FN | TP |
|---|---|---|---|---|
| Decision Tree | 9,403 | 308 | 3,937 | 8,896 |
| KNN | 9,353 | 358 | 4,286 | 8,547 |
| XGBoost | 9,431 | 280 | 4,422 | 8,411 |
| Random Forest | 9,446 | 265 | 4,511 | 8,322 |
| Logistic Regression | 8,983 | 728 | 4,805 | 8,028 |

![ML confusion matrices](../figures/fig12_ml_confusion.png)
<div class="caption">Figure 12 — Confusion matrices for the five tuned ML models on KDDTest+.</div>

![ML ROC curves](../figures/fig13_ml_roc.png)
<div class="caption">Figure 13 — ROC curves on KDDTest+. Note how far the ensembles' AUC (0.96) outruns their F1 at the default 0.5 threshold.</div>

<div class="keyfinding" markdown="1">
**The headline result is not the one the literature usually reports.** Every
model achieves 0.97–0.999 F1 in cross-validation on the training distribution,
but **0.74–0.81 on the official test set**. The best ML model reaches F1 =
0.8074 — against **0.7945 for the hand-written signature + rule baseline of
Section 11.** Tuned XGBoost (0.7815) is *beaten* by twelve hand-written rules
plus a signature table.
</div>

## 8.4 The cross-validation / test gap, and what causes it

| Model | CV F1 (within training) | Test F1 | Drop |
|---|---|---|---|
| XGBoost | 0.99887 | 0.7815 | **−0.217** |
| Random Forest | 0.99875 | 0.7770 | **−0.222** |
| Decision Tree | 0.99805 | 0.8074 | −0.191 |
| KNN | 0.99487 | 0.7864 | −0.208 |
| Logistic Regression | 0.97357 | 0.7437 | −0.230 |

A 0.2 F1 collapse is not an implementation error — it is the dataset doing
exactly what it was designed to do. Three distinct mechanisms contribute, and
the measurements let us separate them.

**1. Novel attack types (the largest factor).** 29.2% of test attacks are types
absent from training. Measured recall on those records:

| Model | Recall, known types | Recall, **unseen** types |
|---|---|---|
| KNN | — | **0.4827** |
| Decision Tree | — | 0.4360 |
| Logistic Regression | — | 0.4091 |
| XGBoost | — | 0.3597 |
| Random Forest | — | 0.3496 |
| *Signature + Rules (Section 11)* | *0.7624* | ***0.5747*** |

<div class="warn" markdown="1">
**Every supervised ML model detects fewer novel attacks than the hand-written
baseline does.** The most accurate overall model (Decision Tree, 0.436) and the
most powerful one (XGBoost, 0.360) both fall well below the rule set's 0.575.
This directly contradicts the common claim that ML "generalises to zero-days";
on this benchmark, supervised learning generalises to *new instances of known
attack classes*, not to new attack classes.
</div>

The ordering inside the ML column is itself informative. **The two strongest
in-distribution models — XGBoost and Random Forest — are the two *worst* on
unseen attacks.** The capacity that lets a boosted ensemble reach 0.9989 CV F1
is capacity spent carving a tight boundary around the 22 attack types it was
shown. Logistic regression, which cannot carve a tight boundary, transfers
slightly better. This is the bias-variance trade-off expressing itself as a
security property.

**2. Distribution shift between the files.** R2L rises from 0.8% of training to
12.2% of test, U2R from 0.04% to 0.9% (Section 4.5). The test set is deliberately
weighted toward exactly the categories the models have least evidence for.

**3. A threshold that no longer fits.** XGBoost scores **ROC-AUC = 0.9648** while
achieving only F1 = 0.7815 at the default 0.5 cut-off. A 0.96 AUC means the
model *ranks* attacks above normal traffic very well; the F1 says the fixed
threshold sits in the wrong place for the shifted test distribution. The
information is largely present in the model — it is the decision rule that is
mis-calibrated. This is an actionable finding, and Section 15.2 returns to it as
the single highest-value improvement available.

Note the signature of this failure in the confusion matrices: precision stays
high (0.92–0.97) while recall falls to 0.63–0.69. The models are not confused;
they are **conservative**. They pass unfamiliar traffic as benign rather than
flagging it — the worst possible failure direction for an IDS.

## 8.5 Detection by attack category

| Model | DoS | Probe | R2L | U2R |
|---|---|---|---|---|
| Decision Tree | 0.8315 | 0.8063 | **0.2219** | **0.6600** |
| KNN | 0.8387 | **0.8596** | 0.0639 | 0.1750 |
| XGBoost | **0.8528** | 0.7493 | 0.0788 | 0.1000 |
| Random Forest | 0.8388 | 0.7695 | 0.0646 | 0.1250 |
| Logistic Regression | 0.8209 | 0.7658 | 0.0127 | 0.0850 |
| *Rule-based (Section 11)* | *0.7596* | *0.7493* | *0.1801* | ***0.6800*** |

Two findings stand out.

**R2L detection is a near-total failure across every ML model** — between 1.3%
and 22.2%. With 995 training examples against 2,754 test examples of mostly
novel types (`snmpguess`, `sendmail`, `xlock`, `named`), and with records that
look like legitimate logins at the network level (Figure 8), there is simply not
enough signal. The expert rules, encoding *a priori* knowledge rather than
learning from 995 examples, do better than three of the five ML models.

**U2R is where hand-written rules win outright.** The expert rules detect 68% of
privilege-escalation attacks; XGBoost detects 10%. The reason is that `R09` and
`R10` encode *what privilege escalation is* — a root shell was obtained, `su` was
attempted, a shell was spawned — while the ML models have **52 training examples**
to induce the same concept from, and correctly learn that predicting "not U2R"
is almost always right. The Decision Tree is the exception at 0.66, because an
unpruned tree will happily build a deep branch for 52 records where a
regularised ensemble averages them away.

<div class="keyfinding" markdown="1">
**Domain knowledge beats data when the data is absent.** This is the clearest
practical lesson in the project: for rare-but-critical attack classes, an expert
rule is not a legacy artefact to be replaced — it is the only thing that works.
</div>

## 8.6 Kernel SVM: measured scalability

Rather than excluding SVM by assertion, an RBF-SVM was fitted on stratified
subsamples and timed.

| Training rows | Fit time | Predict time (22,544 rows) | Support vectors | Accuracy | F1 |
|---|---|---|---|---|---|
| 5,000 | 0.5 s | 3.3 s | 576 | 0.7849 | 0.7825 |
| 10,000 | 1.8 s | 4.6 s | 893 | 0.7606 | 0.7513 |
| 20,000 | 5.9 s | 8.2 s | 1,477 | 0.7816 | 0.7781 |
| 40,000 | **24.0 s** | 12.4 s | 2,327 | 0.7858 | 0.7834 |

![SVM scaling](../figures/fig30_svm_scaling.png)
<div class="caption">Figure 30 — Kernel SVM cost grows super-linearly while accuracy stays flat.</div>

**Eight times the data costs 48 times the training time** (0.5 s → 24.0 s) — a
clean empirical confirmation of the O(n²)–O(n³) complexity of kernel SVM
training. Extrapolating the fitted quadratic to the full 125,973 records gives
roughly 4 minutes for a *single* fit, and a grid search of 25 candidates × 3
folds would therefore take around 5 hours, versus 144 seconds for the same
search with XGBoost.

And the return on that cost is **nothing**: accuracy is flat at ≈0.78 across an
eight-fold increase in training data, and the 40,000-row SVM (F1 = 0.7834) lands
between Random Forest (0.7770) and XGBoost (0.7815). Prediction is also
expensive and *grows with the data*, because the decision function must evaluate
the kernel against every support vector — 2,327 of them at 40k rows, and rising.

This is a finding, not an omission: kernel SVM is the wrong tool for a
high-volume IDS, and the measurement shows exactly why.

## 8.7 Computational cost and model size

| Model | Train time | Inference | Model size | Note |
|---|---|---|---|---|
| Logistic Regression | 4.1 s | **0.8 µs/record** | **4.8 KB** | 122 floats |
| Decision Tree | 3.7 s | 1.0 µs/record | 40.3 KB | |
| XGBoost | 5.0 s | 2.5 µs/record | 523 KB | 400 trees |
| Random Forest | 22.2 s | 10.0 µs/record | 15.2 MB | 300 deep trees |
| **KNN (k=1)** | **0.15 s** | **3,630.9 µs/record** | **120.1 MB** | stores all training data |

KNN is the outlier and deserves comment, because it is the ML algorithm closest
in spirit to signature matching. Its "training" is free — it just stores the
data — but it pays for that at every single prediction, and the bill is
enormous: **3.6 milliseconds per record, 1,452× slower than XGBoost**, with a
120 MB model that must be held in memory and grows without bound as new traffic
is added. At a modest 10,000 connections/second, KNN would need 36 CPU-seconds
per second of traffic.

This mirrors the signature-database problem exactly (Section 3.1): lazy
"learning" by storing examples pushes all cost to inference time and all growth
into the model. Logistic regression, at 4.8 KB and 0.8 µs, is six orders of
magnitude smaller for 0.04 less F1.

# 9. Deep Learning Models and Implementation

## 9.1 Architecture choices and justification

Four architectures were implemented in Keras (`src/s04_dl_models.py`). Each is
justified by a specific property of NSL-KDD rather than selected by default.

### 9.1.1 ANN / MLP — the architecture the data actually calls for

NSL-KDD records are **independent, fixed-length tabular vectors**. There is no
spatial grid and no temporal order *within* a record. A fully-connected network
is therefore the architecturally honest choice: it makes no false assumption
about structure, and its hidden layers learn the feature interactions that
logistic regression cannot represent.

Configuration (selected by the search in Section 10.2): dense layers with ReLU,
each followed by batch normalisation and dropout, and a sigmoid output.
Batch normalisation is included because the inputs, although standardised, pass
through layers whose activation statistics shift during training; dropout
addresses the fact that 121 features over 100,778 rows gives the network ample
room to memorise.

### 9.1.2 1D-CNN — testing a locality assumption

The 121-dimensional vector is treated as a one-dimensional signal and scanned
with convolution kernels. This is a **deliberate test of a hypothesis**, not a
default choice: NSL-KDD's columns are not arbitrarily ordered — the dataset
authors grouped related counters adjacently, so the four `*serror_rate*`
variants, the `*rerror_rate*` family and the `dst_host_*` block each occupy
contiguous positions. A convolution with a width-5 kernel can therefore pool a
whole counter family into one feature map, with far fewer parameters than a
dense layer.

Architecture: Conv1D(64, k=5) → BatchNorm → MaxPool → Conv1D(128, k=3) →
BatchNorm → MaxPool → GlobalAveragePooling → Dense(64) → Dropout(0.3) →
sigmoid.

### 9.1.3 LSTM — testing a sequence assumption

The same vector is read as a 121-step sequence by a stacked LSTM
(64 units → 32 units). LSTMs are the standard choice for *session* or *flow
sequence* modelling, and are very widely applied to NSL-KDD in the literature.

The architecture is included here specifically to test whether that is justified
*for this data representation*. Each NSL-KDD record is already an aggregate
summary of a completed connection; there is no genuine temporal axis left inside
it. If the LSTM does not outperform the MLP, that is a meaningful negative
result about a common practice — and Section 9.4 reports what was measured.

### 9.1.4 Autoencoder — unsupervised anomaly detection

This is the most important deep model in the study, because it is the only
detector of any kind here that **never sees an attack label during training**.

A symmetric network (121 → 64 → 32 → **16** → 32 → 64 → 121) is trained with
MSE loss to reconstruct its input, using **only normal traffic** from the fitting
split. The 16-unit bottleneck forces it to learn a compressed representation of
what benign traffic looks like. At inference, reconstruction error is the
anomaly score: traffic resembling the learned normal manifold reconstructs well;
anything else does not.

```python
Xn = Xfit[yfit == 0]                 # normal traffic ONLY - no attack labels
ae.fit(Xn, Xn, validation_data=(Xn_val, Xn_val), ...)

err_val_norm = recon_err(Xn_val)
thr = np.percentile(err_val_norm, 95)    # threshold from NORMAL traffic alone
pred = (recon_err(Xte) > thr).astype(int)
```

**The threshold is chosen without any attack data**: the 95th percentile of
reconstruction error on held-out *normal* validation traffic, i.e. an explicitly
accepted ~5% false-positive budget. This is exactly how an anomaly detector is
calibrated in a real deployment, where the defender has abundant normal traffic
and no labelled attacks. It makes the autoencoder the deep-learning counterpart
of the classical anomaly detection described in Section 3.3, and the fairest
test in this project of pure novel-threat detection.

## 9.2 Common training configuration

| Setting | Value | Justification |
|---|---|---|
| Loss | Binary cross-entropy (MSE for the autoencoder) | Standard for calibrated binary probability output |
| Optimiser | Adam, lr = 1×10⁻³ | Adaptive per-parameter rates; converges without manual lr schedules |
| Batch size | 512 | Large enough for stable batch-norm statistics, small enough for useful gradient noise |
| Max epochs | 40 (20 for LSTM) | With early stopping, the cap is rarely reached |
| Early stopping | `val_loss`, patience 5, restore best weights | Prevents overfitting; the restored weights are the best seen, not the last |
| LR reduction | ×0.5 on plateau, patience 3, floor 1×10⁻⁵ | Lets the model refine once it stops improving |
| Validation data | The 25,195-record split from `KDDTrain+` | **Never the test set** — no early-stopping decision touches `KDDTest+` |

**Feature set.** Deep models use all 121 features rather than a selected subset.
This is a deliberate design contrast: representation learning is the main thing
deep networks offer over classical ML, so constraining them to a hand-chosen
subset would remove the very capability under test. The comparison in Section 13
therefore contrasts *selected features + classical model* against *all features +
learned representation*.

PLACEHOLDER_DL_RESULTS

# 10. Hyperparameter Tuning and Optimization

## 10.1 Machine-learning hyper-parameter search

Each model was tuned with stratified k-fold cross-validation **inside the
fitting split**, optimising F1. Grid search was used where the space is small
enough to enumerate; randomised search for XGBoost, whose 7-dimensional space
has 864 combinations.

| Model | Strategy | Candidates | Folds | Total fits | Rows | Best CV F1 | Search time |
|---|---|---|---|---|---|---|---|
| Logistic Regression | Grid | 12 | 5 | 60 | 100,778 | 0.97357 | 102 s |
| Decision Tree | Grid | 48 | 5 | 240 | 100,778 | 0.99805 | 70 s |
| KNN | Grid | 20 | 3 | 60 | **25,000** | 0.99487 | 50 s |
| Random Forest | Grid | 32 | 3 | 96 | 100,778 | 0.99875 | **657 s** |
| XGBoost | **Randomised** (25 draws) | 25 | 3 | 75 | 100,778 | **0.99887** | 144 s |

**531 model fits in total.**

Two choices need justification. **KNN was tuned on a 25,000-row stratified
subsample** because k-fold CV for a lazy learner is O(n²) in the fold size — the
full-data search was measured to be prohibitive, and the chosen k transfers
because the optimum (k=1) is driven by the local density of the manifold, not by
sample count. **Random Forest and XGBoost used 3 folds instead of 5** to keep the
search within budget; with ~100k rows per fold the variance of a 3-fold estimate
is already small.

### Selected hyper-parameters

| Model | Best configuration |
|---|---|
| Logistic Regression | `C=10.0`, `l1_ratio=0.0` (L2), `solver=lbfgs`, `class_weight='balanced'` |
| Decision Tree | `criterion='gini'`, `max_depth=None`, `min_samples_leaf=1`, `class_weight=None` |
| KNN | `n_neighbors=1`, `weights='uniform'`, `p=1` (Manhattan) |
| Random Forest | `n_estimators=300`, `max_depth=None`, `max_features=0.3`, `min_samples_leaf=1`, `class_weight=None` |
| XGBoost | `n_estimators=400`, `max_depth=4`, `learning_rate=0.3`, `subsample=1.0`, `colsample_bytree=0.8`, `min_child_weight=1`, `reg_lambda=1.0` |

Three of these are revealing:

* **`k=1` for KNN.** The search chose the least-smoothed possible setting —
  classify by the single nearest neighbour. This says the classes form tight,
  well-separated clusters in the training distribution, and it makes KNN an
  almost literal signature matcher: "has something nearly identical to this been
  seen before?"
* **Unlimited depth with `min_samples_leaf=1` for both tree models.** The search
  selected *no regularisation at all*. Within the training distribution, memorising
  is the optimal strategy — which is precisely the behaviour that then fails to
  transfer (Section 8.4).
* **`class_weight=None` wins for the tree models but `'balanced'` wins for
  logistic regression.** At the binary level the data is 53/47, so reweighting
  mostly adds noise for a flexible model; the linear model, which is
  capacity-limited, benefits from the shifted decision boundary.

## 10.2 Did tuning actually help?

Each tuned model is compared against its untuned reference configuration,
**both refitted on the full training set and scored on `KDDTest+`**:

| Model | Untuned test F1 | Tuned test F1 | Change |
|---|---|---|---|
| KNN | 0.76345 | 0.78640 | **+0.0230** |
| Random Forest | 0.76177 | 0.77700 | **+0.0152** |
| Logistic Regression | 0.74232 | 0.74370 | +0.0014 |
| Decision Tree | 0.80737 | 0.80740 | +0.0000 |
| **XGBoost** | **0.79228** | 0.78150 | **−0.0108** |

<div class="warn" markdown="1">
**Tuning XGBoost made it measurably worse on the test set**, despite raising its
cross-validation F1 to the highest of any model (0.99887). The search optimised
for the training distribution, and under distribution shift that optimisation
transferred negatively.
</div>

This is an uncomfortable result and it is reported rather than hidden, because
it carries a real methodological lesson: **cross-validation inside a single
distribution is not a reliable guide to deployment performance when the
deployment distribution differs.** The models that gained most from tuning (KNN
+0.023, RF +0.015) gained because their defaults were genuinely poor, not
because the search found a more generalisable configuration. For an IDS, a
validation set containing *held-out attack families* would be a far better
selection criterion than random k-fold — a point developed in Section 15.2.

## 10.3 Deep-learning hyper-parameter search

Keras models were tuned with a manual grid on the validation split (scikit-learn's
`GridSearchCV` does not apply directly to Keras 3 models). Six configurations
varied width, depth, dropout and optimiser:

| Hidden layers | Dropout | Optimiser | LR | Val F1 | Val loss | Time |
|---|---|---|---|---|---|---|
| **(256, 128, 64)** | **0.3** | **Adam** | **1e-3** | **0.99534** | **0.01219** | 56 s |
| (64, 32) | 0.2 | Adam | 1e-3 | 0.99531 | 0.01256 | 38 s |
| (128, 64, 32) | 0.3 | Adam | 1e-3 | 0.99487 | 0.01369 | 46 s |
| (128, 64, 32) | 0.3 | RMSprop | 1e-3 | 0.99483 | 0.01497 | 56 s |
| (128, 64, 32) | 0.5 | Adam | 1e-3 | 0.99411 | 0.01656 | 47 s |
| (128, 64, 32) | 0.3 | SGD | 1e-2 | 0.99105 | 0.02037 | 45 s |

**The spread across all six configurations is 0.0043 F1.** Architecture choice
barely matters on this problem — a 2-layer, 26k-parameter network is within
0.00003 F1 of a 3-layer, 256-wide one. Two secondary observations:

* **Adam > RMSprop > SGD**, consistently. SGD with momentum at lr = 0.01 is the
  only configuration that is clearly worse (−0.0043), and it had not fully
  converged at the epoch cap.
* **Dropout 0.5 is worse than 0.3** (−0.0012). At 100,778 rows over 121
  features the network is not starved for data, so heavy regularisation removes
  capacity without buying generalisation.

Beyond this grid, the training regime itself does the real optimisation work:
early stopping on validation loss with best-weight restore, and learning-rate
halving on plateau. These are applied to all four architectures.

PLACEHOLDER_DL_TUNING

# 11. Traditional Detection Baselines (Implemented)

The guidelines require that, where feasible, a signature- or rule-based baseline
be implemented on the same dataset. Both were, in `src/s05_baseline_rules.py`,
so that the comparison in Section 13 rests on measurement rather than citation.
Both operate on the **original, unscaled, un-encoded features** — being readable
by a human is the entire point of these methods.

## 11.1 Baseline A — signature-based detection

Signature matching is modelled faithfully: build a database of patterns from
known attacks, then flag exact matches.

Each connection is reduced to a **fingerprint**:

```
protocol | service | flag | log4(src_bytes) | log4(dst_bytes)
         | serror_rate>0.5 | rerror_rate>0.5 | same_srv_rate>0.5 | logged_in
```

Byte counts are logarithmically binned (base 4) so that a signature tolerates
minor payload variation, exactly as a real signature tolerates whitespace. The
database is built from `KDDTrain+`:

* 567 distinct fingerprints appear on attack traffic
* 573 appear on normal traffic
* **64 appear on both and are discarded as ambiguous** — this is the real-world
  rule that a signature causing false positives gets withdrawn
* **503 unambiguous attack signatures** form the final database

A test record is flagged iff its fingerprint is in that set.

```python
def signature_detector(train, test):
    fp_tr = fingerprint(train)
    attack_fps = set(fp_tr[train.target == 1])
    normal_fps = set(fp_tr[train.target == 0])
    clean = attack_fps - normal_fps        # withdraw ambiguous signatures
    return fp_tr.isin(clean).astype(int), fingerprint(test).isin(clean).astype(int)
```

### The result is the classic signature-detector profile

| | On KDDTrain+ (known threats) | On KDDTest+ (includes novel threats) |
|---|---|---|
| Accuracy | 0.9716 | **0.7092** |
| Precision | **1.0000** | 0.8980 |
| Recall | 0.9391 | **0.5518** |
| F1 | 0.9686 | 0.6836 |
| FPR | **0.0000** | 0.0828 |
| FNR | 0.0609 | 0.4482 |

On the threats it was built from, the signature database achieves **perfect
precision — zero false positives on 67,343 benign records** — and catches 93.9%
of attacks. This is exactly why signature detection has dominated the industry
for thirty years: when it fires, it is right.

On the test set, recall collapses to 0.5518. The breakdown shows precisely where:

<div class="warn" markdown="1">
**Recall on attack types seen in training: 0.6980.
Recall on the 17 attack types NOT seen in training: 0.1976.**

Four out of five novel attacks walk straight through. This is the zero-day blind
spot, measured rather than asserted.
</div>

## 11.2 Baseline B — expert rule-based detection

Twelve rules were hand-written from domain knowledge of the attack taxonomy.
**No threshold was fitted to the data** — each encodes a published description of
an attack mechanism. The full rule set is documented here because the guidelines
require the baseline's decision logic to be explicit.

| Rule | Logic | Targets |
|---|---|---|
| R01-syn-flood | `flag ∈ {S0,S1,S2,S3}` ∧ `serror_rate > 0.8` ∧ `count ≥ 20` | neptune / SYN flood |
| R02-icmp-flood | `protocol = icmp` ∧ `service = ecr_i` ∧ `src_bytes ≥ 1000` ∧ `count ≥ 100` | smurf |
| R03-malformed-fragment | `wrong_fragment > 0` | teardrop, ping-of-death |
| R04-land | `land = 1` | LAND |
| R05-port-sweep | `dst_host_diff_srv_rate > 0.7` ∧ `dst_host_srv_count < 5` | satan, portsweep, nmap |
| R06-rejected-scan | `flag ∈ {REJ,RSTO,RSTOS0,RSTR}` ∧ `rerror_rate > 0.8` | rejected-connection sweeps |
| R07-service-sweep | `srv_diff_host_rate > 0.7` ∧ `srv_count ≥ 5` | ipsweep |
| R08-brute-force-login | `num_failed_logins ≥ 1` | guess_passwd |
| R09-privilege-escalation | `root_shell = 1` ∨ `su_attempted > 0` | buffer_overflow, rootkit |
| R10-shell-spawn | `num_shells > 0` ∨ `num_root > 5` | U2R follow-up activity |
| R11-suspicious-file-activity | `num_file_creations > 2` ∨ `num_access_files > 2` | warezmaster, multihop |
| R12-guest-and-hot | `is_guest_login = 1` ∧ `hot > 2` | warezclient, anonymous FTP abuse |

A connection is flagged if **any** rule fires (logical OR), which is how a Snort
rule set actually behaves.

![Rule firings](../figures/fig18_rule_firings.png)
<div class="caption">Figure 18 — What each rule fires on in KDDTest+ (symlog scale). Green = true positives, red = false positives.</div>

### Per-rule behaviour on KDDTest+

| Rule | Records fired | Precision | Share of all test attacks caught |
|---|---|---|---|
| R06-rejected-scan | 5,032 | 0.9843 | **38.6%** |
| R01-syn-flood | 1,595 | **1.0000** | 12.4% |
| R05-port-sweep | 1,001 | 0.9491 | 7.4% |
| R07-service-sweep | 548 | 0.9489 | 4.1% |
| R08-brute-force-login | 478 | 0.9895 | 3.7% |
| R02-icmp-flood | 433 | **1.0000** | 3.4% |
| R03-malformed-fragment | 100 | 0.4800 | 0.4% |
| R09-privilege-escalation | 56 | 0.6607 | 0.3% |
| R12-guest-and-hot | 42 | **0.0000** | 0.0% |
| R10-shell-spawn | 29 | 0.8621 | 0.2% |
| R11-suspicious-file-activity | 17 | 0.8824 | 0.1% |
| R04-land | 7 | **1.0000** | 0.1% |

This table is the clearest statement of the rule-based trade-off in the whole
project. **Nine of twelve rules exceed 0.86 precision; three exceed 0.98; three
are perfect.** When an expert rule fires, it is almost always right. But the
coverage is brutally uneven: the top two rules account for 51% of everything
caught, and the long tail of host-level rules (R09–R12) catches 0.6% of attacks
between them.

Two rules are worth examining because they *failed*:

* **R12 (`is_guest_login ∧ hot > 2`) achieved zero precision** — all 42 firings
  were false alarms. The rule is a reasonable description of `warezclient`
  behaviour and works acceptably on training data, but in the test set
  legitimate anonymous-FTP sessions with several "hot" indicators are common.
  This is a textbook hand-tuned threshold that does not transfer, and it is left
  in the report rather than quietly deleted because it is exactly the
  maintenance failure mode described in Section 3.2.
* **R03 (`wrong_fragment > 0`) dropped to 0.48 precision** — in `KDDTest+`
  fragmented traffic is roughly half benign. A heuristic that was almost perfect
  on 1998 traffic is a coin-flip on a shifted distribution.

### Rule-based results

| | KDDTrain+ | KDDTest+ |
|---|---|---|
| Accuracy | 0.9070 | **0.7791** |
| Precision | 0.9126 | **0.9693** |
| Recall | 0.8850 | 0.6320 |
| F1 | 0.8986 | 0.7652 |
| FPR | 0.0738 | **0.0265** |
| FNR | 0.1150 | 0.3680 |
| Recall, known attack types | — | 0.7057 |
| Recall, **unseen** attack types | — | **0.4536** |

The rules generalise **more than twice as well as the signatures** on novel
attacks (0.4536 vs 0.1976), with a *lower* false-positive rate (0.0265 vs
0.0828). This confirms the theoretical claim of Section 3.2 experimentally:
encoding a *mechanism* ("a burst of half-open connections") generalises to new
tools implementing that mechanism, whereas encoding a *pattern* does not.

## 11.3 Baseline C — the combined traditional IDS

A real deployment runs both. Taking the logical OR:

| Metric | Signature | Rules | **Signature + Rules** |
|---|---|---|---|
| Accuracy | 0.7092 | 0.7791 | **0.7916** |
| Precision | 0.8980 | **0.9693** | 0.9057 |
| Recall | 0.5518 | 0.6320 | **0.7076** |
| F1 | 0.6836 | 0.7652 | **0.7945** |
| FPR | 0.0828 | **0.0265** | 0.0973 |
| FNR | 0.4482 | 0.3680 | **0.2924** |
| Recall on unseen types | 0.1976 | 0.4536 | **0.5747** |
| Inference cost | 2.7 s to build | **2.9 µs/record** | — |

![Baseline confusion matrices](../figures/fig19_baseline_confusion.png)
<div class="caption">Figure 19 — Confusion matrices for the three traditional detectors on KDDTest+.</div>

![Known vs unseen](../figures/fig20_known_vs_unseen.png)
<div class="caption">Figure 20 — The central weakness of traditional detection, measured: every method is far weaker on attack types it was not built for.</div>

The union is the best traditional configuration, reaching F1 = 0.7945 — but note
the cost: combining them **raises FPR from 0.0265 to 0.0973**, nearly quadrupling
the false alarms relative to rules alone. Union-of-detectors buys recall with
precision. Even so, **29.2% of test attacks are still missed**, and the rule set
caught fewer than six in ten novel attacks.

This is the benchmark the AI models must beat, and Section 13 shows by how much.

# 12. Explainable AI Implementation and Results

Two XAI techniques were applied to the tuned XGBoost model
(`src/s06_xai.py`). XGBoost was chosen as the subject because it is the model
with the strongest ranking performance (ROC-AUC 0.9648) and is representative
of the opaque, high-capacity models an analyst would actually be asked to trust.

| Technique | Type | Guarantee | Cost measured |
|---|---|---|---|
| **SHAP** (TreeExplainer) | Game-theoretic, globally consistent | Exact Shapley values for tree ensembles, in polynomial time | **0.8 s** for 3,000 records × 121 features |
| **LIME** (LimeTabularExplainer) | Local surrogate | Fits an interpretable linear model in a neighbourhood of the instance | **7.7 s** for 4 instances × 5,000 perturbations |

Applying both to the same model and the same instances is deliberate: agreement
between a game-theoretic method and a surrogate method is what would give an
analyst grounds to trust an explanation. Section 12.4 reports what actually
happened when they were compared.

## 12.1 Global explanation — what the model learned

![SHAP summary](../figures/fig21_shap_summary.png)
<div class="caption">Figure 21 — SHAP summary. Each point is one record; horizontal position is that feature's contribution to the attack score; colour is the feature's value.</div>

![SHAP bar](../figures/fig22_shap_bar.png)
<div class="caption">Figure 22 — Global feature importance by mean |SHAP value|.</div>

| Rank | Feature | Mean \|SHAP\| | Operational meaning |
|---|---|---|---|
| 1 | `src_bytes` | 3.273 | Bytes sent to the destination — payload size fingerprints floods and transfers |
| 2 | `dst_bytes` | 1.408 | Bytes returned — near-zero means the service never answered |
| 3 | `dst_host_srv_count` | 1.358 | Connections to the same service on this host |
| 4 | `dst_host_rerror_rate` | 1.311 | Rejected-connection rate — the scan fingerprint |
| 5 | `dst_host_same_src_port_rate` | 1.151 | Same source port reused — automated tooling |
| 6 | `count` | 1.126 | Connections in the 2-second window — burst detection |
| 7 | `service_private` | 1.062 | Connections to unassigned/private ports |
| 8 | `dst_host_same_srv_rate` | 0.695 | Service consistency on the host |
| 9 | `dst_host_diff_srv_rate` | 0.677 | Service diversity — horizontal scanning |
| 10 | `dst_host_count` | 0.570 | Distinct-host contact breadth |

**Validation of the method.** The Spearman rank correlation between the SHAP
ranking and XGBoost's own internal gain-based importance is **0.9129**. Two
independently-computed importance measures agreeing this strongly is evidence
that the SHAP attributions reflect the model's real structure rather than
artefacts of the explainer.

<div class="keyfinding" markdown="1">
**The model independently rediscovered the features the expert rules were
written on.** Counting precisely against the rule set of Section 11.2:

* **Four of the top ten are features a rule tests directly** — `src_bytes`
  (rank 1, rule R02), `dst_host_srv_count` (rank 3, R05), `count` (rank 6,
  R01) and `dst_host_diff_srv_rate` (rank 9, R05).
* **Three more are the same signal measured over a different window** —
  `dst_host_rerror_rate` (rank 4) against R06's `rerror_rate`,
  `service_private` (rank 7) against R02's `service`, and
  `dst_host_same_srv_rate` (rank 8) against `same_srv_rate`. These are the
  redundant counter families identified in Section 5.3.
* **Three have no rule counterpart** — `dst_bytes`,
  `dst_host_same_src_port_rate` and `dst_host_count`.

So **seven of the model's ten most important features correspond to something a
human analyst independently chose to write a rule about**, arrived at from
125,973 labelled examples rather than from domain expertise.

This is the strongest evidence in the project that the models are learning
genuine attack semantics rather than dataset artefacts, and it is only visible
*because* SHAP was applied.
</div>

![SHAP dependence](../figures/fig23_shap_dependence.png)
<div class="caption">Figure 23 — SHAP dependence for the three strongest features: how the decision moves as each feature's value changes.</div>

The dependence plots show the learned decision logic is **non-monotonic**, which
is exactly what a linear model cannot represent and why logistic regression
trails by 0.064 F1. `src_bytes` contributes toward "attack" both when
near-zero (a connection that sent nothing — a scan) *and* when very large
(a flood), while contributing toward "normal" in the middle band of ordinary
request sizes. A single threshold cannot express this; a rule set would need two.

## 12.2 Local explanations — four instances that matter

Four test records were selected for the operational meaning of each, not at
random.

| Case | True label | Category | Predicted | p(attack) | Novel type? |
|---|---|---|---|---|---|
| True positive | `neptune` | DoS | Attack ✓ | 1.0000 | No |
| **False negative** | `mscan` | Probe | **Normal ✗** | **0.4996** | **Yes** |
| **False positive** | `normal` | Normal | **Attack ✗** | 1.0000 | No |
| Novel attack caught | `saint` | Probe | Attack ✓ | 1.0000 | **Yes** |

### 12.2.1 A correctly detected SYN flood (`neptune`)

![SHAP waterfall TP](../figures/fig24_shap_waterfall_true_positive.png)
<div class="caption">Figure 24a — SHAP waterfall for a correctly detected neptune attack.</div>

The explanation an analyst would receive: *this connection targets a private
(unassigned) service (+3.96), the destination host is showing a rejected-connection
rate 2.9 standard deviations above normal (+3.29), it carried essentially no
payload (+4.00), and it arrived inside a burst (+2.59).* Every one of those is
textbook SYN-flood behaviour, and the alert is self-justifying — this is the
transparency that Section 3.1 credits to signature systems, recovered for a
black-box model.

### 12.2.2 The most instructive case: a missed novel attack (`mscan`)

![SHAP waterfall FN](../figures/fig24_shap_waterfall_false_negative.png)
<div class="caption">Figure 24b — SHAP waterfall for a missed <code>mscan</code> attack, an attack type absent from training.</div>

This record received **p(attack) = 0.4996** against a decision threshold of
0.5. **The model missed this attack by four ten-thousandths.**

The SHAP decomposition shows why it is so finely balanced: the evidence is
genuinely split. Pushing toward attack: `src_bytes` (+4.06), an elevated
`dst_host_rerror_rate` (+1.65, z = +1.31), `dst_host_count` (+1.29) and a
`diff_srv_rate` 5.2 standard deviations high (+0.81) — all correct scan
indicators. Pushing toward normal: `dst_host_srv_rerror_rate` (−1.58),
`flag_RSTO` (−1.33, despite being **8.9 standard deviations** from the mean) and
`dst_host_diff_srv_rate` (−1.13).

The decisive observation is that `flag_RSTO` at z = +8.9 — a wildly abnormal
value — is pushing the score *toward normal*. The model learned that association
from the 22 attack types in training, where `RSTO` rarely accompanied an attack.
`mscan` uses it. This is a precise, instance-level picture of how a supervised
model fails on a novel attack: not by lacking evidence, but by having learned an
association that the new attack violates.

<div class="keyfinding" markdown="1">
**This single explanation is worth more operationally than the aggregate
metrics.** It tells an engineer two actionable things: (i) the decision
threshold is badly placed — lowering it from 0.50 to 0.49 catches this attack;
(ii) `flag_RSTO`'s learned polarity is a specific, fixable weakness. Neither
would be visible from a confusion matrix.
</div>

### 12.2.3 A confident false alarm

![SHAP waterfall FP](../figures/fig24_shap_waterfall_false_positive.png)
<div class="caption">Figure 24c — SHAP waterfall for benign traffic flagged with p(attack) = 1.0.</div>

This is benign traffic the model flagged with complete confidence. The
explanation shows it was not a malfunction — **the record genuinely looks like a
scan**: `service_private` (+4.84), `dst_host_rerror_rate` at z = +2.71 (+4.84),
`dst_host_diff_srv_rate` at z = +2.31 (+1.71), `dst_host_same_src_port_rate` at
z = +2.59 (+1.25), and `flag_RSTR` at **z = +7.14**. A benign connection to an
unassigned port, on a host that is rejecting many connections, reusing a source
port, with a reset-by-responder flag.

Note that the top three SHAP features here — `service_private`,
`dst_host_rerror_rate`, `src_bytes` — are **the same three that drove the correct
`neptune` detection in 12.2.1**. The model has a coherent learned concept of
"scan-like"; this benign record simply satisfies it. For a SOC this is precisely
the useful output: the analyst can see in seconds that the alert is explainable
and dismiss it, rather than spending twenty minutes reconstructing the model's
reasoning.

### 12.2.4 A novel attack caught (`saint`)

![SHAP waterfall novel](../figures/fig24_shap_waterfall_novel_attack_detected.png)
<div class="caption">Figure 24d — SHAP waterfall for <code>saint</code>, an attack type absent from training, correctly detected.</div>

`saint` never appears in `KDDTrain+`, yet it was flagged with p = 1.0. The
explanation shows *why generalisation worked here*: every contributing feature is
**behavioural**, not identity-based — `dst_host_rerror_rate` (+4.85, z = +2.74),
`dst_host_diff_srv_rate` (+3.14, z = **+4.85**), `count` (+2.46, z = +3.14),
`diff_srv_rate` (+1.92, z = **+5.20**).

The model is not recognising `saint`; it is recognising *scanning*. Because
`saint` scans the way `satan` and `portsweep` scan, the learned concept
transfers. Contrast this with the signature detector of Section 11.1, which
caught only 19.8% of novel attacks because it matches identity rather than
behaviour — and with the `mscan` failure in 12.2.2, where the novel attack
*violated* a learned association instead of conforming to one.

<div class="keyfinding" markdown="1">
**This is the mechanism behind every "AI detects zero-days" claim, isolated and
made visible.** It works when the novel attack shares behavioural structure with
a trained class, and fails when it does not. XAI is what lets us tell the two
cases apart — and the aggregate 0.36 unseen-attack recall of XGBoost
(Section 8.4) is the balance of the two.
</div>

## 12.3 LIME results

![LIME TP](../figures/fig25_lime_true_positive.png)
<div class="caption">Figure 25a — LIME explanation for the detected <code>neptune</code> attack.</div>

![LIME FP](../figures/fig25_lime_false_positive.png)
<div class="caption">Figure 25b — LIME explanation for the false alarm.</div>

LIME's top condition for both the true positive and the false positive is
`service_private > -0.46` (i.e. the one-hot indicator is set), with weights
+0.356 and +0.357 — consistent with SHAP, which also ranks `service_private`
first or second for both. For the false negative and the novel attack, LIME's
strongest condition is `service_private <= -0.46` with a *negative* weight,
correctly identifying that the absence of that indicator argues against an alert.

## 12.4 Where the two methods disagree — a negative result worth reporting

Feature overlap between each method's top features, per instance:

| Instance | Shared features | Overlap |
|---|---|---|
| False positive | `dst_host_same_srv_rate`, `service_private` | 2 |
| True positive | `service_private` | 1 |
| False negative | — | **0** |
| Novel attack detected | — | **0** |

<div class="warn" markdown="1">
**SHAP and LIME largely disagree on this data**, and the cause is diagnosable
rather than mysterious: **LIME degenerates on high-dimensional one-hot encoded
input.**
</div>

Look at what LIME actually returns for the `saint` instance: `service_shell <=
-0.02`, `service_pop_2 <= -0.02`, `service_aol <= -0.00`, `service_printer <=
-0.02`. These are statements that the connection was *not* to the shell, POP-2,
AOL or printer services — true of essentially every record in the dataset, and
operationally worthless.

The mechanism is LIME's sampling. It perturbs the instance by drawing from each
feature's marginal distribution. For a one-hot column that is zero in 99.9% of
records, almost every perturbed sample is also zero, so the local surrogate sees
a nearly-constant column and can assign it an arbitrary weight that is not
constrained by data. With **84 of the 121 features being one-hot indicators**,
these degenerate conditions crowd out the genuinely informative continuous
features. SHAP's TreeExplainer is immune because it traverses the actual tree
structure rather than sampling a neighbourhood.

**Practical conclusion.** For IDS data with high-cardinality categorical features,
**SHAP should be preferred and LIME treated with caution.** This is not a claim
that LIME is a poor method in general — it is model-agnostic, which SHAP's
TreeExplainer is not — but on this representation it produced explanations an
analyst could not act on. The disagreement is reported because a project that
applied two XAI methods and simply asserted they agreed would be hiding the more
useful finding.

## 12.5 How explainability changes the operational picture

Measured against the needs of a SOC analyst:

1. **Alert triage.** Every alert arrives with a ranked list of contributing
   features and their standardised values (12.2.1). The analyst sees "private
   service, host rejection rate +2.9σ, zero payload, in a burst" instead of
   "0.97 — trust me".
2. **False-alarm handling.** The false positive in 12.2.3 is immediately
   recognisable as explainable-but-wrong, which converts a twenty-minute
   investigation into a thirty-second dismissal, and tells the tuning engineer
   exactly which feature combination to address.
3. **Model debugging.** The `flag_RSTO` polarity problem in 12.2.2 is a concrete,
   fixable defect that no aggregate metric exposes.
4. **Threshold calibration.** Discovering that a missed attack scored 0.4996
   turns the abstract observation "AUC is much higher than F1" (Section 8.4) into
   a specific remediation.
5. **Accountability.** Blocking traffic, or reporting an incident, requires a
   defensible reason. SHAP supplies one in a form that survives review — closing
   most of the interpretability gap that Section 3.4 identified as AI's main
   operational cost.

The honest qualifier: SHAP explains **what the model used**, not **whether the
model is right**. The false positive in 12.2.3 came with a perfectly coherent
explanation and was still wrong. Explainability makes a model auditable; it does
not make it correct.

PLACEHOLDER_FINAL

# 16. References

## Dataset

1. Tavallaee, M., Bagheri, E., Lu, W. & Ghorbani, A. A. (2009). "A Detailed
   Analysis of the KDD CUP 99 Data Set." *Proceedings of the IEEE Symposium on
   Computational Intelligence for Security and Defense Applications (CISDA)*,
   1–6. — The paper that introduced NSL-KDD and documented the redundancy
   defects of KDD'99 that it corrects.
2. Canadian Institute for Cybersecurity, University of New Brunswick. *NSL-KDD
   Dataset.* <https://www.unb.ca/cic/datasets/nsl.html> (accessed 20 November 2026).
3. NSL-KDD distribution mirror used for retrieval:
   <https://github.com/defcom17/NSL_KDD> (`KDDTrain+.txt`, `KDDTest+.txt`,
   `Field Names.csv`).
4. Lippmann, R. et al. (2000). "Evaluating Intrusion Detection Systems: the 1998
   DARPA Off-line Intrusion Detection Evaluation." *DARPA Information
   Survivability Conference and Exposition*, 12–26. — Origin of the traffic from
   which KDD'99 and NSL-KDD derive.

## Traditional intrusion detection

5. Denning, D. E. (1987). "An Intrusion-Detection Model." *IEEE Transactions on
   Software Engineering*, SE-13(2), 222–232. — The foundational statement of
   anomaly-based detection.
6. Roesch, M. (1999). "Snort — Lightweight Intrusion Detection for Networks."
   *Proceedings of LISA '99*, 229–238. — The reference signature/rule engine
   whose matching model Section 11 reproduces.
7. Axelsson, S. (2000). "The Base-Rate Fallacy and the Difficulty of Intrusion
   Detection." *ACM Transactions on Information and System Security*, 3(3),
   186–205. — The formal argument for why a low false-positive *rate* still
   produces an unusable alert stream at network scale; the basis of Section 7.3.
8. Sommer, R. & Paxson, V. (2010). "Outside the Closed World: On Using Machine
   Learning for Network Intrusion Detection." *IEEE Symposium on Security and
   Privacy*, 305–316. — The standard critique of ML-based IDS evaluation;
   informs the limitations in Section 13.

## Machine learning and deep learning methods

9. Breiman, L. (2001). "Random Forests." *Machine Learning*, 45(1), 5–32.
10. Chen, T. & Guestrin, C. (2016). "XGBoost: A Scalable Tree Boosting System."
    *Proceedings of KDD '16*, 785–794.
11. Cortes, C. & Vapnik, V. (1995). "Support-Vector Networks." *Machine
    Learning*, 20(3), 273–297.
12. Hochreiter, S. & Schmidhuber, J. (1997). "Long Short-Term Memory." *Neural
    Computation*, 9(8), 1735–1780.
13. Kingma, D. P. & Ba, J. (2015). "Adam: A Method for Stochastic Optimization."
    *International Conference on Learning Representations (ICLR)*.
14. Ioffe, S. & Szegedy, C. (2015). "Batch Normalization: Accelerating Deep
    Network Training by Reducing Internal Covariate Shift." *ICML*, 448–456.
15. Srivastava, N. et al. (2014). "Dropout: A Simple Way to Prevent Neural
    Networks from Overfitting." *Journal of Machine Learning Research*, 15,
    1929–1958.
16. Guyon, I., Weston, J., Barnhill, S. & Vapnik, V. (2002). "Gene Selection for
    Cancer Classification using Support Vector Machines." *Machine Learning*,
    46, 389–422. — Origin of Recursive Feature Elimination.
17. Tibshirani, R. (1996). "Regression Shrinkage and Selection via the Lasso."
    *Journal of the Royal Statistical Society: Series B*, 58(1), 267–288.

## Anomaly detection and autoencoders

18. Sakurada, M. & Yairi, T. (2014). "Anomaly Detection Using Autoencoders with
    Nonlinear Dimensionality Reduction." *Proceedings of the MLSDA Workshop*,
    4–11. — The reconstruction-error method used in Section 9.5.
19. Chandola, V., Banerjee, A. & Kumar, V. (2009). "Anomaly Detection: A
    Survey." *ACM Computing Surveys*, 41(3), 1–58.

## Explainable AI

20. Lundberg, S. M. & Lee, S.-I. (2017). "A Unified Approach to Interpreting
    Model Predictions." *Advances in Neural Information Processing Systems
    (NeurIPS)*, 4765–4774. — SHAP.
21. Lundberg, S. M., Erion, G. G. & Lee, S.-I. (2018). "Consistent Individualized
    Feature Attribution for Tree Ensembles." *arXiv:1802.03888*. — TreeSHAP, the
    exact polynomial-time algorithm used in Section 12.
22. Ribeiro, M. T., Singh, S. & Guestrin, C. (2016). "'Why Should I Trust You?'
    Explaining the Predictions of Any Classifier." *Proceedings of KDD '16*,
    1135–1144. — LIME.
23. Shapley, L. S. (1953). "A Value for n-Person Games." *Contributions to the
    Theory of Games*, 2(28), 307–317. — The game-theoretic foundation of SHAP.

## Adversarial and operational concerns

24. Biggio, B. et al. (2013). "Evasion Attacks against Machine Learning at Test
    Time." *ECML PKDD*, 387–402.
25. Apruzzese, G. et al. (2022). "The Role of Machine Learning in Cybersecurity."
    *Digital Threats: Research and Practice*, 4(1), 1–38.

## Software

26. Pedregosa, F. et al. (2011). "Scikit-learn: Machine Learning in Python."
    *Journal of Machine Learning Research*, 12, 2825–2830. (v1.9.1)
27. Abadi, M. et al. (2016). "TensorFlow: A System for Large-Scale Machine
    Learning." *OSDI '16*, 265–283. (v2.22.0, Keras 3)
28. Harris, C. R. et al. (2020). "Array Programming with NumPy." *Nature*, 585,
    357–362. (v2.5.2)
29. The pandas development team (2024). *pandas-dev/pandas: pandas.* Zenodo.
    (v3.0.5)
30. Hunter, J. D. (2007). "Matplotlib: A 2D Graphics Environment." *Computing in
    Science & Engineering*, 9(3), 90–95. (v3.11.1) — with seaborn 0.13.2.
31. Lemaître, G., Nogueira, F. & Aridas, C. K. (2017). "Imbalanced-learn: A
    Python Toolbox to Tackle the Curse of Imbalanced Datasets in Machine
    Learning." *JMLR*, 18(17), 1–5. (v0.14.2)

---

<div class="small" markdown="1">

**Statement of originality.** This report and the accompanying code in `src/`
are the original work of the project team listed on the title page — Bhaumik,
Prachi, Aditya Pandey, Sanyogita Sharma and Jagdish Barik. All datasets,
libraries and published methods used are cited above. Every metric, table and
figure in this report was generated by executing that code on the environment
described in Section 7.1; no result has been estimated, adjusted or taken from
another source.

</div>
