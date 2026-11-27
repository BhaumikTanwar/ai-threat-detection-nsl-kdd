<div class="title-page" markdown="1">

# Study Guide

<div class="sub" markdown="1">Everything you need to explain this project — in simple English</div>

<div class="team" markdown="1">

**Project team**

| Name | Roll Number |
|---|---|
| Bhaumik | 2301730058 |
| Prachi | 2301730028 |
| Aditya Pandey | 2301730041 |
| Sanyogita Sharma | 2301730014 |
| Jagdish Barik | 2301730063 |

</div>

<div class="meta" markdown="1">

**Project:** Comparative Analysis of Traditional and AI-Driven Threat Detection

**Course:** AI in Cybersecurity

**For:** Viva preparation and presentation

</div>

<div class="small" markdown="1">
Read Part 1 and Part 7. If you only have 20 minutes, read Part 2 and Part 7.
</div>

</div>

# Part 1. What this project is, in 60 seconds

A **firewall or antivirus** usually spots attacks by matching them against a
list of known-bad patterns. This is called **signature-based detection**. It
works well, but it can only catch attacks someone has already seen and written
down. A brand-new attack walks straight through.

People say **AI fixes this** — that a machine learning model learns what an
attack *behaves* like, so it can catch new attacks it has never seen.

**This project tests whether that is actually true.**

We took one dataset of network connections and built **12 different detectors**
on it:

* **3 traditional** ones (pattern matching and hand-written rules)
* **5 machine learning** ones (Decision Tree, Random Forest, XGBoost, KNN, Logistic Regression)
* **4 deep learning** ones (neural networks)

Then we tested all 12 on the exact same test data and compared them on accuracy,
false alarms, missed attacks, speed, and whether a human can understand their
decisions.

---

## The one sentence to remember

> **On attacks the models had never seen before, 12 hand-written rules beat
> every single AI model — including a fully tuned XGBoost.**

That is the finding. Everything else in the project is evidence for it.

# Part 2. The 6 things you must be able to say

Learn these six. If you can say these, you can handle the viva.

### 1. The AI models looked amazing in testing but got much worse in the real test

XGBoost scored **0.9989 F1** during cross-validation. On the real test file it
scored **0.7815**. That is a drop of **0.22**.

**Why:** cross-validation tested it on the *same kind* of data it learned from.
The real test file contains 17 attack types the model had never seen.

### 2. Hand-written rules beat the AI on new attacks

| Detector | Caught how many *new* attack types? |
|---|---|
| **12 hand-written rules + signatures** | **57.5%** |
| KNN | 48.3% |
| Decision Tree | 43.6% |
| XGBoost (best AI model) | 36.0% |
| Random Forest | 35.0% |

**Why:** the rules describe *how an attack works* ("lots of half-opened
connections = SYN flood"). Any new tool doing the same thing gets caught. The AI
models learned what the 22 specific training attacks looked like, and a new
attack does not look like those.

### 3. The strongest models were the worst at new attacks

XGBoost and Random Forest were the **best** on familiar data and the **worst**
on new attacks.

**Why:** they are powerful enough to draw a very tight boundary around exactly
the attacks they were shown. A tight boundary does not stretch to cover
something new. Simpler models drew a looser boundary that happened to stretch
further.

This is the **bias–variance trade-off**, showing up as a security problem.

### 4. For rare attacks, human knowledge beat the data

**U2R attacks** (where someone becomes the root/admin user) — there were only
**52 examples** in the training data.

| Detector | Caught U2R attacks |
|---|---|
| Hand-written rules | **68%** |
| Decision Tree | 66% |
| XGBoost | **10%** |
| Logistic Regression | 8.5% |

**Why:** a rule can simply say "if a root shell was opened, that is an attack."
An AI model with only 52 examples learns that guessing "not an attack" is almost
always right, so it stops predicting U2R at all.

**Lesson:** when you have almost no data, expert knowledge wins.

### 5. Tuning the model made it worse

We ran a hyperparameter search on XGBoost. It raised the cross-validation score
to the best of all models (0.99887) — and the **real test score went down** by
0.0108.

**Why:** the search optimised for the training data's pattern. That optimisation
did not transfer to the test data, which is different.

### 6. The models are not confused — they are too cautious

Look at the pattern in every AI model:

* **Precision is high** (0.92–0.97) — when they say "attack", they are right.
* **Recall is low** (0.63–0.69) — they miss a third of all attacks.

**Why:** when a model sees traffic it does not recognise, it labels it
"normal" and lets it through. For a security system this is **the worst
possible way to fail.**

# Part 3. The dataset, in plain words

**Name:** NSL-KDD. Free, public, from the University of New Brunswick, Canada.

Each row is **one completed network connection**, summarised into 41 numbers and
labels — how long it lasted, how many bytes went each way, which service it hit,
whether the login succeeded, how many connections hit that host recently, and so
on. Each row is labelled **normal** or with an attack name.

| | Number |
|---|---|
| Training rows | 125,973 |
| Test rows | 22,544 |
| Original features | 41 |
| Features after encoding | 121 |
| Attack types in training | 22 |
| Attack types in test | **37** |
| **Attack types in test that are NOT in training** | **17** |

## Why we chose this dataset (you WILL be asked this)

**Three reasons:**

1. **We could write human rules on it.** Its columns have real meanings —
   `flag`, `num_failed_logins`, `root_shell`. On a dataset of anonymous numbers
   you cannot write a rule, so the whole comparison would be impossible.
2. **It has a built-in test for new attacks.** The test file deliberately
   contains 17 attack types that are not in training — **3,750 records, 29.2% of
   all test attacks.** Almost no other public dataset gives you this.
3. **It fixed the problems of the older KDD'99 dataset**, which had huge amounts
   of duplicate rows. We checked and found **0 duplicates**.

**Its weakness (admit this honestly):** the traffic is from 1998. The specific
attacks are old. But since all 12 detectors see the same data, the *comparison*
between them is still valid. The absolute numbers would differ on a modern
network.

## The four attack types

| Type | What it means | Training examples |
|---|---|---|
| **DoS** | Flood a server so real users cannot use it | 45,927 |
| **Probe** | Scan a network to find targets | 11,656 |
| **R2L** | Break in from outside (e.g. guess a password) | 995 |
| **U2R** | Already inside, become the admin | **52** |

Notice the imbalance — **U2R is 1,295 times rarer than normal traffic.** This is
why accuracy alone is a useless measure here.

# Part 4. What we actually built

## Step 1 — Clean the data

* Dropped the `difficulty` column (it leaks the answer — it records how many old
  classifiers got that row right)
* Checked for duplicates → found 0
* Checked for missing values → found 0
* Dropped `num_outbound_cmds` (it was 0 in every single row — useless)
* Turned the 3 text columns into numbers using **one-hot encoding** (41 → 121 columns)
* Scaled all numbers to the same range using **StandardScaler**

**Important:** the scaler was fitted on training data only. If you fit it on test
data too, that is **data leakage** and the results are invalid.

## Step 2 — Pick the important features

We used **6 methods** in 3 families:

| Family | Methods |
|---|---|
| **Filter** (look at each feature alone) | Correlation, Chi-Square, Mutual Information |
| **Wrapper** (test features inside a model) | RFE |
| **Embedded** (the model picks while training) | L1 Lasso, Random Forest importance |

**Result:** using all 121 features was slightly better than any 25-feature
subset. But the best subset kept **99.8% of the accuracy using only 20% of the
features**, and trained **2.4× faster**.

## Step 3 — Build the traditional detectors

**A. Signature database.** We turned every known attack into a "fingerprint" and
stored 503 of them. A new connection is flagged if its fingerprint is in the list.

**B. 12 hand-written rules.** For example:

```
Rule R01 (SYN flood):
   flag is S0/S1/S2/S3   AND   serror_rate > 0.8   AND   count >= 20
```

This says: *connection got no reply, the host is seeing lots of failed
connections, and there was a burst of them.* That is a SYN flood.

## Step 4 — Build the AI models

5 machine learning models + 4 neural networks, all tuned with cross-validation.
**531 model fits in total.**

## Step 5 — Explain the AI with SHAP and LIME

So a human can see *why* the model flagged something.

# Part 5. The results table

All numbers measured on the official test file, which the models never saw
during training.

| Detector | Type | Accuracy | F1 | Missed attacks (FNR) | False alarms (FPR) | New attacks caught |
|---|---|---|---|---|---|---|
| **Decision Tree** | ML | **0.8117** | **0.8074** | 0.3068 | 0.0317 | 0.4360 |
| **Signature + Rules** | Traditional | 0.7916 | 0.7945 | 0.2924 | 0.0973 | **0.5747** |
| KNN | ML | 0.7940 | 0.7864 | 0.3340 | 0.0369 | 0.4827 |
| XGBoost | ML | 0.7914 | 0.7815 | 0.3446 | 0.0288 | 0.3597 |
| Random Forest | ML | 0.7881 | 0.7770 | 0.3515 | **0.0273** | 0.3496 |
| Rule-based only | Traditional | 0.7791 | 0.7652 | 0.3680 | 0.0265 | 0.4536 |
| Logistic Regression | ML | 0.7546 | 0.7437 | 0.3744 | 0.0750 | 0.4091 |
| Signature only | Traditional | 0.7092 | 0.6836 | 0.4482 | 0.0828 | 0.1976 |

PLACEHOLDER_DL_TABLE

**How to read this:** lower FNR = fewer attacks missed (good). Lower FPR = fewer
false alarms (good). Higher "new attacks caught" = better against zero-days.

# Part 6. What SHAP showed us

**SHAP** answers: *which features pushed this decision, and by how much?*

## Finding A — the AI rediscovered the rules by itself

SHAP's top-10 most important features included `dst_host_rerror_rate`, `count`,
`dst_host_diff_srv_rate` and `src_bytes`.

**These are the same features our hand-written rules use.** The model was never
told about the rules. It found the same indicators on its own, from 125,973
examples.

This proves the model learned **real attack behaviour**, not random noise in the
data.

## Finding B — one attack was missed by 0.0004

An `mscan` attack scored **0.4996**. The cut-off is 0.5. It was missed by four
ten-thousandths.

SHAP showed why: a feature called `flag_RSTO` was **8.9 standard deviations**
from normal, and it was pushing the score *towards* "normal". The model had
learned from training that `RSTO` usually means safe. `mscan` uses it.

**This is a specific, fixable bug that no accuracy number would ever show you.**

## Finding C — LIME did not work well here

SHAP and LIME agreed on only 0–2 features per case.

**Why:** LIME creates fake nearby examples to test the model. With 84 of our 121
columns being one-hot (almost always zero), LIME ends up producing useless
statements like *"this connection was not to the AOL service"* — true of nearly
every row.

**Conclusion:** for this kind of data, **use SHAP, be careful with LIME.** We
reported this honestly instead of pretending they agreed.

# Part 7. Likely viva questions and short answers

### Q: Why did you choose NSL-KDD and not a newer dataset?

Because it is the only common dataset where we could do all three things: write
human-readable rules on it (its features have meaning), test against attacks the
model never saw (the official split has 17 such types), and run the full
experiment on a laptop. We know the traffic is from 1998 — we state that limitation
in the report. Since all 12 detectors see identical data, the comparison is
still fair.

### Q: Why is your accuracy only 0.81? Papers report 99%.

Because those papers shuffle the train and test files together. That destroys
the whole point of NSL-KDD — the test file is *designed* to contain 17 unseen
attack types. **Our models also score 0.99 in cross-validation.** The 0.81 is the
honest number against genuinely new attacks. Shuffling would have given me a
prettier number and a meaningless result.

### Q: Why does high accuracy not matter in cybersecurity?

Two reasons. First, **imbalance**: U2R is 0.04% of the data, so a model that
never predicts U2R is still 99.96% accurate and catches zero privilege
escalations. Second, **the two errors cost different amounts**: a missed attack
means an intruder is inside your network; a false alarm wastes an analyst's time.
At 10 million connections a day, even a 0.5% false-alarm rate means **50,000 false
alerts per day** — nobody can read those, so the system gets ignored.

### Q: What is the difference between signature-based and rule-based detection?

A **signature** matches an exact pattern — like a fingerprint of a specific
attack. A **rule** describes a behaviour — "more than 20 half-open connections in
2 seconds". The rule generalises better because any new tool doing that behaviour
gets caught. Our results prove it: rules caught **45.4%** of new attacks,
signatures only **19.8%**.

### Q: How did you make sure there is no data leakage?

Four ways. The scaler is fitted on training data only. All feature selection is
computed on training data only. All hyperparameters are chosen by
cross-validation inside the training set. The test file is used **exactly once
per model**, right at the end, after everything is frozen. We also dropped the
`difficulty` column because it leaks how hard each row was.

### Q: Why did you use the official split instead of a random split?

Because the official split is the experiment. `KDDTest+` contains 17 attack types
that are not in `KDDTrain+`. A random shuffle would spread those across both
sides and we could no longer measure zero-day detection — which is the entire
question of the project.

### Q: Which model is best?

It depends on what you need, and that is one of our conclusions:

* **Best overall score:** Decision Tree (F1 0.8074)
* **Best at new attacks:** the traditional rules + signatures (57.5%)
* **Best ranking ability:** XGBoost (ROC-AUC 0.9648)
* **Fewest false alarms:** Random Forest (FPR 0.0273)
* **Best for a real deployment:** all of them together — rules for rare and
  known attacks, ML for volume, SHAP for explaining alerts.

### Q: XGBoost has ROC-AUC 0.9648 but F1 only 0.7815. Explain that.

ROC-AUC measures whether the model **ranks** attacks above normal traffic — and
0.96 says it does that very well. F1 measures performance at one fixed cut-off
(0.5). So the information is in the model, but the **threshold is in the wrong
place** for the test distribution. Moving the threshold would recover a lot of
performance. That is our top recommendation for future work.

### Q: Why didn't you use SVM?

We did — but we measured it instead of just running it. Kernel SVM training is
O(n²). We timed it: **8× more data cost 48× more training time**, and accuracy
stayed flat at 0.78. Extrapolating, a grid search on the full dataset would take
about 5 hours versus 144 seconds for XGBoost. So excluding it from the main
comparison is a measured finding about scalability, not laziness.

### Q: What would you do differently / what's next?

Four things: (1) tune the decision threshold instead of leaving it at 0.5; (2)
validate on **held-out attack families** rather than random folds, so the
validation set actually resembles the deployment problem; (3) use the
autoencoder's anomaly score together with the supervised models, since it is the
only one that needs no attack labels; (4) test against adversarial evasion, which
we discuss but did not implement.

### Q: Is AI better than traditional detection?

**Neither replaces the other, and our numbers show why.** AI is better at volume,
at adapting without hand-written rules, and at finding patterns across 121
features no human could tune. Traditional rules are better at rare attacks,
better on brand-new attacks, instantly explainable, and essentially free to run.
The right answer is to layer them.

# Part 8. Word meanings

| Term | Plain English |
|---|---|
| **True Positive (TP)** | An attack, correctly flagged |
| **False Positive (FP)** | Normal traffic, wrongly flagged — a false alarm |
| **False Negative (FN)** | An attack that was missed — the dangerous one |
| **Precision** | Of the alerts raised, how many were real attacks |
| **Recall** | Of the attacks that existed, how many were caught |
| **F1** | One number balancing precision and recall |
| **FPR** | What fraction of normal traffic was wrongly flagged |
| **FNR** | What fraction of attacks were missed |
| **ROC-AUC** | How well the model *ranks* attacks above normal traffic |
| **Cross-validation** | Split training data into k parts, train on k−1, test on 1, repeat |
| **Overfitting** | Learning the training data so exactly that new data fails |
| **Class imbalance** | One class is far rarer than another (U2R is 0.04%) |
| **One-hot encoding** | Turning "service = http" into 70 yes/no columns |
| **Data leakage** | Accidentally letting test information into training |
| **SHAP** | Shows how much each feature pushed a prediction, and in which direction |
| **LIME** | Explains one prediction by fitting a simple model nearby |
| **Zero-day** | An attack nobody has seen or written a signature for yet |
| **Autoencoder** | A network that learns to rebuild normal data; big rebuild error = something odd |

# Part 9. If they ask to see the code

| Ask | File |
|---|---|
| "Show me your preprocessing" | `src/common.py` → `preprocess()` |
| "Show me feature selection" | `src/s02_feature_selection.py` |
| "Show me your ML models" | `src/s03_ml_models.py` |
| "Show me the neural networks" | `src/s04_dl_models.py` |
| "Show me your rules" | `src/s05_baseline_rules.py` → the `RULES` list |
| "Show me SHAP" | `src/s06_xai.py` |

**The two lines that prove there is no leakage:**

```python
scaler = StandardScaler().fit(Xtr_v)     # fitted on TRAIN only
Xtr_v, Xte_v = scaler.transform(Xtr_v), scaler.transform(Xte_v)
```

**The rule they are most likely to ask about:**

```python
("R01-syn-flood",
 lambda d: d.flag.isin(["S0","S1","S2","S3"]) & (d.serror_rate > 0.8)
           & (d["count"] >= 20)),
```

---

<div class="keyfinding" markdown="1">
**If you remember nothing else:** the models scored 0.99 in cross-validation and
0.78 on attacks they had never seen. Twelve hand-written rules beat them on those
new attacks. SHAP showed the models had learned the same indicators the rules
use — they just could not stretch them to cover anything new.
</div>
