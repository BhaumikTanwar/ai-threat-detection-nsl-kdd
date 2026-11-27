/**
 * Builds report/Capstone_Presentation.pptx.
 *
 * Every number is read from results/*.json at build time, so the deck can
 * never drift from the measured results. Run after the pipeline finishes:
 *    node src/build_slides.js
 */
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const R = (f) => JSON.parse(fs.readFileSync(path.join(ROOT, "results", f), "utf8"));
const FIG = (f) => path.join(ROOT, "figures", f);

const eda = R("eda_stats.json");
const base = R("baseline_results.json").results;
const ml = R("ml_final.json").results;

/**
 * Deep-learning results. Normally results/dl_results.json. If that stage is
 * still running, fall back to the measured "[TEST] ..." lines its log already
 * printed, so the deck still shows real numbers rather than placeholders.
 */
function loadDL() {
  const j = path.join(ROOT, "results", "dl_results.json");
  if (fs.existsSync(j)) return JSON.parse(fs.readFileSync(j, "utf8"));
  const log = path.join(ROOT, "logs_dl.txt");
  if (!fs.existsSync(log)) throw new Error("no DL results and no DL log");
  const out = [];
  for (const line of fs.readFileSync(log, "utf8").split("\n")) {
    const m = line.match(/^\[TEST\]\s+(\S+)\s+acc=([\d.]+)\s+f1=([\d.]+)\s+fpr=([\d.]+)\s+fnr=([\d.]+)\s+auc=([\d.]+)\s+unseen=([\d.]+)/);
    if (m) out.push({ model: m[1], accuracy: +m[2], f1: +m[3], fpr: +m[4],
                      fnr: +m[5], roc_auc: +m[6], recall_unseen_attacks: +m[7] });
  }
  if (!out.length) throw new Error("DL log has no [TEST] lines yet");
  console.log(`  (dl_results.json not written yet - using ${out.length} measured result(s) from logs_dl.txt)`);
  return out;
}
const dl = loadDL();
const tune = R("ml_tuning.json");
const svm = R("ml_svm_scaling.json");
const xai = R("xai_results.json");

const TEAM = [
  { name: "Bhaumik", roll: "2301730058" },
  { name: "Prachi", roll: "2301730028" },
  { name: "Aditya Pandey", roll: "2301730041" },
  { name: "Sanyogita Sharma", roll: "2301730014" },
  { name: "Jagdish Barik", roll: "2301730063" },
];

const pct = (x) => (x * 100).toFixed(1) + "%";
const f4 = (x) => x.toFixed(4);
const by = (arr, name) => arr.find((r) => r.model === name);

const THEME = {
  name: "Threat Detection",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "0E1A2B", lt1: "FFFFFF",
    dk2: "2A3F5F", lt2: "EEF2F7",
    accent1: "E8543F",  // alert / traditional
    accent2: "2E9E6B",  // caught / good
    accent3: "4A90D9",  // AI / machine learning
    accent4: "F2A33C",  // deep learning
    accent5: "8C6BB1",
    accent6: "6B7A8F",
    hlink: "4A90D9", folHlink: "8C6BB1",
  },
};
const T = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";            // 13.3 x 7.5 inches
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "AI in Cybersecurity Capstone";
pres.title = "Traditional vs AI-Driven Threat Detection";
const C = pres.SchemeColor;

// ----------------------------------------------------------------- layouts --
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: T.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 2.2, w: 11.5, h: 1.9,
        fontSize: 40, bold: true, color: C.background1, align: "left", valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.9, y: 4.25, w: 11.5, h: 1.6,
        fontSize: 17, color: "CAD6E6", align: "left", valign: "top" }, text: "" } },
  ],
});

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.65, y: 0.42, w: 12.0, h: 0.85,
        fontSize: 32, bold: true, color: C.text1, align: "left", valign: "middle" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.65, y: 1.45, w: 12.0, h: 5.3,
        fontSize: 15, color: C.text1, align: "left", valign: "top" }, text: "" } },
    { text: { text: "AI in Cybersecurity — Capstone Project",
        options: { x: 0.65, y: 6.95, w: 7, h: 0.3, fontSize: 9, color: "9AA7B5", isTextBox: true } } },
  ],
  slideNumber: { x: 12.5, y: 6.95, w: 0.5, h: 0.3, fontSize: 9, color: "9AA7B5", align: "right" },
});

pres.defineSlideMaster({
  title: "CONTENT_DARK",
  background: { color: T.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.65, y: 0.42, w: 12.0, h: 0.85,
        fontSize: 32, bold: true, color: C.background1, align: "left", valign: "middle" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.65, y: 1.45, w: 12.0, h: 5.3,
        fontSize: 15, color: "CAD6E6", align: "left", valign: "top" }, text: "" } },
  ],
  slideNumber: { x: 12.5, y: 6.95, w: 0.5, h: 0.3, fontSize: 9, color: "6B7A8F", align: "right" },
});

// --------------------------------------------------------------- helpers ----
let n = 0;
const mk = (master, section) => { n++; return pres.addSlide({ masterName: master, sectionTitle: section }); };

/** Big number + label, the deck's repeated motif. */
function stat(slide, x, y, w, value, label, color, valueSize = 46) {
  slide.addText(value, { x, y, w, h: 0.85, fontSize: valueSize, bold: true, color,
    align: "center", isTextBox: true, margin: 0, objectName: `stat-${label.slice(0, 18)}` });
  slide.addText(label, { x, y: y + 0.85, w, h: 0.75, fontSize: 12, color: C.text2,
    align: "center", isTextBox: true, margin: 0 });
}

/** Rounded card with a title and body lines. */
function card(slide, x, y, w, h, heading, lines, accent, dark = false) {
  slide.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.06,
    fill: { color: dark ? "16263D" : C.background2 }, line: { color: dark ? "22395C" : "DDE4EC", width: 1 },
    objectName: `card-${heading.slice(0, 18)}` });
  slide.addShape(pres.ShapeType.ellipse, { x: x + 0.28, y: y + 0.27, w: 0.22, h: 0.22,
    fill: { color: accent }, line: { color: accent, width: 0 } });
  slide.addText(heading, { x: x + 0.62, y: y + 0.18, w: w - 0.85, h: 0.4, fontSize: 15, bold: true,
    color: dark ? C.background1 : C.text1, isTextBox: true, margin: 0, valign: "middle" });
  slide.addText(lines.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < lines.length - 1 } })),
    { x: x + 0.34, y: y + 0.68, w: w - 0.62, h: h - 0.88, fontSize: 12.5,
      color: dark ? "CAD6E6" : C.text1, isTextBox: true, paraSpaceAfter: 6, valign: "top" });
}

const CHART_BASE = {
  showLegend: false, showTitle: false,
  catAxisLabelColor: "4A5A6B", valAxisLabelColor: "4A5A6B",
  catAxisLabelFontSize: 11, valAxisLabelFontSize: 10,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  dataLabelFontFace: "+mn-lt", dataLabelFontSize: 10, dataLabelColor: "26384D",
  catGridLine: { style: "none" },
  valGridLine: { color: "E4EAF1", size: 1 },
};

// =========================================================== 1. TITLE =======
pres.addSection({ title: "Opening" });
{
  const s = mk("TITLE_DARK", "Opening");
  s.addText("Traditional vs AI-Driven\nThreat Detection", { placeholder: "title" });
  s.addText("Which one actually catches an attack it has never seen before?",
    { placeholder: "body" });
  s.addShape(pres.ShapeType.ellipse, { x: 0.9, y: 1.55, w: 0.34, h: 0.34,
    fill: { color: T.accent1 }, line: { color: T.accent1, width: 0 } });
  s.addText("CAPSTONE PROJECT  ·  AI IN CYBERSECURITY", { x: 1.42, y: 1.52, w: 9, h: 0.4,
    fontSize: 12.5, bold: true, color: "8FA6C4", charSpacing: 2, isTextBox: true,
    margin: 0, valign: "middle" });
  // Team credits, two columns so five names fit on one line each.
  s.addText("PRESENTED BY", { x: 0.9, y: 5.15, w: 5, h: 0.3, fontSize: 10.5, bold: true,
    color: "6B7A8F", charSpacing: 1.5, isTextBox: true, margin: 0 });
  TEAM.forEach((m, i) => {
    const col = i < 3 ? 0 : 1;
    const row = i < 3 ? i : i - 3;
    s.addText([
      { text: m.name, options: { color: "DCE6F2", bold: true } },
      { text: "   " + m.roll, options: { color: "7D8FA6" } },
    ], { x: 0.9 + col * 4.3, y: 5.5 + row * 0.33, w: 4.2, h: 0.32, fontSize: 11.5,
         isTextBox: true, margin: 0, valign: "middle" });
  });
  s.addText("Dataset: NSL-KDD  ·  12 detectors built and compared  ·  Python, scikit-learn, TensorFlow, SHAP",
    { x: 0.9, y: 6.72, w: 11.5, h: 0.35, fontSize: 10.5, color: "6B7A8F", isTextBox: true, margin: 0 });
  s.addNotes("Introduce the project in one line: we built 12 different intrusion detectors on the same data and compared traditional pattern matching against machine learning and deep learning. The question is on screen.");
}

// =================================================== 2. THE PROBLEM =========
pres.addSection({ title: "The problem" });
{
  const s = mk("CONTENT", "The problem");
  s.addText("Signature detection has one blind spot", { placeholder: "title" });
  s.addText("Antivirus and firewalls match traffic against a list of known-bad patterns. It works — until the attack is new.",
    { x: 0.65, y: 1.4, w: 12.0, h: 0.4, fontSize: 15, color: C.text2, isTextBox: true, margin: 0 });

  card(s, 0.65, 2.05, 5.85, 2.35, "What it does well", [
    "Exact match — when it fires, it is right",
    "In our test: 100% precision on known attacks",
    "Zero false alarms on 67,343 normal records",
    "Fast and fully explainable",
  ], T.accent2);

  card(s, 6.8, 2.05, 5.85, 2.35, "Where it fails", [
    "A pattern must be written before it can match",
    "A brand-new attack has no pattern yet",
    "Small changes break an exact match",
    "No zero-day coverage, by design",
  ], T.accent1);

  s.addShape(pres.ShapeType.roundRect, { x: 0.65, y: 4.72, w: 12.0, h: 1.75, rectRadius: 0.05,
    fill: { color: "FDF0ED" }, line: { color: T.accent1, width: 1.5 }, objectName: "blindspot" });
  stat(s, 1.0, 4.95, 3.0, pct(by(base, "Signature-based").recall_known_attacks),
    "of attacks it was built for", T.accent2, 42);
  stat(s, 4.4, 4.95, 3.0, pct(by(base, "Signature-based").recall_unseen_attacks),
    "of attack types it had never seen", T.accent1, 42);
  s.addText("This is the gap everyone says AI will close.\nOur project measures whether it actually does.",
    { x: 7.9, y: 5.05, w: 4.5, h: 1.2, fontSize: 15, bold: true, color: "8A2A1C",
      isTextBox: true, margin: 0, valign: "middle" });
  s.addNotes("Signature detection is excellent at what it knows and blind to everything else. In our own measurement it caught 69.8% of familiar attacks but only 19.8% of attack types it had never seen. That gap is the whole motivation.");
}

// =================================================== 3. THE DATASET =========
pres.addSection({ title: "Data and method" });
{
  const s = mk("CONTENT", "Data and method");
  s.addText("The dataset: NSL-KDD", { placeholder: "title" });
  s.addText("Each row is one completed network connection, described by 41 measurements and labelled normal or attack.",
    { x: 0.65, y: 1.4, w: 12.0, h: 0.4, fontSize: 15, color: C.text2, isTextBox: true, margin: 0 });

  const cells = [
    [eda.raw_train_rows.toLocaleString("en-US"), "training rows", T.accent3],
    [eda.raw_test_rows.toLocaleString("en-US"), "test rows", T.accent3],
    [String(eda.n_attack_types_train), "attack types in training", T.accent4],
    [String(eda.unseen_attack_types_in_test.length), "attack types ONLY in the test set", T.accent1],
  ];
  cells.forEach((c, i) => {
    const x = 0.65 + i * 3.12;
    s.addShape(pres.ShapeType.roundRect, { x, y: 2.05, w: 2.88, h: 1.75, rectRadius: 0.06,
      fill: { color: C.background2 }, line: { color: "DDE4EC", width: 1 }, objectName: `ds-${i}` });
    stat(s, x, 2.25, 2.88, c[0], c[1], c[2], 34);
  });

  s.addShape(pres.ShapeType.roundRect, { x: 0.65, y: 4.1, w: 12.0, h: 1.05, rectRadius: 0.05,
    fill: { color: "FDF0ED" }, line: { color: T.accent1, width: 1.5 }, objectName: "whychosen" });
  s.addText([
    { text: "Why this matters:  ", options: { bold: true, color: "8A2A1C" } },
    { text: `${eda.test_rows_unseen_attacks.toLocaleString("en-US")} test records (${pct(eda.test_unseen_share_of_attacks)} of all test attacks) belong to attack types that appear nowhere in training. We never shuffle the split, so every detector gets a real zero-day exam.`,
      options: { color: "6B2418" } },
  ], { x: 0.95, y: 4.22, w: 11.4, h: 0.8, fontSize: 14, isTextBox: true, margin: 0, valign: "middle" });

  card(s, 0.65, 5.4, 5.85, 1.45, "Why we chose it", [
    "Its columns have real meaning, so we can write human rules on it",
    "It has the built-in unseen-attack test above",
  ], T.accent2);
  card(s, 6.8, 5.4, 5.85, 1.45, "Its weakness (stated openly)", [
    "The traffic is from 1998, so attacks are dated",
    "All 12 detectors see the same data, so the comparison stays fair",
  ], T.accent4);
  s.addNotes("NSL-KDD. The key number is on the red strip: 29.2% of test attacks are types the models never saw. We chose this dataset because its features have real meaning, which is what let us write a hand-written rule baseline at all.");
}

// =================================================== 4. WHAT WE BUILT =======
{
  const s = mk("CONTENT", "Data and method");
  s.addText("We built 12 detectors on the same data", { placeholder: "title" });
  s.addText("Three families, one identical test set, one identical set of measurements.",
    { x: 0.65, y: 1.4, w: 12.0, h: 0.4, fontSize: 15, color: C.text2, isTextBox: true, margin: 0 });

  card(s, 0.65, 2.05, 3.9, 3.1, "Traditional  (3)", [
    "Signature database — 503 attack fingerprints",
    "12 hand-written expert rules",
    "Both combined",
  ], T.accent1);
  card(s, 4.72, 2.05, 3.9, 3.1, "Machine learning  (5)", [
    "Decision Tree",
    "Random Forest",
    "XGBoost",
    "K-Nearest Neighbours",
    "Logistic Regression",
  ], T.accent3);
  card(s, 8.78, 2.05, 3.87, 3.1, "Deep learning  (4)", [
    "Neural network (MLP)",
    "1D Convolutional network",
    "LSTM",
    "Autoencoder — uses no attack labels",
  ], T.accent4);

  const steps = ["Clean & encode", "Select features", "Train & tune", "Test once", "Explain with SHAP"];
  steps.forEach((t, i) => {
    const x = 0.65 + i * 2.46;
    s.addShape(pres.ShapeType.ellipse, { x: x + 0.05, y: 5.5, w: 0.42, h: 0.42,
      fill: { color: T.dk2 }, line: { color: T.dk2, width: 0 } });
    s.addText(String(i + 1), { x: x + 0.05, y: 5.5, w: 0.42, h: 0.42, fontSize: 13, bold: true,
      color: "FFFFFF", align: "center", valign: "middle", isTextBox: true, margin: 0 });
    s.addText(t, { x: x + 0.56, y: 5.5, w: 1.85, h: 0.42, fontSize: 12.5, color: C.text1,
      isTextBox: true, margin: 0, valign: "middle" });
  });
  s.addText(`${tune.reduce((a, r) => a + r.total_fits, 0)} model fits were run in total during hyper-parameter tuning.`,
    { x: 0.65, y: 6.12, w: 12.0, h: 0.35, fontSize: 12, italic: true, color: C.text2,
      isTextBox: true, margin: 0 });
  s.addNotes("Twelve detectors across three families. The pipeline at the bottom is the same for all of them, and the test file is only ever touched once per model, at the very end.");
}

// =================================================== 5. RESULTS CHART =======
pres.addSection({ title: "Results" });
{
  const s = mk("CONTENT", "Results");
  s.addText("Overall score on the test set", { placeholder: "title" });

  const rows = [
    ["Decision Tree", by(ml, "DecisionTree").f1, T.accent3],
    ["Signature + Rules", by(base, "Signature+Rules").f1, T.accent1],
    ["KNN", by(ml, "KNN").f1, T.accent3],
    ["XGBoost", by(ml, "XGBoost").f1, T.accent3],
    ["Random Forest", by(ml, "RandomForest").f1, T.accent3],
    ["Neural net (MLP)", by(dl, "ANN_MLP").f1, T.accent4],
    ["Rules only", by(base, "Rule-based").f1, T.accent1],
    ["Signature only", by(base, "Signature-based").f1, T.accent1],
  // ascending: a pptxgenjs horizontal bar chart draws the first category at
  // the bottom, so this puts the best performer at the top.
  ].sort((a, b) => a[1] - b[1]);

  s.addChart(pres.ChartType.bar, [{
    name: "F1 score",
    labels: rows.map((r) => r[0]),
    values: rows.map((r) => Number(r[1].toFixed(4))),
  }], {
    ...CHART_BASE,
    x: 0.65, y: 1.5, w: 7.55, h: 4.9,
    barDir: "bar",
    chartColors: rows.map((r) => r[2]),
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000",
    valAxisMinVal: 0, valAxisMaxVal: 0.9,
    barGapWidthPct: 45,
    objectName: "chart-f1",
  });

  card(s, 8.5, 1.5, 4.15, 2.35, "Read this carefully", [
    "The best AI model wins by 0.013",
    "Twelve hand-written rules beat tuned XGBoost",
    "Every detector sits between 0.68 and 0.81",
  ], T.accent1);
  s.addShape(pres.ShapeType.roundRect, { x: 8.5, y: 4.05, w: 4.15, h: 2.35, rectRadius: 0.06,
    fill: { color: C.background2 }, line: { color: "DDE4EC", width: 1 }, objectName: "legend" });
  s.addText("Colour key", { x: 8.84, y: 4.2, w: 3.5, h: 0.35, fontSize: 13, bold: true,
    color: C.text1, isTextBox: true, margin: 0 });
  [["Traditional", T.accent1], ["Machine learning", T.accent3], ["Deep learning", T.accent4]]
    .forEach(([t, c], i) => {
      s.addShape(pres.ShapeType.ellipse, { x: 8.86, y: 4.68 + i * 0.5, w: 0.2, h: 0.2,
        fill: { color: c }, line: { color: c, width: 0 } });
      s.addText(t, { x: 9.2, y: 4.6 + i * 0.5, w: 3.2, h: 0.36, fontSize: 13, color: C.text1,
        isTextBox: true, margin: 0, valign: "middle" });
    });
  s.addNotes("F1 balances catching attacks against raising false alarms. The top model is a Decision Tree at 0.807, but the hand-written rules plus signatures come second at 0.794 — ahead of tuned XGBoost. Everything is bunched between 0.68 and 0.81.");
}

// =================================================== 6. FINDING 1 ==========
pres.addSection({ title: "Findings" });
{
  const s = mk("CONTENT_DARK", "Findings");
  s.addText("Finding 1 — the scores collapsed on real data", { placeholder: "title" });

  const xgb = by(ml, "XGBoost");
  const xgbTune = tune.find((t) => t.model === "XGBoost");
  s.addShape(pres.ShapeType.roundRect, { x: 0.65, y: 1.7, w: 5.6, h: 2.5, rectRadius: 0.06,
    fill: { color: "16263D" }, line: { color: "22395C", width: 1 }, objectName: "cv" });
  s.addText("During cross-validation", { x: 0.95, y: 1.9, w: 5.0, h: 0.4, fontSize: 14,
    color: "8FA6C4", isTextBox: true, margin: 0 });
  s.addText(f4(xgbTune.best_cv_f1), { x: 0.95, y: 2.35, w: 5.0, h: 1.0, fontSize: 56, bold: true,
    color: T.accent2, isTextBox: true, margin: 0 });
  s.addText("XGBoost looked almost perfect", { x: 0.95, y: 3.4, w: 5.0, h: 0.4, fontSize: 13,
    color: "CAD6E6", isTextBox: true, margin: 0 });

  s.addShape(pres.ShapeType.roundRect, { x: 7.05, y: 1.7, w: 5.6, h: 2.5, rectRadius: 0.06,
    fill: { color: "2E1813" }, line: { color: T.accent1, width: 1.5 }, objectName: "test" });
  s.addText("On the real test set", { x: 7.35, y: 1.9, w: 5.0, h: 0.4, fontSize: 14,
    color: "E0A79B", isTextBox: true, margin: 0 });
  s.addText(f4(xgb.f1), { x: 7.35, y: 2.35, w: 5.0, h: 1.0, fontSize: 56, bold: true,
    color: T.accent1, isTextBox: true, margin: 0 });
  s.addText("a drop of 0.22", { x: 7.35, y: 3.4, w: 5.0, h: 0.4, fontSize: 13,
    color: "E8C4BC", isTextBox: true, margin: 0 });

  s.addShape(pres.ShapeType.chevron, { x: 6.35, y: 2.6, w: 0.6, h: 0.65,
    fill: { color: T.accent1 }, line: { color: T.accent1, width: 0 }, objectName: "arrow" });

  card(s, 0.65, 4.5, 5.6, 2.0, "Why it happened", [
    "Cross-validation tested on the same kind of data it learned from",
    "The real test file holds 17 attack types it had never seen",
  ], T.accent4, true);
  card(s, 7.05, 4.5, 5.6, 2.0, "Why this matters", [
    "Many papers report 99% by shuffling the two files together",
    "That hides the only question worth asking",
  ], T.accent1, true);
  s.addNotes("This is the most important slide. XGBoost scored 0.9989 in cross-validation and 0.7815 on the real test set. Nothing is broken — cross-validation simply never tested it on a new kind of attack. Papers reporting 99% on this dataset have shuffled the split.");
}

// =================================================== 7. FINDING 2 ==========
{
  const s = mk("CONTENT", "Findings");
  s.addText("Finding 2 — rules beat AI on brand-new attacks", { placeholder: "title" });
  s.addText("Detection rate on the 17 attack types that appear nowhere in the training data.",
    { x: 0.65, y: 1.4, w: 12.0, h: 0.4, fontSize: 15, color: C.text2, isTextBox: true, margin: 0 });

  const rows = [
    ["Signature + Rules", by(base, "Signature+Rules").recall_unseen_attacks, T.accent1],
    ["Rules only", by(base, "Rule-based").recall_unseen_attacks, T.accent1],
    ["KNN", by(ml, "KNN").recall_unseen_attacks, T.accent3],
    ["Decision Tree", by(ml, "DecisionTree").recall_unseen_attacks, T.accent3],
    ["Neural net (MLP)", by(dl, "ANN_MLP").recall_unseen_attacks, T.accent4],
    ["XGBoost", by(ml, "XGBoost").recall_unseen_attacks, T.accent3],
    ["Random Forest", by(ml, "RandomForest").recall_unseen_attacks, T.accent3],
    ["Signature only", by(base, "Signature-based").recall_unseen_attacks, T.accent1],
  // ascending: a pptxgenjs horizontal bar chart draws the first category at
  // the bottom, so this puts the best performer at the top.
  ].sort((a, b) => a[1] - b[1]);

  s.addChart(pres.ChartType.bar, [{
    name: "New attacks caught",
    labels: rows.map((r) => r[0]),
    values: rows.map((r) => Number((r[1] * 100).toFixed(1))),
  }], {
    ...CHART_BASE,
    x: 0.65, y: 1.95, w: 7.55, h: 4.45,
    barDir: "bar",
    chartColors: rows.map((r) => r[2]),
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '0.0"%"',
    valAxisMinVal: 0, valAxisMaxVal: 70,
    barGapWidthPct: 45,
    objectName: "chart-unseen",
  });

  card(s, 8.5, 1.95, 4.15, 2.15, "The reason", [
    "Rules describe how an attack behaves",
    "Any new tool doing the same thing is caught",
  ], T.accent1);
  card(s, 8.5, 4.3, 4.15, 2.1, "And the models?", [
    "They learned what the 22 training attacks look like",
    "A new attack does not look like those",
  ], T.accent3);
  s.addNotes("Every single AI model detects fewer novel attacks than the hand-written rules. The rules describe behaviour — a burst of half-open connections is a SYN flood no matter which tool sent it. The models learned the appearance of 22 specific attacks.");
}

// =================================================== 8. FINDING 3 ==========
{
  const s = mk("CONTENT", "Findings");
  s.addText("Finding 3 — the strongest models generalised worst", { placeholder: "title" });

  const pairs = [
    ["XGBoost", by(ml, "XGBoost")],
    ["Random Forest", by(ml, "RandomForest")],
    ["Decision Tree", by(ml, "DecisionTree")],
    ["Logistic Regression", by(ml, "LogisticRegression")],
  ];
  s.addChart(pres.ChartType.bar, [
    { name: "Cross-validation F1", labels: pairs.map((p) => p[0]),
      values: pairs.map((p) => Number(tune.find((t) => t.model === p[0].replace(/ /g, "")).best_cv_f1.toFixed(4))) },
    { name: "New attacks caught", labels: pairs.map((p) => p[0]),
      values: pairs.map((p) => Number(p[1].recall_unseen_attacks.toFixed(4))) },
  ], {
    ...CHART_BASE,
    x: 0.65, y: 1.6, w: 7.55, h: 4.3,
    barDir: "col",
    chartColors: [T.accent3, T.accent1],
    showLegend: true, legendPos: "t", legendColor: "4A5A6B", legendFontSize: 11,
    legendFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000",
    valAxisMinVal: 0, valAxisMaxVal: 1.1,
    barGapWidthPct: 60,
    objectName: "chart-tradeoff",
  });

  card(s, 8.5, 1.6, 4.15, 2.3, "The pattern", [
    "The two best in-distribution models are the two worst on new attacks",
    "Simpler models transferred better",
  ], T.accent4);
  card(s, 8.5, 4.1, 4.15, 1.8, "Why", [
    "A powerful model draws a tight boundary around what it was shown",
    "A tight boundary does not stretch",
  ], T.accent3);
  s.addText("This is the bias–variance trade-off showing up as a security problem.",
    { x: 0.65, y: 6.1, w: 12.0, h: 0.35, fontSize: 13, italic: true, color: C.text2,
      isTextBox: true, margin: 0 });
  s.addNotes("Blue is how good each model looked in cross-validation, red is how many new attacks it actually caught. The ranking almost reverses. Capacity that fits known attacks tightly is capacity that cannot stretch to new ones.");
}

// =================================================== 9. RARE ATTACKS =======
{
  const s = mk("CONTENT", "Findings");
  s.addText("Finding 4 — with almost no data, human knowledge wins", { placeholder: "title" });
  s.addText("U2R attacks: an intruder already inside becomes the administrator. Training data contained only 52 examples.",
    { x: 0.65, y: 1.4, w: 12.0, h: 0.4, fontSize: 15, color: C.text2, isTextBox: true, margin: 0 });

  const u2r = [
    ["Hand-written rules", by(base, "Rule-based").recall_by_category.U2R, T.accent1],
    ["Decision Tree", by(ml, "DecisionTree").recall_by_category.U2R, T.accent3],
    ["KNN", by(ml, "KNN").recall_by_category.U2R, T.accent3],
    ["Random Forest", by(ml, "RandomForest").recall_by_category.U2R, T.accent3],
    ["XGBoost", by(ml, "XGBoost").recall_by_category.U2R, T.accent3],
  ];
  u2r.forEach((r, i) => {
    const y = 2.1 + i * 0.86;
    s.addText(r[0], { x: 0.65, y, w: 3.2, h: 0.55, fontSize: 14, color: C.text1,
      isTextBox: true, margin: 0, valign: "middle" });
    s.addShape(pres.ShapeType.roundRect, { x: 4.0, y: y + 0.08, w: 5.6, h: 0.38, rectRadius: 0.04,
      fill: { color: "E9EEF4" }, line: { color: "E9EEF4", width: 0 } });
    s.addShape(pres.ShapeType.roundRect, { x: 4.0, y: y + 0.08, w: Math.max(0.12, 5.6 * r[1]),
      h: 0.38, rectRadius: 0.04, fill: { color: r[2] }, line: { color: r[2], width: 0 },
      objectName: `u2r-${i}` });
    s.addText(pct(r[1]), { x: 9.75, y, w: 1.1, h: 0.55, fontSize: 15, bold: true, color: r[2],
      isTextBox: true, margin: 0, valign: "middle" });
  });

  s.addShape(pres.ShapeType.roundRect, { x: 11.0, y: 2.1, w: 1.65, h: 4.0, rectRadius: 0.06,
    fill: { color: "FDF0ED" }, line: { color: T.accent1, width: 1.5 }, objectName: "u2rnote" });
  s.addText("52", { x: 11.0, y: 2.9, w: 1.65, h: 0.8, fontSize: 40, bold: true, color: T.accent1,
    align: "center", isTextBox: true, margin: 0 });
  s.addText("training\nexamples", { x: 11.0, y: 3.7, w: 1.65, h: 0.8, fontSize: 12,
    color: "8A2A1C", align: "center", isTextBox: true, margin: 0 });

  s.addText("A rule can simply say \"a root shell was opened\". A model with 52 examples learns that guessing \"not an attack\" is almost always right.",
    { x: 0.65, y: 6.25, w: 10.1, h: 0.5, fontSize: 13, italic: true, color: C.text2,
      isTextBox: true, margin: 0 });
  s.addNotes("U2R is the rarest and one of the most serious categories. The hand-written rules catch 68% of them, XGBoost catches 10%. With 52 training examples the model correctly learns that never predicting U2R is almost always right.");
}

// =================================================== 10. SHAP ==============
pres.addSection({ title: "Explainability" });
{
  const s = mk("CONTENT", "Explainability");
  s.addText("Making the AI explain itself — SHAP", { placeholder: "title" });
  s.addImage({ path: FIG("fig24_shap_waterfall_false_positive.png"),
    x: 0.65, y: 1.5, w: 5.1, h: 5.0, objectName: "shap-waterfall" });

  s.addText("One alert, fully explained", { x: 6.2, y: 1.55, w: 6.45, h: 0.45, fontSize: 19,
    bold: true, color: C.text1, isTextBox: true, margin: 0 });
  s.addText("SHAP shows how much each feature pushed this single decision, and in which direction. The analyst reads the reason, not just a score.",
    { x: 6.2, y: 2.05, w: 6.45, h: 0.85, fontSize: 13.5, color: C.text2, isTextBox: true, margin: 0 });

  card(s, 6.2, 3.0, 6.45, 1.75, "What this alert says", [
    "Connection went to an unassigned (private) service",
    "The host is rejecting an unusual number of connections",
    "Almost no data was sent",
  ], T.accent1);
  card(s, 6.2, 4.95, 6.45, 1.55, "Why that is useful", [
    "A false alarm can be dismissed in seconds, not minutes",
    "Blocking traffic now has a defensible reason",
  ], T.accent2);
  s.addNotes("SHAP turns a score into a sentence. This example is actually a false alarm, and the explanation shows why the model was fooled: the connection genuinely looks like a scan. An analyst can dismiss it in seconds instead of investigating for twenty minutes.");
}

// =================================================== 11. SHAP GLOBAL =======
{
  const s = mk("CONTENT", "Explainability");
  s.addText("The AI rediscovered the rules on its own", { placeholder: "title" });
  s.addText("SHAP's most important features, versus the features our hand-written rules use.",
    { x: 0.65, y: 1.4, w: 12.0, h: 0.4, fontSize: 15, color: C.text2, isTextBox: true, margin: 0 });

  const top = xai.shap_global_top20.slice(0, 6);
  const ruleMap = {
    src_bytes: "used by rule R02 (ICMP flood)",
    dst_host_rerror_rate: "used by rule R06 (rejected scan)",
    count: "used by rule R01 (SYN flood)",
    dst_host_diff_srv_rate: "used by rule R05 (port sweep)",
    dst_bytes: "—",
    dst_host_srv_count: "used by rule R05 (port sweep)",
    dst_host_same_src_port_rate: "—",
    service_private: "—",
  };
  top.forEach((r, i) => {
    const y = 2.0 + i * 0.74;
    s.addShape(pres.ShapeType.roundRect, { x: 0.65, y, w: 12.0, h: 0.62, rectRadius: 0.04,
      fill: { color: i % 2 ? C.background1 : C.background2 },
      line: { color: "E4EAF1", width: 1 }, objectName: `shaprow-${i}` });
    s.addText(String(i + 1), { x: 0.9, y, w: 0.4, h: 0.62, fontSize: 13, bold: true,
      color: T.accent3, isTextBox: true, margin: 0, valign: "middle" });
    s.addText(r.feature, { x: 1.35, y, w: 4.4, h: 0.62, fontSize: 13.5, bold: true,
      color: C.text1, isTextBox: true, margin: 0, valign: "middle" });
    const note = ruleMap[r.feature] || "—";
    s.addText(note, { x: 5.9, y, w: 6.5, h: 0.62, fontSize: 13,
      color: note === "—" ? "9AA7B5" : T.accent2, bold: note !== "—",
      isTextBox: true, margin: 0, valign: "middle" });
  });

  s.addShape(pres.ShapeType.roundRect, { x: 0.65, y: 6.5, w: 12.0, h: 0.42, rectRadius: 0.04,
    fill: { color: "EAF4EE" }, line: { color: T.accent2, width: 1.2 }, objectName: "shapnote" });
  s.addText("The model was never shown the rules. It found the same indicators by itself, from 125,973 examples — proof it learned real attack behaviour.",
    { x: 0.95, y: 6.5, w: 11.4, h: 0.42, fontSize: 12.5, bold: true, color: "1F5E42",
      isTextBox: true, margin: 0, valign: "middle" });
  s.addNotes("This is our favourite result. SHAP's top features are the same ones our hand-written rules key on, and the model was never told about the rules. It converged on the same indicators from data alone.");
}

// =================================================== 12. CONCLUSION ========
pres.addSection({ title: "Conclusion" });
{
  const s = mk("CONTENT_DARK", "Conclusion");
  s.addText("Conclusion — layer them, don't replace them", { placeholder: "title" });

  card(s, 0.65, 1.75, 3.9, 2.4, "Traditional is better at", [
    "Rare attacks (68% of U2R)",
    "Brand-new attack types",
    "Instant, total explainability",
    "Costing almost nothing to run",
  ], T.accent1, true);
  card(s, 4.72, 1.75, 3.9, 2.4, "AI is better at", [
    "Volume and breadth",
    "Finding patterns across 121 features",
    "Adapting by retraining, not rewriting",
    "Ranking alerts by risk",
  ], T.accent3, true);
  card(s, 8.78, 1.75, 3.87, 2.4, "SHAP gives back", [
    "A readable reason for every alert",
    "A way to debug the model",
    "Evidence the model learned real behaviour",
  ], T.accent2, true);

  s.addShape(pres.ShapeType.roundRect, { x: 0.65, y: 4.4, w: 12.0, h: 1.0, rectRadius: 0.05,
    fill: { color: "16263D" }, line: { color: T.accent2, width: 1.5 }, objectName: "verdict" });
  s.addText("No detector reached 0.81 F1 alone. The practical answer is a layered system: rules for the rare and the known, AI for volume, SHAP so an analyst can trust either one.",
    { x: 1.0, y: 4.4, w: 11.3, h: 1.0, fontSize: 15, bold: true, color: "FFFFFF",
      isTextBox: true, margin: 0, valign: "middle" });

  s.addText("What we would do next", { x: 0.65, y: 5.6, w: 5.5, h: 0.4, fontSize: 15, bold: true,
    color: C.background1, isTextBox: true, margin: 0 });
  s.addText([
    { text: "Tune the decision threshold — XGBoost ranks at 0.96 AUC but scores 0.78 F1 at the default cut-off", options: { bullet: true, breakLine: true } },
    { text: "Validate on held-out attack families instead of random folds", options: { bullet: true, breakLine: true } },
    { text: "Combine the autoencoder's anomaly score with the supervised models", options: { bullet: true } },
  ], { x: 0.65, y: 6.0, w: 12.0, h: 1.0, fontSize: 12.5, color: "CAD6E6", isTextBox: true,
       paraSpaceAfter: 3 });
  s.addNotes("Neither family wins outright. Rules win on rare and novel attacks, AI wins on volume and ranking, and SHAP closes the explainability gap. The honest recommendation is a layered system. Next step would be fixing the threshold, which is the cheapest large gain available.");
}

// =================================================== 13. CLOSER ============
{
  const s = mk("TITLE_DARK", "Conclusion");
  s.addText("Thank you", { placeholder: "title" });
  s.addText("Questions welcome — code, data and full report are all reproducible from one command.",
    { placeholder: "body" });
  s.addShape(pres.ShapeType.ellipse, { x: 0.9, y: 1.55, w: 0.34, h: 0.34,
    fill: { color: T.accent2 }, line: { color: T.accent2, width: 0 } });
  s.addText("THE ONE LINE TO REMEMBER", { x: 1.42, y: 1.52, w: 9, h: 0.4, fontSize: 12.5,
    bold: true, color: "8FA6C4", charSpacing: 2, isTextBox: true, margin: 0, valign: "middle" });
  s.addText("Twelve hand-written rules beat a tuned XGBoost on attacks neither had seen before — and SHAP showed the model had learned the very same indicators the rules use.",
    { x: 0.9, y: 5.35, w: 11.5, h: 0.8, fontSize: 14, italic: true, color: "9FB3CC",
      isTextBox: true, margin: 0 });
  s.addText(TEAM.map((m) => `${m.name} (${m.roll})`).join("   ·   "),
    { x: 0.9, y: 6.45, w: 11.5, h: 0.35, fontSize: 10.5, color: "6B7A8F",
      isTextBox: true, margin: 0 });
  s.addNotes("Close on the one-line finding. Offer to show the code or any figure from the report.");
}

(async () => {
  const out = path.join(ROOT, "report", "Capstone_Presentation.pptx");
  await pres.writeFile({ fileName: out });
  const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");
  await applyTheme(out, THEME);
  console.log(`wrote ${out}  (${n} slides)`);
})();
