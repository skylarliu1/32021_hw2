# HW2 – Feature Store + ML Pipeline, and AutoML

This project predicts **`total_lift`** (deadlift + clean & jerk + snatch + back squat, in lb)
for CrossFit Games athletes in `athletes.csv`, as a regression task. The four individual
lifts are removed from the inputs so the model can't add them up. **Part A** builds two
feature versions in a Feast feature store and trains XGBoost on a 2 × 2 grid
(feature version × hyperparameter set). Every run is tracked in MLflow, with carbon measured by CodeCarbon.
**Part B** runs FLAML AutoML (inside the MLflow pipeline) and H2O AutoML on the same features
and the same train/test split, and compares them with Part A.

**Written answers to every assignment question: [REPORT.md](REPORT.md).**

## Stack

| Role | Tool |
|---|---|
| MLOps platform (pipeline, experiment tracking, model registry) | MLflow |
| Feature store | Feast (local provider, file offline store) |
| Carbon emissions | CodeCarbon |
| Platform AutoML (Part B) | FLAML (runs inside the MLflow pipeline) |
| Second AutoML (Part B) | H2O AutoML |

## Setup and run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
brew install openjdk@17            # Java for H2O (only needed for part_b.py --tool h2o/all)
# put athletes.csv in the repo root, then:
./run_all.sh                       # ~11 min; ./run_all.sh 30 for a ~4 min smoke test
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001   # browse runs at http://127.0.0.1:5001
```

Single steps:

```bash
.venv/bin/python part_a.py --step features|train|compare|all     # default all
.venv/bin/python part_b.py --tool flaml|h2o|all --budget 120      # needs part_a.py first
```

Export REPORT.pdf (needs `brew install pandoc tectonic`; run from the repo root so image paths resolve):

```bash
pandoc REPORT.md -o REPORT.pdf --pdf-engine=tectonic \
  --lua-filter=docs/pdf_filter.lua -H docs/pdf_header.tex \
  -V geometry:margin=2cm -V mainfont="Helvetica Neue" -V monofont="Menlo" -V fontsize=10pt \
  -V colorlinks=true --resource-path=.
```

## Files

```
README.md                    this file
REPORT.md                    written answers for Part A and Part B, with figures
REPORT.pdf                   REPORT.md exported with pandoc (command above)
requirements.txt             pinned Python dependencies
run_all.sh                   fresh start, then part_a.py and part_b.py
common.py                    paths, constants, cleaning, Feast loading, shared train/test split
part_a.py                    Part A: feature store, 4 experiments, comparison and carbon
part_b.py                    Part B: FLAML and H2O AutoML reports
feature_repo/feature_store.yaml   Feast repo config (registry is regenerated in feature_repo/data/)
outputs/part_a/              results table, metric chart, 2×2 plot grids, CodeCarbon log
outputs/part_b/              FLAML and H2O reports, leaderboards, H2O explain plots
docs/                        screenshots of the MLflow UI and Feast registry
docs/pdf_filter.lua          pandoc filter: placeholder for missing images, table column widths
docs/pdf_header.tex          LaTeX header: fonts, → glyph, smaller table font, figures kept in place
```

## Pipeline

```
athletes.csv ─► common.clean() ─► part_a.build_feature_store() ─► Feast store
                (filter junk rows)   ├─ athlete_features_v1 / athlete_service_v1  (4 features)
                                     └─ athlete_features_v2 / athlete_service_v2  (46 features)
                                                  │  common.load_training_data(): get_historical_features(feature service)
                                                  ▼
                  part_a.run_experiments()   XGBoost × {hp_shallow, hp_deep} × {v1, v2}
                                                  │  MLflow run + CodeCarbon tracker per experiment
                                                  ▼
                  part_a.compare_experiments()  ─► outputs/part_a/
                  part_b.run_flaml()            ─► outputs/part_b/flaml_*
                  part_b.run_h2o()              ─► outputs/part_b/h2o_*
```

**Cleaning** (`common.clean()`): drops mostly-empty columns; keeps rows that have all
demographics, lifts and survey answers; removes impossible values (placeholders like
8,388,607, heights outside 48–96 in, lifts above world-record level) and "Decline to
answer" respondents. 423,006 rows → 30,043.

**Feature versions** (`part_a.features_v1()` / `features_v2()`):
- **v1, baseline:** `gender_male`, `age`, `height`, `weight`
- **v2, engineered:** v1 + `bmi`, `years_crossfit`, region one-hot, and yes/no flags
  for the diet, athletic-background, CrossFit-experience and training-schedule surveys

**Hyperparameter sets** (`part_a.HYPERPARAMS`):
- `hp_shallow`: 100 trees, depth 3, learning rate 0.1
- `hp_deep`: 400 trees, depth 8, learning rate 0.05, row/column subsampling 0.8

All experiments, including Part B, share one 80/20 train/test split (seed 42), so
test metrics are directly comparable.

## Notes

- **Carbon:** one XGBoost fit (0.1–1.5 s) is shorter than CodeCarbon's 1 s sampling
  interval, so each experiment measures 20 fresh fits inside one tracker and reports the
  total ÷ 20. `train_time_s` is timed on a separate single fit, and one untracked warm-up fit runs first.
- **Speed in FLAML** is the training time and prediction time per row of each model
  family's best trial, read from FLAML's search log. **Speed in H2O** is the
  leaderboard's `training_time_ms` and `predict_time_per_row_ms`.
- **Validation score:** FLAML picks holdout or cross-validation by data size (10% holdout on
  all 46 features, 5-fold CV on the top 3). H2O uses 5-fold cross-validated RMSE.
- `h2o` is pinned to 3.46.0.12 because 3.48+ needs an enterprise license to start.
- H2O needs Java 17 (`brew install openjdk@17`). `part_b.py` sets `JAVA_HOME` to it
  only when running H2O.
- H2O's XGBoost isn't available on Apple Silicon, so H2O AutoML skips it there.
- AutoML results vary between runs, because they depend on the time budget and machine speed.
