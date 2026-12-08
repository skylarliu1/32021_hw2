# HW2 Report – Feature Store + ML Pipeline, and AutoML

Task: predict `total_lift` (deadlift + clean & jerk + snatch + back squat, in lb) from
athlete demographics and survey answers. All numbers below come from one full run of
`./run_all.sh` (AutoML budget 120 s per search). Test metrics are on the same 20% hold-out
set everywhere (6,009 athletes, seed 42). How to run the code: [README.md](README.md).

---

## Part A – Feature store with an ML pipeline

### A.1 Use athletes.csv

`common.clean()` filters the raw file from 423,006 rows to 30,043. It drops mostly-empty
columns, keeps rows with all demographics, lifts and survey answers, and removes impossible
values (placeholders like 8,388,607, heights outside 48–96 in, lifts above world-record level)
and "Decline to answer" respondents. The four lifts are summed into the target and then
removed from the inputs.

### A.2 Setup a ML pipeline in any MLOps platform of your choice

The platform is **MLflow** (tracking server on `sqlite:///mlflow.db`). `part_a.py` runs the
pipeline in three steps: `build_feature_store()` → `run_experiments()` → `compare_experiments()`.
Each experiment is one MLflow run in the `athletes_feature_store` experiment. It logs the feature
service name, hyperparameters, test metrics, energy and CO₂, three plots, and the XGBoost
model. `compare_experiments()` reads the runs back from MLflow to build the comparison.

![MLflow: the 4 Part A runs in the athletes_feature_store experiment. MLflow cuts off the exponent of the shallow runs' emissions (1.93e-7 and 1.71e-7 kg); exact values are in A.7.](docs/mlflow_runs.png)

### A.3 Use a feature store with the ML Pipeline

The feature store is **Feast** (local provider, file offline store; config in
`feature_repo/feature_store.yaml`). `build_feature_store()` registers one `athlete` entity,
two `FeatureView`s and two `FeatureService`s. Training never reads the CSV.
`common.load_training_data()` calls `get_historical_features()` with the feature service, and
the labels act as the entity dataframe in a point-in-time join.

![Feast UI: the two registered feature views, v1 (4 features) and v2 (46 features)](docs/feast_registry.png)

### A.4 Load your data and create features with different version

`part_a.features_v1()` and `features_v2()` build the two versions. `write_version()` saves each
one to parquet and registers it as `athlete_features_v1` / `athlete_features_v2`, with
services `athlete_service_v1` / `athlete_service_v2`.

- **v1, baseline (4 features):** `gender_male`, `age`, `height`, `weight`
- **v2, engineered (46 features):** v1 + `bmi`, `years_crossfit`, region one-hot, and yes/no
  flags for the diet, athletic-background, CrossFit-experience and training-schedule surveys

### A.5 Run experiments with the ML pipeline and feature store

`run_experiments()` trains one algorithm, XGBoost, on a 2 × 2 grid: 2 feature versions ×
2 hyperparameter sets = 4 MLflow runs. No AutoML is used in Part A.

- `hp_shallow`: 100 trees, depth 3, learning rate 0.1
- `hp_deep`: 400 trees, depth 8, learning rate 0.05, row/column subsampling 0.8

Each run asks Feast for its feature service by name, and the version is logged as an MLflow tag
and parameter. The MLflow screenshot in A.2 shows the four runs.

### A.6 Compare the results – quantitatively and qualitatively

**Quantitative** (`outputs/part_a/results.md`)

| Experiment | Features | Test RMSE (lb) | MAE (lb) | R² | Train time (s) |
|---|---:|---:|---:|---:|---:|
| xgb_v1_hp_shallow | 4 | 168.7 | 131.0 | 0.634 | 0.17 |
| xgb_v1_hp_deep | 4 | 170.2 | 131.9 | 0.628 | 1.44 |
| **xgb_v2_hp_shallow** | 46 | **144.4** | **110.8** | **0.732** | 0.19 |
| xgb_v2_hp_deep | 46 | 145.2 | 111.2 | 0.729 | 1.53 |

![Part A metrics](outputs/part_a/metrics.png)

- **The feature version matters much more than the hyperparameters.** Moving from v1 to v2
  cuts RMSE by 24–25 lb (14–15%) and raises R² from 0.63 to 0.73, whichever hyperparameter set is used.
- **The bigger model doesn't pay off.** `hp_deep` is slightly *worse* than `hp_shallow` on both
  feature versions and takes about 8× longer to train. With 24k rows and mostly binary features,
  the extra capacity fits noise.
- **Best model: `xgb_v2_hp_shallow`.** It is the most accurate and nearly the cheapest to train.

**Qualitative**

![Predicted vs actual](outputs/part_a/pred_vs_actual.png)

- *Predicted vs. actual:* the v1 models' predictions fall into two separate horizontal bands,
  one for women (about 700 lb) and one for men (about 1,150 lb). With only gender, age, height
  and weight, the model mostly predicts a gender average plus a small body-size adjustment.
  `v1_hp_shallow` also flattens out at about 1,300 lb, so it can't predict the strongest athletes.
  The v2 models give one continuous band along the diagonal: the survey features let them
  separate athletes of the same gender and size. All four models still overpredict weak lifters
  and underpredict strong ones (regression toward the mean).

![Residuals](outputs/part_a/residuals.png)

- *Residuals:* all four are centred at 0. The v2 histograms are visibly narrower, with most
  errors within ±300 lb, against roughly ±400 lb for v1.

![Feature importance](outputs/part_a/feature_importance.png)

- *Feature importance:* gender dominates every model. In v1 it carries over 90% of the gain.
  In v2 the next most important features are survey answers ("I train other people",
  "completed the CrossFit Level 1 course") ahead of height and weight, so training experience
  adds information that body measurements don't.

### A.7 Compare the carbon emissions for the different experiments

CodeCarbon samples power once per second, but one fit takes only 0.17–1.53 s. So each run
times one fit for `train_time_s`, then measures **20 fresh fits** inside one tracker and
divides by 20. One untracked warm-up fit runs before the first experiment, so library loading
isn't charged to it. Full log: `outputs/part_a/emissions.csv`.

| Experiment | Energy per fit (kWh) | CO₂ per fit (kg) | Relative to v1_shallow |
|---|---:|---:|---:|
| xgb_v1_hp_shallow | 7.95e-7 | 1.71e-7 | 1.0× |
| xgb_v2_hp_shallow | 8.96e-7 | 1.93e-7 | 1.1× |
| xgb_v1_hp_deep | 7.28e-6 | 1.57e-6 | 9.2× |
| xgb_v2_hp_deep | 7.81e-6 | 1.68e-6 | 9.8× |

- **The hyperparameter set drives emissions.** On the same features, `hp_deep` emits
  8.7–9.2× more CO₂ per fit than `hp_shallow`. That closely matches its 8.1–8.5× longer
  training time, so emissions here are essentially training time × machine power.
- **The feature version barely matters.** v2 adds 7–13% per fit, because 42 extra binary
  columns add little work per tree.
- **Accuracy and carbon don't trade off here.** The most accurate model (`v2_hp_shallow`)
  is the second-lowest emitter. `v1_hp_deep` is worse than it on both counts.
- The absolute amounts are tiny (about 0.2–1.7 mg of CO₂ per fit) because each fit runs in
  about a second on a laptop. The ratios are what carry over to larger data and repeated retraining.

---

## Part B – AutoML

**Platform AutoML: FLAML, run inside the MLflow pipeline.** MLflow has no AutoML of its own,
so `part_b.run_flaml()` runs FLAML (Microsoft's open-source AutoML library) as a pipeline step
and logs to the `athletes_automl_flaml` MLflow experiment. `part_b.run_h2o()` repeats the
analysis with H2O AutoML (`athletes_automl_h2o`). The tables below put FLAML and H2O side by side.
Full reports: `outputs/part_b/flaml_report.md` and `outputs/part_b/h2o_report.md`.

### B.1 Load the (same) athletes dataset

Both tools call `common.get_split()`. It loads the v2 features (46 columns) from Feast with
the same `athlete_service_v2` and the same 80/20 split (seed 42) as Part A, so every test number
is on the same 6,009 athletes.

### B.2 With your dataset use AutoML to find the best model

Each tool searched for 120 s on all 46 features. FLAML tried LightGBM, XGBoost, depth-limited
XGBoost, random forest, extra trees and a linear SGD model.

- **FLAML best: LightGBM**, validation RMSE 140.9, test RMSE 142.1. Its configuration uses
  1,649 very small trees (4 leaves each, learning rate 0.11). That agrees with Part A, where
  shallow trees beat deep ones.
- **H2O best: `StackedEnsemble_AllModels_3`**, cross-validated RMSE 139.2, test RMSE 142.8.

### B.3 Report any data insights from AutoML run

- **Target:** `total_lift` averages 1,019 lb (median 1,040, standard deviation 277).
- **Gender is the main driver.** Men average 1,141 lb and women 693 lb, and `gender_male` has
  the strongest correlation with the target (r = 0.72). FLAML gives it 58% of importance and H2O 44%.
- **Body size comes second.** Weight (r = 0.62) and height (r = 0.53) correlate strongly with the
  target. Once gender and weight are known, height adds little: both tools rank BMI and age above it.
- **How athletes train matters.** People who started CrossFit alone without a coach, coach others,
  or hold the Level 1 certificate lift more. People who started at an affiliate with a coach, or
  have no sports background outside CrossFit, lift less.
- **The data is imbalanced.** 73% of the cleaned athletes are male.

![FLAML feature importance](outputs/part_b/flaml_feature_importance.png)

H2O's explain plots add direction and model agreement (see B.9):

![H2O SHAP summary](outputs/part_b/h2o_shap_summary.png)

### B.4 What are the reported top 5 features?

FLAML and H2O agree exactly: **`gender_male`, `weight`, `bmi`, `age`, `years_crossfit`**.

### B.5 What are the top 3 models per validation score (RMSE, lb; lower is better)?

| | FLAML – all 46 features | FLAML – top 3 features | H2O – all 46 features | H2O – top 3 features |
|---|---|---|---|---|
| 1 | LightGBM 140.9 | Random forest 174.3 | StackedEnsemble_AllModels_3 139.2 | StackedEnsemble_BestOfFamily_4 174.3 |
| 2 | XGBoost 141.2 | XGBoost (depth-limited) 174.3 | StackedEnsemble_BestOfFamily_4 139.3 | StackedEnsemble_AllModels_3 174.3 |
| 3 | XGBoost (depth-limited) 141.5 | XGBoost 174.3 | StackedEnsemble_AllModels_2 139.6 | StackedEnsemble_AllModels_5 174.3 |

Both tools chose the same top-3 features: `gender_male`, `weight`, `bmi`.

The two tools rank differently. H2O's leaderboard ranks individual models, so its top 3 can all be
stacked ensembles. FLAML ranks the best trial of each model family. To compare like with like,
here is H2O's best model per algorithm family next to FLAML's:

| Family (best per family) | FLAML all | H2O all | FLAML top 3 | H2O top 3 |
|---|---:|---:|---:|---:|
| Gradient boosting (FLAML LightGBM/XGBoost, H2O GBM) | 140.9 | 139.7 | 174.3 | 174.4 |
| Random forest (FLAML rf, H2O DRF) | 148.3 | 143.4 | 174.3 | 181.5 |
| Extra trees | 146.1 | – | 177.8 | – |
| Linear (FLAML SGD, H2O GLM) | 168.1 | 149.0 | 236.0 | 182.7 |
| Neural network (H2O DeepLearning) | – | 143.5 | – | 174.6 |
| Stacked ensemble (H2O) | – | 139.2 | – | 174.3 |

Boosted trees score best in both tools, and H2O's ensemble improves on its best GBM by only
0.5 lb. The validation methods differ, so gaps of 1–2 lb are not meaningful. FLAML used a 10%
holdout on all features and 5-fold CV on the top 3 (it picks the method by data size); H2O used
5-fold CV for both.

**Effect of using only the top 3 features:** every model loses 33–35 lb of RMSE (about 140 → 174).
Age, years of CrossFit and the training survey carry real signal, so cutting to 3 features is a bad trade.

### B.6 What are the top 3 models per speed?

Ranked by training time of the best configuration per model (seconds):

| | FLAML – all features | FLAML – top 3 features | H2O – all features | H2O – top 3 features |
|---|---|---|---|---|
| 1 | Random forest 0.16 s | Extra trees 0.17 s | GBM_grid_1_model_20 0.02 s | GLM_1 0.011 s |
| 2 | XGBoost (depth-limited) 0.56 s | Random forest 0.40 s | GLM_1 0.08 s | GBM_grid_1_model_19 0.09 s |
| 3 | SGD 0.79 s | LightGBM 0.42 s | GBM_grid_1_model_19 0.14 s | GBM_lr_annealing_selection 0.09 s |

- **The fastest models are not the useful ones.** H2O's fastest model on all features
  (`GBM_grid_1_model_20`) has RMSE 197.6, against 149.0 and 142.5 for the next two (`GLM_1`, `GBM_grid_1_model_19`).
- **Ranked by prediction time per row instead**, the fastest models are linear (FLAML SGD,
  H2O GLM) and boosted trees. Random forest and extra trees, which are fast to train, are among
  the slowest to predict (FLAML all features: 0.006–0.011 ms/row, against 0.0007–0.003 for the rest).
- H2O lists a stacked ensemble's training time as the time to fit only the model that combines
  the others. `StackedEnsemble_AllModels_3` shows 0.31 s, but it contains a random forest that
  alone took 4.3 s. Its real training cost is much higher than the leaderboard says.

### B.7 How do the top models compare to Part A in validation score and speed?

Part A has no separate validation set, so the comparison uses the shared test set:

| Model | Test RMSE | Test R² | Train time of final model | Predict time (ms/row) | Search time |
|---|---:|---:|---:|---:|---:|
| Part A `xgb_v2_hp_shallow` | 144.4 | 0.732 | 0.19 s | 0.0023 | – (1 fit) |
| FLAML best (LightGBM, all features) | **142.1** | **0.741** | 2.35 s | 0.0045 | 122 s |
| H2O best (stacked ensemble, all features) | 142.8 | 0.738 | 0.31 s* | 0.0432† | 122 s |
| FLAML best (random forest, top 3) | 177.2 | 0.596 | 0.07 s | 0.0027 | 120 s |
| H2O best (stacked ensemble, top 3) | 177.4 | 0.596 | 0.15 s* | 0.0381† | 121 s |

\* Combining model only; the base models are not included (see B.6).
† Includes the round trip from Python to the H2O Java process.

- **Score:** with all features, both AutoML tools beat the hand-tuned XGBoost, but only by
  1.6–2.3 lb RMSE (about 1%) and 0.006–0.009 R². Part A's two hand-picked settings were already
  close to the best this data allows. With only the top 3 features, AutoML is about 33 lb *worse*
  than Part A, because the feature set matters more than the choice of algorithm.
- **Speed:** Part A is far cheaper. It is one 0.19 s fit, while each AutoML search took about
  2 minutes (roughly 650× the compute) to gain about 1%. The final models are also slower:
  FLAML's LightGBM takes about 12× longer to train, and H2O's ensemble predicts about 18× slower
  per row. Prediction times are rough: Part A's own number varied about 4× between runs
  (0.0005–0.0023 ms/row), because predicting 6,009 rows takes only milliseconds.
- **Conclusion:** for a 1% gain, Part A's model is the better production choice. AutoML is still
  useful because it confirmed that no other model family does meaningfully better.

### B.8 Is your platform AutoML no-code/low-code/full-code and why?

**FLAML in MLflow is full-code.** MLflow has no AutoML of its own and no interface for starting
a search. Everything is Python: loading features from Feast, calling `AutoML().fit(...)`, reading
the search log, and logging to MLflow. FLAML's API itself is close to low-code: the whole search
is one `fit()` call with a time budget. But it runs only inside code you write.

**H2O AutoML** as used here is also full-code, through its Python API. H2O can also be used as
**low-code/no-code** through *H2O Flow*, a browser notebook where you can import data, start
AutoML and view the leaderboard by clicking, without writing code.

### B.9 Repeat 2 – 5 using H2O AutoML

The H2O answers are in the H2O columns of the tables in B.5–B.7. Stated directly:

- **B.2 Best model:** `StackedEnsemble_AllModels_3`, cross-validated RMSE 139.2, test RMSE 142.8
  (R² 0.738). The best single model is `GBM_grid_1_model_15` (CV RMSE 139.7).
- **B.3 Data insights:** variable importance of the best GBM gives gender 44% and weight 30%,
  with everything else under 6% each. The SHAP plot adds direction:
  - being male adds about 80 lb and being female subtracts about 160–280 lb
  - heavier athletes and those with more years of CrossFit are predicted higher, and older athletes lower
  - living in Europe or Latin America, or having no sports background outside CrossFit, lowers the prediction
  - the top 20 models (GBMs and stacked ensembles) make almost perfectly correlated predictions,
    so stacking them adds little
- **B.4 Top 5 features:** `gender_male`, `weight`, `bmi`, `age`, `years_crossfit`, the same as FLAML.
- **B.5 Top 3 by validation score:** all features: `StackedEnsemble_AllModels_3` 139.2,
  `StackedEnsemble_BestOfFamily_4` 139.3, `StackedEnsemble_AllModels_2` 139.6.
  Top 3 features: `StackedEnsemble_BestOfFamily_4`, `StackedEnsemble_AllModels_3`,
  `StackedEnsemble_AllModels_5`, all 174.3.

H2O-only plots:

![H2O variable importance](outputs/part_b/h2o_varimp.png)
![H2O variable importance across models](outputs/part_b/h2o_varimp_heatmap.png)
![H2O model correlation](outputs/part_b/h2o_model_correlation.png)

The SHAP summary is shown in B.3. Full leaderboards are in `outputs/part_b/h2o_leaderboard_all.csv`
and `h2o_leaderboard_top3.csv`.
