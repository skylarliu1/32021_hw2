"""Part A: Feast feature store + MLflow pipeline, 4 experiments, comparison and carbon emissions.

Steps (each is one function, run in order by --step all):
  1. build_feature_store()   clean athletes.csv, build feature versions v1 and v2,
                             register them in Feast as FeatureViews + FeatureServices
  2. run_experiments()       XGBoost x {hp_shallow, hp_deep} x {v1, v2} = 4 MLflow runs,
                             features pulled from Feast, carbon measured with CodeCarbon
  3. compare_experiments()   read the 4 runs back from MLflow, write tables and plots

Outputs go to outputs/part_a/:
  results.csv / results.md      metrics + emissions per experiment
  metrics.png                   RMSE, R², train time, CO₂ per fit (one measure per panel)
  pred_vs_actual.png            2x2 grid of predicted-vs-actual plots
  residuals.png                 2x2 grid of residual histograms
  feature_importance.png        2x2 grid of feature importances
  emissions.csv                 CodeCarbon's own log

Run:  python part_a.py [--step features|train|compare|all]
Then: mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
"""
import argparse
import re
import time
from datetime import datetime, timedelta, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from codecarbon import EmissionsTracker
from feast import Entity, FeatureService, FeatureStore, FeatureView, Field, FileSource
from feast.types import Float64
from feast.value_type import ValueType
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from common import DATA, MLFLOW_URI, OUT_A, REPO, SEED, load_clean, load_training_data

EXPERIMENT = "athletes_feature_store"


# =============================================================================
# 1. Feature store: two feature versions registered in Feast
# =============================================================================
#   v1 (baseline)   : gender, age, height, weight
#   v2 (engineered) : v1 + BMI, years of CrossFit, region one-hot, and
#                     diet / background / experience / schedule survey flags
# Each version gets its own parquet file, FeatureView (athlete_features_v1/_v2) and
# FeatureService (athlete_service_v1/_v2), so training asks the store for a *named
# version* of the features. Labels (total_lift) live in a separate parquet that is
# used as the Feast entity dataframe.

FEATURE_TS = datetime(2026, 1, 1, tzinfo=timezone.utc)   # when the features were computed
LABEL_TS = datetime(2026, 6, 1, tzinfo=timezone.utc)     # when labels are observed (after features)
HOWLONG_YEARS = {"Less than 6 months": 0.25, "6-12 months": 0.75, "1-2 years": 1.5,
                 "2-4 years": 3.0, "4+ years": 5.0}

athlete = Entity(name="athlete", join_keys=["athlete_id"], value_type=ValueType.INT64)


def snake(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:60]


def multi_hot(series: pd.Series, prefix: str) -> pd.DataFrame:
    """Survey answers are '|'-separated multi-select strings -> one 0/1 column per answer."""
    dummies = series.str.get_dummies(sep="|")
    dummies.columns = [f"{prefix}_{snake(c)}" for c in dummies.columns]
    return dummies


def features_v1(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "athlete_id": df["athlete_id"],
        "gender_male": (df["gender"] == "Male").astype(float),
        "age": df["age"], "height": df["height"], "weight": df["weight"],
    })


def features_v2(df: pd.DataFrame) -> pd.DataFrame:
    out = features_v1(df)
    out["bmi"] = 703 * df["weight"] / df["height"] ** 2
    out["years_crossfit"] = df["howlong"].str.split("|").str[0].map(HOWLONG_YEARS)
    region = pd.get_dummies(df["region"].map(snake), prefix="region")
    parts = [out, region,
             multi_hot(df["eat"], "eat"), multi_hot(df["background"], "bg"),
             multi_hot(df["experience"], "exp"), multi_hot(df["schedule"], "sched")]
    out = pd.concat(parts, axis=1)
    return out.fillna(0)


def write_version(feats: pd.DataFrame, version: str) -> FeatureView:
    feats = feats.copy()
    cols = [c for c in feats.columns if c != "athlete_id"]
    feats[cols] = feats[cols].astype("float64")
    feats["event_timestamp"] = FEATURE_TS
    path = DATA / f"features_{version}.parquet"
    feats.to_parquet(path, index=False)
    return FeatureView(
        name=f"athlete_features_{version}",
        entities=[athlete],
        schema=[Field(name=c, dtype=Float64) for c in cols],
        source=FileSource(path=str(path), timestamp_field="event_timestamp"),
        ttl=timedelta(days=3650),
        online=False,
        tags={"version": version},
    )


def build_feature_store() -> None:
    df = load_clean()
    fv1 = write_version(features_v1(df), "v1")
    fv2 = write_version(features_v2(df), "v2")

    labels = df[["athlete_id", "total_lift"]].copy()
    labels["event_timestamp"] = LABEL_TS
    labels.to_parquet(DATA / "labels.parquet", index=False)

    store = FeatureStore(repo_path=str(REPO))
    store.apply([athlete, fv1, fv2,
                 FeatureService(name="athlete_service_v1", features=[fv1]),
                 FeatureService(name="athlete_service_v2", features=[fv2])])
    for fv in store.list_feature_views():
        print(f"registered {fv.name}: {len(fv.features)} features")


# =============================================================================
# 2. Experiments: 1 algorithm (XGBoost) x 2 hyperparameter sets x 2 feature versions
# =============================================================================
# For every run:
#   * features are pulled from the Feast store by feature-service name (v1 or v2)
#   * train_time_s is the time of one fit
#   * CodeCarbon measures N_REPEATS fresh fits, because one fit (0.1-1.3 s) is shorter
#     than CodeCarbon's 1 s sampling interval; per-fit energy/CO₂ = total / N_REPEATS
#   * metrics, params, plots and the model are logged to MLflow

HYPERPARAMS = {
    "hp_shallow": dict(n_estimators=100, max_depth=3, learning_rate=0.1, subsample=1.0),
    "hp_deep":    dict(n_estimators=400, max_depth=8, learning_rate=0.05, subsample=0.8,
                       colsample_bytree=0.8, min_child_weight=5),
}
FEATURE_VERSIONS = ["v1", "v2"]
N_REPEATS = 20


def make_plots(y_test, preds, model, feature_names, title) -> dict[str, plt.Figure]:
    figs = {}
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_test, preds, s=3, alpha=0.3)
    lim = [0, max(y_test.max(), preds.max())]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set(xlabel="Actual total_lift (lb)", ylabel="Predicted total_lift (lb)", title=title)
    fig.tight_layout()
    figs["pred_vs_actual.png"] = fig

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(y_test - preds, bins=60)
    ax.set(xlabel="Residual (actual - predicted, lb)", ylabel="Count", title=title)
    fig.tight_layout()
    figs["residuals.png"] = fig

    imp = pd.Series(model.feature_importances_, index=feature_names).nlargest(15)[::-1]
    fig, ax = plt.subplots(figsize=(6, 5))
    imp.plot.barh(ax=ax)
    ax.set(xlabel="Importance (gain)", title=title)
    fig.tight_layout()
    figs["feature_importance.png"] = fig
    return figs


def warm_up(store: FeatureStore) -> None:
    """One untracked fit so library loading / first-call overhead doesn't land in the first tracked run."""
    X, y = load_training_data(store, FEATURE_VERSIONS[0])
    XGBRegressor(random_state=SEED, n_jobs=-1, **HYPERPARAMS["hp_shallow"]).fit(X, y)


def run_one(store: FeatureStore, version: str, hp_name: str) -> None:
    X, y = load_training_data(store, version)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    params = HYPERPARAMS[hp_name]
    run_name = f"xgb_{version}_{hp_name}"

    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags({"feature_version": version, "hp_set": hp_name})
        mlflow.log_params({"feature_service": f"athlete_service_{version}",
                           "n_features": X.shape[1], "n_train": len(X_train),
                           "carbon_n_repeats": N_REPEATS, **params})

        # One timed fit: this is the model that gets evaluated and logged.
        model = XGBRegressor(random_state=SEED, n_jobs=-1, **params)
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_s = time.perf_counter() - t0

        # Carbon: N_REPEATS fresh fits inside one tracker, then divide.
        tracker = EmissionsTracker(project_name=run_name, output_dir=str(OUT_A),
                                   log_level="error", measure_power_secs=1)
        tracker.start()
        for _ in range(N_REPEATS):
            XGBRegressor(random_state=SEED, n_jobs=-1, **params).fit(X_train, y_train)
        emissions_total = tracker.stop()
        energy_total = tracker.final_emissions_data.energy_consumed

        t0 = time.perf_counter()
        preds = model.predict(X_test)
        predict_ms_per_row = (time.perf_counter() - t0) * 1000 / len(X_test)

        metrics = {
            "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
            "mae": float(mean_absolute_error(y_test, preds)),
            "r2": float(r2_score(y_test, preds)),
            "train_time_s": train_s,
            "predict_ms_per_row": predict_ms_per_row,
            "energy_kwh_per_fit": energy_total / N_REPEATS,
            "emissions_kg_per_fit": emissions_total / N_REPEATS,
            "energy_kwh_total": energy_total,
            "emissions_kg_total": emissions_total,
        }
        mlflow.log_metrics(metrics)
        for name, fig in make_plots(y_test, preds, model, X.columns, run_name).items():
            mlflow.log_figure(fig, name, save_kwargs={"bbox_inches": "tight"})
            plt.close(fig)
        mlflow.xgboost.log_model(model, name="model", input_example=X_test.head(5))
        print(f"{run_name:<22} rmse={metrics['rmse']:.1f}  r2={metrics['r2']:.3f}  "
              f"train={train_s:.2f}s  co2/fit={metrics['emissions_kg_per_fit']:.2e} kg")


def run_experiments() -> None:
    OUT_A.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)
    store = FeatureStore(repo_path=str(REPO))
    warm_up(store)
    for version in FEATURE_VERSIONS:
        for hp_name in HYPERPARAMS:
            run_one(store, version, hp_name)


# =============================================================================
# 3. Comparison: quantitative (metrics), qualitative (plots), carbon
# =============================================================================

COLORS = {"v1": "#257de0", "v2": "#f47230"}   # one fixed hue per feature version
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
METRICS = [("rmse", "RMSE (lb) - lower is better"), ("r2", "R² - higher is better"),
           ("train_time_s", "Training time per fit (s)"), ("emissions_kg_per_fit", "CO₂ per fit (kg)")]
RESULT_COLS = ["run_name", "feature_version", "hp_set", "n_features", "rmse", "mae", "r2",
               "train_time_s", "predict_ms_per_row", "energy_kwh_per_fit", "emissions_kg_per_fit",
               "energy_kwh_total", "emissions_kg_total"]


def latest_runs() -> pd.DataFrame:
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT], order_by=["start_time DESC"])
    runs = runs[runs["status"] == "FINISHED"].drop_duplicates("tags.mlflow.runName")
    runs = runs.rename(columns=lambda c: c.split(".", 1)[1] if c.startswith(("metrics.", "params.", "tags.")) else c)
    runs = runs.rename(columns={"mlflow.runName": "run_name"})
    return runs.sort_values(["feature_version", "hp_set"]).reset_index(drop=True)


def metric_chart(runs: pd.DataFrame) -> None:
    hp_sets = sorted(runs["hp_set"].unique())
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    width = 0.38
    for ax, (col, label) in zip(axes, METRICS):
        for i, version in enumerate(["v1", "v2"]):
            sub = runs[runs["feature_version"] == version].set_index("hp_set").loc[hp_sets]
            xs = [x + (i - 0.5) * (width + 0.02) for x in range(len(hp_sets))]
            bars = ax.bar(xs, sub[col], width, color=COLORS[version], label=f"features {version}")
            fmt = ("{:.2e}" if col == "emissions_kg_per_fit" else "{:.3f}" if col == "r2"
                   else "{:.1f}" if col == "rmse" else "{:.2f}")
            ax.bar_label(bars, [fmt.format(v) for v in sub[col]], fontsize=8, color=TEXT, padding=2)
        ax.set_xticks(range(len(hp_sets)), hp_sets, color=TEXT)
        ax.set_title(label, fontsize=10, color=TEXT, loc="left")
        ax.tick_params(colors=MUTED, length=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.margins(y=0.15)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("Part A: XGBoost - 2 feature versions x 2 hyperparameter sets", x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT_A / "metrics.png", dpi=150)
    plt.close(fig)


def artifact_grid(runs: pd.DataFrame, artifact: str) -> None:
    """2x2 grid of one plot type, downloaded from each run's MLflow artifacts."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 11))
    for ax, (_, run) in zip(axes.flat, runs.iterrows()):
        path = mlflow.artifacts.download_artifacts(run_id=run["run_id"], artifact_path=artifact)
        ax.imshow(mpimg.imread(path))
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT_A / artifact, dpi=150)
    plt.close(fig)


def compare_experiments() -> None:
    mlflow.set_tracking_uri(MLFLOW_URI)
    OUT_A.mkdir(parents=True, exist_ok=True)
    runs = latest_runs()
    table = runs[RESULT_COLS]
    table.to_csv(OUT_A / "results.csv", index=False)
    (OUT_A / "results.md").write_text(table.to_markdown(index=False, floatfmt=".4g"))
    print(table.to_string(index=False))

    metric_chart(runs)
    for artifact in ["pred_vs_actual.png", "residuals.png", "feature_importance.png"]:
        artifact_grid(runs, artifact)
    print(f"\nwrote tables and charts to {OUT_A}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--step", choices=["features", "train", "compare", "all"], default="all")
    step = parser.parse_args().step
    if step in ("features", "all"):
        build_feature_store()
    if step in ("train", "all"):
        run_experiments()
    if step in ("compare", "all"):
        compare_experiments()
