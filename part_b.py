"""Part B: AutoML with FLAML (the platform AutoML, run inside the MLflow pipeline) and H2O AutoML.

Both tools use the same Feast v2 features and the same 80/20 train/test split as Part A.
Each tool searches twice: on all 46 features, then on the top TOP_K (=3) features it reported.

Each report answers:
  * data insights            (target stats, correlations, feature importance / H2O explain plots)
  * top 5 features
  * top 3 models by validation score  - all features, then top-3 features only
  * top 3 models by speed             - all features, then top-3 features only
  * comparison with the best Part A model on the shared test set

Outputs go to outputs/part_b/:
  flaml_report.md, flaml_feature_importance.png, flaml_all.log, flaml_top3.log
  h2o_report.md, h2o_leaderboard_all.csv, h2o_leaderboard_top3.csv,
  h2o_varimp.png, h2o_varimp_heatmap.png, h2o_shap_summary.png, h2o_model_correlation.png

H2O needs Java 17 (brew install openjdk@17); FLAML-only runs don't.
Run:  python part_b.py [--tool flaml|h2o|all] [--budget SECONDS]     (part_a.py must have run first)
"""
import argparse
import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

from common import MLFLOW_URI, OUT_B, SEED, TOP_K, get_split, md_table, part_a_best

CMP_KEYS = ["test_rmse", "test_r2", "train_time_s", "predict_ms_per_row"]


def part_a_row() -> dict:
    a = part_a_best()
    return {"model": f"Part A {a['run_name']}", "test_rmse": a["rmse"], "test_r2": a["r2"],
            "train_time_s": a["train_time_s"], "predict_ms_per_row": a["predict_ms_per_row"]}


# =============================================================================
# FLAML
# =============================================================================
# FLAML searches several model families (LightGBM, XGBoost, random forest, extra trees,
# linear SGD, ...) and their hyperparameters within a time budget. "Validation score"
# is the best validation RMSE each family reached; "speed" is that best trial's training
# time and prediction time per row (both read from FLAML's search log).

def flaml_per_estimator_summary(log_path) -> pd.DataFrame:
    """Best trial per model family from FLAML's JSON-lines log."""
    rows = []
    with open(log_path) as f:
        for line in f:
            rec = json.loads(line)
            if "learner" not in rec:
                continue
            rows.append({
                "model": rec["learner"],
                "val_rmse": rec["validation_loss"],
                "train_time_s": rec["trial_time"],
                "pred_time_ms_per_row": (rec.get("logged_metric") or {}).get("pred_time", np.nan) * 1000,
                "sample_size": rec["sample_size"],
            })
    trials = pd.DataFrame(rows)
    best = trials.sort_values("val_rmse").drop_duplicates("model")
    return best.reset_index(drop=True)


def gain_importance(est) -> np.ndarray:
    """Gain-based importance (LightGBM's default counts splits, which over-ranks continuous features)."""
    if hasattr(est, "booster_"):                       # LightGBM
        return est.booster_.feature_importance(importance_type="gain")
    return est.feature_importances_                    # XGBoost (gain) / sklearn trees (impurity)


def flaml_search(X_train, y_train, X_test, y_test, label: str, budget: int):
    from flaml import AutoML

    log_path = OUT_B / f"flaml_{label}.log"
    automl = AutoML()
    t0 = time.perf_counter()
    automl.fit(X_train, y_train, task="regression", metric="rmse", time_budget=budget,
               seed=SEED, log_file_name=str(log_path), log_type="all",  # log every trial, not just improvements
               verbose=0, mlflow_logging=False)
    search_s = time.perf_counter() - t0

    summary = flaml_per_estimator_summary(log_path)
    t0 = time.perf_counter()
    preds = automl.predict(X_test)
    pred_ms = (time.perf_counter() - t0) * 1000 / len(X_test)
    test = {
        "best_model": automl.best_estimator,
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
        "test_r2": float(r2_score(y_test, preds)),
        "train_time_s": automl.best_config_train_time,
        "predict_ms_per_row": pred_ms,
        "search_time_s": search_s,
    }
    mlflow.log_metrics({f"{label}_{k}": v for k, v in test.items() if k != "best_model"})
    mlflow.log_param(f"{label}_best_model", automl.best_estimator)
    mlflow.log_param(f"{label}_best_config", json.dumps(automl.best_config))
    mlflow.log_artifact(str(log_path))
    return automl, summary, test


def flaml_insights(X, y, importance: pd.Series) -> str:
    df = X.assign(total_lift=y.values)
    by_gender = df.groupby(df["gender_male"].map({1.0: "Male", 0.0: "Female"}))["total_lift"].describe()
    corr = df.corr(numeric_only=True)["total_lift"].drop("total_lift")
    corr = corr.reindex(corr.abs().sort_values(ascending=False).index).head(10)
    lines = [
        f"- Rows used for training: {len(df):,}; features: {X.shape[1]}",
        f"- total_lift: mean {y.mean():.0f} lb, median {y.median():.0f} lb, std {y.std():.0f} lb",
        "\n**total_lift by gender**\n", by_gender.round(0).to_markdown(),
        "\n**Strongest linear correlations with total_lift**\n",
        corr.round(3).to_frame("corr").to_markdown(),
        "\n**Feature importance of the best model (top 10)**\n",
        importance.head(10).round(4).to_frame("importance").to_markdown(),
    ]
    return "\n".join(lines)


def run_flaml(budget: int) -> None:
    mlflow.set_experiment("athletes_automl_flaml")
    report = [f"# Part B - FLAML AutoML (time budget {budget}s per search)\n"]

    with mlflow.start_run(run_name="flaml_automl"):
        # ---- all features -------------------------------------------------
        X_train, X_test, y_train, y_test = get_split()
        automl, summary_all, test_all = flaml_search(X_train, y_train, X_test, y_test, "all", budget)

        imp = pd.Series(gain_importance(automl.model.estimator), index=automl.feature_names_in_)
        imp = (imp / imp.sum()).sort_values(ascending=False)
        top5 = list(imp.index[:5])
        top_k = list(imp.index[:TOP_K])

        fig, ax = plt.subplots(figsize=(6, 5))
        imp.head(15)[::-1].plot.barh(ax=ax, color="#257de0")
        ax.set(xlabel="Normalised importance (gain)", title=f"FLAML best model ({automl.best_estimator})")
        fig.tight_layout()
        fig.savefig(OUT_B / "flaml_feature_importance.png", dpi=150, bbox_inches="tight")
        mlflow.log_figure(fig, "feature_importance.png")
        plt.close(fig)

        # ---- top-k features only -----------------------------------------
        X_train_k, X_test_k, y_train_k, y_test_k = get_split(top_k)
        _, summary_top, test_top = flaml_search(X_train_k, y_train_k, X_test_k, y_test_k, f"top{TOP_K}", budget)

        mlflow.log_param("top5_features", top5)
        report += ["## Data insights\n", flaml_insights(X_train, y_train, imp), "",
                   "## Top 5 features\n", "\n".join(f"{i}. {f}" for i, f in enumerate(top5, 1)), ""]
        for name, summary in [("all features", summary_all), (f"top {TOP_K} features {top_k}", summary_top)]:
            report += [f"## Top 3 models by validation score ({name})\n",
                       md_table(summary.sort_values("val_rmse").head(3)), "",
                       f"## Top 3 models by speed - training time of best trial ({name})\n",
                       md_table(summary.sort_values("train_time_s").head(3)), "",
                       f"## All model families tried ({name})\n", md_table(summary), ""]

        cmp = pd.DataFrame([
            part_a_row(),
            {"model": f"FLAML all ({test_all['best_model']})", **{k: test_all[k] for k in CMP_KEYS}},
            {"model": f"FLAML top{TOP_K} ({test_top['best_model']})", **{k: test_top[k] for k in CMP_KEYS}},
        ])
        report += ["## Comparison with Part A (same held-out test set)\n", md_table(cmp), "",
                   f"FLAML search wall-clock time: {test_all['search_time_s']:.0f}s (all) / "
                   f"{test_top['search_time_s']:.0f}s (top {TOP_K}), versus one fit for Part A.\n"]

        text = "\n".join(report)
        (OUT_B / "flaml_report.md").write_text(text)
        mlflow.log_text(text, "flaml_report.md")
        print(text)


# =============================================================================
# H2O AutoML
# =============================================================================
# Validation score = 5-fold cross-validated RMSE from the H2O leaderboard.
# Speed = training_time_ms / predict_time_per_row_ms from the leaderboard.
# h2o is imported only in this code path so FLAML-only runs don't need Java.

JAVA_17 = Path("/opt/homebrew/opt/openjdk@17")
TARGET = "total_lift"
LB_COLS = ["model_id", "algo", "rmse", "mae", "training_time_ms", "predict_time_per_row_ms"]


def h2o_frame(X: pd.DataFrame, y: pd.Series):
    import h2o
    return h2o.H2OFrame(X.assign(**{TARGET: y.values}))


def h2o_search(X_train, y_train, X_test, y_test, label: str, budget: int):
    import h2o
    from h2o.automl import H2OAutoML

    train = h2o_frame(X_train, y_train)
    test = h2o_frame(X_test, y_test)
    aml = H2OAutoML(max_runtime_secs=budget, seed=SEED, sort_metric="RMSE",
                    project_name=f"athletes_{label}", verbosity=None)
    t0 = time.perf_counter()
    aml.train(y=TARGET, training_frame=train)
    search_s = time.perf_counter() - t0

    lb = h2o.automl.get_leaderboard(aml, extra_columns="ALL").as_data_frame(use_multi_thread=True)
    lb = lb[LB_COLS]

    t0 = time.perf_counter()
    preds = aml.leader.predict(test).as_data_frame(use_multi_thread=True)["predict"].values
    pred_ms = (time.perf_counter() - t0) * 1000 / len(X_test)
    result = {
        "best_model": aml.leader.model_id,
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
        "test_r2": float(r2_score(y_test, preds)),
        "train_time_s": float(lb.iloc[0]["training_time_ms"]) / 1000,
        "predict_ms_per_row": pred_ms,
        "search_time_s": search_s,
    }
    mlflow.log_metrics({f"{label}_{k}": v for k, v in result.items() if k != "best_model"})
    mlflow.log_param(f"{label}_best_model", aml.leader.model_id)
    lb_path = OUT_B / f"h2o_leaderboard_{label}.csv"
    lb.to_csv(lb_path, index=False)
    mlflow.log_artifact(str(lb_path))
    return aml, lb, test, result


def h2o_best_single_model(lb):
    """Stacked ensembles have no variable importance -> use the best non-ensemble model."""
    import h2o
    model_id = lb[lb["algo"] != "StackedEnsemble"].iloc[0]["model_id"]
    return h2o.get_model(model_id)


def best_per_family(lb: pd.DataFrame) -> pd.DataFrame:
    """Best (lowest RMSE) leaderboard row per algorithm family - comparable to FLAML's per-family tables."""
    return lb.sort_values("rmse").drop_duplicates("algo").reset_index(drop=True)


def save_current_fig(name: str) -> None:
    fig = plt.gcf()
    fig.savefig(OUT_B / name, dpi=150, bbox_inches="tight")
    mlflow.log_artifact(str(OUT_B / name))
    plt.close("all")


def h2o_insights(aml, model, test, varimp: pd.DataFrame) -> str:
    # Plots from H2O's explain module, saved for the write-up.
    model.varimp_plot(num_of_features=15, server=True)
    save_current_fig("h2o_varimp.png")
    try:
        aml.varimp_heatmap()
        save_current_fig("h2o_varimp_heatmap.png")
    except Exception as e:  # not every leaderboard has >1 model with varimp
        print("varimp heatmap skipped:", e)
    if model.algo in ("gbm", "xgboost", "drf"):
        model.shap_summary_plot(test)
        save_current_fig("h2o_shap_summary.png")
    aml.model_correlation_heatmap(test)
    save_current_fig("h2o_model_correlation.png")

    return "\n".join([
        f"- Best single model used for insights: `{model.model_id}`",
        "- Plots: h2o_varimp.png, h2o_varimp_heatmap.png, h2o_shap_summary.png, h2o_model_correlation.png",
        "\n**Scaled variable importance (top 10)**\n",
        md_table(varimp.head(10)[["variable", "relative_importance", "scaled_importance", "percentage"]]),
    ])


def run_h2o(budget: int) -> None:
    if "JAVA_HOME" not in os.environ and JAVA_17.exists():
        os.environ["JAVA_HOME"] = str(JAVA_17)
        os.environ["PATH"] = f"{JAVA_17 / 'bin'}:{os.environ['PATH']}"
    import h2o

    h2o.init(nthreads=-1, max_mem_size="4G")
    h2o.no_progress()
    mlflow.set_experiment("athletes_automl_h2o")
    report = [f"# Part B - H2O AutoML (max_runtime_secs={budget} per run)\n",
              "Validation score = 5-fold cross-validated RMSE from the H2O leaderboard. "
              "Speed = training_time_ms / predict_time_per_row_ms from the leaderboard.\n"]

    try:
        with mlflow.start_run(run_name="h2o_automl"):
            # ---- all features -------------------------------------------------
            X_train, X_test, y_train, y_test = get_split()
            aml, lb_all, test_frame, res_all = h2o_search(X_train, y_train, X_test, y_test, "all", budget)

            single = h2o_best_single_model(lb_all)
            varimp = single.varimp(use_pandas=True)
            top5 = list(varimp["variable"][:5])
            top_k = list(varimp["variable"][:TOP_K])
            report += ["## Data insights\n", h2o_insights(aml, single, test_frame, varimp), "",
                       "## Top 5 features\n", "\n".join(f"{i}. {f}" for i, f in enumerate(top5, 1)), ""]
            mlflow.log_param("top5_features", top5)

            # ---- top-k features only -----------------------------------------
            X_train_k, X_test_k, y_train_k, y_test_k = get_split(top_k)
            _, lb_top, _, res_top = h2o_search(X_train_k, y_train_k, X_test_k, y_test_k, f"top{TOP_K}", budget)

            for name, lb in [("all features", lb_all), (f"top {TOP_K} features {top_k}", lb_top)]:
                report += [f"## Top 3 models by validation score ({name})\n",
                           md_table(lb.sort_values("rmse").head(3)), "",
                           f"## Top 3 models by speed - training time ({name})\n",
                           md_table(lb.sort_values("training_time_ms").head(3)), "",
                           f"## Top 3 models by speed - prediction time per row ({name})\n",
                           md_table(lb.sort_values("predict_time_per_row_ms").head(3)), "",
                           f"## Best model per algorithm family ({name})\n",
                           md_table(best_per_family(lb)), ""]

            cmp = pd.DataFrame([
                part_a_row(),
                {"model": f"H2O all ({res_all['best_model']})", **{k: res_all[k] for k in CMP_KEYS}},
                {"model": f"H2O top{TOP_K} ({res_top['best_model']})", **{k: res_top[k] for k in CMP_KEYS}},
            ])
            report += ["## Comparison with Part A (same held-out test set)\n", md_table(cmp), "",
                       "Note: H2O predict time includes the round trip from Python to the H2O JVM.\n",
                       f"H2O AutoML wall-clock time: {res_all['search_time_s']:.0f}s (all) / "
                       f"{res_top['search_time_s']:.0f}s (top {TOP_K}).\n"]

            text = "\n".join(report)
            (OUT_B / "h2o_report.md").write_text(text)
            mlflow.log_text(text, "h2o_report.md")
            print(text)
    finally:
        h2o.cluster().shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tool", choices=["flaml", "h2o", "all"], default="all")
    parser.add_argument("--budget", type=int, default=120, help="AutoML time budget per search, in seconds")
    args = parser.parse_args()

    OUT_B.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_URI)
    if args.tool in ("flaml", "all"):
        run_flaml(args.budget)
    if args.tool in ("h2o", "all"):
        run_h2o(args.budget)
