"""Shared code for Part A and Part B: paths, constants, cleaning, and loading data from Feast.

Target: total_lift = deadlift + candj + snatch + backsq  (regression).
The four individual lifts are removed from the features to avoid leakage.

Part A and Part B both import from here; neither imports from the other.
"""
from pathlib import Path

import pandas as pd
from feast import FeatureStore
from sklearn.model_selection import train_test_split

# ---- paths and constants ---------------------------------------------------
ROOT = Path(__file__).resolve().parent
RAW_CSV = ROOT / "athletes.csv"
DATA = ROOT / "data"                     # cleaned data, feature parquet files, labels
CLEAN_PARQUET = DATA / "athletes_clean.parquet"
REPO = ROOT / "feature_repo"             # Feast repo (feature_store.yaml + registry)
OUT = ROOT / "outputs"
OUT_A = OUT / "part_a"
OUT_B = OUT / "part_b"

MLFLOW_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
SEED = 42
TOP_K = 3                                # "top features" subset size for Part B

SURVEY_COLS = ["eat", "background", "experience", "schedule", "howlong"]
LIFT_COLS = ["deadlift", "candj", "snatch", "backsq"]


# ---- cleaning ----------------------------------------------------------------
def clean(df: pd.DataFrame) -> pd.DataFrame:
    # Columns that are mostly empty, free text, or identifying -> drop.
    df = df.drop(columns=[
        "name", "affiliate", "team", "train",
        "fran", "helen", "grace", "filthy50", "fgonebad", "run400", "run5k", "pullups",
    ])
    df = df.dropna(subset=["region", "gender", "age", "height", "weight", *LIFT_COLS, *SURVEY_COLS])
    df = df.dropna(subset=["athlete_id"]).drop_duplicates("athlete_id")

    # Physically plausible ranges (removes sentinel values like 8,388,607).
    df = df[df["gender"].isin(["Male", "Female"])]
    df = df[(df["age"] >= 18) & (df["age"] <= 80)]
    df = df[(df["height"] >= 48) & (df["height"] <= 96)]          # inches
    df = df[(df["weight"] >= 75) & (df["weight"] <= 500)]          # lbs
    # Lift caps roughly at world-record level.
    df = df[(df["deadlift"] > 0) & ((df["deadlift"] <= 1105) |
            ((df["gender"] == "Female") & (df["deadlift"] <= 636)))]
    df = df[(df["candj"] > 0) & (df["candj"] <= 395)]
    df = df[(df["snatch"] > 0) & (df["snatch"] <= 496)]
    df = df[(df["backsq"] > 0) & (df["backsq"] <= 1069)]

    # Respondents who declined any survey question.
    declined = df[SURVEY_COLS].apply(lambda c: c.str.contains("Decline to answer", regex=False)).any(axis=1)
    df = df[~declined]

    df["total_lift"] = df[LIFT_COLS].sum(axis=1)
    df["athlete_id"] = df["athlete_id"].astype("int64")
    return df.reset_index(drop=True)


def load_clean() -> pd.DataFrame:
    """Cleaned athletes table, cached as parquet after the first call."""
    if not CLEAN_PARQUET.exists():
        DATA.mkdir(exist_ok=True)
        clean(pd.read_csv(RAW_CSV)).to_parquet(CLEAN_PARQUET, index=False)
    return pd.read_parquet(CLEAN_PARQUET)


# ---- loading features from Feast --------------------------------------------
def load_training_data(store: FeatureStore, version: str) -> tuple[pd.DataFrame, pd.Series]:
    """Point-in-time join of labels (entity df) with a versioned feature service."""
    entity_df = pd.read_parquet(DATA / "labels.parquet")
    service = store.get_feature_service(f"athlete_service_{version}")
    df = store.get_historical_features(entity_df=entity_df, features=service).to_df()
    df = df.sort_values("athlete_id").reset_index(drop=True)
    X = df.drop(columns=["athlete_id", "event_timestamp", "total_lift"])
    return X, df["total_lift"]


def get_split(columns: list[str] | None = None, version: str = "v2"):
    """The shared 80/20 train/test split. Part B uses all v2 features or a subset of them."""
    store = FeatureStore(repo_path=str(REPO))
    X, y = load_training_data(store, version)
    if columns:
        X = X[columns]
    return train_test_split(X, y, test_size=0.2, random_state=SEED)


# ---- reporting helpers -------------------------------------------------------
def md_table(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, floatfmt=".4g")


def part_a_best() -> pd.Series:
    """Best Part A run (lowest test RMSE). Needs `python part_a.py` to have run first."""
    res = pd.read_csv(OUT_A / "results.csv")
    return res.sort_values("rmse").iloc[0]
