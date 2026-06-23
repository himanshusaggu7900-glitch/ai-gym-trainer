import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

from config import (
    GYM_CSV_PATH,
    EXERCISE_CSV_PATH,
    TRAINED_MODEL_DIR,
    SCHEDULE_MODEL_PATH,
    MEAL_MODEL_PATH,
    EXERCISE_LIBRARY_PATH,
    GYM_MODEL_CONFIG_PATH
)


def clean_columns(df):
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.replace("_", " ", regex=False)
        .str.replace("-", " ", regex=False)
    )
    return df


def normalize_text(df):
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def get_column(df, possible_names, required=True):
    normalized = {col.lower().replace(" ", ""): col for col in df.columns}
    for name in possible_names:
        key = name.lower().replace(" ", "")
        if key in normalized:
            return normalized[key]
    if required:
        raise ValueError(f"Missing column. Expected one of {possible_names}. Found: {list(df.columns)}")
    return None


def available_columns(df, candidate_names):
    cols = []
    for names in candidate_names:
        col = get_column(df, names, required=False)
        if col and col not in cols:
            cols.append(col)
    return cols


def train_random_forest(df, features, target, save_path, model_name):
    df = df.dropna(subset=features + [target]).copy()
    df[target] = df[target].astype(str).str.strip()
    df = df[df[target] != ""]

    numeric_features = []
    categorical_features = []

    for col in features:
        converted = pd.to_numeric(df[col], errors="coerce")
        numeric_ratio = converted.notna().mean()
        if numeric_ratio > 0.9:
            df[col] = converted
            numeric_features.append(col)
        else:
            df[col] = df[col].astype(str).str.strip()
            categorical_features.append(col)

    X = df[features]
    y = df[target]

    transformers = []

    if categorical_features:
        transformers.append((
            "categorical",
            Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_features
        ))

    if numeric_features:
        transformers.append((
            "numeric",
            Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_features
        ))

    preprocessor = ColumnTransformer(transformers=transformers)

    model = RandomForestClassifier(
        n_estimators=350,
        random_state=42,
        class_weight="balanced",
        max_depth=None,
        n_jobs=-1
    )

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    stratify = y if y.value_counts().min() >= 2 and y.nunique() > 1 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    print("\n===================================")
    print(model_name)
    print("Rows used:", len(df))
    print("Features:", features)
    print("Target:", target)
    print("Classes:", y.nunique())
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, zero_division=0))
    print("===================================\n")

    joblib.dump(pipeline, save_path)
    print(f"Saved {model_name}: {save_path}")

    return {
        "model_name": model_name,
        "features": features,
        "target": target,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "classes": sorted([str(x) for x in y.unique()])
    }


def train_gym_models():
    if not os.path.exists(GYM_CSV_PATH):
        raise FileNotFoundError(f"GYM.csv not found at {GYM_CSV_PATH}")

    df = pd.read_csv(GYM_CSV_PATH)
    df = clean_columns(df)
    df = normalize_text(df)

    print("Original GYM rows:", len(df))
    print("Full duplicate rows:", df.duplicated().sum())
    df = df.drop_duplicates()
    print("Rows after duplicate removal:", len(df))

    gender_col = get_column(df, ["Gender"])
    goal_col = get_column(df, ["Goal", "Fitness Goal"])
    bmi_cat_col = get_column(df, ["BMI Category", "BMI Category "])
    schedule_col = get_column(df, ["Exercise Schedule", "Schedule", "Workout Schedule"])
    meal_col = get_column(df, ["Meal Plan", "Diet Plan", "Meal"])

    schedule_feature_candidates = [
        ["Age"],
        ["Gender"],
        ["Weight kg", "Weight_kg", "Weight (kg)"],
        ["Height m", "Height_m", "Height (m)"],
        ["BMI"],
        ["BMI Category"],
        ["Goal", "Fitness Goal"],
        ["Activity Level"],
        ["Workout Type"],
        ["Workout Frequency", "Workout Frequency days per week", "Workout_Frequency_days_per_week"],
        ["Experience Level"],
        ["Calories Burned"],
        ["Water Intake (liters)"]
    ]

    meal_feature_candidates = schedule_feature_candidates + [
        ["Diet Preference"],
        ["Exercise Schedule", "Schedule", "Workout Schedule"],
        ["Calorie Target"],
        ["Protein Target (g)"],
        ["Carbs Target (g)"],
        ["Fat Target (g)"]
    ]

    schedule_features = available_columns(df, schedule_feature_candidates)
    meal_features = available_columns(df, meal_feature_candidates)

    schedule_config = train_random_forest(
        df=df,
        features=schedule_features,
        target=schedule_col,
        save_path=SCHEDULE_MODEL_PATH,
        model_name="Advanced Schedule Prediction Model"
    )

    meal_config = train_random_forest(
        df=df,
        features=meal_features,
        target=meal_col,
        save_path=MEAL_MODEL_PATH,
        model_name="Advanced Meal Prediction Model"
    )

    config = {
        "columns": {
            "Gender": gender_col,
            "Goal": goal_col,
            "BMI Category": bmi_cat_col,
            "Exercise Schedule": schedule_col,
            "Meal Plan": meal_col
        },
        "schedule_model": schedule_config,
        "meal_model": meal_config
    }

    with open(GYM_MODEL_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    print("Saved GYM model config:", GYM_MODEL_CONFIG_PATH)


def prepare_exercise_library():
    if not os.path.exists(EXERCISE_CSV_PATH):
        print(f"megaGymDataset.csv not found at {EXERCISE_CSV_PATH}. Skipping exercise library.")
        return

    df = pd.read_csv(EXERCISE_CSV_PATH)
    df = clean_columns(df)
    df = normalize_text(df)

    for col in list(df.columns):
        if col.lower().startswith("unnamed"):
            df = df.drop(columns=[col])

    title_col = get_column(df, ["Title", "Exercise", "Exercise Name", "Name"])
    type_col = get_column(df, ["Type", "Exercise Type"])
    body_col = get_column(df, ["BodyPart", "Body Part"])
    equipment_col = get_column(df, ["Equipment"])
    level_col = get_column(df, ["Level", "Difficulty"])
    desc_col = get_column(df, ["Desc", "Description"], required=False)
    rating_col = get_column(df, ["Rating"], required=False)

    library = df.copy()
    rename_map = {
        title_col: "Title",
        type_col: "Type",
        body_col: "BodyPart",
        equipment_col: "Equipment",
        level_col: "Level"
    }
    if desc_col:
        rename_map[desc_col] = "Desc"
    else:
        library["Desc"] = "No description available."
    if rating_col:
        rename_map[rating_col] = "Rating"
    else:
        library["Rating"] = 0

    library = library.rename(columns=rename_map)
    library = library[["Title", "Desc", "Type", "BodyPart", "Equipment", "Level", "Rating"]]
    library = library.dropna(subset=["Title", "Type", "BodyPart", "Equipment", "Level"])
    library = library.drop_duplicates()

    joblib.dump(library, EXERCISE_LIBRARY_PATH)
    print("Saved exercise library:", EXERCISE_LIBRARY_PATH)
    print("Exercise records:", len(library))


if __name__ == "__main__":
    os.makedirs(TRAINED_MODEL_DIR, exist_ok=True)
    print("Training advanced AI Gym Trainer models...")
    train_gym_models()
    prepare_exercise_library()
    print("Training completed successfully.")
