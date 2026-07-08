import json
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

os.environ["TQDM_DISABLE"] = "1"
warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)

EPS = 1e-6
BEST_THRESHOLD = 0.62
RIDGE_ALPHA = 30.538555088334185


def parse_torque(s):
    # "91Nm@4250rpm" -> (91.0, 4250.0)
    m = re.match(r"([\d.]+)Nm@(\d+)rpm", str(s))
    if m:
        return float(m.group(1)), float(m.group(2))
    return np.nan, np.nan


def parse_power(s):
    # "67.06bhp@5500rpm" -> (67.06, 5500.0)
    m = re.match(r"([\d.]+)bhp@(\d+)rpm", str(s))
    if m:
        return float(m.group(1)), float(m.group(2))
    return np.nan, np.nan


def parse_car_age(s):
    # "4 years and 6 months" -> 54 (total months)
    years = 0
    months = 0

    y = re.search(r"(\d+)\s*years?", str(s))
    m = re.search(r"(\d+)\s*months?", str(s))

    if y:
        years = int(y.group(1))
    if m:
        months = int(m.group(1))

    return years * 12 + months


def parse_features_list(s):
    # "['a', 'b']" -> ["a", "b"]
    try:
        return json.loads(str(s).replace("'", '"'))
    except (ValueError, json.JSONDecodeError):
        return []


def build_preprocess_artifacts(train_df):
    """
    Learn preprocessing artifacts from the training data:
    1) Fixed vocabulary for the 'features' column
    2) Category levels for categorical columns
    3) Redundant columns that can be removed (e.g., columns fully determined by car_model)
    """
    train_tmp = train_df.copy()

    # 1. Build features vocabulary
    train_tmp["features_list"] = train_tmp["features"].apply(parse_features_list)

    all_features = set()
    for lst in train_tmp["features_list"]:
        all_features.update(lst)
    all_features = sorted(all_features)

    # 2. Identify redundant columns (determined by car_model)
    redundant_cols = []
    if "car_model" in train_tmp.columns:
        exclude_cols = {
            "policy_id", "claim", "safety_rating",
            "torque", "power", "car_age", "features",
            "features_list", "car_model"
        }
        candidate_cols = [c for c in train_tmp.columns if c not in exclude_cols]

        nunique_by_model = train_tmp.groupby("car_model")[candidate_cols].nunique(dropna=False)
        redundant_cols = nunique_by_model.columns[nunique_by_model.max() == 1].tolist()

    # 3. Extract category levels
    # Note: newly created has_* columns are not included here (they are numeric)
    cat_cols = train_tmp.select_dtypes(include=["object", "string"]).columns.tolist()
    cat_cols = [c for c in cat_cols if c not in ["torque", "power", "car_age", "features"]]

    category_levels = {}
    for col in cat_cols:
        vals = train_tmp[col].dropna().astype(str).unique().tolist()
        category_levels[col] = sorted(vals)

    artifacts = {
        "all_features": all_features,
        "redundant_cols": redundant_cols,
        "category_levels": category_levels,
    }
    return artifacts


def preprocess(df, artifacts):
    df = df.copy()

    all_features = artifacts["all_features"]
    redundant_cols = artifacts["redundant_cols"]
    category_levels = artifacts["category_levels"]

    # 1. Parse torque / power / car_age
    df[["torque_nm", "torque_rpm"]] = df["torque"].apply(lambda x: pd.Series(parse_torque(x)))
    df[["power_bhp", "power_rpm"]] = df["power"].apply(lambda x: pd.Series(parse_power(x)))
    df["car_age_months"] = df["car_age"].apply(parse_car_age)

    # 2. Expand features into binary columns
    df["features_list"] = df["features"].apply(parse_features_list)

    for f in all_features:
        df[f"has_{f}"] = df["features_list"].apply(lambda lst: int(f in lst))

    df["n_features"] = df["features_list"].apply(len)

    # 3. Feature engineering
    if {"power_bhp", "gross_weight"}.issubset(df.columns):
        df["power_to_weight"] = df["power_bhp"] / (df["gross_weight"] + EPS)

    if {"displacement", "cylinder"}.issubset(df.columns):
        df["displacement_per_cyl"] = df["displacement"] / (df["cylinder"] + EPS)

    if {"torque_nm", "power_bhp"}.issubset(df.columns):
        df["torque_to_power"] = df["torque_nm"] / (df["power_bhp"] + EPS)

    if {"length", "width", "height"}.issubset(df.columns):
        df["vehicle_volume"] = df["length"] * df["width"] * df["height"]

    if {"annual_mileage_km", "car_age_months"}.issubset(df.columns):
        df["age_mileage_ratio"] = df["annual_mileage_km"] / (df["car_age_months"] + 1)

    if {"policy_age_months", "policyholder_age"}.issubset(df.columns):
        df["policy_holder_interaction"] = df["policy_age_months"] * df["policyholder_age"]

    if {"policy_age_months", "annual_mileage_km"}.issubset(df.columns):
        df["policy_mileage_exposure"] = df["policy_age_months"] * df["annual_mileage_km"]

    if {"car_age_months", "gross_weight"}.issubset(df.columns):
        df["car_age_weight"] = df["car_age_months"] * df["gross_weight"]

    if {"car_age_months", "power_bhp"}.issubset(df.columns):
        df["power_age_ratio"] = df["power_bhp"] / (df["car_age_months"] + 1)

    if {"population_density", "annual_mileage_km"}.issubset(df.columns):
        df["density_mileage_exposure"] = df["population_density"] * df["annual_mileage_km"]

    # 4. Drop raw and redundant columns
    drop_cols = [
        "policy_id",
        "torque",
        "power",
        "car_age",
        "features",
        "features_list",
    ]

    for c in redundant_cols:
        if c not in ["claim", "safety_rating"]:
            drop_cols.append(c)

    drop_cols = [c for c in drop_cols if c in df.columns]
    df = df.drop(columns=drop_cols)

    # 5. Convert object columns to category
    for col in df.select_dtypes(include=["object", "string"]).columns:
        if col in category_levels:
            df[col] = pd.Categorical(df[col].astype(str), categories=category_levels[col])
        else:
            df[col] = df[col].astype("category")

    return df


def build_ridge_model(X_reg):
    cat_cols = X_reg.select_dtypes(include=["category"]).columns.tolist()
    num_cols = [c for c in X_reg.columns if c not in cat_cols]

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    ridge_preprocessor = ColumnTransformer([
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols)
    ])

    ridge_model = Pipeline([
        ("preprocessor", ridge_preprocessor),
        ("model", Ridge(alpha=RIDGE_ALPHA))
    ])
    return ridge_model


def build_lgbm_features(X):
    X_lgb = X.copy()
    cat_cols = X_lgb.select_dtypes(include=["category"]).columns.tolist()
    for col in cat_cols:
        X_lgb[col] = X_lgb[col].cat.codes
    return X_lgb


def main():
    if len(sys.argv) == 3:
        train_file = sys.argv[1]
        test_file = sys.argv[2]
    else:
        # Fallback for local IDE running
        train_file = "train.csv"
        test_file = "test.csv"
        print("No command-line arguments detected.")
        print(f"Using default files: {train_file}, {test_file}")

    train_df = pd.read_csv(train_file)
    test_df = pd.read_csv(test_file)

    # Keep policy_id for output
    test_policy_id = test_df["policy_id"].copy()

    artifacts = build_preprocess_artifacts(train_df)

    train_processed = preprocess(train_df, artifacts)
    test_processed = preprocess(test_df, artifacts)

    # Ensure test feature columns match training features
    feature_cols_train = [c for c in train_processed.columns if c not in ["claim", "safety_rating"]]
    test_processed = test_processed.reindex(columns=feature_cols_train, fill_value=0)

    # Regression: Ridge
    X_reg_train = train_processed.drop(columns=["claim", "safety_rating"])
    y_reg_train = train_processed["safety_rating"]

    ridge_model = build_ridge_model(X_reg_train)
    ridge_model.fit(X_reg_train, y_reg_train)
    safety_pred = ridge_model.predict(test_processed)

    # Classification: LightGBM + threshold 0.62
    X_clf_train = train_processed.drop(columns=["claim", "safety_rating"])
    y_clf_train = train_processed["claim"]

    X_clf_train_lgb = build_lgbm_features(X_clf_train)
    X_test_lgb = build_lgbm_features(test_processed)

    lgb_clf = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        min_child_samples=20,
        num_leaves=31,
        subsample=1.0,
        colsample_bytree=1.0,
        reg_alpha=0.0,
        reg_lambda=0.0,
        is_unbalance=True,
        random_state=42,
        verbosity=-1
    )

    lgb_clf.fit(X_clf_train_lgb, y_clf_train)
    claim_probs = lgb_clf.predict_proba(X_test_lgb)[:, 1]
    claim_pred = (claim_probs >= BEST_THRESHOLD).astype(int)

    # Required assignment outputs:
    # z{studentID}_regression.csv and z{studentID}_classification.csv
    regression_output = pd.DataFrame({
        "policy_id": test_policy_id,
        "safety_rating": safety_pred,
    })

    classification_output = pd.DataFrame({
        "policy_id": test_policy_id,
        "claim": claim_pred,
    })

    regression_output.to_csv("regression.csv", index=False)
    classification_output.to_csv("classification.csv", index=False)

    print("Predictions saved to regression.csv and classification.csv")


if __name__ == "__main__":
    main()