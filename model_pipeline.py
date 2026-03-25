import pandas as pd
import joblib

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)

from imblearn.combine import SMOTEENN
from xgboost import XGBClassifier

# -----------------------------
# PATHS
# -----------------------------
TRAIN_PATH = "churn-bigml-80.csv"
TEST_PATH = "churn-bigml-20.csv"

XGB_IMPORTANCE_COLS = [
    "Total charge",
    "Area code_415",
    "Area code_408",
    "Customer service calls",
    "Area code_510",
    "Total intl calls",
    "International plan",
    "Number vmail messages",
    "State_SC",
    "State_TX",
    "State_MT",
    "Total intl charge",
    "State_IL",
    "CScalls Rate",
]

# -----------------------------
# LOAD DATA
# -----------------------------
def load_data(train_path=TRAIN_PATH, test_path=TEST_PATH):
    X = pd.read_csv(train_path)
    y = pd.read_csv(test_path)

    if "Churn" not in X.columns or "Churn" not in y.columns:
        raise ValueError("Missing 'Churn' column")

    return X, y


# -----------------------------
# PREPARE DATA
# -----------------------------
def prepare_data(X, y):

    for col in ["International plan", "Voice mail plan"]:
        X[col] = X[col].map({"No": 0, "Yes": 1})
        y[col] = y[col].map({"No": 0, "Yes": 1})

    encoder_state = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoder_area = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

    state_train = encoder_state.fit_transform(X[["State"]])
    state_test = encoder_state.transform(y[["State"]])
    area_train = encoder_area.fit_transform(X[["Area code"]])
    area_test = encoder_area.transform(y[["Area code"]])

    X = X.drop(["State", "Area code"], axis=1)
    y = y.drop(["State", "Area code"], axis=1)

    X = pd.concat(
        [X,
         pd.DataFrame(state_train, columns=encoder_state.get_feature_names_out(["State"])),
         pd.DataFrame(area_train, columns=encoder_area.get_feature_names_out(["Area code"]))],
        axis=1,
    )

    y = pd.concat(
        [y,
         pd.DataFrame(state_test, columns=encoder_state.get_feature_names_out(["State"])),
         pd.DataFrame(area_test, columns=encoder_area.get_feature_names_out(["Area code"]))],
        axis=1,
    )

    for df in (X, y):
        df["Total calls"] = (
            df["Total day calls"]
            + df["Total eve calls"]
            + df["Total night calls"]
            + df["Total intl calls"]
        )
        df["Total charge"] = (
            df["Total day charge"]
            + df["Total eve charge"]
            + df["Total night charge"]
            + df["Total intl charge"]
        )
        df["CScalls Rate"] = df["Customer service calls"] / df["Account length"]

    correlated = [
        "Total day minutes",
        "Total eve minutes",
        "Total night minutes",
        "Total intl minutes",
        "Voice mail plan",
    ]

    X = X.drop(correlated, axis=1)
    y = y.drop(correlated, axis=1)

    X_train = X.drop("Churn", axis=1)
    y_train = X["Churn"]
    X_test = y.drop("Churn", axis=1)
    y_test = y["Churn"]

    smote_enn = SMOTEENN(sampling_strategy=30 / 70, random_state=42)
    X_res, y_res = smote_enn.fit_resample(X_train, y_train)

    return X_res, X_test, y_res, y_test, encoder_state, encoder_area


# -----------------------------
# TRAIN MODEL
# -----------------------------
def train_model(X_train, y_train):

    X_train_subset = X_train[XGB_IMPORTANCE_COLS].astype(float)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_subset)

    model = XGBClassifier(
        n_estimators=150,
        learning_rate=0.014319674883945213,
        max_depth=10,
        min_child_weight=3,
        subsample=0.9993815446215235,
        colsample_bytree=0.9185894728369491,
        gamma=1.9937854420882333,
        random_state=42,
        eval_metric="logloss",
    )

    model.fit(X_train_scaled, y_train)
    return model, scaler


# -----------------------------
# EVALUATE MODEL
# -----------------------------
def evaluate_model(model, scaler, X_test, y_test):

    X_test_subset = X_test[XGB_IMPORTANCE_COLS].astype(float)
    X_test_scaled = scaler.transform(X_test_subset)

    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }


# -----------------------------
# SAVE MODEL
# -----------------------------
def save_model(model, scaler, encoder_state, encoder_area, prefix="churn"):
    joblib.dump(model, f"{prefix}_model.pkl")
    joblib.dump(scaler, f"{prefix}_scaler.pkl")
    joblib.dump(encoder_state, f"{prefix}_encoder_state.pkl")
    joblib.dump(encoder_area, f"{prefix}_encoder_area.pkl")


# -----------------------------
# LOAD MODEL
# -----------------------------
def load_model(prefix="churn"):
    return (
        joblib.load(f"{prefix}_model.pkl"),
        joblib.load(f"{prefix}_scaler.pkl"),
        joblib.load(f"{prefix}_encoder_state.pkl"),
        joblib.load(f"{prefix}_encoder_area.pkl"),
    )

