import argparse
import os
import joblib
from datetime import datetime

import mlflow
import mlflow.sklearn
from elasticsearch import Elasticsearch

from model_pipeline import (
    load_data,
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

# =========================
# Elasticsearch configuration
# =========================
es = Elasticsearch("http://localhost:9200")

def log_to_elasticsearch(data, index="mlflow-metrics"):
    data["@timestamp"] = datetime.utcnow()
    es.index(index=index, document=data)


# =========================
# Main pipeline
# =========================
def main():

    # -------- Argument parser --------
    parser = argparse.ArgumentParser(description="MLOps Monitoring Pipeline")
    parser.add_argument(
        "command",
        nargs="?",
        default="all",
        choices=["prepare", "train", "evaluate", "all"],
        help="Pipeline step to execute",
    )
    args = parser.parse_args()

    # -------- MLflow configuration --------
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Mohamedali_Jabri4DS6")

    artifact_dir = "mlflow_artifacts"
    os.makedirs(artifact_dir, exist_ok=True)

    # -------- Start MLflow run --------
    with mlflow.start_run(run_name=args.command):

        mlflow.log_param("command", args.command)
        mlflow.log_param("model_family", "XGBoost")

        # =========================
        # PREPARE
        # =========================
        if args.command in ["prepare", "all"]:
            print("🔹 PREPARE DATA")

            X_raw, y_raw = load_data()
            X_train, X_test, y_train, y_test, enc_state, enc_area = prepare_data(
                X_raw, y_raw
            )

            joblib.dump(
                (X_train, X_test, y_train, y_test),
                f"{artifact_dir}/prepared_data.pkl",
            )
            joblib.dump(
                (enc_state, enc_area),
                f"{artifact_dir}/encoders.pkl",
            )

            mlflow.log_artifact(f"{artifact_dir}/prepared_data.pkl")
            mlflow.log_artifact(f"{artifact_dir}/encoders.pkl")

            mlflow.log_metric("train_samples", len(X_train))
            mlflow.log_metric("test_samples", len(X_test))

            log_to_elasticsearch({
                "stage": "prepare",
                "train_samples": len(X_train),
                "test_samples": len(X_test),
                "status": "success"
            })

            if args.command == "prepare":
                return

        # =========================
        # TRAIN
        # =========================
        if args.command in ["train", "all"]:
            print("🔹 TRAIN MODEL")

            X_train, X_test, y_train, y_test = joblib.load(
                f"{artifact_dir}/prepared_data.pkl"
            )
            enc_state, enc_area = joblib.load(f"{artifact_dir}/encoders.pkl")

            model, scaler = train_model(X_train, y_train)
            save_model(model, scaler, enc_state, enc_area)

            # ----- MLflow params -----
            mlflow.log_param("model_type", type(model).__name__)
            mlflow.log_param("n_estimators", model.n_estimators)
            mlflow.log_param("max_depth", model.max_depth)
            mlflow.log_param("learning_rate", model.learning_rate)
            mlflow.log_param("subsample", model.subsample)
            mlflow.log_param("colsample_bytree", model.colsample_bytree)
            mlflow.log_param("gamma", model.gamma)

            # ----- MLflow model & artifacts -----
            mlflow.sklearn.log_model(model, "model")

            mlflow.log_artifact("churn_model.pkl")
            mlflow.log_artifact("churn_scaler.pkl")
            mlflow.log_artifact("churn_encoder_state.pkl")
            mlflow.log_artifact("churn_encoder_area.pkl")

            log_to_elasticsearch({
                "stage": "train",
                "model_type": type(model).__name__,
                "status": "success"
            })

            if args.command == "train":
                return

        # =========================
        # EVALUATE
        # =========================
        if args.command in ["evaluate", "all"]:
            print("🔹 EVALUATE MODEL")

            model, scaler, _, _ = load_model()
            X_train, X_test, y_train, y_test = joblib.load(
                f"{artifact_dir}/prepared_data.pkl"
            )

            metrics = evaluate_model(model, scaler, X_test, y_test)

            # ----- MLflow metrics -----
            for name, value in metrics.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(name, value)

            log_to_elasticsearch({
                "stage": "evaluate",
                "accuracy": metrics.get("accuracy"),
                "roc_auc": metrics.get("roc_auc"),
                "status": "success"
            })

            print("✅ Evaluation completed")


# =========================
# Entry point
# =========================
if __name__ == "__main__":
    main()

