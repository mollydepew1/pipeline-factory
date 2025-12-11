"""
Main script to run the MLOps pipeline.
"""

import argparse
import logging
from pathlib import Path

import mlflow
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)
from sklearn.preprocessing import StandardScaler
import json
import tempfile
import os

from src.utils.io import load_config

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    """Main execution function for the pipeline."""
    parser = argparse.ArgumentParser(description="Run the MLOps pipeline")
    parser.add_argument(
        "--config",
        type=str,
        default="src/config/sample.yaml",
        help="Path to configuration file",
    )
    args = parser.parse_args()

    logger.info(f"Loading configuration from {args.config}")
    config = load_config(args.config)

    runtime_cfg = config.get("runtime", {})
    runtime_mode = runtime_cfg.get("mode", "aws").lower()

    mlflow_config = config.get("mlflow", {})
    tracking_uri = mlflow_config.get("tracking_uri")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    experiment_name = mlflow_config.get("experiment_name", config["pipeline"]["name"])
    mlflow.set_experiment(experiment_name)

    run_name = mlflow_config.get("run_name", "pipeline-run")

    with mlflow.start_run(run_name=run_name):
        logger.info(f"Building pipeline: {config['pipeline']['name']}")

        # Log high-level configuration parameters
        model_params = config.get("model", {}).get("parameters", {})
        if model_params:
            mlflow.log_params(model_params)

        training_cfg = config.get("training", {})
        if training_cfg:
            prefixed_training_cfg = {
                f"training_{k}": v for k, v in training_cfg.items()
            }
            mlflow.log_params(prefixed_training_cfg)

        # Log the config file as an artifact for reproducibility
        config_path = Path(args.config)
        if config_path.exists():
            mlflow.log_artifact(str(config_path))

        if runtime_mode == "aws":
            logger.info(
                "Runtime mode 'aws' selected: building and submitting SageMaker pipeline."
            )
            try:
                # Import build_pipeline only when needed for AWS mode
                from src.pipelines.build_pipeline import build_pipeline

                pipeline = build_pipeline(config)

                # Create or update the pipeline definition
                logger.info("Creating/updating SageMaker pipeline definition...")
                pipeline.upsert(role_arn=config.get("project", {}).get("role_arn"))

                # Log pipeline creation to MLflow
                mlflow.log_param("pipeline_name", pipeline.name)
                mlflow.log_param("pipeline_definition_created", True)

                # Optionally start the pipeline execution
                aws_cfg = config.get("aws", {})
                auto_execute = aws_cfg.get("auto_execute", False)

                if auto_execute:
                    logger.info("Starting SageMaker pipeline execution...")
                    execution = pipeline.start()
                    mlflow.log_param("pipeline_execution_arn", execution.arn)
                    logger.info(f"Pipeline execution started: {execution.arn}")
                else:
                    logger.info(
                        "Pipeline definition created. Set aws.auto_execute=true in config to auto-start, "
                        "or manually start via SageMaker console/SDK."
                    )

            except Exception as e:
                logger.error(f"Failed to build/submit AWS pipeline: {e}")
                mlflow.log_param("pipeline_error", str(e))
                raise
        elif runtime_mode == "local":
            logger.info(
                "Runtime mode 'local' selected: running dummy model pipeline locally."
            )

            # Step 1: Generate synthetic data
            logger.info("Step 1: Generating synthetic dataset")
            model_cfg = config.get("model", {}).get("parameters", {})
            n_samples = model_cfg.get("n_samples", 1000)
            n_features = model_cfg.get("n_features", 20)
            random_state = config.get("training", {}).get("random_state", 42)

            X, y = make_classification(
                n_samples=n_samples,
                n_features=n_features,
                n_classes=2,
                random_state=random_state,
                n_informative=min(10, n_features),
            )
            logger.info(
                f"Generated dataset: {X.shape[0]} samples, {X.shape[1]} features"
            )

            # Step 2: Preprocessing
            logger.info("Step 2: Preprocessing data")
            preprocess_cfg = config.get("preprocessing", {})
            normalize = preprocess_cfg.get("normalize", True)

            if normalize:
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)
            else:
                X_scaled = X

            # Step 3: Train/test split
            training_cfg = config.get("training", {})
            test_size = training_cfg.get("test_size", 0.2)

            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled, y, test_size=test_size, random_state=random_state
            )
            logger.info(
                f"Split data: {X_train.shape[0]} train, {X_test.shape[0]} test samples"
            )

            # Step 4: Train model
            logger.info("Step 3: Training RandomForest model")
            n_estimators = model_cfg.get("n_estimators", 100)
            max_depth = model_cfg.get("max_depth", None)

            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state,
            )
            model.fit(X_train, y_train)

            # Step 5: Evaluate model
            logger.info("Step 4: Evaluating model")
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)

            # Calculate comprehensive metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average="weighted")
            recall = recall_score(y_test, y_pred, average="weighted")

            # Log basic metrics to MLflow
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("precision", precision)
            mlflow.log_metric("recall", recall)
            mlflow.log_metric("n_train_samples", len(X_train))
            mlflow.log_metric("n_test_samples", len(X_test))

            # === VERBOSE ARTIFACT LOGGING ===

            # 1. Create temporary directory for artifacts
            with tempfile.TemporaryDirectory() as temp_dir:
                # 2. Log data samples as CSV
                train_sample = pd.DataFrame(
                    X_train[:100],
                    columns=[f"feature_{i}" for i in range(X_train.shape[1])],
                )
                train_sample["target"] = y_train[:100]
                train_sample_path = os.path.join(temp_dir, "train_sample.csv")
                train_sample.to_csv(train_sample_path, index=False)
                mlflow.log_artifact(train_sample_path)

                # 3. Log feature importance plot
                feature_importance = pd.DataFrame(
                    {
                        "feature": [
                            f"feature_{i}"
                            for i in range(len(model.feature_importances_))
                        ],
                        "importance": model.feature_importances_,
                    }
                ).sort_values("importance", ascending=False)

                plt.figure(figsize=(10, 6))
                plt.barh(
                    feature_importance["feature"][:10],
                    feature_importance["importance"][:10],
                )
                plt.title("Top 10 Feature Importances")
                plt.xlabel("Importance")
                plt.tight_layout()
                importance_path = os.path.join(temp_dir, "feature_importance.png")
                plt.savefig(importance_path, dpi=150, bbox_inches="tight")
                plt.close()
                mlflow.log_artifact(importance_path)

                # 4. Log confusion matrix
                cm = confusion_matrix(y_test, y_pred)
                plt.figure(figsize=(8, 6))
                sns.heatmap(
                    cm,
                    annot=True,
                    fmt="d",
                    cmap="Blues",
                    xticklabels=["Class 0", "Class 1"],
                    yticklabels=["Class 0", "Class 1"],
                )
                plt.title("Confusion Matrix")
                plt.ylabel("True Label")
                plt.xlabel("Predicted Label")
                cm_path = os.path.join(temp_dir, "confusion_matrix.png")
                plt.savefig(cm_path, dpi=150, bbox_inches="tight")
                plt.close()
                mlflow.log_artifact(cm_path)

                # 5. Log prediction distribution
                plt.figure(figsize=(10, 4))
                plt.subplot(1, 2, 1)
                plt.hist(y_proba[:, 1], bins=20, alpha=0.7, color="skyblue")
                plt.title("Prediction Probability Distribution")
                plt.xlabel("Probability of Class 1")
                plt.ylabel("Count")

                plt.subplot(1, 2, 2)
                plt.scatter(y_proba[:, 1], y_test, alpha=0.6, c=y_test, cmap="viridis")
                plt.title("Predicted Probabilities vs True Labels")
                plt.xlabel("Predicted Probability")
                plt.ylabel("True Label")
                plt.tight_layout()
                pred_dist_path = os.path.join(temp_dir, "prediction_analysis.png")
                plt.savefig(pred_dist_path, dpi=150, bbox_inches="tight")
                plt.close()
                mlflow.log_artifact(pred_dist_path)

                # 6. Log detailed classification report
                class_report = classification_report(y_test, y_pred, output_dict=True)
                report_path = os.path.join(temp_dir, "classification_report.json")
                with open(report_path, "w") as f:
                    json.dump(class_report, f, indent=2)
                mlflow.log_artifact(report_path)

                # 7. Log feature statistics
                feature_stats = {
                    "n_features": X_train.shape[1],
                    "feature_means": X_train.mean().tolist(),
                    "feature_stds": X_train.std().tolist(),
                    "feature_ranges": {
                        "min": X_train.min().tolist(),
                        "max": X_train.max().tolist(),
                    },
                }
                stats_path = os.path.join(temp_dir, "feature_statistics.json")
                with open(stats_path, "w") as f:
                    json.dump(feature_stats, f, indent=2)
                mlflow.log_artifact(stats_path)

                # 8. Log model hyperparameters as JSON
                model_params = {
                    "n_estimators": model.n_estimators,
                    "max_depth": model.max_depth,
                    "random_state": model.random_state,
                    "n_features_in_": model.n_features_in_,
                    "n_classes_": model.n_classes_,
                }
                params_path = os.path.join(temp_dir, "model_hyperparameters.json")
                with open(params_path, "w") as f:
                    json.dump(model_params, f, indent=2)
                mlflow.log_artifact(params_path)

                logger.info(
                    "Logged comprehensive artifacts: data samples, plots, statistics, and reports"
                )

            # Log model to MLflow (handle version compatibility)
            try:
                mlflow.sklearn.log_model(model, "model")
                logger.info("Model successfully logged to MLflow")
            except Exception as e:
                logger.warning(
                    f"Model logging failed (likely version compatibility): {e}"
                )
                logger.info("Metrics and parameters were logged successfully")

            logger.info(
                f"Model performance - Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}"
            )
            logger.info("Local pipeline execution completed successfully")
        else:
            logger.error(
                "Invalid runtime mode '%s'. Expected 'aws' or 'local'.", runtime_mode
            )

        logger.info("Pipeline orchestration completed.")


if __name__ == "__main__":
    main()
