"""Preprocessing script for California housing dataset.

This script downloads the California housing dataset, performs preprocessing,
and splits it into train/test sets for SageMaker pipeline processing.
"""

import argparse
import logging
import os
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Preprocess California housing dataset"
    )

    # SageMaker processing arguments
    parser.add_argument("--input-data", type=str, default="/opt/ml/processing/input")
    parser.add_argument("--output-data", type=str, default="/opt/ml/processing/output")

    # Preprocessing arguments
    parser.add_argument(
        "--normalize", type=str, default="true", help="Whether to normalize features"
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test set size as fraction of total data",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random state for reproducible splits",
    )

    return parser.parse_args()


def download_california_housing():
    """Download California housing dataset from sklearn."""
    logger.info("Downloading California housing dataset...")

    # Fetch the dataset
    housing = fetch_california_housing(as_frame=True)

    # Create DataFrame with features and target
    df = housing.frame

    logger.info(f"Dataset downloaded successfully. Shape: {df.shape}")
    logger.info(f"Features: {housing.feature_names}")
    logger.info(f"Target: {housing.target_names[0]}")

    return df


def preprocess_data(df, normalize=True):
    """Preprocess the housing dataset."""
    logger.info("Starting data preprocessing...")

    # Check for missing values
    missing_values = df.isnull().sum()
    if missing_values.any():
        logger.warning(f"Found missing values:\n{missing_values[missing_values > 0]}")
        df = df.fillna(df.median())
        logger.info("Missing values filled with median")

    # Separate features and target
    X = df.drop("MedHouseVal", axis=1)
    y = df["MedHouseVal"]

    # Normalize features if requested
    if normalize:
        logger.info("Normalizing features using StandardScaler...")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)

        # Save scaler for later use in inference
        import joblib

        os.makedirs("/opt/ml/processing/output/model", exist_ok=True)
        joblib.dump(scaler, "/opt/ml/processing/output/model/scaler.pkl")
        logger.info("Scaler saved to /opt/ml/processing/output/model/scaler.pkl")

    logger.info(f"Preprocessed data shape - Features: {X.shape}, Target: {y.shape}")
    return X, y


def split_and_save_data(
    X, y, test_size=0.2, random_state=42, output_path="/opt/ml/processing/output"
):
    """Split data into train/test sets and save as CSV files."""
    logger.info(
        f"Splitting data with test_size={test_size}, random_state={random_state}"
    )

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Create train and test DataFrames
    train_data = pd.concat([X_train, y_train], axis=1)
    test_data = pd.concat([X_test, y_test], axis=1)

    # Ensure output directories exist
    os.makedirs(f"{output_path}/train", exist_ok=True)
    os.makedirs(f"{output_path}/test", exist_ok=True)

    # Save datasets
    train_path = f"{output_path}/train/train.csv"
    test_path = f"{output_path}/test/test.csv"

    train_data.to_csv(train_path, index=False)
    test_data.to_csv(test_path, index=False)

    logger.info(f"Training data saved to: {train_path} (shape: {train_data.shape})")
    logger.info(f"Test data saved to: {test_path} (shape: {test_data.shape})")

    # Save dataset info
    dataset_info = {
        "train_samples": len(train_data),
        "test_samples": len(test_data),
        "features": list(X.columns),
        "target": "MedHouseVal",
        "test_size": test_size,
        "random_state": random_state,
    }

    import json

    with open(f"{output_path}/dataset_info.json", "w") as f:
        json.dump(dataset_info, f, indent=2)

    logger.info("Dataset info saved to dataset_info.json")


def main():
    """Main preprocessing function."""
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Parse arguments
    args = parse_args()

    logger.info("Starting California housing dataset preprocessing...")
    logger.info(f"Input path: {args.input_data}")
    logger.info(f"Output path: {args.output_data}")
    logger.info(f"Normalize: {args.normalize}")
    logger.info(f"Test size: {args.test_size}")
    logger.info(f"Random state: {args.random_state}")

    try:
        # Download dataset
        df = download_california_housing()

        # Preprocess data
        normalize = args.normalize.lower() == "true"
        X, y = preprocess_data(df, normalize=normalize)

        # Split and save data
        split_and_save_data(
            X,
            y,
            test_size=args.test_size,
            random_state=args.random_state,
            output_path=args.output_data,
        )

        logger.info("Preprocessing completed successfully!")

    except Exception as e:
        logger.error(f"Preprocessing failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()
