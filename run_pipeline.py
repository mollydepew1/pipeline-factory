"""
Main script to run the MLOps pipeline.
"""
import argparse
import logging
from pathlib import Path

from src.utils.io import load_config
from src.pipelines.build_pipeline import build_pipeline
from src.steps.preprocess import preprocess_data
from src.steps.train import train_model
from src.steps.evaluate import evaluate_model

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main execution function for the pipeline."""
    parser = argparse.ArgumentParser(description='Run the MLOps pipeline')
    parser.add_argument(
        '--config',
        type=str,
        default='src/config/sample.yaml',
        help='Path to configuration file'
    )
    args = parser.parse_args()

    logger.info(f"Loading configuration from {args.config}")
    config = load_config(args.config)

    logger.info(f"Building pipeline: {config['pipeline']['name']}")
    pipeline = build_pipeline(config)

    logger.info("Starting pipeline execution")

    # Example pipeline execution flow
    logger.info("Step 1: Preprocessing data")
    # preprocessed_data = preprocess_data(input_data, config['preprocessing'])

    logger.info("Step 2: Training model")
    # trained_model = train_model(preprocessed_data, config['training'])

    logger.info("Step 3: Evaluating model")
    # metrics = evaluate_model(trained_model, test_data, config['evaluation'])

    logger.info("Pipeline execution completed successfully")


if __name__ == "__main__":
    main()
