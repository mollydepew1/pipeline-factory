from __future__ import annotations

import logging
from typing import Dict, Any
from sagemaker.session import Session
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.inputs import TrainingInput
from sagemaker.workflow.steps import TrainingStep, CacheConfig

from src.base.basepipelinestep import BasePipelineStep

logger = logging.getLogger(__name__)


class TrainingComponent(BasePipelineStep[TrainingStep]):
    """Component for training a model."""

    def __init__(self, cfg: Dict[str, Any], session: Session, preprocess_step=None):
        super().__init__(cfg, session)
        self.preprocess_step = preprocess_step
        self.estimator = self._setup_estimator()
        self.inputs = self._setup_training_inputs()

    @classmethod
    def from_config(
        cls, cfg: Dict[str, Any], session: Session, preprocess_step=None
    ) -> "TrainingComponent":
        """Factory method to instantiate the training component from configuration."""
        return cls(cfg=cfg, session=session, preprocess_step=preprocess_step)

    def _setup_estimator(self) -> SKLearn:
        """Set up the SageMaker estimator for training."""
        training_config = self.cfg.get("training", {})
        model_config = self.cfg.get("model", {})

        # Get training script path - check external scripts first
        if "scripts" in self.cfg and "train" in self.cfg["scripts"]:
            training_script = self.cfg["scripts"]["train"]
            logger.info(f"Using external training script: {training_script}")
        else:
            # Fallback to traditional config
            training_script = training_config.get(
                "script_path", "src/training/train.py"
            )
            logger.info(f"Using default training script: {training_script}")

        # Set up SKLearn estimator with configuration
        estimator = SKLearn(
            entry_point=training_script,
            role=self.cfg.get("project", {}).get("role_arn"),
            instance_type="ml.m5.xlarge",
            instance_count=1,
            framework_version="1.2-1",
            py_version="py3",
            sagemaker_session=self.session,
            hyperparameters={
                "n_estimators": model_config.get("parameters", {}).get(
                    "n_estimators", 100
                ),
                "max_depth": model_config.get("parameters", {}).get("max_depth"),
                "test_size": training_config.get("test_size", 0.2),
                "random_state": training_config.get("random_state", 42),
            },
            tags=[
                {"Key": "pipeline", "Value": self.cfg["pipeline"]["name"]},
                {"Key": "step", "Value": "train"},
            ],
        )

        return estimator

    def _setup_training_inputs(self) -> Dict[str, TrainingInput]:
        """Set up training inputs from preprocessing step output or config."""
        if self.preprocess_step:
            # Use preprocessing step output as training input with proper lineage tracking
            return {
                "training": TrainingInput(
                    s3_data=self.preprocess_step.properties.ProcessingOutputConfig.Outputs[
                        "train_data"
                    ].S3Output.S3Uri,
                    content_type="text/csv",
                )
            }
        else:
            # Fallback to configured input path
            return {
                "training": TrainingInput(
                    s3_data=f"{self.cfg['data']['output_path']}/train",
                    content_type="text/csv",
                )
            }

    def build(self) -> TrainingStep:
        """Build the training step."""
        return TrainingStep(
            name="Train",
            estimator=self.estimator,
            inputs=self.inputs,
            # outputs=[TrainingOutput(output_name="model", source="/opt/ml/model")],
            cache_config=CacheConfig(enable_caching=True, expire_after="30d"),
            depends_on=[self.preprocess_step] if self.preprocess_step else None,
            # description="Train the model",  # Not supported in this SageMaker version
            # display_name="Train",  # Not supported in this SageMaker version
            # tags not supported in this SageMaker version
            # retry_config=RetryConfig(max_attempts=3),  # RetryConfig not available in this SageMaker version
            # timeout_config=TimeoutConfig(timeout_in_seconds=3600),
        )
