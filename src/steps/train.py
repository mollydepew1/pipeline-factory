from __future__ import annotations

import logging
from typing import Any, Dict, List
from src.steps.basepipelinestep import BasePipelineStep


from sagemaker.workflow.steps import TrainingStep, CacheConfig
from sagemaker.workflow.step_collections import RegisterModel
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.retry import RetryConfig

from sagemaker import image_uris


logger = logging.getLogger(__name__)

class TrainingComponent(BasePipelineStep[TrainingStep]):
    """Component for training a model."""

    def build(self) -> TrainingStep:
        """Build the training step."""
        return TrainingStep(
            name="Train",
            estimator=self.estimator,
            inputs=self.inputs,
            # outputs=[TrainingOutput(output_name="model", source="/opt/ml/model")],
            cache_config=CacheConfig(enable_caching=True, expire_after="30d"),
            depends_on=[self.preprocess_step],
            description="Train the model",
            display_name="Train",
            tags={
                "pipeline": self.cfg["pipeline"]["name"],
                "step": "train",
            },
            retry_config=RetryConfig(max_attempts=3),
            # timeout_config=TimeoutConfig(timeout_in_seconds=3600),
        )
