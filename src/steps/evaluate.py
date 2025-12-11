from __future__ import annotations

import logging
from typing import Any, Dict, List
from src.steps.basepipelinestep import BasePipelineStep

from sagemaker.workflow.steps import ProcessingStep, CacheConfig
from sagemaker.workflow.step_collections import RegisterModel
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.retry import RetryConfig




logger = logging.getLogger(__name__)

class EvaluateComponent(BasePipelineStep[ProcessingStep]):
    """Component for model evaluation."""

    def build(self, training_step: TrainingStep) -> ProcessingStep:
        eval_cfg = self.cfg["evaluation"]
        proc_cfg = self.cfg["processing"]

        processor = EstimatorProcessor(
            estimator=training_step.estimator,
            inputs=[
                ProcessingInput(
                    source=training_step.properties.ModelArtifacts.S3ModelArtifacts,
                    destination="/opt/ml/processing/model",
                ),
                ProcessingInput(
                    source=self.cfg["data"]["processed_s3_uri"] + "validation/",
                    destination="/opt/ml/processing/validation",
                ),
            ],
        )

        step = ProcessingStep(
            name="EvaluateModel",
            processor=processor,
            inputs=[
                ProcessingInput(
                    source=training_step.properties.ModelArtifacts.S3ModelArtifacts,
                    destination="/opt/ml/processing/model",
                ),
                ProcessingInput(
                    source=self.cfg["data"]["processed_s3_uri"] + "validation/",
                    destination="/opt/ml/processing/validation",
                ),
            ],
            outputs=[ProcessingOutput(output_name="evaluation", source="/opt/ml/processing/evaluation")],
            code="src/steps/evaluate.py",
            job_arguments=["--metric-name", eval_cfg["metric_name"]],
        )