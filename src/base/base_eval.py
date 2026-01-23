from __future__ import annotations

import logging
from src.base.basepipelinestep import BasePipelineStep

from sagemaker.workflow.steps import ProcessingStep, TrainingStep
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.sklearn.processing import SKLearnProcessor


logger = logging.getLogger(__name__)


class EvaluateComponent(BasePipelineStep[ProcessingStep]):
    """Component for model evaluation."""

    def build(self, training_step: TrainingStep) -> ProcessingStep:
        eval_cfg = self.cfg["evaluation"]

        # Get user-specified evaluation script path from config
        eval_script = eval_cfg.get("script_path", "src/steps/evaluate.py")

        processor = SKLearnProcessor(
            framework_version="1.2-1",
            py_version="py3",
            instance_type="ml.m5.xlarge",
            instance_count=1,
            role=self.cfg.get("project", {}).get("role_arn"),
            sagemaker_session=self.session,
        )

        return ProcessingStep(
            name="Evaluate",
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
        )

        return ProcessingStep(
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
            outputs=[
                ProcessingOutput(
                    output_name="evaluation", source="/opt/ml/processing/evaluation"
                )
            ],
            code=eval_script,  # User-configurable evaluation script
            job_arguments=["--metric-name", eval_cfg["metric_name"]],
        )
