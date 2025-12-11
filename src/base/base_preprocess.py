from __future__ import annotations

import logging
from typing import Dict, Any
from sagemaker.session import Session
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.workflow.steps import ProcessingStep
from sagemaker.processing import ProcessingInput, ProcessingOutput

from src.base.basepipelinestep import BasePipelineStep


logger = logging.getLogger(__name__)


class PreprocessComponent(BasePipelineStep[ProcessingStep]):
    """Component for preprocessing data."""

    def __init__(self, cfg: Dict[str, Any], session: Session):
        super().__init__(cfg, session)
        self.processor = self._setup_processor()

    @classmethod
    def from_config(
        cls, cfg: Dict[str, Any], session: Session
    ) -> "PreprocessComponent":
        """Factory method to instantiate the preprocessing component from configuration."""
        return cls(cfg=cfg, session=session)

    def _setup_processor(self) -> SKLearnProcessor:
        """Set up the SageMaker processor for preprocessing."""
        return SKLearnProcessor(
            framework_version="1.2-1",
            instance_type="ml.m5.xlarge",
            instance_count=1,
            role=self.cfg.get("project", {}).get("role_arn"),
            sagemaker_session=self.session,
            tags=[
                {"Key": "pipeline", "Value": self.cfg["pipeline"]["name"]},
                {"Key": "step", "Value": "preprocess"},
            ],
        )

    def build(self) -> ProcessingStep:
        """Build the preprocessing step."""
        # Handle both old and new config structures
        preprocessing_config = self.cfg.get("preprocessing", {})
        if not preprocessing_config and "data" in self.cfg:
            preprocessing_config = self.cfg["data"].get("preprocessing", {})
        
        # Get preprocessing script path - check external scripts first
        if "scripts" in self.cfg and "preprocess" in self.cfg["scripts"]:
            preprocess_script = self.cfg["scripts"]["preprocess"]
            logger.info(f"Using external preprocessing script: {preprocess_script}")
        else:
            # Fallback to traditional config
            preprocess_script = preprocessing_config.get(
                "script_path", "src/steps/preprocess.py"
            )
            logger.info(f"Using default preprocessing script: {preprocess_script}")

        # Configure job arguments
        job_arguments = [
            "--normalize",
            str(preprocessing_config.get("normalize", "true")),
            "--test-size",
            str(self.cfg["training"].get("test_size", 0.2)),
            "--random-state",
            str(self.cfg["training"].get("random_state", 42)),
        ]

        return ProcessingStep(
            name="Preprocess",
            processor=self.processor,
            inputs=[
                ProcessingInput(
                    source=self.cfg["data"]["input_path"],
                    destination="/opt/ml/processing/input",
                    input_name="input_data",
                ),
            ],
            outputs=[
                ProcessingOutput(
                    output_name="train_data",
                    source="/opt/ml/processing/output/train",
                    destination=f"{self.cfg['data']['output_path']}/train",
                ),
                ProcessingOutput(
                    output_name="test_data",
                    source="/opt/ml/processing/output/test",
                    destination=f"{self.cfg['data']['output_path']}/test",
                ),
                ProcessingOutput(
                    output_name="model_artifacts",
                    source="/opt/ml/processing/output/model",
                    destination=f"{self.cfg['data']['output_path']}/model",
                ),
                ProcessingOutput(
                    output_name="dataset_info",
                    source="/opt/ml/processing/output/dataset_info.json",
                    destination=f"{self.cfg['data']['output_path']}/dataset_info.json",
                ),
            ],
            code=preprocess_script,
            job_arguments=job_arguments,
            description="Preprocess California housing dataset and split into train/test",
            display_name="Preprocess Data",
            cache_config=None,  # Disable caching to ensure fresh data processing
        )
