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

from sagemaker import image_uris


logger = logging.getLogger(__name__)


#DUMMY PLACE HOLDER FOR NOW
#this prbably makes 0 ssense need a ML person

class PreprocessComponent(BasePipelineStep[ProcessingStep]):
    """Component for preprocessing data."""

    def build(self) -> ProcessingStep:
        """Build the preprocessing step."""
        return ProcessingStep(
            name="Preprocess",
            processor=self.processor,
            inputs=[
                ProcessingInput(
                    source=self.cfg["data"]["input_path"],
                    destination="/opt/ml/processing/input",
                ),
            ],
            output_path=self.cfg["data"]["output_path"],
            code="src/steps/preprocess.py",
            job_arguments=["--normalize", self.cfg["preprocessing"]["normalize"]],
        )   #TODO: Implement the preprocessing step
        