from __future__ import annotations

import logging
from typing import Any, Dict, List
from src.steps.basepipelinestep import BasePipelineStep

from sagemaker.workflow.steps import TrainingStep, CacheConfig
from sagemaker.workflow.step_collections import RegisterModel, ProcessingStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.retry import RetryConfig

from sagemaker import image_uris


logger = logging.getLogger(__name__)    

class RegisterModelComponent(BasePipelineStep[ConditionStep]):
    """Pipeline step for registering model with conditional threshold."""

    def build(self, train_step: TrainingStep, eval_step: ProcessingStep) -> ConditionStep:
        eval_cfg = self.cfg["evaluation"]
        inf_cfg = self.cfg["inference"]
        pipe_cfg = self.cfg["pipeline"]

        evaluation_report = PropertyFile(
            name="EvaluationReport",
            output_name="evaluation",
            path="metrics.json",
        )
        eval_step.add_property_files([evaluation_report])

        register_step = RegisterModel(
            name="RegisterModel",
            estimator=train_step.estimator,
            model_data=train_step.properties.ModelArtifacts.S3ModelArtifacts,
            content_types=["application/json"],
            response_types=["application/json"],
            inference_instances=[inf_cfg["instance_type"]],
            transform_instances=[inf_cfg["instance_type"]],
            model_package_group_name=pipe_cfg["model_package_group"],
            approval_status="PendingManualApproval",
        )

        cond = ConditionGreaterThanOrEqualTo(
            left=evaluation_report.prop(eval_cfg["metric_name"]),
            right=float(eval_cfg["threshold"]),
        )

        cond_step = ConditionStep(
            name="CheckAndRegisterModel",
            conditions=[cond],
            if_steps=[register_step],
            else_steps=[],
        )
        logger.info("Built Register Step with conditional threshold.")
        return cond_step
