from __future__ import annotations

import logging
from typing import Any, List
from src.base.basepipelinestep import BasePipelineStep

from sagemaker.workflow.steps import (
    TrainingStep,
    CreateModelStep,
)

logger = logging.getLogger(__name__)


class DeployComponent(BasePipelineStep[List[Any]]):
    def build(self, train_step: TrainingStep) -> List[Any]:
        inf_cfg = self.cfg["inference"]
        pipe_cfg = self.cfg["pipeline"]

        create_model = CreateModelStep(
            name="CreateModel",
            model_data=train_step.properties.ModelArtifacts.S3ModelArtifacts,
            image_uri=train_step.estimator.training_image_uri(),
            model_name=f"{pipe_cfg['name']}-model",
            role=self.cfg.get("project", {}).get("role_arn"),
        )

        endpoint_config = EndpointConfigStep(
            name="CreateEndpointConfig",
            endpoint_config_name=f"{pipe_cfg['name']}-config",
            model_name=create_model.properties.ModelName,
            initial_instance_count=inf_cfg["initial_instance_count"],
            instance_type=inf_cfg["instance_type"],
        )

        endpoint = EndpointStep(
            name="DeployModel",
            endpoint_name=inf_cfg["endpoint_name"],
            endpoint_config_name=endpoint_config.properties.EndpointConfigName,
        )

        logger.info("Built Deploy Steps Successfully")
        return [create_model, endpoint_config, endpoint]
