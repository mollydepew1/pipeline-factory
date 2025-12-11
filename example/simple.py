from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.steps import CreateModelStep, EndpointConfigStep, EndpointStep
from sagemaker.workflow.parameters import ParameterString, ParameterFloat
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.cache import CacheConfig
from sagemaker.workflow.model import Model
from sagemaker.workflow.endpoint import EndpointConfig
from sagemaker.workflow.endpoint import Endpoint

def build_pipeline(sess: Session, cfg: Dict[str, Any]) -> Pipeline:
    """Assemble the SageMaker Pipeline with optional deployment.

    Steps:
      1) Preprocess
      2) Train
      3) Evaluate
      4) Register model (if metric passes)
      5) (Optional) Deploy model if approved/threshold met
    """
    params = {
        "Region": ParameterString(name="Region", default_value=cfg["project"]["region"]),
        "ModelName": ParameterString(name="ModelName", default_value=cfg["pipeline"]["name"]),
        "MetricThreshold": ParameterFloat(
            name="MetricThreshold", default_value=float(cfg["evaluation"]["threshold"])
        ),
    }

    cache = CacheConfig(enable_caching=True, expire_after="30d")

    preprocess_step, processed_uri = _processing_step(sess, cfg, cache)
    train_step = _training_step(sess, cfg, processed_uri, cache)
    eval_step = _evaluation_step(sess, cfg, train_step, cache)

    # --- Register Model Step ---
    register_step = RegisterModel(
        name="RegisterModel",
        estimator=train_step.estimator,
        model_data=train_step.properties.ModelArtifacts.S3ModelArtifacts,
        content_types=["application/json"],
        response_types=["application/json"],
        inference_instances=[cfg["inference"]["instance_type"]],
        transform_instances=[cfg["inference"]["instance_type"]],
        model_package_group_name=cfg["pipeline"]["model_package_group"],
        approval_status="PendingManualApproval",
    )

  #--- Evaluation property file ---
    evaluation_report = PropertyFile(
        name="EvaluationReport",
        output_name="evaluation",
        path="metrics.json",
    )
    eval_step.add_property_files([evaluation_report])

    cond = ConditionGreaterThanOrEqualTo(
        left=evaluation_report.prop(cfg["evaluation"]["metric_name"]),
        right=params["MetricThreshold"],
    )

    # --- Optional Deployment ---
    deploy_on_approve = cfg["pipeline"].get("deploy_on_approve", False)

    steps_after_eval = [register_step]
    if deploy_on_approve:
        logger.info("Deployment enabled for passing models.")

        # Create Model
        create_model_step = CreateModelStep(
            name="CreateModel",
            model_data=train_step.properties.ModelArtifacts.S3ModelArtifacts,
            image_uri=train_step.estimator.training_image_uri(),
            model_name=f"{cfg['pipeline']['name']}-model",
            role=cfg["project"]["role_arn"],
        )

        # Create EndpointConfig
        endpoint_config_step = EndpointConfigStep(
            name="CreateEndpointConfig",
            endpoint_config_name=f"{cfg['pipeline']['name']}-endpoint-config",
            model_name=create_model_step.properties.ModelName,
            initial_instance_count=cfg["inference"]["initial_instance_count"],
            instance_type=cfg["inference"]["instance_type"],
        )

        # Create Endpoint
        endpoint_step = EndpointStep(
            name="DeployModelToEndpoint",
            endpoint_name=cfg["inference"]["endpoint_name"],
            endpoint_config_name=endpoint_config_step.properties.EndpointConfigName,
        )

        steps_after_eval.extend([create_model_step, endpoint_config_step, endpoint_step])

    # Conditional registration (and deployment if enabled)
    cond_step = ConditionStep(
        name="CheckMetricsRegisterAndDeploy",
        conditions=[cond],
        if_steps=steps_after_eval,
        else_steps=[],
    )

    pipeline = Pipeline(
        name=cfg["pipeline"]["name"],
        parameters=list(params.values()),
        steps=[preprocess_step, train_step, eval_step, cond_step],
        sagemaker_session=sess,
    )

    return pipeline


