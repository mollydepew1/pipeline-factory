"""Build SageMaker Pipeline from configuration."""

from typing import Dict, Any, List
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.parameters import ParameterString

from src.utils.aws import sm_session
from src.base.base_preprocess import PreprocessComponent
from src.base.base_train import TrainingComponent
from src.base.base_eval import EvaluateComponent
# from src.utils.deploy import DeployComponent  # Commented out due to SageMaker version compatibility
# from src.utils.register import RegisterModelComponent  # Commented out due to SageMaker version compatibility


def build_pipeline(config: Dict[str, Any]) -> Pipeline:
    """
    Build a complete SageMaker Pipeline from configuration.

    This example demonstrates how to:
    1. Create pipeline parameters from config
    2. Instantiate step components using the base classes
    3. Build steps with proper dependencies
    4. Assemble them into a complete pipeline

    Args:
        config: Configuration dictionary containing pipeline settings

    Returns:
        Pipeline: Configured SageMaker Pipeline object with all steps
    """
    # Create session using config
    region = config.get("project", {}).get("region", "us-east-1")
    sess = sm_session(region)

    # Example: Create pipeline parameters from config
    pipeline_params = _create_pipeline_parameters(config)

    # Step 1: Create preprocessing component
    preprocess_component = PreprocessComponent.from_config(config, sess)
    preprocess_step = preprocess_component.build()

    # Step 2: Create training component
    training_component = TrainingComponent.from_config(config, sess, preprocess_step)
    training_step = training_component.build()

    # # Step 3: Create evaluation component
    # eval_component = EvaluateComponent.from_config(config, sess)
    # eval_step = eval_component.build(training_step)  # Would depend on training
    # eval_step.after(training_step)

    # register_component = RegisterModelComponent.from_config(config, sess)
    # register_step = register_component.build(training_step)
    # register_step.after(training_step)

    # Include preprocessing and training steps
    pipeline_steps = [preprocess_step, training_step]

    # Create the complete pipeline
    pipeline = Pipeline(
        name=config["pipeline"]["name"],
        parameters=pipeline_params,
        steps=pipeline_steps,
        sagemaker_session=sess,
    )

    return pipeline


def _create_pipeline_parameters(config: Dict[str, Any]) -> List[ParameterString]:
    """
    Create SageMaker Pipeline parameters from configuration.

    This allows runtime parameterization of the pipeline.
    """
    params = []

    # Input/Output paths as parameters
    params.append(
        ParameterString(
            name="InputDataPath", default_value=config["data"]["input_path"]
        )
    )

    params.append(
        ParameterString(
            name="OutputDataPath", default_value=config["data"]["output_path"]
        )
    )

    # Model name as parameter
    if "name" in config.get("model", {}):
        params.append(
            ParameterString(name="ModelName", default_value=config["model"]["name"])
        )

    return params
