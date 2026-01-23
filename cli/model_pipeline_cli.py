#!/usr/bin/env python3
"""
CLI tool for ML engineers to manage individual model pipelines.

This tool allows ML engineers to:
- Create pipelines from their model configs
- Deploy and manage individual models
- Monitor pipeline status
- Validate configurations
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Dict, Any

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipelines.model_pipeline_factory import (
    ModelPipelineFactory,
    create_model_pipeline,
    list_models,
)
from src.utils.io import load_config

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def cmd_list_models(args) -> None:
    """List all available model configurations."""
    try:
        models = list_models(args.config_path)

        if not models:
            print("No model configurations found.")
            return

        print(f"\nFound {len(models)} model configurations:")
        print("-" * 80)

        for model in models:
            print(f"Model: {model['model_name']}")
            print(f"  Framework: {model['framework']}")
            print(f"  Type: {model['model_type']}")
            print(f"  Owner: {model['owner']}")
            print(f"  Config: {model['config_file']}")
            if model["description"]:
                print(f"  Description: {model['description']}")
            print()

    except Exception as e:
        logger.error(f"Failed to list models: {e}")
        sys.exit(1)


def cmd_validate_config(args) -> None:
    """Validate a model configuration file."""
    try:
        factory = ModelPipelineFactory(args.config_path)

        if args.model_name:
            # Validate specific model by name
            config_file = Path(args.config_path) / "models" / f"{args.model_name}.yaml"
            if not config_file.exists():
                print(f"Error: Model config not found: {config_file}")
                sys.exit(1)
            config_path = str(config_file)
        else:
            # Validate specific config file
            config_path = args.config_file
            if not Path(config_path).exists():
                print(f"Error: Config file not found: {config_path}")
                sys.exit(1)

        result = factory.validate_model_config(config_path)

        print(f"Validating: {config_path}")
        print("-" * 50)

        if result["valid"]:
            print("✅ Configuration is valid!")
        else:
            print("❌ Configuration has errors!")

        if result["errors"]:
            print("\nErrors:")
            for error in result["errors"]:
                print(f"  • {error}")

        if result["warnings"]:
            print("\nWarnings:")
            for warning in result["warnings"]:
                print(f"  • {warning}")

        if not result["valid"]:
            sys.exit(1)

    except Exception as e:
        logger.error(f"Failed to validate config: {e}")
        sys.exit(1)


def cmd_create_pipeline(args) -> None:
    """Create a SageMaker pipeline from model configuration."""
    try:
        print(f"Creating pipeline for model: {args.model_name}")

        pipeline = create_model_pipeline(args.model_name, args.config_path)

        print(f"✅ Pipeline created successfully!")
        print(f"Pipeline Name: {pipeline.name}")
        print(f"Steps: {[step.name for step in pipeline.steps]}")
        print(f"Parameters: {[p.name for p in pipeline.parameters]}")

        if args.dry_run:
            print("🔍 Dry run mode - pipeline not deployed to SageMaker")
            return

        # Deploy pipeline to SageMaker
        print("Deploying pipeline to SageMaker...")

        # Load config to get role
        factory = ModelPipelineFactory(args.config_path)
        model_config_path = (
            Path(args.config_path) / "models" / f"{args.model_name}.yaml"
        )
        model_config = load_config(str(model_config_path))

        # Get role from shared config
        shared_configs = factory._shared_configs
        role_arn = shared_configs.get("project", {}).get("role_arn")

        if not role_arn:
            print(
                "❌ Error: No IAM role configured. Check config/shared/infrastructure.yaml"
            )
            sys.exit(1)

        pipeline.upsert(role_arn=role_arn)
        print(f"🚀 Pipeline '{pipeline.name}' deployed successfully!")

    except Exception as e:
        logger.error(f"Failed to create pipeline: {e}")
        sys.exit(1)


def cmd_start_execution(args) -> None:
    """Start pipeline execution."""
    try:
        print(f"Starting execution for model: {args.model_name}")

        pipeline = create_model_pipeline(args.model_name, args.config_path)

        # Prepare execution parameters
        execution_params = {}
        if args.parameters:
            for param in args.parameters:
                key, value = param.split("=", 1)
                execution_params[key] = value

        # Start execution
        execution = pipeline.start(
            parameters=execution_params if execution_params else None
        )

        print(f"🚀 Pipeline execution started!")
        print(f"Execution ARN: {execution.arn}")
        print(f"Execution Name: {execution.name}")

        if args.wait:
            print("⏳ Waiting for execution to complete...")
            execution.wait()

            status = execution.describe()["PipelineExecutionStatus"]
            print(f"Execution completed with status: {status}")

            if status == "Failed":
                sys.exit(1)

    except Exception as e:
        logger.error(f"Failed to start execution: {e}")
        sys.exit(1)


def cmd_pipeline_status(args) -> None:
    """Check pipeline and execution status."""
    try:
        pipeline = create_model_pipeline(args.model_name, args.config_path)

        print(f"Pipeline: {pipeline.name}")
        print("-" * 50)

        # Get recent executions
        executions = pipeline.list_executions(max_results=5)

        if not executions:
            print("No recent executions found.")
            return

        print(f"Recent executions (last 5):")
        for execution in executions:
            status = execution["PipelineExecutionStatus"]
            start_time = execution["CreationTime"].strftime("%Y-%m-%d %H:%M:%S")

            status_icon = {
                "Executing": "🔄",
                "Succeeded": "✅",
                "Failed": "❌",
                "Stopped": "⏹️",
                "Stopping": "⏸️",
            }.get(status, "❓")

            print(f"  {status_icon} {execution['PipelineExecutionArn'].split('/')[-1]}")
            print(f"     Status: {status}")
            print(f"     Started: {start_time}")

            if status == "Failed" and args.show_failures:
                try:
                    # Get failure details
                    execution_details = pipeline.sagemaker_session.sagemaker_client.describe_pipeline_execution(
                        PipelineExecutionArn=execution["PipelineExecutionArn"]
                    )
                    if "FailureReason" in execution_details:
                        print(f"     Failure: {execution_details['FailureReason']}")
                except Exception:
                    pass
            print()

    except Exception as e:
        logger.error(f"Failed to get pipeline status: {e}")
        sys.exit(1)


def cmd_generate_config_template(args) -> None:
    """Generate a template configuration file for a new model."""
    templates = {
        "xgboost": """# XGBoost Model Configuration Template
model:
  name: "my-xgboost-model"
  type: "classifier"  # or "regressor"
  framework: "xgboost" 
  owner: "your-email@company.com"
  description: "Description of your model"
  
  parameters:
    n_estimators: 100
    max_depth: 6
    learning_rate: 0.1
    subsample: 0.8

data:
  source: "your_data_source"  # Reference from shared/data_sources.yaml
  target_column: "target"
  
  preprocessing:
    normalize: true
    handle_missing: "median"
    feature_selection: []

training:
  test_size: 0.2
  validation_size: 0.1
  cross_validation_folds: 5
  random_state: 42

pipeline:
  name: "my-xgboost-pipeline"
  schedule: "cron(0 2 * * MON)"  # Weekly retraining
  
deployment:
  auto_deploy: false
  deployment_approval_required: true
""",
        "sklearn": """# Scikit-learn Model Configuration Template  
model:
  name: "my-sklearn-model"
  type: "classifier"  # or "regressor"
  framework: "sklearn"
  owner: "your-email@company.com"
  description: "Description of your model"
  
  parameters:
    # Add your model-specific parameters here
    n_estimators: 100
    max_depth: 10

data:
  source: "your_data_source"  # Reference from shared/data_sources.yaml
  target_column: "target"
  
  preprocessing:
    normalize: true
    handle_missing: "median"
    feature_selection: []

training:
  test_size: 0.2
  validation_size: 0.1
  cross_validation_folds: 5
  random_state: 42

pipeline:
  name: "my-sklearn-pipeline"
  schedule: "cron(0 2 * * MON)"

deployment:
  auto_deploy: false
  deployment_approval_required: true
""",
        "tensorflow": """# TensorFlow Model Configuration Template
model:
  name: "my-tensorflow-model" 
  type: "classifier"  # or "regressor"
  framework: "tensorflow"
  owner: "your-email@company.com"
  description: "Description of your model"
  
  parameters:
    epochs: 50
    batch_size: 32
    learning_rate: 0.001
    layers: [128, 64, 32]

data:
  source: "your_data_source"  # Reference from shared/data_sources.yaml
  target_column: "target"
  
  preprocessing:
    normalize: true
    handle_missing: "median"
    feature_selection: []

training:
  test_size: 0.2
  validation_size: 0.1
  random_state: 42

pipeline:
  name: "my-tensorflow-pipeline"
  schedule: "cron(0 2 * * MON)"
  
  infrastructure:
    training_instance_type: "ml.p3.2xlarge"  # GPU instance for deep learning

deployment:
  auto_deploy: false
  deployment_approval_required: true
""",
    }

    if args.framework not in templates:
        print(f"❌ Unknown framework: {args.framework}")
        print(f"Available frameworks: {', '.join(templates.keys())}")
        sys.exit(1)

    output_file = args.output or f"{args.model_name}.yaml"

    with open(output_file, "w") as f:
        f.write(templates[args.framework])

    print(f"✅ Generated template configuration: {output_file}")
    print(f"📝 Please edit the file to customize for your model")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="ML Model Pipeline CLI - Manage individual model pipelines"
    )

    # Global arguments
    parser.add_argument(
        "--config-path",
        default="config",
        help="Path to configuration directory (default: config)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable verbose logging"
    )

    # Subcommands
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # List models
    list_parser = subparsers.add_parser("list", help="List all available models")

    # Validate config
    validate_parser = subparsers.add_parser(
        "validate", help="Validate model configuration"
    )
    validate_group = validate_parser.add_mutually_exclusive_group(required=True)
    validate_group.add_argument("--model-name", help="Model name to validate")
    validate_group.add_argument(
        "--config-file", help="Specific config file to validate"
    )

    # Create pipeline
    create_parser = subparsers.add_parser("create", help="Create SageMaker pipeline")
    create_parser.add_argument("model_name", help="Name of the model")
    create_parser.add_argument(
        "--dry-run", action="store_true", help="Don't deploy to SageMaker"
    )

    # Start execution
    start_parser = subparsers.add_parser("start", help="Start pipeline execution")
    start_parser.add_argument("model_name", help="Name of the model")
    start_parser.add_argument(
        "--parameters", "-p", nargs="*", help="Execution parameters (key=value)"
    )
    start_parser.add_argument(
        "--wait", action="store_true", help="Wait for execution to complete"
    )

    # Pipeline status
    status_parser = subparsers.add_parser("status", help="Check pipeline status")
    status_parser.add_argument("model_name", help="Name of the model")
    status_parser.add_argument(
        "--show-failures", action="store_true", help="Show failure details"
    )

    # Generate template
    template_parser = subparsers.add_parser("template", help="Generate config template")
    template_parser.add_argument("model_name", help="Name for the new model")
    template_parser.add_argument(
        "framework", choices=["xgboost", "sklearn", "tensorflow"], help="ML framework"
    )
    template_parser.add_argument(
        "--output", "-o", help="Output filename (default: <model_name>.yaml)"
    )

    # Parse arguments
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Execute command
    commands = {
        "list": cmd_list_models,
        "validate": cmd_validate_config,
        "create": cmd_create_pipeline,
        "start": cmd_start_execution,
        "status": cmd_pipeline_status,
        "template": cmd_generate_config_template,
    }

    commands[args.command](args)


if __name__ == "__main__":
    main()
