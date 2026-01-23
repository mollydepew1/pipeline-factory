"""
ModelPipelineFactory - Creates individual pipelines from model-specific configurations.

This factory pattern allows ML engineers to maintain their own model configs
while sharing common infrastructure and pipeline patterns.
"""

import logging
from pathlib import Path
from typing import Dict, Any, List

from sagemaker.workflow.pipeline import Pipeline

from src.pipelines.build_pipeline import build_pipeline
from src.utils.io import load_config

logger = logging.getLogger(__name__)


class ModelPipelineFactory:
    """Factory for creating SageMaker pipelines from individual model configurations."""

    def __init__(self, config_base_path: str = "config"):
        """
        Initialize the factory with configuration paths.

        Args:
            config_base_path: Base path to configuration directory
        """
        self.config_base_path = Path(config_base_path)
        self.models_config_path = self.config_base_path / "models"
        self.shared_config_path = self.config_base_path / "shared"

        # Load shared configurations once
        self._shared_configs = self._load_shared_configs()

    def _load_shared_configs(self) -> Dict[str, Any]:
        """Load all shared configuration files."""
        shared_configs = {}

        # Load infrastructure config
        infra_config_path = self.shared_config_path / "infrastructure.yaml"
        if infra_config_path.exists():
            shared_configs.update(load_config(str(infra_config_path)))
            logger.info(f"Loaded shared infrastructure config from {infra_config_path}")

        # Load data sources config
        data_sources_path = self.shared_config_path / "data_sources.yaml"
        if data_sources_path.exists():
            data_sources_config = load_config(str(data_sources_path))
            shared_configs["data_sources"] = data_sources_config.get("data_sources", {})
            logger.info(f"Loaded shared data sources config from {data_sources_path}")

        return shared_configs

    def _resolve_external_scripts(
        self, model_config: Dict[str, Any], config_file_path: str
    ) -> Dict[str, Any]:
        """
        Resolve external script paths relative to the model config file location.

        Args:
            model_config: Model configuration
            config_file_path: Path to the model config file

        Returns:
            Updated model config with resolved script paths
        """
        if "scripts" not in model_config:
            return model_config

        config_dir = Path(config_file_path).parent
        project_root = config_dir.parent  # Assume config is in project_root/config/

        scripts_config = model_config["scripts"].copy()
        resolved_scripts = {}

        for script_type, script_path in scripts_config.items():
            # Convert relative path to absolute path
            if not Path(script_path).is_absolute():
                resolved_path = project_root / script_path
            else:
                resolved_path = Path(script_path)

            # Verify script exists
            if not resolved_path.exists():
                logger.warning(f"External script not found: {resolved_path}")
                # Keep original path for now, will be caught in validation
                resolved_scripts[script_type] = script_path
            else:
                resolved_scripts[script_type] = str(resolved_path)
                logger.info(f"Resolved {script_type} script: {resolved_path}")

        model_config["scripts"] = resolved_scripts
        return model_config

    def _merge_configs(
        self, model_config: Dict[str, Any], config_file_path: str = ""
    ) -> Dict[str, Any]:
        """
        Merge model-specific config with shared configurations.

        Args:
            model_config: Model-specific configuration
            config_file_path: Path to the model config file (for external script resolution)

        Returns:
            Merged configuration with model config taking precedence
        """
        merged_config = self._shared_configs.copy()

        # Resolve external scripts first
        if config_file_path:
            model_config = self._resolve_external_scripts(
                model_config, config_file_path
            )

        # Handle data source references
        if "data" in model_config and "source" in model_config["data"]:
            data_source_name = model_config["data"]["source"]
            if data_source_name in merged_config.get("data_sources", {}):
                data_source = merged_config["data_sources"][data_source_name]

                # Merge data source config with model data config
                model_data_config = model_config["data"].copy()
                model_data_config["input_path"] = data_source["input_path"]
                model_data_config["format"] = data_source.get("format", "csv")
                model_data_config["schema"] = data_source.get("schema", [])

                model_config["data"] = model_data_config

                # Set output path based on model name
                model_name = model_config["model"]["name"]
                base_output_path = merged_config.get("data", {}).get(
                    "output_base_path", ""
                )
                model_config["data"]["output_path"] = f"{base_output_path}/{model_name}"

                logger.info(f"Resolved data source '{data_source_name}' for model")

        # Merge infrastructure overrides
        if "pipeline" in model_config and "infrastructure" in model_config["pipeline"]:
            infra_overrides = model_config["pipeline"]["infrastructure"]

            # Apply compute overrides
            compute_config = merged_config.get("compute", {})
            for key, value in infra_overrides.items():
                if key.endswith("_instance_type") or key.endswith("_instance_count"):
                    compute_config[key] = value

            merged_config["compute"] = compute_config

        # Deep merge model config (model config takes precedence)
        def deep_merge(base_dict: Dict, override_dict: Dict) -> Dict:
            result = base_dict.copy()
            for key, value in override_dict.items():
                if (
                    key in result
                    and isinstance(result[key], dict)
                    and isinstance(value, dict)
                ):
                    result[key] = deep_merge(result[key], value)
                else:
                    result[key] = value
            return result

        return deep_merge(merged_config, model_config)

    def create_pipeline_from_config(self, model_config_path: str) -> Pipeline:
        """
        Create a SageMaker pipeline from a model configuration file.

        Args:
            model_config_path: Path to model configuration YAML file

        Returns:
            Configured SageMaker Pipeline
        """
        # Load model-specific config
        model_config = load_config(model_config_path)

        # Merge with shared configs and resolve external scripts
        full_config = self._merge_configs(model_config, model_config_path)

        # Create pipeline using existing build_pipeline function
        pipeline = build_pipeline(full_config)

        model_name = model_config["model"]["name"]
        logger.info(f"Created pipeline '{pipeline.name}' for model '{model_name}'")

        return pipeline

    def create_pipeline_from_model_name(self, model_name: str) -> Pipeline:
        """
        Create pipeline from model name by finding corresponding config file.

        Args:
            model_name: Name of the model (matches config filename without .yaml)

        Returns:
            Configured SageMaker Pipeline
        """
        config_path = self.models_config_path / f"{model_name}.yaml"

        if not config_path.exists():
            raise FileNotFoundError(f"Model config not found: {config_path}")

        return self.create_pipeline_from_config(str(config_path))

    def list_available_models(self) -> List[Dict[str, Any]]:
        """
        List all available model configurations.

        Returns:
            List of model metadata (name, owner, framework, description)
        """
        model_configs = []

        for config_file in self.models_config_path.glob("*.yaml"):
            try:
                config = load_config(str(config_file))
                model_info = {
                    "config_file": str(config_file),
                    "model_name": config["model"]["name"],
                    "framework": config["model"].get("framework", "unknown"),
                    "owner": config["model"].get("owner", "unknown"),
                    "description": config["model"].get("description", ""),
                    "model_type": config["model"].get("type", "unknown"),
                }
                model_configs.append(model_info)
            except Exception as e:
                logger.warning(f"Failed to load model config {config_file}: {e}")

        return model_configs

    def create_all_pipelines(self) -> Dict[str, Pipeline]:
        """
        Create pipelines for all available model configurations.

        Returns:
            Dictionary mapping model names to Pipeline objects
        """
        pipelines = {}

        for model_info in self.list_available_models():
            try:
                model_name = model_info["model_name"]
                config_file = model_info["config_file"]

                pipeline = self.create_pipeline_from_config(config_file)
                pipelines[model_name] = pipeline

                logger.info(f"Successfully created pipeline for model '{model_name}'")

            except Exception as e:
                logger.error(
                    f"Failed to create pipeline for {model_info['config_file']}: {e}"
                )

        return pipelines

    def validate_model_config(self, config_path: str) -> Dict[str, Any]:
        """
        Validate a model configuration file.

        Args:
            config_path: Path to model configuration file

        Returns:
            Validation results with errors and warnings
        """
        validation_result = {"valid": True, "errors": [], "warnings": []}

        try:
            config = load_config(config_path)

            # Required sections
            required_sections = ["model", "data", "training", "pipeline"]
            for section in required_sections:
                if section not in config:
                    validation_result["errors"].append(
                        f"Missing required section: {section}"
                    )
                    validation_result["valid"] = False

            # Model section validation
            if "model" in config:
                model_config = config["model"]
                required_model_fields = ["name", "type", "framework"]

                for field in required_model_fields:
                    if field not in model_config:
                        validation_result["errors"].append(
                            f"Missing required model field: {field}"
                        )
                        validation_result["valid"] = False

            # Data source validation
            if "data" in config and "source" in config["data"]:
                data_source = config["data"]["source"]
                available_sources = self._shared_configs.get("data_sources", {})

                if data_source not in available_sources:
                    validation_result["errors"].append(
                        f"Unknown data source: {data_source}. "
                        f"Available sources: {list(available_sources.keys())}"
                    )
                    validation_result["valid"] = False

            # Pipeline name validation
            if "pipeline" in config and "name" in config["pipeline"]:
                pipeline_name = config["pipeline"]["name"]
                if not pipeline_name.replace("-", "").replace("_", "").isalnum():
                    validation_result["warnings"].append(
                        "Pipeline name should only contain alphanumeric characters, hyphens, and underscores"
                    )

        except Exception as e:
            validation_result["errors"].append(f"Failed to load config file: {e}")
            validation_result["valid"] = False

        return validation_result


# Convenience functions for common operations
def create_model_pipeline(
    model_name: str, config_base_path: str = "config"
) -> Pipeline:
    """
    Convenience function to create a pipeline for a specific model.

    Args:
        model_name: Name of the model configuration file (without .yaml)
        config_base_path: Base path to configuration directory

    Returns:
        Configured SageMaker Pipeline
    """
    factory = ModelPipelineFactory(config_base_path)
    return factory.create_pipeline_from_model_name(model_name)


def list_models(config_base_path: str = "config") -> List[Dict[str, Any]]:
    """
    Convenience function to list all available models.

    Args:
        config_base_path: Base path to configuration directory

    Returns:
        List of model information dictionaries
    """
    factory = ModelPipelineFactory(config_base_path)
    return factory.list_available_models()
