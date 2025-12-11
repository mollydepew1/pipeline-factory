import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.pipelines.build_pipeline import build_pipeline


def build_pipeline_example():
    """
    Complete example showing how to use build_pipeline() function.

    This demonstrates:
    1. Loading configuration
    2. Building the pipeline
    3. Pipeline operations (upsert, start, etc.)
    """
    from src.utils.io import load_config

    # Load your configuration
    config = load_config("config/sample.yaml")

    # Build the pipeline using your base components
    pipeline = build_pipeline(config)

    print(f"Built pipeline: {pipeline.name}")
    print(f"Parameters: {[p.name for p in pipeline.parameters]}")
    print(f"Steps: {[step.name for step in pipeline.steps]}")

    # Example pipeline operations
    try:
        # Create or update pipeline definition in SageMaker
        role_arn = config.get("project", {}).get("role_arn")
        pipeline.upsert(role_arn=role_arn)
        print("Pipeline definition created/updated successfully")

        # Optional: Start pipeline execution
        # execution = pipeline.start()
        # print(f"🚀 Pipeline execution started: {execution.arn}")

    except Exception as e:
        print(f"Pipeline operation failed: {e}")

    return pipeline


if __name__ == "__main__":
    # Run the example
    example_pipeline = build_pipeline_example()
