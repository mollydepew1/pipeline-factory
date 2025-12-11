"""
I/O utility functions for reading and writing data.
"""
import yaml


def load_config(config_path):
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to configuration file

    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def save_model(model, output_path):
    """
    Save trained model to disk.

    Args:
        model: Trained model object
        output_path: Path to save the model
    """
    pass


def load_model(model_path):
    """
    Load trained model from disk.

    Args:
        model_path: Path to the saved model

    Returns:
        Loaded model object
    """
    pass
