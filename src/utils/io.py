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
    with open(config_path, "r") as f:
        return yaml.safe_load(f)
