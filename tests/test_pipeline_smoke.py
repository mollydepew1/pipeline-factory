"""
Smoke tests for the ML pipeline.
"""
import pytest


def test_pipeline_imports():
    """Test that all pipeline modules can be imported."""
    from src.pipelines import build_pipeline
    from src.steps import preprocess, train, evaluate
    from src.utils import aws, io
    assert True


def test_config_loading():
    """Test configuration file can be loaded."""
    from src.utils.io import load_config
    config = load_config('src/config/sample.yaml')
    assert config is not None
    assert 'pipeline' in config


def test_pipeline_build():
    """Test that pipeline can be built with sample config."""
    from src.pipelines.build_pipeline import build_pipeline
    from src.utils.io import load_config

    config = load_config('src/config/sample.yaml')
    pipeline = build_pipeline(config)
    assert pipeline is not None
