"""
AWS utility functions for interacting with AWS services.
"""

from sagemaker.session import Session


def sm_session(region: str) -> Session:
    """
    Create a SageMaker session.

    Args:
        region: AWS region

    Returns:
        SageMaker Session object
    """
    return Session(default_bucket=None)
