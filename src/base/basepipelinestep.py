from abc import ABC, abstractmethod
from typing import Dict, Any, TypeVar, Generic
from sagemaker.session import Session


TStep = TypeVar("TStep")  # Generic type for SageMaker step (TrainingStep, ProcessingStep, etc.)

class BasePipelineStep(ABC, Generic[TStep]):
    """Base class for all pipeline steps that produce SageMaker steps.

    Type Parameters:
        TStep: The type of SageMaker SDK step object that this class produces (e.g., TrainingStep).
    """

    def __init__(self, cfg: Dict[str, Any], session: Session) -> None:
        self.cfg = cfg
        self.session = session

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], session: Session) -> "BasePipelineStep[TStep]":
        """Factory method to instantiate the step from configuration."""
        return cls(cfg=cfg, session=session)

    @abstractmethod
    def build(self) -> TStep:
        """Build the component."""
        raise NotImplementedError("Subclasses must implement this method.")
 