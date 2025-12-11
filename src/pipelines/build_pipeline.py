from src.utils.io import load_yaml
from src.utils.aws import sm_session
from src.pipelines.steps import (
    PreprocessStep,
    TrainStep,
    EvaluateStep,
    RegisterModelStep,
    DeployStep,
)

cfg = load_yaml("src/config/sample.yaml")
sess = sm_session(cfg["project"]["region"])

pre = PreprocessStep.from_config(cfg, sess).build()
train = TrainStep.from_config(cfg, sess).build(processed_s3_uri=cfg["data"]["processed_s3_uri"])
eval_ = EvaluateStep.from_config(cfg, sess).build(train)
register = RegisterModelStep.from_config(cfg, sess).build(train, eval_)

steps = [pre, train, eval_, register]

if cfg["pipeline"].get("deploy_on_approve", False):
    deploy = DeployStep.from_config(cfg, sess).build(train)
    steps.extend(deploy)
