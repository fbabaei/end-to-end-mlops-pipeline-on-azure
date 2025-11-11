# ml/aml_pipeline.py
from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient, command, Input, Output
from azure.ai.ml.entities import Environment
from azure.ai.ml.constants import AssetTypes

import os
subscription_id = os.environ["AZURE_SUBSCRIPTION_ID"]
resource_group = "rg-mlops-prod"
workspace = "aml-workspace-prod"
ml_client = MLClient(DefaultAzureCredential(), subscription_id, resource_group, workspace)

env = Environment(name="train-env")
env.docker.image = "mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04:latest"
env.python.conda_dependencies = {"conda_dependencies_file": "ml/conda.yml"}

train_cmd = command(
    code="./ml",
    command="python train.py ./outputs",
    environment=env,
    compute="cpu-cluster",
    inputs={},
    outputs={"model_out": Output(type="uri_folder")}
)

from azure.ai.ml import dsl
@dsl.pipeline(compute="cpu-cluster")
def training_pipeline():
    step = train_cmd()
    return {"model_out": step.outputs.model_out}

pipeline = training_pipeline()
job = ml_client.jobs.create_or_update(pipeline)
ml_client.jobs.stream(job.name)
# Then register model
