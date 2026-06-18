import torch
from omegaconf import DictConfig

from .brainnetcnn import BrainNetCNN
from .LRBGT import BrainNetworkTransformer
from .transformer import GraphTransformer


def model_factory(config: DictConfig):
    if config.model.name in ["LogisticRegression", "SVC"]:
        return None

    models = {
        "BrainNetCNN": BrainNetCNN,
        "BrainNetworkTransformer": BrainNetworkTransformer,
        "GraphTransformer": GraphTransformer,
    }
    if config.model.name not in models:
        raise ValueError(f"Unsupported model: {config.model.name}")

    return models[config.model.name](config).to(torch.device(config.device))
