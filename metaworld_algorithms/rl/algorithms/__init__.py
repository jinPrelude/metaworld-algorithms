from metaworld_algorithms.config.rl import AlgorithmConfig

from .base import Algorithm
from .rl2 import RL2, RL2Config


def get_algorithm_for_config(config: AlgorithmConfig) -> type[Algorithm]:
    if type(config) is RL2Config:
        return RL2
    else:
        raise ValueError(f"Invalid config type: {type(config)}")


__all__ = [
    "Algorithm",
    "RL2",
    "RL2Config",
]
