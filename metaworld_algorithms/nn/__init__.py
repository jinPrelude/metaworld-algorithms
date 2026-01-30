import flax.linen as nn

import metaworld_algorithms.config.nn

from .base import VanillaNetwork


def get_nn_arch_for_config(
    config: metaworld_algorithms.config.nn.NeuralNetworkConfig,
) -> type[nn.Module]:
    if type(config) is metaworld_algorithms.config.nn.VanillaNetworkConfig:
        return VanillaNetwork
    else:
        raise ValueError(
            f"Unknown config type: {type(config)}. (NeuralNetworkConfig by itself is not supported, use VanillaNetworkConfig)"
        )


__all__ = ["VanillaNetwork"]
