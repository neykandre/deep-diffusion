from __future__ import annotations

import torch
import torch.nn as nn


def build_mlp(layer_sizes: list[int], final_activation: nn.Module | None = None) -> nn.Sequential:
    layers: list[nn.Module] = []
    for in_features, out_features in zip(layer_sizes[:-2], layer_sizes[1:-1]):
        layers.append(nn.Linear(in_features, out_features))
        layers.append(nn.ReLU())
    layers.append(nn.Linear(layer_sizes[-2], layer_sizes[-1]))
    if final_activation is not None:
        layers.append(final_activation)
    return nn.Sequential(*layers)


def initialize_mlp(module: nn.Sequential, last_gain: float) -> None:
    linear_layers = [layer for layer in module.modules() if isinstance(layer, nn.Linear)]
    for layer in linear_layers[:-1]:
        nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
        nn.init.zeros_(layer.bias)

    output_layer = linear_layers[-1]
    nn.init.xavier_normal_(output_layer.weight, gain=last_gain)
    nn.init.zeros_(output_layer.bias)


class MLPAutoEncoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.encoder = build_mlp([input_dim, 128, 64, 32, latent_dim])
        self.decoder = build_mlp([latent_dim, 32, 64, 128, input_dim])
        initialize_mlp(self.encoder, last_gain=0.5)
        initialize_mlp(self.decoder, last_gain=1.0)

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.encoder(inputs)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder(latent)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.encode(inputs)
        reconstruction = self.decode(latent)
        return latent, reconstruction
