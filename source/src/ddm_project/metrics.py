from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


@torch.no_grad()
def get_autoencoder_outputs(
    model: nn.Module,
    features: np.ndarray,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    inputs = torch.tensor(features, dtype=torch.float32, device=device)
    model.eval()
    latent, reconstruction = model(inputs)
    return latent.cpu().numpy(), reconstruction.cpu().numpy()
