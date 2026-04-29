from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch

from .config import ExperimentConfig
from .distances import DistanceArtifacts
from .losses import (
    anti_collapse_loss,
    dm_kernel_loss,
    matrix_distance_loss,
    reconstruction_loss,
    spectrum_loss,
)
from .models import MLPAutoEncoder
from .utils import seed_everything


@dataclass(slots=True)
class DistanceObjectiveTrainingResult:
    model: MLPAutoEncoder
    objective_name: str
    total_history: list[float]
    reconstruction_history: list[float]
    objective_history: list[float]
    variance_history: list[float]
    covariance_history: list[float]
    lr_history: list[float]
    best_loss: float
    best_epoch: int


@dataclass(slots=True)
class PretrainResult:
    model: MLPAutoEncoder
    reconstruction_history: list[float]
    lr_history: list[float]


def _to_input_tensor(features: np.ndarray, device: str) -> torch.Tensor:
    return torch.tensor(features, dtype=torch.float32, device=device)


def _to_edge_tensor(artifact: DistanceArtifacts, device: str) -> torch.Tensor | None:
    if artifact.edge_index is None:
        return None
    return torch.tensor(artifact.edge_index, dtype=torch.long, device=device)


def _to_operator_tensor(artifact: DistanceArtifacts, device: str) -> torch.Tensor | None:
    if artifact.operator is None:
        return None
    return torch.tensor(artifact.operator, dtype=torch.float32, device=device)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: ExperimentConfig,
    total_epochs: int,
):
    if not config.use_scheduler or config.scheduler_name is None:
        return None

    scheduler_name = config.scheduler_name.lower()

    if scheduler_name == "cosine":
        t_max = total_epochs if config.scheduler_t_max <= 0 else config.scheduler_t_max
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=t_max,
            eta_min=config.scheduler_eta_min,
        )

    if scheduler_name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=config.scheduler_factor,
            patience=config.scheduler_patience,
        )

    if scheduler_name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config.scheduler_step_size,
            gamma=config.scheduler_gamma,
        )

    raise ValueError(f"Unknown scheduler_name: {config.scheduler_name}")


def _scheduler_step(scheduler, loss_value: float) -> None:
    if scheduler is None:
        return
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        scheduler.step(loss_value)
    else:
        scheduler.step()


def pretrain_autoencoder(config: ExperimentConfig, features: np.ndarray) -> PretrainResult:
    seed_everything(config.seed)
    inputs = _to_input_tensor(features, config.device)

    model = MLPAutoEncoder(input_dim=inputs.shape[1], latent_dim=config.latent_dim).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = build_scheduler(optimizer, config, total_epochs=config.pretrain_epochs)

    reconstruction_history: list[float] = []
    lr_history: list[float] = []

    for epoch in range(1, config.pretrain_epochs + 1):
        model.train()
        optimizer.zero_grad()

        _, reconstruction = model(inputs)
        loss = reconstruction_loss(reconstruction, inputs)
        loss.backward()

        if config.grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)

        optimizer.step()

        current_lr = float(optimizer.param_groups[0]["lr"])
        lr_history.append(current_lr)
        _scheduler_step(scheduler, float(loss.item()))

        reconstruction_history.append(float(loss.item()))
        if epoch % config.print_every == 0 or epoch == 1:
            print(f"Epoch {epoch:4d} | lr = {current_lr:.6e} | recon = {loss.item():.8f}")

    return PretrainResult(
        model=model,
        reconstruction_history=reconstruction_history,
        lr_history=lr_history,
    )


def _train_distance_objective_autoencoder(
    config: ExperimentConfig,
    features: np.ndarray,
    artifact: DistanceArtifacts,
    objective_name: str,
    pretrained_model: MLPAutoEncoder | None = None,
) -> DistanceObjectiveTrainingResult:
    seed_everything(config.seed)
    inputs = _to_input_tensor(features, config.device)
    target = torch.tensor(artifact.distances, dtype=torch.float32, device=config.device)
    target_operator = _to_operator_tensor(artifact, config.device)
    edge_index = _to_edge_tensor(artifact, config.device)

    model = pretrained_model.to(config.device) if pretrained_model is not None else MLPAutoEncoder(
        input_dim=inputs.shape[1],
        latent_dim=config.latent_dim,
    ).to(config.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = build_scheduler(optimizer, config, total_epochs=config.epochs)

    total_history: list[float] = []
    reconstruction_history: list[float] = []
    objective_history: list[float] = []
    variance_history: list[float] = []
    covariance_history: list[float] = []
    lr_history: list[float] = []

    best_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    bad_epochs = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        optimizer.zero_grad()

        latent, reconstruction = model(inputs)
        reconstruction_penalty = reconstruction_loss(reconstruction, inputs)

        if objective_name == "matrix":
            objective_penalty = matrix_distance_loss(
                latent,
                target,
                distance_name=artifact.name,
                edge_index=edge_index,
                sigma=artifact.sigma,
                config=config,
            )
        elif objective_name == "spectrum":
            objective_penalty = spectrum_loss(
                latent,
                target,
                distance_name=artifact.name,
                edge_index=edge_index,
                sigma=artifact.sigma,
                config=config,
            )
        elif objective_name == "dm_kernel":
            objective_penalty = dm_kernel_loss(
                latent=latent,
                target_distances=target,
                target_operator=target_operator,
                distance_name=artifact.name,
                edge_index=edge_index,
                sigma=artifact.sigma,
                config=config,
            )
        else:
            raise ValueError(f"Unknown objective_name: {objective_name}")

        variance_penalty, covariance_penalty = anti_collapse_loss(
            latent,
            gamma=config.variance_gamma,
        )

        total_loss = (
            config.lambda_recon * reconstruction_penalty
            + config.lambda_objective * objective_penalty
            + config.lambda_var * variance_penalty
            + config.lambda_cov * covariance_penalty
        )

        total_loss.backward()

        if config.grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)

        optimizer.step()

        current_lr = float(optimizer.param_groups[0]["lr"])
        lr_history.append(current_lr)
        _scheduler_step(scheduler, float(total_loss.item()))

        current_total = float(total_loss.item())
        total_history.append(current_total)
        reconstruction_history.append(float(reconstruction_penalty.item()))
        objective_history.append(float(objective_penalty.item()))
        variance_history.append(float(variance_penalty.item()))
        covariance_history.append(float(covariance_penalty.item()))

        if current_total < best_loss:
            best_loss = current_total
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        if epoch % config.print_every == 0 or epoch == 1:
            print(
                f"Epoch {epoch:4d} | lr = {current_lr:.6e} | "
                f"total = {total_loss.item():.8f} | "
                f"recon = {reconstruction_penalty.item():.8f} | "
                f"{objective_name} = {objective_penalty.item():.8f} | "
                f"var = {variance_penalty.item():.8f} | "
                f"cov = {covariance_penalty.item():.8f} | "
                f"best_epoch = {best_epoch}"
            )

        if config.early_stopping_patience > 0 and bad_epochs >= config.early_stopping_patience:
            print(f"Early stopping at epoch {epoch}, best_epoch = {best_epoch}, best_loss = {best_loss:.8f}")
            break

    model.load_state_dict(best_state)

    return DistanceObjectiveTrainingResult(
        model=model,
        objective_name=objective_name,
        total_history=total_history,
        reconstruction_history=reconstruction_history,
        objective_history=objective_history,
        variance_history=variance_history,
        covariance_history=covariance_history,
        lr_history=lr_history,
        best_loss=best_loss,
        best_epoch=best_epoch,
    )


def train_matrix_autoencoder(
    config: ExperimentConfig,
    features: np.ndarray,
    artifact: DistanceArtifacts,
    pretrained_model: MLPAutoEncoder | None = None,
) -> DistanceObjectiveTrainingResult:
    return _train_distance_objective_autoencoder(
        config=config,
        features=features,
        artifact=artifact,
        objective_name="matrix",
        pretrained_model=pretrained_model,
    )


def train_spectrum_autoencoder(
    config: ExperimentConfig,
    features: np.ndarray,
    artifact: DistanceArtifacts,
    pretrained_model: MLPAutoEncoder | None = None,
) -> DistanceObjectiveTrainingResult:
    return _train_distance_objective_autoencoder(
        config=config,
        features=features,
        artifact=artifact,
        objective_name="spectrum",
        pretrained_model=pretrained_model,
    )


def train_eigenpair_autoencoder(
    config: ExperimentConfig,
    features: np.ndarray,
    artifact: DistanceArtifacts,
    pretrained_model: MLPAutoEncoder | None = None,
) -> DistanceObjectiveTrainingResult:
    return _train_distance_objective_autoencoder(
        config=config,
        features=features,
        artifact=artifact,
        objective_name="dm_kernel",
        pretrained_model=pretrained_model,
    )
