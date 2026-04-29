from __future__ import annotations

import torch

from .config import ExperimentConfig
from .latent_geometry import latent_distance_matrix, latent_operator_matrix


def reconstruction_loss(reconstruction: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    return torch.mean((reconstruction - inputs) ** 2)


def off_diagonal_entries(matrix: torch.Tensor) -> torch.Tensor:
    n_rows, n_cols = matrix.shape
    if n_rows != n_cols:
        raise ValueError("Expected a square matrix when extracting off-diagonal entries.")
    mask = ~torch.eye(n_rows, dtype=torch.bool, device=matrix.device)
    return matrix[mask]


def anti_collapse_loss(
    latent: torch.Tensor,
    gamma: float = 1.0,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    centered = latent - latent.mean(dim=0, keepdim=True)
    std = torch.sqrt(centered.var(dim=0, unbiased=False) + eps)
    variance_penalty = torch.mean(torch.relu(gamma - std))

    covariance = (centered.T @ centered) / max(latent.shape[0] - 1, 1)
    covariance_penalty = torch.mean(off_diagonal_entries(covariance) ** 2)
    return variance_penalty, covariance_penalty


def normalize_distance_matrix(distances: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    distances = torch.nan_to_num(distances, nan=0.0, posinf=1e6, neginf=0.0)
    n = distances.shape[0]
    mask = ~torch.eye(n, dtype=torch.bool, device=distances.device)
    scale = distances[mask].mean().detach().clamp_min(eps)
    return distances / scale


def normalize_operator_matrix(operator: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    operator = torch.nan_to_num(operator, nan=0.0, posinf=1e6, neginf=-1e6)
    scale = torch.linalg.norm(operator).detach().clamp_min(eps)
    return operator / scale


def matrix_distance_loss(
    latent: torch.Tensor,
    target_distances: torch.Tensor,
    distance_name: str,
    edge_index: torch.Tensor | None,
    sigma: float | None,
    config: ExperimentConfig,
) -> torch.Tensor:
    latent_distances = latent_distance_matrix(latent, distance_name, edge_index, sigma, config)
    if config.normalize_distance_loss:
        latent_distances = normalize_distance_matrix(latent_distances)
        target_distances = normalize_distance_matrix(target_distances)
    return torch.mean((latent_distances - target_distances) ** 2)


def classical_mds_gram_from_distances(distances: torch.Tensor) -> torch.Tensor:
    distances = torch.nan_to_num(distances, nan=0.0, posinf=1e6, neginf=0.0)
    distances = torch.clamp(distances, min=0.0)
    n = distances.shape[0]
    identity = torch.eye(n, dtype=distances.dtype, device=distances.device)
    centering = identity - torch.ones((n, n), dtype=distances.dtype, device=distances.device) / n
    gram = -0.5 * centering @ (distances ** 2) @ centering
    return 0.5 * (gram + gram.T)


def clean_symmetric_matrix(matrix: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    matrix = torch.nan_to_num(matrix, nan=0.0, posinf=1e6, neginf=-1e6)
    matrix = 0.5 * (matrix + matrix.T)
    n = matrix.shape[0]
    eye = torch.eye(n, dtype=matrix.dtype, device=matrix.device)
    return matrix + eps * eye


def operator_from_distances(distances: torch.Tensor, source: str = "gram") -> torch.Tensor:
    if source == "distance":
        operator = distances
    elif source == "gram":
        operator = classical_mds_gram_from_distances(distances)
    else:
        raise ValueError(f"Unknown spectral source: {source}")
    return clean_symmetric_matrix(operator)


def _top_eigenvalues(operator: torch.Tensor, k: int | None = None) -> torch.Tensor:
    operator = clean_symmetric_matrix(operator)
    original_dtype = operator.dtype
    eigenvalues = torch.linalg.eigvalsh(operator.to(torch.float64)).to(original_dtype)
    eigenvalues = torch.sort(eigenvalues, descending=True).values
    if k is not None:
        eigenvalues = eigenvalues[: min(k, eigenvalues.shape[0])]
    return eigenvalues


def spectrum_loss(
    latent: torch.Tensor,
    target_distances: torch.Tensor,
    distance_name: str,
    edge_index: torch.Tensor | None,
    sigma: float | None,
    config: ExperimentConfig,
) -> torch.Tensor:
    latent_distances = latent_distance_matrix(latent, distance_name, edge_index, sigma, config)
    if config.normalize_distance_loss:
        latent_distances = normalize_distance_matrix(latent_distances)
        target_distances = normalize_distance_matrix(target_distances)

    latent_operator = operator_from_distances(latent_distances, source=config.spectral_source)
    target_operator = operator_from_distances(target_distances, source=config.spectral_source)

    latent_eigenvalues = _top_eigenvalues(latent_operator, config.spectrum_k)
    target_eigenvalues = _top_eigenvalues(target_operator, config.spectrum_k).detach()

    scale = target_eigenvalues.abs().mean().detach().clamp_min(1e-12)
    return torch.mean(((latent_eigenvalues - target_eigenvalues) / scale) ** 2)


def _resolve_dm_skip_first(distance_name: str, config: ExperimentConfig) -> bool:
    value = config.dm_kernel_skip_first
    if isinstance(value, bool):
        return value
    value = str(value).lower()
    if value in {"true", "1", "yes"}:
        return True
    if value in {"false", "0", "no"}:
        return False
    if value == "auto":
        return distance_name.lower() == "diffusion"
    raise ValueError(f"Unknown dm_kernel_skip_first value: {config.dm_kernel_skip_first}")


def _select_dm_operator(
    latent: torch.Tensor,
    target_distances: torch.Tensor,
    target_operator: torch.Tensor | None,
    distance_name: str,
    edge_index: torch.Tensor | None,
    sigma: float | None,
    config: ExperimentConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    source = config.dm_kernel_source.lower()

    if source == "operator":
        latent_operator = latent_operator_matrix(latent, distance_name, edge_index, sigma, config)
        if target_operator is None:
            target_operator = target_distances
        return clean_symmetric_matrix(latent_operator), clean_symmetric_matrix(target_operator)

    latent_distances = latent_distance_matrix(latent, distance_name, edge_index, sigma, config)

    if config.normalize_distance_loss:
        latent_distances = normalize_distance_matrix(latent_distances)
        target_distances = normalize_distance_matrix(target_distances)

    if source == "distance":
        return clean_symmetric_matrix(latent_distances), clean_symmetric_matrix(target_distances)

    if source == "gram":
        return (
            operator_from_distances(latent_distances, source="gram"),
            operator_from_distances(target_distances, source="gram"),
        )

    raise ValueError(f"Unknown dm_kernel_source: {config.dm_kernel_source}")


def diffusion_map_kernel_from_operator(
    operator: torch.Tensor,
    n_components: int | None,
    t: int,
    skip_first: bool,
    clamp_eigenvalues: bool,
    normalize_kernel: bool,
) -> torch.Tensor:
    operator = clean_symmetric_matrix(operator)

    original_dtype = operator.dtype
    eigenvalues, eigenvectors = torch.linalg.eigh(operator.to(torch.float64))
    eigenvalues = eigenvalues.to(original_dtype)
    eigenvectors = eigenvectors.to(original_dtype)

    order = torch.argsort(eigenvalues, descending=True)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    start = 1 if skip_first else 0
    if n_components is None:
        stop = eigenvalues.shape[0]
    else:
        stop = min(start + n_components, eigenvalues.shape[0])

    selected_values = eigenvalues[start:stop]
    selected_vectors = eigenvectors[:, start:stop]

    if clamp_eigenvalues:
        selected_values = torch.clamp(selected_values, min=0.0)

    weights = selected_values ** (2 * t)
    kernel = (selected_vectors * weights[None, :]) @ selected_vectors.T
    kernel = clean_symmetric_matrix(kernel, eps=0.0)

    if normalize_kernel:
        kernel = normalize_operator_matrix(kernel)

    return kernel


def dm_kernel_loss(
    latent: torch.Tensor,
    target_distances: torch.Tensor,
    target_operator: torch.Tensor | None,
    distance_name: str,
    edge_index: torch.Tensor | None,
    sigma: float | None,
    config: ExperimentConfig,
) -> torch.Tensor:
    latent_operator, selected_target_operator = _select_dm_operator(
        latent=latent,
        target_distances=target_distances,
        target_operator=target_operator,
        distance_name=distance_name,
        edge_index=edge_index,
        sigma=sigma,
        config=config,
    )

    skip_first = _resolve_dm_skip_first(distance_name, config)

    latent_kernel = diffusion_map_kernel_from_operator(
        latent_operator,
        n_components=config.dm_kernel_components,
        t=config.dm_kernel_t,
        skip_first=skip_first,
        clamp_eigenvalues=config.dm_kernel_clamp_eigenvalues,
        normalize_kernel=config.dm_kernel_normalize,
    )

    target_kernel = diffusion_map_kernel_from_operator(
        selected_target_operator,
        n_components=config.dm_kernel_components,
        t=config.dm_kernel_t,
        skip_first=skip_first,
        clamp_eigenvalues=config.dm_kernel_clamp_eigenvalues,
        normalize_kernel=config.dm_kernel_normalize,
    ).detach()

    return torch.mean((latent_kernel - target_kernel) ** 2)


def eigenpair_loss(
    latent: torch.Tensor,
    target_distances: torch.Tensor,
    distance_name: str,
    edge_index: torch.Tensor | None,
    sigma: float | None,
    config: ExperimentConfig,
) -> torch.Tensor:
    return dm_kernel_loss(
        latent=latent,
        target_distances=target_distances,
        target_operator=None,
        distance_name=distance_name,
        edge_index=edge_index,
        sigma=sigma,
        config=config,
    )
