from __future__ import annotations

import torch

from .config import ExperimentConfig
from .fixed_graph import (
    dense_from_edges_torch,
    edge_lengths_torch,
    pairwise_distances_torch,
    weights_from_edge_lengths_torch,
)


def _clean_symmetric_operator(matrix: torch.Tensor) -> torch.Tensor:
    matrix = torch.nan_to_num(matrix, nan=0.0, posinf=1e6, neginf=-1e6)
    return 0.5 * (matrix + matrix.T)


def _symmetrize_dense(matrix: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "avg":
        return 0.5 * (matrix + matrix.T)
    if mode == "max":
        return torch.maximum(matrix, matrix.T)
    if mode == "min":
        return torch.minimum(matrix, matrix.T)
    if mode == "none":
        return matrix
    raise ValueError(f"Unknown symmetrize mode: {mode}")


def soft_knn_adjacency_from_distances(
    distances: torch.Tensor,
    n_neighbors: int,
    tau: float,
    symmetrize: str = "avg",
    eps: float = 1e-12,
) -> torch.Tensor:
    n = distances.shape[0]
    tau = max(float(tau), eps)
    eye_bool = torch.eye(n, dtype=torch.bool, device=distances.device)

    logits = -distances / tau
    logits = logits.masked_fill(eye_bool, -1e9)

    probabilities = torch.softmax(logits, dim=1)
    expected_degree = max(float(n_neighbors), 1.0)

    adjacency = 1.0 - torch.exp(-expected_degree * probabilities)
    adjacency = adjacency.masked_fill(eye_bool, 0.0)
    adjacency = _symmetrize_dense(adjacency, symmetrize)
    adjacency = torch.clamp(adjacency, min=0.0, max=1.0)
    adjacency = adjacency.masked_fill(eye_bool, 0.0)
    return adjacency


def soft_knn_adjacency(
    latent: torch.Tensor,
    n_neighbors: int,
    tau: float,
    symmetrize: str = "avg",
) -> tuple[torch.Tensor, torch.Tensor]:
    distances = pairwise_distances_torch(latent)
    adjacency = soft_knn_adjacency_from_distances(
        distances,
        n_neighbors=n_neighbors,
        tau=tau,
        symmetrize=symmetrize,
    )
    return distances, adjacency


def euclidean_latent_distances(latent: torch.Tensor) -> torch.Tensor:
    return pairwise_distances_torch(latent)


def fixed_geodesic_latent_distances(
    latent: torch.Tensor,
    edge_index: torch.Tensor,
    config: ExperimentConfig,
    eps: float = 1e-12,
) -> torch.Tensor:
    params = config.geodesic
    n = latent.shape[0]
    edge_lengths = edge_lengths_torch(latent, edge_index, eps=eps)

    if params.use_edge_lengths:
        edge_costs = edge_lengths
    else:
        edge_costs = torch.ones_like(edge_lengths)

    large = torch.tensor(1e6, dtype=latent.dtype, device=latent.device)
    distances = torch.full((n, n), large, dtype=latent.dtype, device=latent.device)
    eye_bool = torch.eye(n, dtype=torch.bool, device=latent.device)
    distances[eye_bool] = 0.0

    rows = edge_index[0]
    cols = edge_index[1]
    distances[rows, cols] = edge_costs
    distances[cols, rows] = edge_costs

    for k in range(n):
        via_k = distances[:, k:k + 1] + distances[k:k + 1, :]
        distances = torch.minimum(distances, via_k)

    distances = 0.5 * (distances + distances.T)
    distances = torch.nan_to_num(distances, nan=0.0, posinf=1e6, neginf=0.0)
    distances = torch.clamp(distances, min=0.0)
    distances[eye_bool] = 0.0
    return distances


def soft_geodesic_latent_distances(
    latent: torch.Tensor,
    config: ExperimentConfig,
    eps: float = 1e-12,
) -> torch.Tensor:
    params = config.geodesic
    n = latent.shape[0]
    pairwise_distances, adjacency = soft_knn_adjacency(
        latent,
        n_neighbors=params.n_neighbors,
        tau=params.soft_knn_tau,
        symmetrize=params.soft_knn_symmetrize,
    )

    if params.use_edge_lengths:
        costs = pairwise_distances / (adjacency + params.soft_knn_cost_eps)
    else:
        costs = 1.0 / (adjacency + params.soft_knn_cost_eps)

    eye_bool = torch.eye(n, dtype=torch.bool, device=latent.device)
    costs = torch.nan_to_num(costs, nan=1e6, posinf=1e6, neginf=0.0)
    costs = torch.clamp(costs, min=0.0, max=1e6)
    costs[eye_bool] = 0.0

    distances = costs
    for k in range(n):
        via_k = distances[:, k:k + 1] + distances[k:k + 1, :]
        distances = torch.minimum(distances, via_k)

    distances = 0.5 * (distances + distances.T)
    distances = torch.nan_to_num(distances, nan=0.0, posinf=1e6, neginf=0.0)
    distances = torch.clamp(distances, min=0.0)
    distances[eye_bool] = 0.0
    return distances


def geodesic_latent_distances(
    latent: torch.Tensor,
    edge_index: torch.Tensor | None,
    config: ExperimentConfig,
) -> torch.Tensor:
    if config.geodesic.latent_graph_mode == "soft_knn":
        return soft_geodesic_latent_distances(latent, config)
    if config.geodesic.latent_graph_mode == "fixed":
        if edge_index is None:
            raise ValueError("edge_index is required for fixed geodesic latent distances.")
        return fixed_geodesic_latent_distances(latent, edge_index, config)
    raise ValueError(f"Unknown geodesic latent_graph_mode: {config.geodesic.latent_graph_mode}")


def _graph_weights_from_latent_fixed(
    latent: torch.Tensor,
    edge_index: torch.Tensor,
    graph_weight: str,
    sigma: float,
    eps: float = 1e-12,
) -> torch.Tensor:
    edge_lengths = edge_lengths_torch(latent, edge_index, eps=eps)
    edge_weights = weights_from_edge_lengths_torch(edge_lengths, graph_weight, sigma, eps=eps)
    return dense_from_edges_torch(latent.shape[0], edge_index, edge_weights)


def _weights_from_dense_distances(
    distances: torch.Tensor,
    adjacency: torch.Tensor,
    graph_weight: str,
    sigma: float,
    eps: float = 1e-12,
) -> torch.Tensor:
    if graph_weight == "connectivity":
        weights = adjacency
    elif graph_weight == "inverse_distance":
        weights = adjacency / (distances + eps)
    elif graph_weight == "gaussian":
        weights = adjacency * torch.exp(-(distances ** 2) / (2.0 * sigma * sigma))
    else:
        raise ValueError(f"Unknown graph_weight: {graph_weight}")

    n = distances.shape[0]
    eye_bool = torch.eye(n, dtype=torch.bool, device=distances.device)
    weights = torch.nan_to_num(weights, nan=0.0, posinf=1e6, neginf=0.0)
    weights = torch.clamp(weights, min=0.0)
    weights = weights.masked_fill(eye_bool, 0.0)
    return 0.5 * (weights + weights.T)


def _graph_weights_from_latent_soft(
    latent: torch.Tensor,
    n_neighbors: int,
    tau: float,
    symmetrize: str,
    graph_weight: str,
    sigma: float,
    eps: float = 1e-12,
) -> torch.Tensor:
    distances, adjacency = soft_knn_adjacency(
        latent,
        n_neighbors=n_neighbors,
        tau=tau,
        symmetrize=symmetrize,
    )
    return _weights_from_dense_distances(
        distances,
        adjacency=adjacency,
        graph_weight=graph_weight,
        sigma=sigma,
        eps=eps,
    )


def diffusion_latent_weights(
    latent: torch.Tensor,
    edge_index: torch.Tensor | None,
    sigma: float,
    config: ExperimentConfig,
) -> torch.Tensor:
    params = config.diffusion
    if params.latent_graph_mode == "soft_knn":
        return _graph_weights_from_latent_soft(
            latent,
            n_neighbors=params.n_neighbors,
            tau=params.soft_knn_tau,
            symmetrize=params.soft_knn_symmetrize,
            graph_weight=params.graph_weight,
            sigma=sigma,
        )
    if params.latent_graph_mode == "fixed":
        if edge_index is None:
            raise ValueError("edge_index is required for fixed diffusion latent weights.")
        return _graph_weights_from_latent_fixed(
            latent,
            edge_index=edge_index,
            graph_weight=params.graph_weight,
            sigma=sigma,
        )
    raise ValueError(f"Unknown diffusion latent_graph_mode: {params.latent_graph_mode}")


def resistance_latent_weights(
    latent: torch.Tensor,
    edge_index: torch.Tensor | None,
    sigma: float,
    config: ExperimentConfig,
) -> torch.Tensor:
    params = config.resistance
    if params.latent_graph_mode == "soft_knn":
        return _graph_weights_from_latent_soft(
            latent,
            n_neighbors=params.n_neighbors,
            tau=params.soft_knn_tau,
            symmetrize=params.soft_knn_symmetrize,
            graph_weight=params.graph_weight,
            sigma=sigma,
        )
    if params.latent_graph_mode == "fixed":
        if edge_index is None:
            raise ValueError("edge_index is required for fixed resistance latent weights.")
        return _graph_weights_from_latent_fixed(
            latent,
            edge_index=edge_index,
            graph_weight=params.graph_weight,
            sigma=sigma,
        )
    raise ValueError(f"Unknown resistance latent_graph_mode: {params.latent_graph_mode}")


def diffusion_latent_operator(
    latent: torch.Tensor,
    edge_index: torch.Tensor | None,
    sigma: float,
    config: ExperimentConfig,
    eps: float = 1e-12,
) -> torch.Tensor:
    weights = diffusion_latent_weights(latent, edge_index, sigma, config)
    degrees = weights.sum(dim=1).clamp_min(eps)
    inv_sqrt = torch.rsqrt(degrees)
    operator = weights * inv_sqrt[:, None] * inv_sqrt[None, :]
    return _clean_symmetric_operator(operator)


def diffusion_latent_distances(
    latent: torch.Tensor,
    edge_index: torch.Tensor | None,
    sigma: float,
    config: ExperimentConfig,
    eps: float = 1e-12,
) -> torch.Tensor:
    params = config.diffusion
    n = latent.shape[0]

    weights = diffusion_latent_weights(latent, edge_index, sigma, config)
    degrees = weights.sum(dim=1).clamp_min(eps)
    transition = weights / degrees[:, None]
    stationary = (degrees / degrees.sum().clamp_min(eps)).clamp_min(eps)

    transition_power = transition
    for _ in range(max(params.steps - 1, 0)):
        transition_power = transition_power @ transition

    diff = transition_power[:, None, :] - transition_power[None, :, :]
    squared = torch.sum((diff * diff) / stationary[None, None, :], dim=2)
    distances = torch.sqrt(torch.clamp(squared, min=0.0) + eps)

    eye = torch.eye(n, dtype=latent.dtype, device=latent.device)
    distances = torch.nan_to_num(distances, nan=0.0, posinf=1e6, neginf=0.0)
    return distances * (1.0 - eye)


def resistance_latent_operator(
    latent: torch.Tensor,
    edge_index: torch.Tensor | None,
    sigma: float,
    config: ExperimentConfig,
) -> torch.Tensor:
    params = config.resistance
    weights = resistance_latent_weights(latent, edge_index, sigma, config)

    degrees = weights.sum(dim=1)
    laplacian = torch.diag(degrees) - weights

    inverse = torch.linalg.pinv(
        laplacian.to(torch.float64),
        rtol=params.pinv_rcond,
    ).to(latent.dtype)
    return _clean_symmetric_operator(inverse)


def resistance_latent_distances(
    latent: torch.Tensor,
    edge_index: torch.Tensor | None,
    sigma: float,
    config: ExperimentConfig,
    eps: float = 1e-12,
) -> torch.Tensor:
    inverse = resistance_latent_operator(
        latent,
        edge_index=edge_index,
        sigma=sigma,
        config=config,
    )

    n = latent.shape[0]
    eye = torch.eye(n, dtype=latent.dtype, device=latent.device)
    diag = torch.diag(inverse)
    resistance = diag[:, None] + diag[None, :] - 2.0 * inverse
    resistance = torch.nan_to_num(resistance, nan=0.0, posinf=1e6, neginf=0.0)
    resistance = torch.clamp(resistance, min=0.0)

    if config.resistance.sqrt_distance:
        resistance = torch.sqrt(resistance + eps)

    return resistance * (1.0 - eye)


def latent_distance_matrix(
    latent: torch.Tensor,
    distance_name: str,
    edge_index: torch.Tensor | None,
    sigma: float | None,
    config: ExperimentConfig,
) -> torch.Tensor:
    name = distance_name.lower()

    if name == "euclidean":
        return euclidean_latent_distances(latent)

    if name == "geodesic":
        return geodesic_latent_distances(latent, edge_index, config)
    if name == "diffusion":
        if sigma is None:
            raise ValueError("sigma is required for diffusion latent distances.")
        return diffusion_latent_distances(latent, edge_index, sigma, config)
    if name == "resistance":
        if sigma is None:
            raise ValueError("sigma is required for resistance latent distances.")
        return resistance_latent_distances(latent, edge_index, sigma, config)

    raise ValueError(f"Unknown distance matrix type: {distance_name}")


def latent_operator_matrix(
    latent: torch.Tensor,
    distance_name: str,
    edge_index: torch.Tensor | None,
    sigma: float | None,
    config: ExperimentConfig,
) -> torch.Tensor:
    name = distance_name.lower()

    if name == "euclidean":
        return _clean_symmetric_operator(euclidean_latent_distances(latent))
    if name == "geodesic":
        return _clean_symmetric_operator(geodesic_latent_distances(latent, edge_index, config))
    if name == "diffusion":
        if sigma is None:
            raise ValueError("sigma is required for diffusion operator.")
        return diffusion_latent_operator(latent, edge_index, sigma, config)
    if name == "resistance":
        if sigma is None:
            raise ValueError("sigma is required for resistance operator.")
        return resistance_latent_operator(latent, edge_index, sigma, config)

    raise ValueError(f"Unknown operator type for distance_name: {distance_name}")
