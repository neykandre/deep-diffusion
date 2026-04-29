from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import shortest_path

from .config import ExperimentConfig
from .fixed_graph import (
    build_fixed_knn_edges,
    choose_sigma,
    edge_lengths_np,
    pairwise_distances_np,
    sparse_from_edges,
    weights_from_edge_lengths_np,
)


@dataclass(slots=True)
class DistanceArtifacts:
    name: str
    distances: np.ndarray
    edge_index: np.ndarray | None = None
    sigma: float | None = None
    operator: np.ndarray | None = None
    operator_kind: str = "distance"


def _safe_symmetric_distance(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=1e6, neginf=0.0)
    matrix = 0.5 * (matrix + matrix.T)
    matrix = np.maximum(matrix, 0.0)
    np.fill_diagonal(matrix, 0.0)
    return matrix.astype(np.float64)


def _safe_symmetric_operator(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=1e6, neginf=-1e6)
    matrix = 0.5 * (matrix + matrix.T)
    return matrix.astype(np.float64)


def _replace_infinite_distances(distances: np.ndarray, multiplier: float = 1.05) -> np.ndarray:
    distances = np.asarray(distances, dtype=np.float64)
    if np.isfinite(distances).all():
        return distances
    finite = distances[np.isfinite(distances)]
    fill_value = float(finite.max() * multiplier) if finite.size else 1.0
    return np.where(np.isfinite(distances), distances, fill_value)


def _symmetric_diffusion_operator(weights: np.ndarray) -> np.ndarray:
    degrees = np.maximum(weights.sum(axis=1), 1e-12)
    inv_sqrt = 1.0 / np.sqrt(degrees)
    operator = weights * inv_sqrt[:, None] * inv_sqrt[None, :]
    return _safe_symmetric_operator(operator)


def euclidean_distance_artifacts(features: np.ndarray, config: ExperimentConfig) -> DistanceArtifacts:
    distances = _safe_symmetric_distance(pairwise_distances_np(features))
    return DistanceArtifacts(
        name="euclidean",
        distances=distances,
        operator=_safe_symmetric_operator(distances),
        operator_kind="distance",
    )


def geodesic_distance_artifacts(features: np.ndarray, config: ExperimentConfig) -> DistanceArtifacts:
    params = config.geodesic
    edge_index = build_fixed_knn_edges(features, params.n_neighbors, params.symmetrize)
    lengths = edge_lengths_np(features, edge_index)

    if params.use_edge_lengths:
        costs = lengths
        unweighted = False
    else:
        costs = np.ones_like(lengths, dtype=np.float64)
        unweighted = True

    graph = sparse_from_edges(features.shape[0], edge_index, costs)
    distances = shortest_path(graph, directed=False, unweighted=unweighted)
    distances = _replace_infinite_distances(distances, params.disconnected_fill_multiplier)
    distances = _safe_symmetric_distance(distances)

    return DistanceArtifacts(
        name="geodesic",
        distances=distances,
        edge_index=edge_index,
        operator=_safe_symmetric_operator(distances),
        operator_kind="distance",
    )


def diffusion_distance_artifacts(features: np.ndarray, config: ExperimentConfig) -> DistanceArtifacts:
    params = config.diffusion
    edge_index = build_fixed_knn_edges(features, params.n_neighbors, params.symmetrize)
    lengths = edge_lengths_np(features, edge_index)
    sigma = choose_sigma(lengths, params.sigma_quantile)
    edge_weights = weights_from_edge_lengths_np(lengths, params.graph_weight, sigma)

    weights = sparse_from_edges(features.shape[0], edge_index, edge_weights).toarray()
    degrees = np.maximum(weights.sum(axis=1), 1e-12)
    transition = weights / degrees[:, None]
    stationary = np.maximum(degrees / degrees.sum(), 1e-12)

    transition_power = np.linalg.matrix_power(transition, params.steps)
    diff = transition_power[:, None, :] - transition_power[None, :, :]
    squared = np.sum((diff * diff) / stationary[None, None, :], axis=2)
    distances = np.sqrt(np.maximum(squared, 0.0))

    return DistanceArtifacts(
        name="diffusion",
        distances=_safe_symmetric_distance(distances),
        edge_index=edge_index,
        sigma=sigma,
        operator=_symmetric_diffusion_operator(weights),
        operator_kind="symmetric_diffusion",
    )


def resistance_distance_artifacts(features: np.ndarray, config: ExperimentConfig) -> DistanceArtifacts:
    params = config.resistance
    edge_index = build_fixed_knn_edges(features, params.n_neighbors, params.symmetrize)
    lengths = edge_lengths_np(features, edge_index)
    sigma = choose_sigma(lengths, params.sigma_quantile)
    edge_weights = weights_from_edge_lengths_np(lengths, params.graph_weight, sigma)

    weights = sparse_from_edges(features.shape[0], edge_index, edge_weights).toarray()
    degrees = weights.sum(axis=1)
    laplacian = np.diag(degrees) - weights
    inverse = np.linalg.pinv(laplacian, rcond=params.pinv_rcond)

    diag = np.diag(inverse)
    resistance = diag[:, None] + diag[None, :] - 2.0 * inverse
    resistance = np.maximum(resistance, 0.0)
    if params.sqrt_distance:
        resistance = np.sqrt(resistance + 1e-12)

    return DistanceArtifacts(
        name="resistance",
        distances=_safe_symmetric_distance(resistance),
        edge_index=edge_index,
        sigma=sigma,
        operator=_safe_symmetric_operator(inverse),
        operator_kind="laplacian_pseudoinverse",
    )


def build_distance_artifacts(
    features: np.ndarray,
    config: ExperimentConfig,
    distance_name: str,
) -> DistanceArtifacts:
    name = distance_name.lower()
    if name == "euclidean":
        return euclidean_distance_artifacts(features, config)
    if name == "geodesic":
        return geodesic_distance_artifacts(features, config)
    if name == "diffusion":
        return diffusion_distance_artifacts(features, config)
    if name == "resistance":
        return resistance_distance_artifacts(features, config)
    raise ValueError(f"Unknown distance matrix type: {distance_name}")


def build_all_distance_artifacts(features: np.ndarray, config: ExperimentConfig) -> dict[str, DistanceArtifacts]:
    return {
        name: build_distance_artifacts(features, config, name)
        for name in ["euclidean", "geodesic", "diffusion", "resistance"]
    }
