from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.neighbors import kneighbors_graph


def pairwise_distances_np(features: np.ndarray) -> np.ndarray:
    features = np.asarray(features, dtype=np.float64)
    squared_norms = np.sum(features * features, axis=1, keepdims=True)
    squared = squared_norms + squared_norms.T - 2.0 * (features @ features.T)
    squared = np.maximum(squared, 0.0)
    distances = np.sqrt(squared)
    np.fill_diagonal(distances, 0.0)
    return distances


def pairwise_distances_torch(points: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    squared_norms = torch.sum(points * points, dim=1, keepdim=True)
    squared = squared_norms + squared_norms.T - 2.0 * (points @ points.T)
    squared = torch.clamp(squared, min=0.0)
    distances = torch.sqrt(squared + eps)
    n = points.shape[0]
    eye = torch.eye(n, dtype=points.dtype, device=points.device)
    return distances * (1.0 - eye)


def symmetrize_sparse(matrix: sp.csr_matrix, mode: str) -> sp.csr_matrix:
    if mode == "max":
        return matrix.maximum(matrix.T).tocsr()
    if mode == "min":
        return matrix.minimum(matrix.T).tocsr()
    if mode == "avg":
        return ((matrix + matrix.T) * 0.5).tocsr()
    if mode == "none":
        return matrix.tocsr()
    raise ValueError(f"Unknown symmetrize mode: {mode}")


def build_fixed_knn_edges(
    features: np.ndarray,
    n_neighbors: int,
    symmetrize: str = "max",
) -> np.ndarray:
    n_neighbors = min(int(n_neighbors), max(features.shape[0] - 1, 1))
    graph = kneighbors_graph(
        features,
        n_neighbors=n_neighbors,
        mode="connectivity",
        metric="minkowski",
        p=2,
        include_self=False,
    ).tocsr()
    graph = symmetrize_sparse(graph, symmetrize)
    graph.eliminate_zeros()

    rows, cols = graph.nonzero()
    mask = rows < cols
    edges = np.stack([rows[mask], cols[mask]], axis=0).astype(np.int64)
    return edges


def edge_lengths_np(features: np.ndarray, edge_index: np.ndarray) -> np.ndarray:
    source = edge_index[0]
    target = edge_index[1]
    diff = features[source] - features[target]
    return np.sqrt(np.sum(diff * diff, axis=1)).astype(np.float64)


def choose_sigma(edge_lengths: np.ndarray, quantile: float) -> float:
    positive = edge_lengths[edge_lengths > 0]
    if positive.size == 0:
        return 1.0
    return max(float(np.quantile(positive, quantile)), 1e-8)


def weights_from_edge_lengths_np(
    edge_lengths: np.ndarray,
    graph_weight: str,
    sigma: float,
) -> np.ndarray:
    if graph_weight == "connectivity":
        return np.ones_like(edge_lengths, dtype=np.float64)
    if graph_weight == "inverse_distance":
        return 1.0 / (edge_lengths + 1e-12)
    if graph_weight == "gaussian":
        return np.exp(-(edge_lengths ** 2) / (2.0 * sigma * sigma))
    raise ValueError(f"Unknown graph_weight: {graph_weight}")


def sparse_from_edges(
    n_nodes: int,
    edge_index: np.ndarray,
    values: np.ndarray,
) -> sp.csr_matrix:
    rows = edge_index[0]
    cols = edge_index[1]
    all_rows = np.concatenate([rows, cols])
    all_cols = np.concatenate([cols, rows])
    all_values = np.concatenate([values, values]).astype(np.float64)
    return sp.csr_matrix((all_values, (all_rows, all_cols)), shape=(n_nodes, n_nodes))


def edge_lengths_torch(points: torch.Tensor, edge_index: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    source = edge_index[0]
    target = edge_index[1]
    diff = points[source] - points[target]
    return torch.sqrt(torch.sum(diff * diff, dim=1) + eps)


def dense_from_edges_torch(
    n_nodes: int,
    edge_index: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    matrix = torch.zeros((n_nodes, n_nodes), dtype=values.dtype, device=values.device)
    rows = edge_index[0]
    cols = edge_index[1]
    matrix[rows, cols] = values
    matrix[cols, rows] = values
    return matrix


def weights_from_edge_lengths_torch(
    edge_lengths: torch.Tensor,
    graph_weight: str,
    sigma: float,
    eps: float = 1e-12,
) -> torch.Tensor:
    if graph_weight == "connectivity":
        return torch.ones_like(edge_lengths)
    if graph_weight == "inverse_distance":
        return 1.0 / (edge_lengths + eps)
    if graph_weight == "gaussian":
        return torch.exp(-(edge_lengths ** 2) / (2.0 * sigma * sigma))
    raise ValueError(f"Unknown graph_weight: {graph_weight}")
