from __future__ import annotations

import numpy as np


def classical_mds(distances: np.ndarray, latent_dim: int = 2) -> tuple[np.ndarray, np.ndarray]:
    distances = np.asarray(distances, dtype=np.float64)
    n_samples = distances.shape[0]
    centering = np.eye(n_samples) - np.ones((n_samples, n_samples)) / n_samples
    gram = -0.5 * centering @ (distances ** 2) @ centering
    gram = 0.5 * (gram + gram.T)

    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    ordering = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[ordering]
    eigenvectors = eigenvectors[:, ordering]

    selected_values = np.clip(eigenvalues[:latent_dim], a_min=0.0, a_max=None)
    selected_vectors = eigenvectors[:, :latent_dim]
    embedding = selected_vectors * np.sqrt(selected_values)[None, :]
    return embedding.astype(np.float32), eigenvalues.astype(np.float32)
