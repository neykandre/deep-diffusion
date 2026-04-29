from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _maybe_save(output_path: str | Path | None) -> None:
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, bbox_inches="tight", dpi=150)


def plot_loss_curve(history: list[float], title: str, ylabel: str, output_path: str | Path | None = None) -> None:
    plt.figure(figsize=(6, 4))
    plt.plot(history)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    _maybe_save(output_path)
    plt.close()


def plot_latent_embedding(
    embedding: np.ndarray,
    color: np.ndarray,
    title: str,
    output_path: str | Path | None = None,
) -> None:
    plt.figure(figsize=(6, 6))
    plt.scatter(embedding[:, 0], embedding[:, 1], c=color, s=10, cmap="Spectral")
    plt.title(title)
    plt.xlabel("z1")
    plt.ylabel("z2")
    plt.grid(True, alpha=0.3)
    _maybe_save(output_path)
    plt.close()


def plot_3d_features(
    features: np.ndarray,
    color: np.ndarray,
    title: str,
    output_path: str | Path | None = None,
) -> None:
    if features.shape[1] < 3:
        return
    figure = plt.figure(figsize=(8, 6))
    axis = figure.add_subplot(111, projection="3d")
    axis.scatter(features[:, 0], features[:, 1], features[:, 2], c=color, s=10, cmap="Spectral")
    axis.set_title(title)
    axis.set_xlabel("x1")
    axis.set_ylabel("x2")
    axis.set_zlabel("x3")
    _maybe_save(output_path)
    plt.close()


def plot_distance_matrix(
    distances: np.ndarray,
    title: str,
    output_path: str | Path | None = None,
    max_show: int = 500,
) -> None:
    n = min(max_show, distances.shape[0])
    plt.figure(figsize=(6, 5))
    plt.imshow(distances[:n, :n], aspect="auto")
    plt.title(title)
    plt.colorbar()
    _maybe_save(output_path)
    plt.close()
