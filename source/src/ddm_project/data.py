from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn import datasets
from sklearn.datasets import make_s_curve, make_swiss_roll

from .config import ExperimentConfig


@dataclass(slots=True)
class DatasetBundle:
    features: np.ndarray
    color: np.ndarray
    name: str


def standardize_features(features: np.ndarray) -> np.ndarray:
    features = features.astype(np.float32)
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True) + 1e-8
    return ((features - mean) / std).astype(np.float32)


def load_swiss_roll(config: ExperimentConfig) -> DatasetBundle:
    features, color = make_swiss_roll(
        n_samples=config.n_samples,
        noise=config.noise,
        random_state=config.seed,
    )
    return DatasetBundle(
        features=standardize_features(features),
        color=color.astype(np.float32),
        name="swiss_roll",
    )


def load_s_curve(config: ExperimentConfig) -> DatasetBundle:
    features, color = make_s_curve(
        n_samples=config.n_samples,
        noise=config.noise,
        random_state=config.seed,
    )
    return DatasetBundle(
        features=standardize_features(features),
        color=color.astype(np.float32),
        name="s_curve",
    )


def load_helix(config: ExperimentConfig) -> DatasetBundle:
    rng = np.random.default_rng(config.seed)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=config.n_samples)
    features = np.stack(
        [
            np.cos(theta),
            np.sin(2.0 * theta),
            np.cos(3.0 * theta),
        ],
        axis=1,
    )
    if config.noise > 0:
        features = features + rng.normal(scale=config.noise, size=features.shape)
    return DatasetBundle(
        features=standardize_features(features),
        color=theta.astype(np.float32),
        name="helix",
    )


def load_iris(config: ExperimentConfig) -> DatasetBundle:
    iris = datasets.load_iris()
    return DatasetBundle(
        features=standardize_features(iris.data),
        color=iris.target.astype(np.float32),
        name="iris",
    )


def load_dataset(config: ExperimentConfig) -> DatasetBundle:
    name = config.dataset_name.lower()
    if name == "swiss_roll":
        return load_swiss_roll(config)
    if name == "s_curve":
        return load_s_curve(config)
    if name == "helix":
        return load_helix(config)
    if name == "iris":
        return load_iris(config)
    raise ValueError(f"Unknown dataset_name: {config.dataset_name}")
