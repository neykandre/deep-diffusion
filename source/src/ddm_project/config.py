from __future__ import annotations

from dataclasses import dataclass, field

from .utils import get_default_device


@dataclass(slots=True)
class EuclideanDistanceConfig:
    enabled: bool = True


@dataclass(slots=True)
class GeodesicDistanceConfig:
    n_neighbors: int = 12
    symmetrize: str = "max"
    use_edge_lengths: bool = True
    disconnected_fill_multiplier: float = 1.05

    latent_graph_mode: str = "soft_knn"
    soft_knn_tau: float = 0.1
    soft_knn_symmetrize: str = "avg"
    soft_knn_cost_eps: float = 1e-3


@dataclass(slots=True)
class DiffusionDistanceConfig:
    n_neighbors: int = 12
    symmetrize: str = "max"
    graph_weight: str = "gaussian"
    sigma_quantile: float = 0.5
    steps: int = 5

    latent_graph_mode: str = "soft_knn"
    soft_knn_tau: float = 0.1
    soft_knn_symmetrize: str = "avg"


@dataclass(slots=True)
class ResistanceDistanceConfig:
    n_neighbors: int = 12
    symmetrize: str = "max"
    graph_weight: str = "gaussian"
    sigma_quantile: float = 0.5
    pinv_rcond: float = 1e-5
    sqrt_distance: bool = False

    latent_graph_mode: str = "soft_knn"
    soft_knn_tau: float = 0.1
    soft_knn_symmetrize: str = "avg"


@dataclass(slots=True)
class ExperimentConfig:
    n_samples: int = 800
    dataset_name: str = "swiss_roll"
    latent_dim: int = 2
    noise: float = 0.0
    seed: int = 42

    euclidean: EuclideanDistanceConfig = field(default_factory=EuclideanDistanceConfig)
    geodesic: GeodesicDistanceConfig = field(default_factory=GeodesicDistanceConfig)
    diffusion: DiffusionDistanceConfig = field(default_factory=DiffusionDistanceConfig)
    resistance: ResistanceDistanceConfig = field(default_factory=ResistanceDistanceConfig)

    lr: float = 1e-4
    weight_decay: float = 1e-5
    epochs: int = 1000
    pretrain_epochs: int = 500
    print_every: int = 100

    lambda_recon: float = 1.0
    lambda_objective: float = 0.3
    lambda_var: float = 0.1
    lambda_cov: float = 1e-2
    lambda_eigenvalues: float = 1.0
    lambda_eigenvectors: float = 1.0

    variance_gamma: float = 1.0
    normalize_distance_loss: bool = True
    spectrum_k: int | None = 2
    eigen_k: int = 2
    spectral_source: str = "gram"

    dm_kernel_source: str = "operator"
    dm_kernel_components: int | None = 2
    dm_kernel_t: int = 1
    dm_kernel_skip_first: str = "auto"
    dm_kernel_clamp_eigenvalues: bool = True
    dm_kernel_normalize: bool = True

    early_stopping_patience: int = 50
    grad_clip_norm: float | None = 5.0

    use_scheduler: bool = False
    scheduler_name: str | None = None
    scheduler_t_max: int = 0
    scheduler_eta_min: float = 1e-5
    scheduler_patience: int = 20
    scheduler_factor: float = 0.5
    scheduler_step_size: int = 100
    scheduler_gamma: float = 0.5

    torch_threads: int = 1
    device: str = field(default_factory=get_default_device)
