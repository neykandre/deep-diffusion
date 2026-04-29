from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch

from .config import ExperimentConfig
from .data import load_dataset
from .distances import build_all_distance_artifacts, build_distance_artifacts
from .mds import classical_mds
from .metrics import get_autoencoder_outputs
from .models import MLPAutoEncoder
from .plotting import plot_3d_features, plot_distance_matrix, plot_latent_embedding, plot_loss_curve
from .training import (
    pretrain_autoencoder,
    train_eigenpair_autoencoder,
    train_matrix_autoencoder,
    train_spectrum_autoencoder,
)


DISTANCE_NAMES = ["euclidean", "geodesic", "diffusion", "resistance"]
OBJECTIVE_NAMES = ["mds", "matrix_ae", "spectrum_ae", "eigen_ae"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare fixed-kNN graph distance matrices and objectives.")
    parser.add_argument("--dataset", choices=["swiss_roll", "s_curve", "helix", "iris"], default="swiss_roll")
    parser.add_argument("--distance", choices=DISTANCE_NAMES + ["all"], default="all")
    parser.add_argument("--objective", choices=OBJECTIVE_NAMES + ["all"], default="all")
    parser.add_argument("--n-samples", type=int, default=600)
    parser.add_argument("--latent-dim", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--pretrain-epochs", type=int, default=100)
    parser.add_argument("--print-every", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lambda-recon", type=float, default=1.0)
    parser.add_argument("--lambda-objective", type=float, default=0.3)
    parser.add_argument("--lambda-var", type=float, default=0.1)
    parser.add_argument("--lambda-cov", type=float, default=1e-2)
    parser.add_argument("--spectrum-k", type=int, default=2)
    parser.add_argument("--eigen-k", type=int, default=2)
    parser.add_argument("--spectral-source", choices=["distance", "gram"], default="gram")
    parser.add_argument("--dm-kernel-source", choices=["operator", "distance", "gram"], default="operator")
    parser.add_argument("--dm-kernel-components", type=int, default=2)
    parser.add_argument("--dm-kernel-t", type=int, default=1)
    parser.add_argument("--dm-kernel-skip-first", choices=["auto", "true", "false"], default="auto")
    parser.add_argument("--no-dm-kernel-normalize", action="store_true")

    parser.add_argument("--geodesic-k", type=int, default=12)
    parser.add_argument("--diffusion-k", type=int, default=12)
    parser.add_argument("--diffusion-steps", type=int, default=5)
    parser.add_argument("--resistance-k", type=int, default=12)
    parser.add_argument("--resistance-pinv-rcond", type=float, default=1e-5)
    parser.add_argument("--resistance-ridge", type=float, default=None)

    parser.add_argument("--latent-graph-mode", choices=["soft_knn", "fixed"], default="soft_knn")
    parser.add_argument("--soft-knn-tau", type=float, default=0.1)
    parser.add_argument("--soft-knn-symmetrize", choices=["avg", "max", "min", "none"], default="avg")
    parser.add_argument("--geodesic-soft-knn-cost-eps", type=float, default=1e-3)

    parser.add_argument("--early-stopping-patience", type=int, default=50)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--save-dir", type=str, default="outputs_fixed_knn")
    return parser.parse_args()


def selected_values(value: str, all_values: list[str]) -> list[str]:
    if value == "all":
        return all_values
    return [value]


def run_mds(distance_name: str, artifact, color, config: ExperimentConfig, output_dir: Path) -> None:
    embedding, eigenvalues = classical_mds(artifact.distances, latent_dim=config.latent_dim)
    plot_latent_embedding(
        embedding,
        color,
        f"MDS from {distance_name} distances",
        output_dir / f"{distance_name}__mds.png",
    )
    print(f"[{distance_name}][mds] top eigenvalues: {eigenvalues[:10]}")


def run_trainable_objective(
    objective_name: str,
    distance_name: str,
    features,
    color,
    artifact,
    config: ExperimentConfig,
    output_dir: Path,
    base_state,
) -> None:
    model = MLPAutoEncoder(input_dim=features.shape[1], latent_dim=config.latent_dim).to(config.device)
    model.load_state_dict(copy.deepcopy(base_state))

    if objective_name == "matrix_ae":
        result = train_matrix_autoencoder(config, features, artifact, pretrained_model=model)
    elif objective_name == "spectrum_ae":
        result = train_spectrum_autoencoder(config, features, artifact, pretrained_model=model)
    elif objective_name == "eigen_ae":
        result = train_eigenpair_autoencoder(config, features, artifact, pretrained_model=model)
    else:
        raise ValueError(f"Unknown trainable objective: {objective_name}")

    latent, _ = get_autoencoder_outputs(result.model, features, config.device)
    plot_latent_embedding(
        latent,
        color,
        f"{objective_name} from {distance_name} geometry",
        output_dir / f"{distance_name}__{objective_name}.png",
    )
    plot_loss_curve(
        result.total_history,
        f"{objective_name} total loss ({distance_name})",
        "Loss",
        output_dir / f"{distance_name}__{objective_name}__loss.png",
    )


def main() -> None:
    args = parse_args()
    torch.set_num_threads(max(args.torch_threads, 1))

    output_dir = Path(args.save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = ExperimentConfig(
        dataset_name=args.dataset,
        n_samples=args.n_samples,
        latent_dim=args.latent_dim,
        epochs=args.epochs,
        pretrain_epochs=args.pretrain_epochs,
        print_every=args.print_every,
        lr=args.lr,
        lambda_recon=args.lambda_recon,
        lambda_objective=args.lambda_objective,
        lambda_var=args.lambda_var,
        lambda_cov=args.lambda_cov,
        spectrum_k=args.spectrum_k,
        eigen_k=args.eigen_k,
        spectral_source=args.spectral_source,
        dm_kernel_source=args.dm_kernel_source,
        dm_kernel_components=args.dm_kernel_components,
        dm_kernel_t=args.dm_kernel_t,
        dm_kernel_skip_first=args.dm_kernel_skip_first,
        dm_kernel_normalize=not args.no_dm_kernel_normalize,
        early_stopping_patience=args.early_stopping_patience,
        torch_threads=args.torch_threads,
    )
    config.geodesic.n_neighbors = args.geodesic_k
    config.diffusion.n_neighbors = args.diffusion_k
    config.diffusion.steps = args.diffusion_steps
    config.resistance.n_neighbors = args.resistance_k
    config.resistance.pinv_rcond = (
        args.resistance_pinv_rcond
        if args.resistance_ridge is None
        else args.resistance_ridge
    )

    config.geodesic.latent_graph_mode = args.latent_graph_mode
    config.diffusion.latent_graph_mode = args.latent_graph_mode
    config.resistance.latent_graph_mode = args.latent_graph_mode

    config.geodesic.soft_knn_tau = args.soft_knn_tau
    config.diffusion.soft_knn_tau = args.soft_knn_tau
    config.resistance.soft_knn_tau = args.soft_knn_tau

    config.geodesic.soft_knn_symmetrize = args.soft_knn_symmetrize
    config.diffusion.soft_knn_symmetrize = args.soft_knn_symmetrize
    config.resistance.soft_knn_symmetrize = args.soft_knn_symmetrize
    config.geodesic.soft_knn_cost_eps = args.geodesic_soft_knn_cost_eps

    print(config)

    dataset = load_dataset(config)
    plot_3d_features(
        dataset.features,
        dataset.color,
        f"{dataset.name} dataset",
        output_dir / f"{dataset.name}_3d.png",
    )

    distance_names = selected_values(args.distance, DISTANCE_NAMES)
    objective_names = selected_values(args.objective, OBJECTIVE_NAMES)

    if args.distance == "all":
        distance_artifacts = build_all_distance_artifacts(dataset.features, config)
    else:
        artifact = build_distance_artifacts(dataset.features, config, args.distance)
        distance_artifacts = {artifact.name: artifact}

    needs_pretrain = any(name != "mds" for name in objective_names)
    base_state = None
    if needs_pretrain:
        pretrain = pretrain_autoencoder(config, dataset.features)
        base_state = copy.deepcopy(pretrain.model.state_dict())

    for distance_name in distance_names:
        artifact = distance_artifacts[distance_name]
        plot_distance_matrix(
            artifact.distances,
            f"{distance_name} distance matrix",
            output_dir / f"{distance_name}__distance_matrix.png",
        )

        for objective_name in objective_names:
            if objective_name == "mds":
                run_mds(distance_name, artifact, dataset.color, config, output_dir)
            else:
                run_trainable_objective(
                    objective_name,
                    distance_name,
                    dataset.features,
                    dataset.color,
                    artifact,
                    config,
                    output_dir,
                    base_state=base_state,
                )


if __name__ == "__main__":
    main()
