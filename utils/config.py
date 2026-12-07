"""YAML + CLI configuration parser for S4-CZSL."""

import argparse
import os
import sys
from pathlib import Path
import yaml


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="S4-CZSL: ComposDG Training and Evaluation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Paths & experiment
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--name", type=str, default=None, help="Run name (subdirectory under --output_dir).")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Root directory for checkpoints and logs.")
    parser.add_argument("--data_root", type=str, default=None, help="Root directory containing datasets.")
    parser.add_argument("--data_dir", type=str, default=None, help="Dataset subdirectory under --data_root.")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset identifier (utzappos | mitstates).")
    parser.add_argument("--splitname", type=str, default=None, help="Compositional split name.")
    parser.add_argument("--feasibility_path", type=str, default=None, help="Path to Open-World feasibility tensor.")

    # Domains & protocol
    parser.add_argument(
        "--source_domain",
        type=str,
        default="natural",
        choices=["natural", "painting", "cartoon"],
        help="Training and validation source domain.",
    )
    parser.add_argument(
        "--target_domain",
        type=str,
        default=None,
        choices=["natural", "painting", "cartoon"],
        help="Target evaluation domain (defaults to --source_domain).",
    )
    parser.add_argument("--open_world", action="store_true", default=False, help="Enable Open-World CZSL evaluation.")
    parser.add_argument("--subset", action="store_true", default=False, help="Use a 1000-sample subset for quick debugging.")

    # Model
    parser.add_argument("--clip_arch", type=str, default=None, help="Path to OpenAI-format CLIP ViT checkpoint.")
    parser.add_argument("--clip_model", type=str, default=None, help="CLIP backbone display name (e.g., ViT-L/14).")
    parser.add_argument("--context_length", type=int, default=None, help="CLIP text context length.")
    parser.add_argument("--reduction_factor", type=int, default=None, help="Bottleneck reduction factor for vision adapters.")
    parser.add_argument("--attr_dropout", type=float, default=None, help="Dropout on learnable primitive embeddings.")
    parser.add_argument("--fft_bands", type=int, default=None, help="Number of logarithmic radial FFT frequency bands.")
    parser.add_argument("--fft_noise_std", type=float, default=None, help="Training-time Gaussian noise std for FFT descriptor.")

    # Loss & fusion weights
    parser.add_argument("--comp_loss_weight", type=float, default=None)
    parser.add_argument("--attr_loss_weight", type=float, default=None)
    parser.add_argument("--obj_loss_weight", type=float, default=None)
    parser.add_argument("--superclass_loss_weight", type=float, default=None)
    parser.add_argument("--comp_fusion_weight", type=float, default=None)
    parser.add_argument("--attr_fusion_weight", type=float, default=None)
    parser.add_argument("--obj_fusion_weight", type=float, default=None)

    # Training
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--test_batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--wd", type=float, default=None)
    parser.add_argument("--max_epochs", type=int, default=None)
    parser.add_argument("--eval_val_every", type=int, default=None)
    parser.add_argument("--log_interval", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)

    # Evaluation & checkpointing
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path to load.")
    parser.add_argument("--test_set", type=str, default=None, choices=["val", "test"], help="Evaluation split.")
    parser.add_argument("--topk", type=int, default=None)
    parser.add_argument("--bias", type=float, default=None)
    parser.add_argument("--threshold", type=float, default=None, help="Fixed Open-World feasibility threshold (otherwise calibrated on val).")
    parser.add_argument("--threshold_trials", type=int, default=None, help="Number of feasibility thresholds to sweep on val.")
    parser.add_argument("--text_batch_size", type=int, default=None, help="Chunk size for encoding Open-World text prompts.")
    parser.add_argument("--results_file", type=str, default=None, help="Path to write JSON evaluation metrics.")

    # Distributed
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dist_url", type=str, default="env://")
    return parser


def load_config(args: argparse.Namespace) -> argparse.Namespace:
    """Merge YAML configuration with explicit CLI overrides (CLI always wins)."""
    explicit = set()
    for token in sys.argv[1:]:
        if token.startswith("--"):
            explicit.add(token[2:].split("=", 1)[0].replace("-", "_"))

    with open(args.config, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    for section in cfg.values():
        if isinstance(section, dict):
            for key, value in section.items():
                if key not in explicit or getattr(args, key, None) is None:
                    setattr(args, key, value)

    if os.environ.get("S4_CZSL_DATA_ROOT") and "data_root" not in explicit:
        args.data_root = os.environ["S4_CZSL_DATA_ROOT"]

    return args


def save_config(args: argparse.Namespace, run_dir: str) -> None:
    """Persist resolved configuration and CLI invocation inside run_dir."""
    out = Path(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "config_resolved.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(vars(args), handle, default_flow_style=False, sort_keys=True)
    with (out / "command.txt").open("w", encoding="utf-8") as handle:
        handle.write(" ".join(sys.argv) + "\n")
