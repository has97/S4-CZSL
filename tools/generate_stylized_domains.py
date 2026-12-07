"""Generate stylized (Painting / Cartoon) domain images for S4-CZSL.

Uses Qwen-Image-Edit (via Hugging Face ``diffusers``) to re-render natural
dataset images into target stylistic domains while preserving the exact
directory layout expected by ``data/dataset.py``.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Tuple

import torch
from PIL import Image
from tqdm import tqdm

STYLE_PROMPTS: Dict[str, str] = {
    "cartoon": (
        "Turn this image into vector-style line art: thick ink outlines, "
        "flat bright colors, no shading, no gradients, no paint texture, "
        "pure cartoon look."
    ),
    "painting": (
        "Repaint this image as an expressive oil painting on canvas with "
        "visible brushstrokes, painterly texture, and rich artistic colors "
        "while preserving the exact objects and their attributes."
    ),
}

SUPPORTED_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate stylized Painting / Cartoon domain images for S4-CZSL."
    )
    parser.add_argument(
        "--input_root",
        type=str,
        required=True,
        help="Path to source natural images directory (e.g., <DATA_ROOT>/mit-states/images).",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        required=True,
        help="Path to output stylized images directory (mirrors input_root structure).",
    )
    parser.add_argument(
        "--style",
        type=str,
        choices=sorted(STYLE_PROMPTS.keys()),
        default="cartoon",
        help="Preset stylistic domain prompt (ignored if --prompt is provided).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Custom editing prompt (overrides --style preset).",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="ovedrive/qwen-image-edit-4bit",
        help="Hugging Face model ID or local snapshot path for QwenImageEditPipeline.",
    )
    parser.add_argument("--num_inference_steps", type=int, default=7)
    parser.add_argument("--true_cfg_scale", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip images whose output file already exists (resume-safe).",
    )
    parser.add_argument(
        "--num_shards",
        type=int,
        default=1,
        help="Total number of shards for parallel multi-GPU execution.",
    )
    parser.add_argument(
        "--shard_index",
        type=int,
        default=0,
        help="Zero-based shard index [0..num_shards-1].",
    )
    return parser


def discover_images(input_root: str, output_root: str) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for root, _, files in os.walk(input_root):
        for fname in files:
            if fname.lower().endswith(SUPPORTED_EXT):
                in_path = os.path.join(root, fname)
                rel_path = os.path.relpath(in_path, input_root)
                out_path = os.path.join(output_root, rel_path)
                pairs.append((in_path, out_path))
    pairs.sort(key=lambda item: item[0])
    return pairs


def main() -> None:
    args = build_parser().parse_args()
    prompt = args.prompt if args.prompt is not None else STYLE_PROMPTS[args.style]

    if not (0 <= args.shard_index < args.num_shards):
        print(
            f"Invalid shard: shard_index={args.shard_index}, num_shards={args.num_shards}",
            file=sys.stderr,
        )
        sys.exit(1)

    all_pairs = discover_images(args.input_root, args.output_root)
    shard_pairs = [
        pair for idx, pair in enumerate(all_pairs) if (idx % args.num_shards) == args.shard_index
    ]
    print(
        f"[Style: {args.style}] Shard {args.shard_index + 1}/{args.num_shards} | "
        f"Total images: {len(all_pairs)} | This shard: {len(shard_pairs)}"
    )
    if not shard_pairs:
        print("Nothing to process in this shard. Exiting.")
        return

    if not torch.cuda.is_available():
        print("ERROR: CUDA is required to run QwenImageEditPipeline.", file=sys.stderr)
        sys.exit(1)

    from diffusers import QwenImageEditPipeline

    print(f"Loading pipeline from {args.model_name}...", flush=True)
    pipe = QwenImageEditPipeline.from_pretrained(args.model_name, torch_dtype=torch.bfloat16)
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=None)
    print("Pipeline ready.", flush=True)

    saved = skipped = open_fail = infer_fail = 0

    for in_path, out_path in tqdm(
        shard_pairs, desc=f"{args.style} shard {args.shard_index + 1}/{args.num_shards}"
    ):
        if args.skip_existing and os.path.isfile(out_path):
            skipped += 1
            continue

        try:
            img = Image.open(in_path).convert("RGB")
        except Exception as exc:
            print(f"[open FAIL] {in_path}: {exc}")
            open_fail += 1
            continue

        inputs = {
            "image": img,
            "prompt": prompt,
            "generator": torch.manual_seed(args.seed + args.shard_index),
            "true_cfg_scale": args.true_cfg_scale,
            "num_inference_steps": args.num_inference_steps,
        }

        try:
            with torch.inference_mode():
                out_img = pipe(**inputs).images[0]
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            out_img.save(out_path)
            saved += 1
        except Exception as exc:
            print(f"[infer FAIL] {in_path}: {exc}")
            infer_fail += 1

    print(
        f"[Summary] style={args.style} saved={saved} skipped={skipped} "
        f"open_fail={open_fail} infer_fail={infer_fail}"
    )


if __name__ == "__main__":
    main()
