"""Standalone generator and CLI for previewing training-time synthetic defects."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.config import (
    DatasetConfig,
    PipelineConfig,
    detect_aligned_native_size,
    discover_mvtec_categories,
)
from src.dataset import _read_and_resize_image
from src.extractors import get_extractor
from src.models.dcae import generate_synthetic_defect_examples
from src.visualization import save_synthetic_defect_samples


def _resolve_preview_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print(f"[WARN] Requested device {requested!r} is unavailable; falling back to 'cpu'.")
        return torch.device("cpu")
    return torch.device(requested)


def _load_preview_train_batch(
    dataset_cfg: DatasetConfig,
    sample_index: int,
    max_batch_images: int,
) -> np.ndarray:
    """Load up to max_batch_images normal training images starting at sample_index."""
    train_good = dataset_cfg.train_dir / "good"
    if not train_good.is_dir():
        raise FileNotFoundError(f"Training 'good' directory does not exist: {train_good}")

    train_paths = sorted(train_good.glob("*.png"))
    if not train_paths:
        raise FileNotFoundError(f"No PNG training images found in: {train_good}")

    count = min(max_batch_images, len(train_paths))
    h, w = dataset_cfg.image_size
    c = dataset_cfg.channels
    batch = np.empty((count, h, w, c), dtype=np.uint8)

    start = sample_index % len(train_paths)
    for out_idx in range(count):
        src_path = train_paths[(start + out_idx) % len(train_paths)]
        img, _ = _read_and_resize_image(src_path, (h, w), dataset_cfg.grayscale)
        batch[out_idx] = img

    return batch


def preview_synthetic_defects(
    config: PipelineConfig,
    sample_index: int = 0,
    max_batch_images: int = 4,
) -> dict[str, list[Path]]:
    """Generate synthetic defect previews under <output-dir>/synthetic_defects/<category>/."""
    if sample_index < 0:
        raise ValueError(f"sample_index must be >= 0, got {sample_index}")
    if max_batch_images < 1:
        raise ValueError(f"max_batch_images must be >= 1, got {max_batch_images}")
    if config.autoencoder.riad_num_masks < 2:
        raise ValueError(
            f"riad_num_masks must be >= 2, got {config.autoencoder.riad_num_masks}"
        )

    if config.dataset.category == "all":
        categories = discover_mvtec_categories(config.dataset.root_dir)
        if not categories:
            raise FileNotFoundError(
                f"No valid MVTec AD category directories found under {config.dataset.root_dir}"
            )
    else:
        categories = [config.dataset.category]

    device = _resolve_preview_device(config.device)
    stride_factor = 2**config.autoencoder.num_stages
    saved_by_category: dict[str, list[Path]] = {}

    for category in categories:
        cat_dir = config.dataset.root_dir / category
        cat_image_size = (
            detect_aligned_native_size(cat_dir, stride_factor)
            if config.dataset.full_res and config.dataset.category == "all"
            else config.dataset.image_size
        )
        cat_cfg = replace(
            config,
            dataset=replace(config.dataset, category=category, image_size=cat_image_size),
        )
        sample_np = _load_preview_train_batch(cat_cfg.dataset, sample_index, max_batch_images)
        extractor = get_extractor(cat_cfg, device)

        with torch.no_grad():
            sample_x = extractor.extract_batch(sample_np)  # Shape: (B_s, C, H_in, W_in)
            examples = generate_synthetic_defect_examples(
                sample_x,
                seed=config.seed,
                riad_patch_sizes=config.autoencoder.riad_patch_sizes,
                riad_num_masks=config.autoencoder.riad_num_masks,
            )
            orig_ref = sample_x[:1]  # Shape: (1, C, H_in, W_in)
            orig_u8 = extractor.to_uint8_images(orig_ref)[0]
            target_hw = (int(orig_u8.shape[0]), int(orig_u8.shape[1]))
            vis_samples: list[tuple[str, np.ndarray, np.ndarray]] = []
            for defect_name, x_corrupt in examples:
                corrupt_u8 = extractor.to_uint8_images(x_corrupt)[0]
                diff_t = (x_corrupt.float() - orig_ref.float()).abs().mean(
                    dim=1, keepdim=True
                )  # Shape: (1, 1, H_in, W_in)
                if diff_t.shape[-2:] != target_hw:
                    diff_t = torch.nn.functional.interpolate(
                        diff_t,
                        size=target_hw,
                        mode="nearest",
                    )  # Shape: (1, 1, H_out, W_out)
                diff_np = diff_t[0, 0].cpu().numpy()
                vis_samples.append((defect_name, corrupt_u8, diff_np))

        out_dir = config.output.base_dir / "synthetic_defects" / category
        saved = save_synthetic_defect_samples(
            original=orig_u8,
            defect_samples=vis_samples,
            output_dir=out_dir,
            subdir=None,
        )
        print(
            f"Saved {len(saved)} synthetic defect previews for '{category}' "
            f"({cat_image_size[0]}x{cat_image_size[1]}) -> {out_dir}"
        )
        saved_by_category[category] = saved

    return saved_by_category


def _build_preview_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.synthetic_preview",
        description="Preview training-time synthetic defects without training",
    )
    parser.add_argument("--data-dir", type=str, default="data", help="Root dataset directory")
    parser.add_argument(
        "-c",
        "--category",
        type=str,
        default="carpet",
        help="MVTec AD category name, or 'all'",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Base output directory (previews saved under <output-dir>/synthetic_defects/)",
    )
    parser.add_argument(
        "--image-size",
        nargs=2,
        type=int,
        default=[256, 256],
        metavar=("H", "W"),
        help="Target image height and width",
    )
    parser.add_argument(
        "--full-res",
        action="store_true",
        help="Use native category resolution aligned to 2**num_stages",
    )
    parser.add_argument("--grayscale", action="store_true", help="Load images as 1-channel gray")
    parser.add_argument(
        "--num-stages",
        type=int,
        default=4,
        help="Stride-2 depth used for --full-res grid alignment",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
        help="Starting train/good image index",
    )
    parser.add_argument(
        "--riad-patch-sizes",
        nargs="+",
        type=int,
        default=None,
        help="Optional RIAD disjoint mask patch sizes (e.g. 8 16 32)",
    )
    parser.add_argument(
        "--riad-num-masks",
        type=int,
        default=4,
        help="Number of disjoint RIAD masks M",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Compute device (cuda or cpu)")
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for standalone synthetic defect preview generation."""
    args = _build_preview_parser().parse_args(argv)
    config = PipelineConfig.from_args(**vars(args))
    preview_synthetic_defects(config, sample_index=args.sample_index)


if __name__ == "__main__":
    main()
