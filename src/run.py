"""Data-oriented anomaly detection pipeline orchestrator."""

from __future__ import annotations

import csv
import gc
import json
import math
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tifffile
import torch

from src.config import (
    PipelineConfig,
    detect_aligned_native_size,
    discover_mvtec_categories,
)
from src.dataset import MVTecSplit, iter_batches, load_mvtec_category
from src.extractors import get_extractor
from src.metrics import compute_metrics_with_curves
from src.models import get_model
from src.models.dcae import generate_synthetic_defect_examples
from src.results import export_results_csvs
from src.visualization import (
    save_diagnostic_samples,
    save_pro_and_roc_plots,
    save_synthetic_defect_samples,
    save_training_and_score_plots,
)


def _set_deterministic_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print(f"[WARN] Requested device {requested!r} is unavailable; falling back to 'cpu'.")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        gpu_name = torch.cuda.get_device_name(device)
        print(
            f"[INFO] Using CUDA device: {gpu_name} "
            f"(torch={torch.__version__}, cuda={torch.version.cuda})"
        )
    return device


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def _format_metric(val: float) -> str:
    return "  N/A " if math.isnan(val) else f"{val:.4f}"


def _print_summary_table(
    config: PipelineConfig,
    metrics: dict[str, Any],
    train_time_s: float,
    infer_time_s: float,
    num_test: int,
) -> None:
    fps = num_test / infer_time_s if infer_time_s > 0 else 0.0
    pro_limit = metrics["pro_integration_limit"]
    print("\n" + "=" * 78)
    print(
        f"Experiment: {config.output.experiment_name} | "
        f"Category: {config.dataset.category} | "
        f"Extractor: {config.extractor_name} | Model: {config.model_name}"
    )
    print("=" * 78)
    print(f"{f'AU-PRO (FPR<={pro_limit:g})':<26}: {_format_metric(metrics['au_pro'])}")
    print(f"{'Image AU-ROC (max)':<26}: {_format_metric(metrics['classification_au_roc_max'])}")
    print(f"{'Image AUROC (top-k%)':<26}: {_format_metric(metrics['image_auroc'])}")
    print(f"{'Image AP':<26}: {_format_metric(metrics['image_ap'])}")
    print(f"{'Image F1-max':<26}: {_format_metric(metrics['f1_max'])}")
    print(f"{'Optimal Threshold':<26}: {_format_metric(metrics['optimal_threshold'])}")
    print(f"{'Accuracy @ Opt Thresh':<26}: {_format_metric(metrics['accuracy_at_opt_th'])}")
    print("-" * 78)
    print(f"{'Pixel AUROC':<26}: {_format_metric(metrics['pixel_auroc'])}")
    print(f"{'Pixel AP':<26}: {_format_metric(metrics['pixel_ap'])}")
    print(f"{'Pixel F1-max':<26}: {_format_metric(metrics['pixel_f1_max'])}")
    print("-" * 78)
    print(f"{'Train Time (s)':<26}: {train_time_s:.2f}")
    print(f"{'Inference Time (s)':<26}: {infer_time_s:.2f} ({fps:.1f} FPS)")

    per_defect = metrics.get("per_defect", {})
    if per_defect:
        print("-" * 78)
        print(
            f"{'Defect Type':<22} {'N':>4} {'Recall@Th':>10} "
            f"{'AUROC':>10} {'AU-PRO':>10} {'Mean Score':>12}"
        )
        for defect, stats in per_defect.items():
            print(
                f"{defect:<22} {stats['count']:>4d} "
                f"{_format_metric(stats['recall_at_opt_th']):>10} "
                f"{_format_metric(stats['image_auroc']):>10} "
                f"{_format_metric(stats['au_pro']):>10} "
                f"{stats['mean_score']:>12.5f}"
            )
    print("=" * 78 + "\n")


def _write_per_sample_csv(
    csv_path: Path,
    image_paths: list[Path],
    defect_types: list[str],
    labels: np.ndarray,
    image_scores: np.ndarray,
    optimal_threshold: float,
) -> None:
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["index", "image_path", "defect_type", "label", "image_score", "predicted_label"]
        )
        for idx, (path, defect, label, score) in enumerate(
            zip(image_paths, defect_types, labels, image_scores, strict=True)
        ):
            pred = int(score >= optimal_threshold)
            writer.writerow([idx, str(path), defect, int(label), f"{float(score):.6f}", pred])


def _export_tiff_anomaly_maps(
    anomaly_maps: np.ndarray,
    test_split: MVTecSplit,
    category: str,
    anomaly_maps_dir: Path,
) -> int:
    """Export native-resolution float32 .tiff anomaly maps matching MVTec AD layout."""
    count = 0
    for idx, (img_path, defect, amap) in enumerate(
        zip(test_split.image_paths, test_split.defect_types, anomaly_maps, strict=True)
    ):
        out_path = anomaly_maps_dir / category / "test" / defect / f"{img_path.stem}.tiff"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        orig_hw = (
            test_split.original_sizes[idx] if idx < len(test_split.original_sizes) else amap.shape
        )
        orig_h, orig_w = int(orig_hw[0]), int(orig_hw[1])
        map_f32 = amap.astype(np.float32, copy=False)
        if map_f32.shape != (orig_h, orig_w):
            map_f32 = cv2.resize(map_f32, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        tifffile.imwrite(str(out_path), np.ascontiguousarray(map_f32, dtype=np.float32))
        count += 1
    return count


def _serialize_hyperparams(config: PipelineConfig) -> dict[str, Any]:
    """Flatten training, model, and scoring hyperparameters for metrics.json persistence."""
    ae = config.autoencoder
    ds = config.dataset
    raw = config.extractors.raw
    payload: dict[str, Any] = {
        "model": config.model_name,
        "extractor": config.extractor_name,
        "loss_type": ae.loss_type,
        "num_stages": ae.num_stages,
        "base_channels": ae.base_channels,
        "latent_dim": ae.latent_dim,
        "epochs": ae.epochs,
        "batch_size": ds.batch_size,
        "lr": ae.lr,
        "weight_decay": ae.weight_decay,
        "gaussian_sigma": ae.gaussian_sigma,
        "score_top_k_pct": ae.score_top_k_pct,
        "spatial_dropout": ae.spatial_dropout,
        "denoise_prob": ae.denoise_prob,
        "texture_damping": ae.texture_damping,
        "loss_floor": ae.loss_floor,
        "guided_filter_radius": ae.guided_filter_radius,
        "guided_filter_eps": ae.guided_filter_eps,
        "grad_loss_weight": ae.grad_loss_weight,
        "riad_patch_sizes": list(ae.riad_patch_sizes),
        "riad_num_masks": ae.riad_num_masks,
        "l1_channel_max_weight": ae.l1_channel_max_weight,
        "calib_spatial_size": ae.calib_spatial_size,
        "calib_spatial_weight": ae.calib_spatial_weight,
        "calib_z_shift": ae.calib_z_shift,
        "recalibrate": ae.recalibrate,
        "full_res": ds.full_res,
        "grayscale": ds.grayscale,
        "use_amp": ae.use_amp,
        "normalize_mean": list(raw.normalize_mean) if raw.normalize_mean is not None else None,
        "normalize_std": list(raw.normalize_std) if raw.normalize_std is not None else None,
        "pro_integration_limit": config.pro_integration_limit,
        "seed": config.seed,
    }
    if config.model_name == "wta_ae":
        wta = config.wta
        payload.update(
            {
                "wta_spatial_window": wta.spatial_window,
                "wta_lifetime_sparsity": wta.lifetime_sparsity,
                "wta_ema_momentum": wta.ema_momentum,
                "wta_eval_threshold_scale": wta.eval_threshold_scale,
                "wta_activation_cap": wta.activation_cap,
                "wta_decoder_kernel": wta.decoder_kernel,
            }
        )
    if config.model_name == "mem_ae":
        mem = config.mem_ae
        payload.update(
            {
                "mem_num_slots": mem.num_slots,
                "mem_temperature": mem.temperature,
                "mem_shrink_thres": mem.shrink_thres,
                "mem_entropy_weight": mem.entropy_weight,
            }
        )
    if config.extractor_name == "dinov3":
        dv3 = config.extractors.dinov3
        payload.update(
            {
                "dinov3_model": dv3.model_name,
                "dinov3_stride": dv3.stride,
                "dinov3_layers": list(dv3.layers) if dv3.layers is not None else None,
                "dinov3_prune_registers": dv3.prune_registers,
                "dinov3_mean_centering_alpha": dv3.mean_centering_alpha,
                "dinov3_target_short_edge": dv3.target_short_edge,
                "dinov3_plain_last_hidden_state": dv3.plain_last_hidden_state,
            }
        )
    return payload


def _run_single_category(
    config: PipelineConfig,
    tiff_base_dir: Path | None = None,
    refresh_results_csv: bool = True,
) -> dict[str, Any]:
    """Execute training/loading, inference, evaluation, and artifact export for one category."""
    _set_deterministic_seeds(config.seed)
    config.validate()
    device = _resolve_device(config.device)

    output_dir = config.output.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    train_split, test_split = load_mvtec_category(config.dataset)
    print(
        f"Loaded MVTec '{config.dataset.category}': "
        f"train={len(train_split.images)}, test={len(test_split.images)}, "
        f"image_size={config.dataset.image_size}, device={device}"
    )
    ae_cfg = config.autoencoder
    wta_info = (
        f", wta_window={config.wta.spatial_window}, "
        f"wta_lifetime={config.wta.lifetime_sparsity:g}, "
        f"wta_eval_scale={config.wta.eval_threshold_scale:g}, "
        f"wta_cap={config.wta.activation_cap:g}, "
        f"wta_kernel={config.wta.decoder_kernel}"
        if config.model_name == "wta_ae"
        else ""
    )
    mem_info = (
        f", mem_slots={config.mem_ae.num_slots}, "
        f"mem_temp={config.mem_ae.temperature:g}, "
        f"mem_shrink={config.mem_ae.shrink_thres:g}, "
        f"mem_entropy_w={config.mem_ae.entropy_weight:g}"
        if config.model_name == "mem_ae"
        else ""
    )
    grad_info = (
        f", grad_weight={ae_cfg.grad_loss_weight:g}" if ae_cfg.loss_type == "l1_grad" else ""
    )
    riad_info = (
        f", riad_patches={list(ae_cfg.riad_patch_sizes)}, riad_masks={ae_cfg.riad_num_masks}"
        if ae_cfg.riad_patch_sizes
        else ""
    )
    print(
        f"Autoencoder ({config.model_name}) config: loss={ae_cfg.loss_type}, "
        f"stages={ae_cfg.num_stages}, base_ch={ae_cfg.base_channels}, "
        f"latent={ae_cfg.latent_dim}, dropout={ae_cfg.spatial_dropout:g}, "
        f"denoise={ae_cfg.denoise_prob:g}, texture_damping={ae_cfg.texture_damping:g}"
        f"{grad_info}{riad_info}{wta_info}{mem_info}"
    )

    extractor = get_extractor(config, device)
    model = get_model(
        config,
        in_channels=extractor.out_channels,
        device=device,
        use_sigmoid=extractor.is_unit_range,
    )

    epoch_losses: list[float] = []
    train_time_s = 0.0
    if config.autoencoder.load_weights is not None:
        model.load(config.autoencoder.load_weights)
        print(f"Loaded weights from {config.autoencoder.load_weights}")
        if config.autoencoder.recalibrate:
            print("[INFO] Re-calibrating normal baseline on training split...")
            model.calibrate(train_split.images, extractor)
    else:
        t_train = time.perf_counter()
        epoch_losses = model.fit(train_split.images, extractor)
        train_time_s = time.perf_counter() - t_train
        if config.autoencoder.save_weights:
            weights_path = config.output.weights_dir / "model.pt"
            model.save(weights_path)
            print(f"Saved model weights to {weights_path}")

    calibration_info: dict[str, Any] = {"calibrated": False}
    if hasattr(model, "net") and hasattr(model.net, "calibrated"):
        is_cal = bool(model.net.calibrated.item())
        calibration_info = {
            "calibrated": is_cal,
            "err_mean": float(model.net.err_mean.item()),
            "err_std": float(model.net.err_std.item()),
            "texture_damping": config.autoencoder.texture_damping,
            "calib_spatial_size": int(model.net.normal_mu_map.shape[-1]),
            "calib_spatial_weight": config.autoencoder.calib_spatial_weight,
            "calib_z_shift": config.autoencoder.calib_z_shift,
        }
        if (
            config.autoencoder.load_weights is not None
            and not config.autoencoder.recalibrate
            and is_cal
        ):
            print(
                f"Loaded calibration baseline: err_mean={calibration_info['err_mean']:.6f}, "
                f"err_std={calibration_info['err_std']:.6f}"
            )

    has_wta = hasattr(model, "net") and hasattr(model.net, "wta")
    if has_wta:
        model.net.wta.reset_density_stats(mode="eval")
    has_mem = hasattr(model, "net") and hasattr(model.net, "memory_unit")
    if has_mem:
        model.net.memory_unit.reset_diagnostics(mode="eval")

    t_infer = time.perf_counter()
    score_batches: list[np.ndarray] = []
    map_batches: list[np.ndarray] = []
    recon_batches: list[np.ndarray] = []
    target_hw = config.dataset.image_size

    for batch_np in iter_batches(
        test_split.images,
        batch_size=config.dataset.batch_size,
        shuffle=False,
    ):
        scores, amaps, recons = model.predict_batch(batch_np, extractor, target_hw)
        score_batches.append(scores)
        map_batches.append(amaps)
        recon_batches.append(recons)

    infer_time_s = time.perf_counter() - t_infer

    wta_diagnostics: dict[str, float] | None = None
    if has_wta:
        wta_stats: dict[str, float] = model.net.wta.get_density_stats()
        wta_diagnostics = wta_stats
        eval_active = wta_stats["eval_active_density"]
        print(
            f"[WTA Test Density] eval_active={eval_active:.4f} "
            f"(thresh_mean={wta_stats['threshold_mean']:.4f}, "
            f"thresh_max={wta_stats['threshold_max']:.4f})"
        )
        if not math.isnan(eval_active):
            if eval_active < 0.005:
                print(
                    f"[WARN] WTA bottleneck active density is very low "
                    f"({eval_active:.4f} < 0.005); "
                    "possible bottleneck collapse. Consider lowering --wta-eval-scale or "
                    "increasing --wta-lifetime-sparsity."
                )
            elif eval_active > 0.50:
                print(
                    f"[WARN] WTA bottleneck active density is high ({eval_active:.4f} > 0.50); "
                    "sparsity constraint is weak. Consider increasing --wta-eval-scale or "
                    "lowering --wta-lifetime-sparsity."
                )

    mem_diagnostics: dict[str, float] | None = None
    if has_mem:
        mem_stats: dict[str, float] = model.net.memory_unit.get_diagnostics()
        mem_diagnostics = mem_stats
        eval_eff_k = mem_stats["eval_effective_k"]
        eval_used = mem_stats["eval_active_slots_ratio"]
        eval_ent = mem_stats["eval_avg_entropy"]
        print(
            f"[MemAE Test Diagnostics] eval_eff_k={eval_eff_k:.2f} | "
            f"eval_used_slots={eval_used:.1%} | eval_entropy={eval_ent:.4f}"
        )
        if not math.isnan(eval_used) and eval_used < 0.05:
            print(
                f"[WARN] MemAE active slot ratio is very low ({eval_used:.1%} < 5.0%); "
                "possible memory collapse. Consider lowering --mem-shrink-thres or "
                "--mem-entropy-weight."
            )
        if not math.isnan(eval_eff_k) and eval_eff_k > 0.5 * float(config.mem_ae.num_slots):
            print(
                f"[WARN] MemAE effective addressing count is high "
                f"({eval_eff_k:.2f} > {0.5 * config.mem_ae.num_slots:.1f}); "
                "addressing is flat/unsparse. Consider lowering --mem-temperature or "
                "raising --mem-shrink-thres."
            )

    image_scores = np.concatenate(score_batches, axis=0)
    anomaly_maps = np.concatenate(map_batches, axis=0)
    reconstructions = np.concatenate(recon_batches, axis=0)

    metrics, curves = compute_metrics_with_curves(
        labels=test_split.labels,
        image_scores=image_scores,
        masks=test_split.masks,
        anomaly_maps=anomaly_maps,
        defect_types=test_split.defect_types,
        pro_integration_limit=config.pro_integration_limit,
    )

    _print_summary_table(config, metrics, train_time_s, infer_time_s, len(test_split.images))

    if config.output.save_tiff_maps:
        tiff_root = tiff_base_dir if tiff_base_dir is not None else config.output.anomaly_maps_dir
        exported = _export_tiff_anomaly_maps(
            anomaly_maps=anomaly_maps,
            test_split=test_split,
            category=config.dataset.category,
            anomaly_maps_dir=tiff_root,
        )
        print(f"Exported {exported} native-resolution .tiff anomaly maps to {tiff_root}")

    results_payload: dict[str, Any] = {
        "experiment_name": config.output.experiment_name,
        "category": config.dataset.category,
        "extractor": config.extractor_name,
        "model": config.model_name,
        "device": str(device),
        "image_size": list(config.dataset.image_size),
        "num_train": len(train_split.images),
        "num_test": len(test_split.images),
        "train_time_s": train_time_s,
        "infer_time_s": infer_time_s,
        "infer_fps": len(test_split.images) / infer_time_s if infer_time_s > 0 else 0.0,
        "hyperparams": _serialize_hyperparams(config),
        "calibration": calibration_info,
        "epoch_losses": epoch_losses,
        "metrics": metrics,
    }
    if wta_diagnostics is not None:
        results_payload["wta_diagnostics"] = wta_diagnostics
    if mem_diagnostics is not None:
        results_payload["mem_diagnostics"] = mem_diagnostics

    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(_sanitize_for_json(results_payload), f, indent=2)

    csv_path = output_dir / "per_sample_scores.csv"
    _write_per_sample_csv(
        csv_path=csv_path,
        image_paths=test_split.image_paths,
        defect_types=test_split.defect_types,
        labels=test_split.labels,
        image_scores=image_scores,
        optimal_threshold=float(metrics["optimal_threshold"]),
    )

    if config.output.save_visualizations:
        save_diagnostic_samples(
            images=test_split.images,
            masks=test_split.masks,
            reconstructions=reconstructions,
            anomaly_maps=anomaly_maps,
            image_scores=image_scores,
            defect_types=test_split.defect_types,
            output_dir=output_dir,
            optimal_threshold=float(metrics["optimal_threshold"]),
            max_samples=config.output.max_vis_samples,
            pixel_threshold=float(metrics["pixel_optimal_threshold"]),
        )
        save_training_and_score_plots(
            epoch_losses=epoch_losses,
            labels=test_split.labels,
            image_scores=image_scores,
            optimal_threshold=float(metrics["optimal_threshold"]),
            output_dir=output_dir,
        )
        save_pro_and_roc_plots(
            roc_fpr=curves["roc_fpr"],
            roc_tpr=curves["roc_tpr"],
            classification_au_roc_max=float(metrics["classification_au_roc_max"]),
            image_auroc_topk=float(metrics["image_auroc"]),
            pro_fpr=curves["pro_fpr"],
            pro_vals=curves["pro_vals"],
            au_pro=float(metrics["au_pro"]),
            pro_integration_limit=config.pro_integration_limit,
            output_dir=output_dir,
        )
        _export_synthetic_defect_samples(
            train_images=train_split.images,
            extractor=extractor,
            config=config,
            output_dir=output_dir,
        )

    if refresh_results_csv:
        exp_csv, _ = export_results_csvs(config.output.base_dir)
        print(f"Updated experiment comparison CSV: {exp_csv}")

    return results_payload


def _export_synthetic_defect_samples(
    train_images: np.ndarray,
    extractor: Any,
    config: PipelineConfig,
    output_dir: Path,
) -> list[Path]:
    """Export one preview image per training-time synthetic defect into synthetic_defects/."""
    if config.autoencoder.denoise_prob <= 0.0 or len(train_images) == 0:
        return []

    with torch.no_grad():
        sample_np = train_images[: min(4, len(train_images))]
        sample_x = extractor.extract_batch(sample_np)  # Shape: (B_s, C, H_in, W_in)
        examples = generate_synthetic_defect_examples(
            sample_x,
            seed=config.seed,
            riad_patch_sizes=config.autoencoder.riad_patch_sizes,
            riad_num_masks=config.autoencoder.riad_num_masks,
        )
        if not examples:
            return []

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

    return save_synthetic_defect_samples(
        original=orig_u8,
        defect_samples=vis_samples,
        output_dir=output_dir,
    )


_MVTEC_TEXTURE_CATEGORIES = frozenset({"carpet", "grid", "leather", "tile", "wood"})
_SUMMARY_METRIC_KEYS: tuple[tuple[str, str], ...] = (
    ("mean_au_pro", "au_pro"),
    ("mean_classification_au_roc_max", "classification_au_roc_max"),
    ("mean_image_auroc", "image_auroc"),
    ("mean_image_ap", "image_ap"),
    ("mean_f1_max", "f1_max"),
    ("mean_pixel_auroc", "pixel_auroc"),
    ("mean_pixel_ap", "pixel_ap"),
    ("mean_pixel_f1_max", "pixel_f1_max"),
)


def _safe_nanmean(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or bool(np.all(np.isnan(arr))):
        return float("nan")
    return float(np.nanmean(arr))


def _aggregate_category_means(entries: list[dict[str, Any]]) -> dict[str, float]:
    return {
        out_key: _safe_nanmean([float(p["metrics"][metric_key]) for p in entries])
        for out_key, metric_key in _SUMMARY_METRIC_KEYS
    }


def _compute_group_means(
    per_category: dict[str, dict[str, Any]],
) -> dict[str, dict[str, float]]:
    textures = [p for cat, p in per_category.items() if cat in _MVTEC_TEXTURE_CATEGORIES]
    objects = [p for cat, p in per_category.items() if cat not in _MVTEC_TEXTURE_CATEGORIES]
    group_means: dict[str, dict[str, float]] = {}
    if textures:
        group_means["textures"] = _aggregate_category_means(textures)
    if objects:
        group_means["objects"] = _aggregate_category_means(objects)
    return group_means


def _print_multi_category_table(
    experiment_name: str,
    per_category: dict[str, dict[str, Any]],
    pro_limit: float,
) -> None:
    width = 104
    print("\n" + "=" * width)
    print(f"MVTec AD Multi-Category Summary: {experiment_name} (PRO limit={pro_limit:g})")
    print("=" * width)
    print(
        f"{'Category':<18} {'AU-PRO':>10} {'AU-ROC(max)':>12} "
        f"{'AUROC(top-k)':>13} {'Pixel AUROC':>12} {'Pixel AP':>11} {'Pixel F1':>11}"
    )
    print("-" * width)

    for cat, payload in per_category.items():
        m = payload["metrics"]
        print(
            f"{cat:<18} {_format_metric(m['au_pro']):>10} "
            f"{_format_metric(m['classification_au_roc_max']):>12} "
            f"{_format_metric(m['image_auroc']):>13} "
            f"{_format_metric(m['pixel_auroc']):>12} "
            f"{_format_metric(m['pixel_ap']):>11} "
            f"{_format_metric(m['pixel_f1_max']):>11}"
        )

    print("-" * width)
    group_means = _compute_group_means(per_category)
    if "textures" in group_means and "objects" in group_means:
        for label, gkey in (("Textures", "textures"), ("Objects", "objects")):
            gm = group_means[gkey]
            print(
                f"{label:<18} {_format_metric(gm['mean_au_pro']):>10} "
                f"{_format_metric(gm['mean_classification_au_roc_max']):>12} "
                f"{_format_metric(gm['mean_image_auroc']):>13} "
                f"{_format_metric(gm['mean_pixel_auroc']):>12} "
                f"{_format_metric(gm['mean_pixel_ap']):>11} "
                f"{_format_metric(gm['mean_pixel_f1_max']):>11}"
            )

    overall = _aggregate_category_means(list(per_category.values()))
    print(
        f"{'Mean':<18} {_format_metric(overall['mean_au_pro']):>10} "
        f"{_format_metric(overall['mean_classification_au_roc_max']):>12} "
        f"{_format_metric(overall['mean_image_auroc']):>13} "
        f"{_format_metric(overall['mean_pixel_auroc']):>12} "
        f"{_format_metric(overall['mean_pixel_ap']):>11} "
        f"{_format_metric(overall['mean_pixel_f1_max']):>11}"
    )
    print("=" * width + "\n")


def run_multi_category_pipeline(config: PipelineConfig) -> dict[str, Any]:
    """Run the pipeline across all MVTec AD categories discovered in config.dataset.root_dir."""
    config.validate()
    categories = discover_mvtec_categories(config.dataset.root_dir)
    root_output_dir = config.output.output_dir
    root_output_dir.mkdir(parents=True, exist_ok=True)
    shared_tiff_dir = config.output.anomaly_maps_dir if config.output.save_tiff_maps else None

    stride_factor = 2**config.autoencoder.num_stages
    per_category: dict[str, dict[str, Any]] = {}

    for category in categories:
        cat_image_size = (
            detect_aligned_native_size(config.dataset.root_dir / category, stride_factor)
            if config.dataset.full_res
            else config.dataset.image_size
        )
        cat_dataset_cfg = replace(
            config.dataset,
            category=category,
            image_size=cat_image_size,
        )
        cat_output_cfg = replace(
            config.output,
            base_dir=root_output_dir,
            experiment_name=category,
        )
        cat_cfg = replace(
            config,
            dataset=cat_dataset_cfg,
            output=cat_output_cfg,
        )
        per_category[category] = _run_single_category(
            cat_cfg,
            tiff_base_dir=shared_tiff_dir,
            refresh_results_csv=False,
        )
        gc.collect()
        torch.cuda.empty_cache()

    _print_multi_category_table(
        config.output.experiment_name,
        per_category,
        config.pro_integration_limit,
    )

    overall_means = _aggregate_category_means(list(per_category.values()))
    group_means = _compute_group_means(per_category)
    summary_payload: dict[str, Any] = {
        "experiment_name": config.output.experiment_name,
        "categories": categories,
        "pro_integration_limit": config.pro_integration_limit,
        **overall_means,
        "group_means": group_means,
        "per_category": per_category,
    }

    summary_path = root_output_dir / "summary_metrics.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(_sanitize_for_json(summary_payload), f, indent=2)

    exp_csv, _ = export_results_csvs(config.output.base_dir)
    print(f"Updated experiment comparison CSV: {exp_csv}")

    return summary_payload


def run_pipeline(config: PipelineConfig) -> dict[str, Any]:
    """Run the pipeline for a single category or all categories when category == 'all'."""
    if config.dataset.category == "all":
        return run_multi_category_pipeline(config)
    return _run_single_category(config)
