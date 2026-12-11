"""Fast unit and end-to-end smoke tests for the anomaly detection pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import tifffile
import torch

from src.__main__ import build_parser
from src.config import (
    AutoencoderConfig,
    DatasetConfig,
    DINOv3ExtractorConfig,
    OutputConfig,
    PipelineConfig,
    RawExtractorConfig,
    WTAConfig,
)
from src.dataset import iter_batches, load_mvtec_category
from src.extractors.dinov3 import DINOv3Extractor
from src.extractors.raw import RawPixelExtractor
from src.metrics import (
    compute_au_pro,
    compute_classification_roc,
    compute_metrics,
    compute_pro_curve,
    trapezoid,
)
from src.models import get_model
from src.models.dcae import (
    ConvAutoencoder,
    RawAutoencoderModel,
    _build_riad_disjoint_masks,
    _compute_raw_error_map,
    _corrupt_batch,
    _cosine_loss,
    _gms_map,
    _guided_filter_2d,
    _iter_msgms_error_scales,
    _l1_grad_loss,
    _morphological_open_2d,
    _ms_l1_ssim_loss,
    _resolve_amp_settings,
    _riad_corrupt_batch,
    _ssim_map,
    generate_synthetic_defect_examples,
)
from src.models.wta_ae import WTAAutoencoderModel, WTAConvAutoencoder, WTASparsity2d
from src.results import (
    format_leaderboard_table,
    inspect_results_folders,
    parse_experiment_name_hyperparams,
    scan_results,
)
from src.results import main as results_main
from src.run import _compute_group_means, _print_multi_category_table, run_pipeline


def _create_synthetic_mvtec(root: Path, category: str = "carpet") -> Path:
    """Create a tiny valid MVTec-style directory tree on disk."""
    cat_dir = root / category
    train_good = cat_dir / "train" / "good"
    test_good = cat_dir / "test" / "good"
    test_hole = cat_dir / "test" / "hole"
    gt_hole = cat_dir / "ground_truth" / "hole"

    for d in (train_good, test_good, test_hole, gt_hole):
        d.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(123)
    base_pattern = rng.integers(90, 130, size=(64, 64, 3), dtype=np.uint8)

    for i in range(4):
        img = np.clip(base_pattern.astype(np.int16) + rng.integers(-5, 6, size=(64, 64, 3)), 0, 255)
        cv2.imwrite(str(train_good / f"{i:03d}.png"), img.astype(np.uint8))

    for i in range(2):
        img = np.clip(base_pattern.astype(np.int16) + rng.integers(-5, 6, size=(64, 64, 3)), 0, 255)
        cv2.imwrite(str(test_good / f"{i:03d}.png"), img.astype(np.uint8))

    for i in range(2):
        img = base_pattern.copy()
        img[20:40, 20:40] = 250
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[20:40, 20:40] = 255
        cv2.imwrite(str(test_hole / f"{i:03d}.png"), img)
        cv2.imwrite(str(gt_hole / f"{i:03d}_mask.png"), mask)

    return root


def test_config_validation_and_from_args(tmp_path: Path) -> None:
    data_root = _create_synthetic_mvtec(tmp_path)
    cfg = PipelineConfig.from_args(
        data_dir=str(data_root),
        category="carpet",
        image_size=[64, 64],
        epochs=2,
        batch_size=2,
        output="unit_test",
        output_dir=str(tmp_path / "results"),
        device="cpu",
    )
    cfg.validate()

    bad_size_cfg = PipelineConfig(
        dataset=DatasetConfig(root_dir=data_root, image_size=(65, 64)),
        autoencoder=AutoencoderConfig(num_stages=4),
        device="cpu",
    )
    with pytest.raises(ValueError, match="divisible"):
        bad_size_cfg.validate()

    bottleneck_1x1_cfg = PipelineConfig(
        dataset=DatasetConfig(root_dir=data_root, image_size=(64, 64)),
        autoencoder=AutoencoderConfig(num_stages=6),
        device="cpu",
    )
    with pytest.raises(ValueError, match="1x1 bottleneck"):
        bottleneck_1x1_cfg.validate()


def test_dataset_loader_and_missing_mask(tmp_path: Path) -> None:
    data_root = _create_synthetic_mvtec(tmp_path)
    ds_cfg = DatasetConfig(root_dir=data_root, image_size=(64, 64), num_workers=2)
    train_split, test_split = load_mvtec_category(ds_cfg)

    assert train_split.images.shape == (4, 64, 64, 3)
    assert train_split.images.dtype == np.uint8
    assert train_split.images.flags["C_CONTIGUOUS"]
    assert np.all(train_split.labels == 0)
    assert np.all(train_split.masks == 0)

    assert test_split.images.shape == (4, 64, 64, 3)
    assert test_split.masks.shape == (4, 64, 64)
    assert set(np.unique(test_split.masks)).issubset({0, 1})
    assert list(test_split.labels) == [0, 0, 1, 1]
    assert test_split.defect_types == ["good", "good", "hole", "hole"]

    batches = list(iter_batches(train_split.images, batch_size=3, shuffle=True, seed=7))
    assert [b.shape[0] for b in batches] == [3, 1]
    assert all(b.flags["C_CONTIGUOUS"] for b in batches)

    # Grayscale mode
    gray_cfg = DatasetConfig(root_dir=data_root, image_size=(32, 32), grayscale=True, num_workers=1)
    gray_train, _ = load_mvtec_category(gray_cfg)
    assert gray_train.images.shape == (4, 32, 32, 1)

    # Missing mask raises FileNotFoundError
    (data_root / "carpet" / "ground_truth" / "hole" / "000_mask.png").unlink()
    with pytest.raises(FileNotFoundError, match="Missing ground-truth mask"):
        load_mvtec_category(ds_cfg)


def test_raw_extractor_and_autoencoder_roundtrip(tmp_path: Path) -> None:
    ds_cfg = DatasetConfig(image_size=(64, 64), grayscale=False)
    raw_cfg = RawExtractorConfig(normalize_mean=(0.5, 0.5, 0.5), normalize_std=(0.25, 0.25, 0.25))
    device = torch.device("cpu")
    extractor = RawPixelExtractor(ds_cfg, raw_cfg, device)
    assert extractor.out_channels == 3
    assert not extractor.is_unit_range

    batch = np.full((2, 64, 64, 3), 128, dtype=np.uint8)
    tensor = extractor.extract_batch(batch)
    assert tensor.shape == (2, 3, 64, 64)
    assert tensor.dtype == torch.float32
    reconstructed_u8 = extractor.to_uint8_images(tensor)
    assert reconstructed_u8.shape == (2, 64, 64, 3)
    assert np.allclose(reconstructed_u8, 128, atol=1)

    ae = ConvAutoencoder(in_channels=3, base_channels=16, latent_dim=32, num_stages=3)
    out = ae(torch.zeros((2, 3, 64, 64)))
    assert out.shape == (2, 3, 64, 64)

    ae_cfg = AutoencoderConfig(
        latent_dim=16,
        base_channels=8,
        num_stages=3,
        epochs=1,
        gaussian_sigma=1.5,
    )
    model = RawAutoencoderModel(in_channels=3, config=ae_cfg, device=device, batch_size=2)
    losses = model.fit(batch, RawPixelExtractor(ds_cfg, RawExtractorConfig(), device))
    assert len(losses) == 1
    ckpt_path = tmp_path / "model.pt"
    model.save(ckpt_path)

    loaded = RawAutoencoderModel(in_channels=3, config=ae_cfg, device=device, batch_size=2)
    loaded.load(ckpt_path)
    scores, amaps, recons = loaded.predict_batch(
        batch, RawPixelExtractor(ds_cfg, RawExtractorConfig(), device), (64, 64)
    )
    assert scores.shape == (2,)
    assert amaps.shape == (2, 64, 64)
    assert recons.shape == (2, 64, 64, 3)


def test_compute_metrics() -> None:
    labels = np.array([0, 0, 1, 1], dtype=np.int32)
    scores = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float32)
    masks = np.zeros((4, 8, 8), dtype=np.uint8)
    masks[2:, 2:6, 2:6] = 1
    amaps = np.full((4, 8, 8), 0.05, dtype=np.float32)
    amaps[2:, 2:6, 2:6] = 0.95

    m = compute_metrics(labels, scores, masks, amaps, ["good", "good", "hole", "hole"])
    assert m["au_pro"] == pytest.approx(1.0)
    assert m["pro_integration_limit"] == pytest.approx(0.3)
    assert m["classification_au_roc_max"] == pytest.approx(1.0)
    assert m["image_auroc"] == pytest.approx(1.0)
    assert m["image_ap"] == pytest.approx(1.0)
    assert m["f1_max"] == pytest.approx(1.0)
    assert m["pixel_auroc"] == pytest.approx(1.0)
    assert m["pixel_ap"] == pytest.approx(1.0)
    assert m["per_defect"]["hole"]["count"] == 2
    assert m["per_defect"]["hole"]["recall_at_opt_th"] == pytest.approx(1.0)
    assert m["per_defect"]["hole"]["image_auroc"] == pytest.approx(1.0)
    assert m["per_defect"]["hole"]["au_pro"] == pytest.approx(1.0)


def test_official_pro_and_roc_parity() -> None:
    # Verify trapezoid linear interpolation at x_max=0.3
    x = np.array([0.0, 0.2, 0.4, 1.0])
    y = np.array([0.0, 0.6, 0.8, 1.0])
    # y(0.3) = 0.7 -> area = 0.5*0.2*(0+0.6) + 0.5*0.1*(0.6+0.7) = 0.06 + 0.065 = 0.125
    assert trapezoid(x, y, x_max=0.3) == pytest.approx(0.125)

    # Verify per-region equal weighting in compute_pro_curve:
    # One small 2x2 component (score=0.9) and one large 6x6 component (score=0.1)
    # Background pixels all have score=0.5 -> at FPR=0, PRO should equal 0.5 (1 of 2 regions)
    gt = np.zeros((1, 16, 16), dtype=np.uint8)
    gt[0, 0:2, 0:2] = 1
    gt[0, 8:14, 8:14] = 1
    amap = np.full((1, 16, 16), 0.5, dtype=np.float32)
    amap[0, 0:2, 0:2] = 0.9
    amap[0, 8:14, 8:14] = 0.1

    fprs, pros = compute_pro_curve(amap, gt)
    zero_fpr_pros = pros[fprs == 0.0]
    assert float(np.max(zero_fpr_pros)) == pytest.approx(0.5)

    au_pro, _, _ = compute_au_pro(amap, gt, integration_limit=0.3)
    assert au_pro == pytest.approx(0.5)

    # Verify compute_classification_roc matches official roc_curve_util behavior
    rng = np.random.default_rng(7)
    rand_maps = rng.random((20, 8, 8), dtype=np.float32)
    rand_labels = np.array([0] * 10 + [1] * 10, dtype=np.int32)
    au_roc, roc_fpr, roc_tpr = compute_classification_roc(rand_maps, rand_labels)
    assert roc_fpr[0] == 0.0 and roc_fpr[-1] == 1.0
    assert roc_tpr[0] == 0.0 and roc_tpr[-1] == 1.0
    assert 0.0 <= au_roc <= 1.0


def test_end_to_end_pipeline_and_weight_reload(tmp_path: Path) -> None:
    data_root = _create_synthetic_mvtec(tmp_path / "data")
    out_base = tmp_path / "results"

    cfg = PipelineConfig(
        dataset=DatasetConfig(root_dir=data_root, image_size=(64, 64), batch_size=2, num_workers=1),
        autoencoder=AutoencoderConfig(
            latent_dim=16,
            base_channels=8,
            num_stages=3,
            epochs=2,
            gaussian_sigma=1.0,
        ),
        output=OutputConfig(
            base_dir=out_base,
            experiment_name="smoke",
            max_vis_samples=4,
            save_tiff_maps=True,
        ),
        device="cpu",
    )
    payload = run_pipeline(cfg)

    exp_dir = out_base / "smoke"
    assert (exp_dir / "metrics.json").is_file()
    assert (exp_dir / "per_sample_scores.csv").is_file()
    assert (exp_dir / "loss_curve.png").is_file()
    assert (exp_dir / "score_distribution.png").is_file()
    assert (exp_dir / "pro_roc_curves.png").is_file()
    assert (exp_dir / "weights" / "model.pt").is_file()
    assert len(list((exp_dir / "heatmaps").glob("*.png"))) == 4
    assert len(list((exp_dir / "synthetic_defects").glob("*.png"))) == 8

    tiff_good = exp_dir / "anomaly_maps" / "carpet" / "test" / "good" / "000.tiff"
    tiff_hole = exp_dir / "anomaly_maps" / "carpet" / "test" / "hole" / "000.tiff"
    assert tiff_good.is_file() and tiff_hole.is_file()
    loaded_tiff = tifffile.imread(str(tiff_hole))
    assert loaded_tiff.shape == (64, 64)
    assert loaded_tiff.dtype == np.float32

    with (exp_dir / "metrics.json").open(encoding="utf-8") as f:
        saved = json.load(f)
    assert saved["num_train"] == 4
    assert saved["num_test"] == 4
    assert "au_pro" in saved["metrics"]
    assert "classification_au_roc_max" in saved["metrics"]
    assert "au_pro" in saved["metrics"]["per_defect"]["hole"]
    assert saved["hyperparams"]["loss_type"] == "l2"
    assert (out_base / "all_experiments_metrics.csv").is_file()
    assert (out_base / "all_per_defect_metrics.csv").is_file()

    with (exp_dir / "per_sample_scores.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert payload["metrics"]["image_auroc"] >= 0.0

    # Reload saved weights
    reload_cfg = PipelineConfig(
        dataset=cfg.dataset,
        autoencoder=AutoencoderConfig(
            latent_dim=16,
            base_channels=8,
            num_stages=3,
            epochs=2,
            gaussian_sigma=1.0,
            load_weights=exp_dir / "weights" / "model.pt",
        ),
        output=OutputConfig(
            base_dir=out_base,
            experiment_name="smoke_reload",
            save_visualizations=False,
        ),
        device="cpu",
    )
    reload_payload = run_pipeline(reload_cfg)
    assert reload_payload["epoch_losses"] == []
    assert reload_payload["metrics"]["image_auroc"] == pytest.approx(
        payload["metrics"]["image_auroc"]
    )


def test_multi_category_pipeline(tmp_path: Path) -> None:
    data_root = tmp_path / "multi_data"
    _create_synthetic_mvtec(data_root, category="carpet")
    _create_synthetic_mvtec(data_root, category="leather")
    (data_root / "mvtec_ad_evaluation").mkdir(parents=True)  # should be ignored

    out_base = tmp_path / "results"
    cfg = PipelineConfig.from_args(
        data_dir=str(data_root),
        category="all",
        image_size=[64, 64],
        num_stages=3,
        base_channels=8,
        latent_dim=16,
        epochs=1,
        batch_size=2,
        num_workers=1,
        output="multi_smoke",
        output_dir=str(out_base),
        no_vis=True,
        save_tiff=True,
        device="cpu",
    )
    summary = run_pipeline(cfg)
    assert summary["categories"] == ["carpet", "leather"]
    assert (out_base / "multi_smoke" / "summary_metrics.json").is_file()
    assert (out_base / "multi_smoke" / "carpet" / "metrics.json").is_file()
    assert (out_base / "multi_smoke" / "leather" / "metrics.json").is_file()
    assert (
        out_base / "multi_smoke" / "anomaly_maps" / "leather" / "test" / "hole" / "000.tiff"
    ).is_file()

    inv, records, _ = scan_results(out_base)
    inv_map = {entry.folder_name: entry for entry in inv}
    assert inv_map["multi_smoke"].num_tiff_maps == 8

    rec_map = {rec.experiment_name: rec for rec in records}
    assert rec_map["multi_smoke/carpet"].num_tiff_maps == 4
    assert rec_map["multi_smoke/leather"].num_tiff_maps == 4

    with (out_base / "all_experiments_metrics.csv").open(encoding="utf-8") as f:
        csv_rows = {row["experiment_name"]: row for row in csv.DictReader(f)}
    assert csv_rows["multi_smoke/carpet"]["num_tiff_maps"] == "4"
    assert csv_rows["multi_smoke/leather"]["num_tiff_maps"] == "4"

    saved_summary = json.loads(
        (out_base / "multi_smoke" / "summary_metrics.json").read_text(encoding="utf-8")
    )
    per_cat = saved_summary["per_category"]
    for mean_key, metric_key in (
        ("mean_au_pro", "au_pro"),
        ("mean_classification_au_roc_max", "classification_au_roc_max"),
        ("mean_image_auroc", "image_auroc"),
        ("mean_image_ap", "image_ap"),
        ("mean_f1_max", "f1_max"),
        ("mean_pixel_auroc", "pixel_auroc"),
        ("mean_pixel_ap", "pixel_ap"),
        ("mean_pixel_f1_max", "pixel_f1_max"),
    ):
        expected_mean = (
            per_cat["carpet"]["metrics"][metric_key] + per_cat["leather"]["metrics"][metric_key]
        ) / 2.0
        assert saved_summary[mean_key] == pytest.approx(expected_mean)

    assert "textures" in saved_summary["group_means"]
    assert "objects" not in saved_summary["group_means"]
    assert saved_summary["group_means"]["textures"]["mean_pixel_ap"] == pytest.approx(
        saved_summary["mean_pixel_ap"]
    )
    assert saved_summary["group_means"]["textures"]["mean_pixel_f1_max"] == pytest.approx(
        saved_summary["mean_pixel_f1_max"]
    )


def test_multi_category_group_means_and_table(capsys: pytest.CaptureFixture[str]) -> None:
    per_category = {
        "carpet": {
            "metrics": {
                "au_pro": 0.90,
                "classification_au_roc_max": 0.80,
                "image_auroc": 0.82,
                "image_ap": 0.84,
                "f1_max": 0.86,
                "pixel_auroc": 0.92,
                "pixel_ap": 0.40,
                "pixel_f1_max": 0.45,
            }
        },
        "bottle": {
            "metrics": {
                "au_pro": 0.70,
                "classification_au_roc_max": 0.60,
                "image_auroc": 0.62,
                "image_ap": 0.64,
                "f1_max": 0.66,
                "pixel_auroc": 0.88,
                "pixel_ap": 0.20,
                "pixel_f1_max": 0.25,
            }
        },
    }
    group_means = _compute_group_means(per_category)
    assert set(group_means.keys()) == {"textures", "objects"}
    assert group_means["textures"]["mean_pixel_ap"] == pytest.approx(0.40)
    assert group_means["objects"]["mean_pixel_f1_max"] == pytest.approx(0.25)

    _print_multi_category_table("mvtec_test", per_category, pro_limit=0.3)
    out = capsys.readouterr().out
    assert "=" * 104 in out
    assert "Pixel AP" in out
    assert "Pixel F1" in out
    assert "Textures" in out
    assert "Objects" in out
    assert "Mean" in out


def test_results_guided_filter_and_name_parsing(tmp_path: Path) -> None:
    parsed_std = parse_experiment_name_hyperparams(
        "all_dcae_fullres_l1_s5_c64_z128_ep150_drop0.3_gfr8_tiff"
    )
    assert parsed_std["model"] == "dcae"
    assert parsed_std["full_res"] is True
    assert parsed_std["loss_type"] == "l1"
    assert parsed_std["num_stages"] == 5
    assert parsed_std["base_channels"] == 64
    assert parsed_std["latent_dim"] == 128
    assert parsed_std["spatial_dropout"] == pytest.approx(0.3)
    assert parsed_std["guided_filter_radius"] == 8

    parsed_custom = parse_experiment_name_hyperparams("custom_run_drop0.25_gfr0")
    assert parsed_custom["spatial_dropout"] == pytest.approx(0.25)
    assert parsed_custom["guided_filter_radius"] == 0

    res_dir = tmp_path / "results"
    rec_dir = res_dir / "carpet_dcae_fullres_l1_s5_c64_z128_ep150_drop0.1_gfr8"
    rec_dir.mkdir(parents=True)
    (rec_dir / "metrics.json").write_text(
        json.dumps(
            {
                "experiment_name": rec_dir.name,
                "category": "carpet",
                "device": "cuda",
                "image_size": [1024, 1024],
                "num_train": 10,
                "num_test": 4,
                "hyperparams": {
                    "model": "dcae",
                    "extractor": "raw",
                    "loss_type": "l1",
                    "num_stages": 5,
                    "base_channels": 64,
                    "latent_dim": 128,
                    "epochs": 150,
                    "spatial_dropout": 0.1,
                    "guided_filter_radius": 8,
                    "guided_filter_eps": 0.01,
                },
                "epoch_losses": [0.2, 0.1],
                "metrics": {
                    "au_pro": 0.90,
                    "classification_au_roc_max": 0.85,
                    "image_auroc": 0.84,
                    "pixel_auroc": 0.95,
                    "pixel_ap": 0.42,
                    "per_defect": {},
                },
            }
        ),
        encoding="utf-8",
    )

    inc_dir = res_dir / "carpet_dcae_fullres_l1_s5_c64_z128_ep150_drop0.3_gfr8"
    inc_dir.mkdir(parents=True)

    _, records, _ = scan_results(res_dir, include_incomplete=True)
    by_name = {rec.experiment_name: rec for rec in records}

    rec = by_name[rec_dir.name]
    assert rec.guided_filter_radius == 8
    assert rec.guided_filter_eps == pytest.approx(0.01)
    assert rec.spatial_dropout == pytest.approx(0.1)

    inc = by_name[inc_dir.name]
    assert inc.guided_filter_radius == 8
    assert inc.guided_filter_eps is None
    assert inc.spatial_dropout == pytest.approx(0.3)

    table = format_leaderboard_table(records)
    assert "Drp" in table and "GFR" in table
    assert "0.3" in table and "8" in table

    results_main(["--results-dir", str(res_dir), "--include-incomplete"])
    with (res_dir / "all_experiments_metrics.csv").open(encoding="utf-8") as f:
        csv_rows = {row["experiment_name"]: row for row in csv.DictReader(f)}
    assert "guided_filter_radius" in csv_rows[rec_dir.name]
    assert "guided_filter_eps" in csv_rows[rec_dir.name]
    assert csv_rows[rec_dir.name]["guided_filter_radius"] == "8"
    assert csv_rows[rec_dir.name]["guided_filter_eps"] == "0.01"
    assert csv_rows[inc_dir.name]["guided_filter_radius"] == "8"
    assert csv_rows[inc_dir.name]["guided_filter_eps"] == ""
    assert csv_rows[inc_dir.name]["spatial_dropout"] == "0.3"


def _naive_2d_ssim_map(x: torch.Tensor, y: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    x_f32 = x.float()
    y_f32 = y.float()
    c1 = 0.01**2
    c2 = 0.03**2
    pad = window_size // 2
    mu_x = torch.nn.functional.avg_pool2d(x_f32, window_size, stride=1, padding=pad)
    mu_y = torch.nn.functional.avg_pool2d(y_f32, window_size, stride=1, padding=pad)
    mu_x_sq = mu_x.pow(2)
    mu_y_sq = mu_y.pow(2)
    mu_xy = mu_x * mu_y
    sigma_x_sq = (
        torch.nn.functional.avg_pool2d(x_f32 * x_f32, window_size, stride=1, padding=pad) - mu_x_sq
    ).clamp(min=0.0)
    sigma_y_sq = (
        torch.nn.functional.avg_pool2d(y_f32 * y_f32, window_size, stride=1, padding=pad) - mu_y_sq
    ).clamp(min=0.0)
    sigma_xy = (
        torch.nn.functional.avg_pool2d(x_f32 * y_f32, window_size, stride=1, padding=pad) - mu_xy
    )
    ssim_n = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    ssim_d = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    return (ssim_n / ssim_d).clamp(0.0, 1.0)


def test_separable_ssim_matches_2d_and_bfloat16_finite() -> None:
    torch.manual_seed(0)
    x = torch.rand((2, 3, 64, 64), dtype=torch.float32)
    y = torch.rand((2, 3, 64, 64), dtype=torch.float32)

    sep = _ssim_map(x, y, window_size=11)
    ref = _naive_2d_ssim_map(x, y, window_size=11)
    assert sep.shape == ref.shape
    assert torch.allclose(sep, ref, atol=1e-5, rtol=1e-5)

    # Constant inputs + bfloat16 precision should produce strictly finite bounded outputs
    ones_bf16 = torch.ones((1, 3, 32, 32), dtype=torch.bfloat16)
    zeros_bf16 = torch.zeros((1, 3, 32, 32), dtype=torch.bfloat16)
    bf_same = _ssim_map(ones_bf16, ones_bf16)
    bf_rand = _ssim_map(x.to(torch.bfloat16), y.to(torch.bfloat16))
    bf_extreme = _ssim_map(ones_bf16, zeros_bf16)
    for out in (bf_same, bf_rand, bf_extreme):
        assert out.dtype == torch.float32
        assert torch.isfinite(out).all()
        assert float(out.min().item()) >= 0.0
        assert float(out.max().item()) <= 1.0
    # Full [0, 1] dynamic range: ones vs zeros in interior should be near 0.0 (not 0.5)
    assert float(bf_extreme[:, :, 11:-11, 11:-11].mean().item()) < 0.01


def test_gms_map_finite_and_sensitive_to_thin_lines() -> None:
    torch.manual_seed(1)
    x = torch.rand((2, 3, 64, 64), dtype=torch.float32)
    y = torch.rand((2, 3, 64, 64), dtype=torch.float32)

    # Identical inputs -> similarity == 1.0 everywhere (including borders), error == 0.0
    same_f32 = _gms_map(x, x)
    assert same_f32.dtype == torch.float32
    assert same_f32.shape == x.shape
    assert torch.allclose(same_f32, torch.ones_like(same_f32), atol=1e-6)

    # bfloat16 constant, random, and extreme inputs must remain finite and in [0, 1]
    ones_bf16 = torch.ones((1, 3, 32, 32), dtype=torch.bfloat16)
    zeros_bf16 = torch.zeros((1, 3, 32, 32), dtype=torch.bfloat16)
    for out in (
        _gms_map(ones_bf16, ones_bf16),
        _gms_map(x.to(torch.bfloat16), y.to(torch.bfloat16)),
        _gms_map(ones_bf16, zeros_bf16),
    ):
        assert out.dtype == torch.float32
        assert torch.isfinite(out).all()
        assert float(out.min().item()) >= 0.0
        assert float(out.max().item()) <= 1.0

    # Small spatial edge case (1x1 and 2x2) does not crash on reflect padding
    tiny = torch.rand((1, 3, 1, 1), dtype=torch.float32)
    tiny_out = _gms_map(tiny, tiny)
    assert torch.isfinite(tiny_out).all()

    # Thin high-gradient line simulating metal_contamination / thread on uniform grey background
    recon = torch.full((1, 3, 64, 64), 0.5, dtype=torch.float32)
    orig = recon.clone()
    orig[:, :, 31:33, 20:44] = 0.95  # 2-pixel-thick bright staple/line
    gms_err = 1.0 - _gms_map(recon, orig)
    line_peak = float(gms_err[:, :, 28:36, 20:44].max().item())
    bg_mean = float(gms_err[:, :, :15, :15].mean().item())
    assert line_peak > 0.3
    assert bg_mean == pytest.approx(0.0, abs=1e-6)

    # Multi-scale MSGMS weights and shapes
    scales = _iter_msgms_error_scales(recon, orig)
    assert [w for w, _ in scales] == pytest.approx([0.35, 0.40, 0.25])
    assert [tuple(m.shape[-2:]) for _, m in scales] == [(64, 64), (32, 32), (16, 16)]
    assert all(torch.isfinite(m).all() for _, m in scales)

    # Raw error map under ms_l1_ssim on odd/tiny shapes and bfloat16
    for hw in ((65, 65), (1, 1)):
        xh_t = torch.rand((2, 3, *hw), dtype=torch.bfloat16)
        x_t = torch.rand((2, 3, *hw), dtype=torch.bfloat16)
        raw_em = _compute_raw_error_map(xh_t, x_t, "ms_l1_ssim")
        assert raw_em.dtype == torch.float32
        assert raw_em.shape == (2, 1, *hw)
        assert torch.isfinite(raw_em).all()

    # ConvAutoencoder with InstanceNorm2d under channels_last + bfloat16 autocast
    net = ConvAutoencoder(in_channels=3, base_channels=8, latent_dim=16, num_stages=3).to(
        memory_format=torch.channels_last
    )
    x_cl = torch.rand((2, 3, 32, 32), dtype=torch.float32).to(memory_format=torch.channels_last)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y_cl = net(x_cl)
        loss_cl = _ms_l1_ssim_loss(y_cl, x_cl)
    loss_cl.backward()
    assert torch.isfinite(loss_cl)
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


def test_ms_l1_ssim_denoising_training_and_calibration() -> None:
    # Verify batch corruption behavior
    clean = torch.rand((4, 3, 64, 64), dtype=torch.float32)
    assert torch.equal(_corrupt_batch(clean, denoise_prob=0.0, seed=1), clean)
    corrupted_a = _corrupt_batch(clean, denoise_prob=1.0, seed=42)
    corrupted_b = _corrupt_batch(clean, denoise_prob=1.0, seed=42)
    assert torch.equal(corrupted_a, corrupted_b)
    assert not torch.equal(corrupted_a, clean)
    assert float(corrupted_a.min().item()) >= float(clean.min().item()) - 1e-6
    assert float(corrupted_a.max().item()) <= float(clean.max().item()) + 1e-6

    # Verify multi-scale loss decreases with better reconstruction
    assert float(_ms_l1_ssim_loss(clean, clean).item()) < float(
        _ms_l1_ssim_loss(corrupted_a, clean).item()
    )

    rng = np.random.default_rng(9)
    # Create textured background so texture damping can also be verified
    grid_y, grid_x = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    checker = (((grid_y // 2 + grid_x // 2) % 2) * 80 + 70).astype(np.int16)
    base_rgb = np.stack([checker, checker, checker], axis=-1)
    train_u8 = np.clip(
        base_rgb[None, ...] + rng.integers(-4, 5, size=(4, 64, 64, 3), dtype=np.int16),
        0,
        255,
    ).astype(np.uint8)

    device = torch.device("cpu")
    extractor = RawPixelExtractor(
        DatasetConfig(image_size=(64, 64)),
        RawExtractorConfig(),
        device=device,
    )
    cfg = AutoencoderConfig(
        latent_dim=16,
        base_channels=16,
        num_stages=3,
        loss_type="ms_l1_ssim",
        epochs=6,
        lr=5e-3,
        score_top_k_pct=0.02,
        gaussian_sigma=1.0,
        spatial_dropout=0.1,
        denoise_prob=0.5,
        texture_damping=2.0,
    )
    model = RawAutoencoderModel(
        in_channels=3,
        config=cfg,
        device=device,
        batch_size=2,
        seed=42,
    )
    losses = model.fit(train_u8, extractor)
    assert len(losses) == 6
    assert losses[-1] < losses[0]
    assert bool(model.net.calibrated.item()) is True
    assert torch.isfinite(model.net.err_mean).all()
    assert float(model.net.err_std.item()) >= 1e-4
    assert float(model.net.err_p99.item()) >= float(model.net.err_mean.item())
    assert model.net.normal_mu_map.shape == (
        1,
        1,
        cfg.calib_spatial_size,
        cfg.calib_spatial_size,
    )
    assert model.net.normal_std_map.shape == (
        1,
        1,
        cfg.calib_spatial_size,
        cfg.calib_spatial_size,
    )
    assert any(isinstance(m, torch.nn.InstanceNorm2d) for m in model.net.encoder)

    # Multi-seed corruption covers all modes (including smooth Gaussian blob stain) within bounds
    for s in range(10):
        c_out = _corrupt_batch(clean, denoise_prob=1.0, seed=s)
        assert torch.isfinite(c_out).all()
        assert float(c_out.min().item()) >= float(clean.min().item()) - 1e-6
        assert float(c_out.max().item()) <= float(clean.max().item()) + 1e-6

    normal_test = train_u8[:1].copy()
    defect_test = train_u8[:1].copy()
    defect_test[0, 20:40, 20:40, :] = 250
    both = np.concatenate([normal_test, defect_test], axis=0)
    scores, amaps, recons = model.predict_batch(both, extractor, target_hw=(64, 64))
    assert scores.shape == (2,)
    assert amaps.shape == (2, 64, 64)
    assert recons.shape == (2, 64, 64, 3)
    assert np.isfinite(scores).all() and np.isfinite(amaps).all()
    assert float(amaps.min()) > 0.0  # smooth softplus avoids flat zero ties
    assert scores[1] > scores[0]
    amaps_t = torch.from_numpy(amaps).unsqueeze(1)
    score_map = torch.nn.functional.avg_pool2d(amaps_t, kernel_size=3, stride=1, padding=1)
    flat_amaps = np.sort(score_map.squeeze(1).numpy().reshape(2, -1), axis=1)[:, ::-1]
    k_expected = max(1, int(np.ceil(flat_amaps.shape[1] * cfg.score_top_k_pct)))
    k_core_expected = max(1, int(np.ceil(k_expected * 0.1)))
    expected_scores = 0.5 * flat_amaps[:, :k_core_expected].mean(axis=1) + 0.5 * flat_amaps[
        :, :k_expected
    ].mean(axis=1)
    assert np.allclose(scores, expected_scores, atol=1e-5)

    # Check texture damping reduces raw error over textured reconstructions when uncalibrated
    with torch.inference_mode():
        model.net.eval()
        x_t = extractor.extract_batch(normal_test)
        _, raw_damped = model._score_batch_tensor(x_t, target_hw=(64, 64), apply_calibration=False)
        model.config = AutoencoderConfig(
            latent_dim=16,
            base_channels=16,
            num_stages=3,
            loss_type="ms_l1_ssim",
            epochs=6,
            lr=5e-3,
            score_top_k_pct=0.02,
            gaussian_sigma=1.0,
            spatial_dropout=0.1,
            denoise_prob=0.5,
            texture_damping=0.0,
        )
        _, raw_undamped = model._score_batch_tensor(
            x_t, target_hw=(64, 64), apply_calibration=False
        )
        assert float(raw_damped.mean().item()) < float(raw_undamped.mean().item())


def test_save_load_preserves_weights_metadata_and_buffers(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    train_u8 = rng.integers(80, 140, size=(2, 32, 32, 3), dtype=np.uint8)
    device = torch.device("cpu")
    extractor = RawPixelExtractor(
        DatasetConfig(image_size=(32, 32)),
        RawExtractorConfig(),
        device=device,
    )
    cfg = AutoencoderConfig(
        latent_dim=16,
        base_channels=8,
        num_stages=3,
        loss_type="ms_l1_ssim",
        epochs=2,
        spatial_dropout=0.25,
        denoise_prob=0.5,
        texture_damping=2.0,
    )
    model = RawAutoencoderModel(in_channels=3, config=cfg, device=device, batch_size=2, seed=7)
    model.fit(train_u8, extractor)
    scores_before, maps_before, recons_before = model.predict_batch(
        train_u8, extractor, target_hw=(32, 32)
    )

    ckpt_path = tmp_path / "weights" / "model.pt"
    model.save(ckpt_path)
    raw_ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    assert raw_ckpt["meta"]["spatial_dropout"] == pytest.approx(0.25)
    assert raw_ckpt["meta"]["latent_dim"] == 16
    assert raw_ckpt["meta"]["num_stages"] == 3

    reloaded = RawAutoencoderModel(in_channels=3, config=cfg, device=device, batch_size=2, seed=7)
    reloaded.load(ckpt_path)

    for (k_a, v_a), (k_b, v_b) in zip(
        model.net.state_dict().items(), reloaded.net.state_dict().items(), strict=True
    ):
        assert k_a == k_b
        assert torch.equal(v_a, v_b)

    scores_after, maps_after, recons_after = reloaded.predict_batch(
        train_u8, extractor, target_hw=(32, 32)
    )
    assert np.allclose(scores_before, scores_after, atol=1e-6)
    assert np.allclose(maps_before, maps_after, atol=1e-6)
    assert np.array_equal(recons_before, recons_after)


def test_cli_new_flags_and_config_validation(tmp_path: Path) -> None:
    data_root = _create_synthetic_mvtec(tmp_path)
    args = build_parser().parse_args(
        [
            "--data-dir",
            str(data_root),
            "--loss",
            "ms_l1_ssim",
            "--spatial-dropout",
            "0.2",
            "--denoise-prob",
            "0.75",
            "--texture-damping",
            "1.5",
            "--device",
            "cpu",
        ]
    )
    cfg = PipelineConfig.from_args(**vars(args))
    cfg.validate()
    assert cfg.autoencoder.loss_type == "ms_l1_ssim"
    assert cfg.autoencoder.score_top_k_pct == pytest.approx(0.0005)
    assert AutoencoderConfig().score_top_k_pct == pytest.approx(0.0005)
    assert cfg.autoencoder.spatial_dropout == pytest.approx(0.2)
    assert cfg.autoencoder.denoise_prob == pytest.approx(0.75)
    assert cfg.autoencoder.texture_damping == pytest.approx(1.5)

    for bad_ae in (
        AutoencoderConfig(spatial_dropout=1.0),
        AutoencoderConfig(denoise_prob=1.5),
        AutoencoderConfig(texture_damping=-0.1),
    ):
        bad_cfg = PipelineConfig(
            dataset=DatasetConfig(root_dir=data_root),
            autoencoder=bad_ae,
            device="cpu",
        )
        with pytest.raises(ValueError):
            bad_cfg.validate()


def test_results_scan_mixed_layout_and_csv_export(tmp_path: Path) -> None:
    res_dir = tmp_path / "results"

    # 1) Recorded new-format single-category run with per_sample_scores.csv
    rec_dir = res_dir / "carpet_fullres_ms_l1_ssim_s6_c64_z128"
    (rec_dir / "heatmaps").mkdir(parents=True)
    (rec_dir / "heatmaps" / "000.png").write_bytes(b"png")
    (rec_dir / "metrics.json").write_text(
        json.dumps(
            {
                "experiment_name": "carpet_fullres_ms_l1_ssim_s6_c64_z128",
                "category": "carpet",
                "device": "cuda",
                "image_size": [1024, 1024],
                "num_train": 76,
                "num_test": 4,
                "train_time_s": 60.0,
                "infer_fps": 30.0,
                "hyperparams": {
                    "loss_type": "ms_l1_ssim",
                    "num_stages": 6,
                    "base_channels": 64,
                    "latent_dim": 128,
                    "epochs": 120,
                    "batch_size": 16,
                    "lr": 1e-3,
                    "weight_decay": 1e-5,
                    "gaussian_sigma": 10.0,
                    "score_top_k_pct": 0.002,
                    "spatial_dropout": 0.1,
                    "denoise_prob": 0.5,
                    "texture_damping": 2.0,
                    "full_res": True,
                    "use_amp": True,
                    "pro_integration_limit": 0.3,
                    "seed": 42,
                },
                "calibration": {"calibrated": True, "err_mean": 0.18, "err_std": 0.03},
                "epoch_losses": [0.4, 0.25],
                "metrics": {
                    "au_pro": 0.75,
                    "pro_integration_limit": 0.3,
                    "classification_au_roc_max": 0.72,
                    "image_auroc": 0.70,
                    "image_ap": 0.85,
                    "f1_max": 0.90,
                    "optimal_threshold": 3.0,
                    "accuracy_at_opt_th": 0.88,
                    "pixel_auroc": 0.91,
                    "pixel_ap": 0.25,
                    "pixel_f1_max": 0.33,
                    "per_defect": {
                        "hole": {
                            "count": 2,
                            "recall_at_opt_th": 1.0,
                            "image_auroc": 0.8,
                            "au_pro": 0.78,
                            "mean_score": 5.5,
                            "std_score": 0.4,
                        }
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (rec_dir / "per_sample_scores.csv").write_text(
        "index,image_path,defect_type,label,image_score,predicted_label\n"
        "0,a.png,good,0,1.0,0\n"
        "1,b.png,good,0,2.0,0\n"
        "2,c.png,hole,1,5.0,1\n"
        "3,d.png,hole,1,6.0,1\n",
        encoding="utf-8",
    )

    # 2) Legacy run without "hyperparams" block
    leg_dir = res_dir / "hazelnut_fullres_l1_ssim_s5_c48_z128"
    leg_dir.mkdir(parents=True)
    (leg_dir / "metrics.json").write_text(
        json.dumps(
            {
                "experiment_name": "hazelnut_fullres_l1_ssim_s5_c48_z128",
                "category": "hazelnut",
                "device": "cuda",
                "image_size": [1024, 1024],
                "num_train": 391,
                "num_test": 110,
                "train_time_s": 300.0,
                "infer_fps": 15.0,
                "epoch_losses": [0.3, 0.2, 0.1],
                "metrics": {
                    "au_pro": 0.88,
                    "pro_integration_limit": 0.3,
                    "classification_au_roc_max": 0.66,
                    "image_auroc": 0.65,
                    "image_ap": 0.79,
                    "f1_max": 0.80,
                    "optimal_threshold": 0.14,
                    "accuracy_at_opt_th": 0.70,
                    "pixel_auroc": 0.95,
                    "pixel_ap": 0.30,
                    "pixel_f1_max": 0.31,
                    "per_defect": {},
                },
            }
        ),
        encoding="utf-8",
    )

    # 3) Nested multi-category partial run
    multi_bottle = res_dir / "mvtec_fullres_l1ssim_s5" / "bottle"
    multi_bottle.mkdir(parents=True)
    (multi_bottle / "metrics.json").write_text(
        json.dumps(
            {
                "experiment_name": "bottle",
                "category": "bottle",
                "device": "cuda",
                "image_size": [896, 896],
                "num_train": 209,
                "num_test": 83,
                "train_time_s": 100.0,
                "infer_fps": 20.0,
                "epoch_losses": [0.2, 0.1],
                "metrics": {"au_pro": 0.81, "classification_au_roc_max": 0.79, "per_defect": {}},
            }
        ),
        encoding="utf-8",
    )

    # 4) Empty / incomplete folder
    (res_dir / "carpet_fullres_l1_ssim_s4_c64_z256").mkdir(parents=True)

    inv = inspect_results_folders(res_dir)
    by_name = {entry.folder_name: entry for entry in inv}
    assert by_name["carpet_fullres_ms_l1_ssim_s6_c64_z128"].status == "complete"
    assert by_name["carpet_fullres_ms_l1_ssim_s6_c64_z128"].num_heatmaps == 1
    assert by_name["mvtec_fullres_l1ssim_s5"].status == "partial_multi"
    assert by_name["carpet_fullres_l1_ssim_s4_c64_z256"].status == "incomplete"

    _, records, defects = scan_results(res_dir, include_incomplete=False)
    assert len(records) == 3
    rec_map = {r.experiment_name: r for r in records}
    assert rec_map["carpet_fullres_ms_l1_ssim_s6_c64_z128"].hp_source == "recorded"
    assert rec_map["carpet_fullres_ms_l1_ssim_s6_c64_z128"].good_mean_score == pytest.approx(1.5)
    assert rec_map["carpet_fullres_ms_l1_ssim_s6_c64_z128"].defect_mean_score == pytest.approx(5.5)

    leg = rec_map["hazelnut_fullres_l1_ssim_s5_c48_z128"]
    assert leg.hp_source == "inferred"
    assert leg.loss_type == "l1_ssim"
    assert (leg.num_stages, leg.base_channels, leg.latent_dim, leg.epochs) == (5, 48, 128, 3)

    multi = rec_map["mvtec_fullres_l1ssim_s5/bottle"]
    assert multi.parent_experiment == "mvtec_fullres_l1ssim_s5"
    assert multi.loss_type == "l1_ssim"
    assert multi.num_stages == 5
    assert len(defects) == 1

    # CLI execution writes both CSVs
    results_main(["--results-dir", str(res_dir), "--include-incomplete"])
    exp_csv = res_dir / "all_experiments_metrics.csv"
    def_csv = res_dir / "all_per_defect_metrics.csv"
    assert exp_csv.is_file() and def_csv.is_file()
    with exp_csv.open(encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 4
    with def_csv.open(encoding="utf-8") as f:
        def_rows = list(csv.DictReader(f))
    assert len(def_rows) == 1
    assert def_rows[0]["defect_type"] == "hole"


def test_morphological_open_2d_and_block_masking() -> None:
    # Isolated 1-pixel spike is erased, while contiguous 5x5 defect block is preserved
    err = torch.zeros((1, 1, 32, 32), dtype=torch.float32)
    err[0, 0, 6, 6] = 10.0  # isolated single-pixel spike
    err[0, 0, 18:23, 18:23] = 5.0  # contiguous 5x5 region
    opened = _morphological_open_2d(err, kernel_size=3)
    assert float(opened[0, 0, 6, 6].item()) == pytest.approx(0.0, abs=1e-6)
    assert float(opened[0, 0, 20, 20].item()) == pytest.approx(5.0, abs=1e-6)

    # Structured grid masking + smooth stain modes across a batch remain bounded and finite
    clean = torch.rand((8, 3, 64, 64), dtype=torch.float32)
    corrupted = _corrupt_batch(clean, denoise_prob=1.0, seed=123)
    assert torch.isfinite(corrupted).all()
    assert not torch.equal(corrupted, clean)
    assert float(corrupted.min().item()) >= float(clean.min().item()) - 1e-6
    assert float(corrupted.max().item()) <= float(clean.max().item()) + 1e-6


def test_loss_floor_early_stopping_and_cli_flag(tmp_path: Path) -> None:
    data_root = _create_synthetic_mvtec(tmp_path)
    args = build_parser().parse_args(
        ["--data-dir", str(data_root), "--loss-floor", "0.01", "--device", "cpu"]
    )
    cfg_cli = PipelineConfig.from_args(**vars(args))
    cfg_cli.validate()
    assert cfg_cli.autoencoder.loss_floor == pytest.approx(0.01)

    bad_cfg = PipelineConfig(
        dataset=DatasetConfig(root_dir=data_root),
        autoencoder=AutoencoderConfig(loss_floor=-0.01),
        device="cpu",
    )
    with pytest.raises(ValueError, match="loss_floor"):
        bad_cfg.validate()

    # Train 25 max epochs with high loss_floor so early stopping triggers at epoch 21 (2 hits >= 20)
    rng = np.random.default_rng(3)
    train_u8 = rng.integers(100, 150, size=(2, 32, 32, 3), dtype=np.uint8)
    device = torch.device("cpu")
    extractor = RawPixelExtractor(
        DatasetConfig(image_size=(32, 32)),
        RawExtractorConfig(),
        device=device,
    )
    ae_cfg = AutoencoderConfig(
        latent_dim=8,
        base_channels=8,
        num_stages=3,
        loss_type="l2",
        epochs=25,
        loss_floor=0.5,
        denoise_prob=0.0,
    )
    model = RawAutoencoderModel(in_channels=3, config=ae_cfg, device=device, batch_size=2, seed=42)
    losses = model.fit(train_u8, extractor)
    assert len(losses) == 21
    assert bool(model.net.calibrated.item()) is True


class _MockRoPE(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.last_hw: tuple[int, int] | None = None

    def forward(self, pixel_values: torch.Tensor) -> tuple[int, int]:
        self.last_hw = (pixel_values.shape[-2], pixel_values.shape[-1])
        return self.last_hw


class _MockDINOv3Embeddings(torch.nn.Module):
    def __init__(self, hidden_size: int = 32, num_registers: int = 4) -> None:
        super().__init__()
        self.patch_embeddings = torch.nn.Conv2d(3, hidden_size, kernel_size=16, stride=16)
        self.rope_embeddings = _MockRoPE()
        self.num_registers = num_registers

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        self.rope_embeddings(pixel_values)
        feats = self.patch_embeddings(pixel_values).flatten(2).transpose(1, 2)
        b, _, d = feats.shape
        cls_and_regs = torch.ones((b, 1 + self.num_registers, d), device=feats.device)
        return torch.cat([cls_and_regs, feats], dim=1)


class _MockDINOv3Model(torch.nn.Module):
    def __init__(self, hidden_size: int = 32, num_registers: int = 4) -> None:
        super().__init__()
        from types import SimpleNamespace

        self.config = SimpleNamespace(hidden_size=hidden_size, num_register_tokens=num_registers)
        self.embeddings = _MockDINOv3Embeddings(
            hidden_size=hidden_size, num_registers=num_registers
        )
        self.layernorm = torch.nn.LayerNorm(hidden_size)

    def forward(
        self, pixel_values: torch.Tensor, output_hidden_states: bool = False
    ) -> object:
        from types import SimpleNamespace

        tokens = self.embeddings(pixel_values)
        normed = self.layernorm(tokens)
        if output_hidden_states:
            return SimpleNamespace(
                last_hidden_state=normed,
                hidden_states=[tokens * (0.5 * i + 1.0) for i in range(5)],
            )
        return SimpleNamespace(last_hidden_state=normed, hidden_states=None)


def test_dinov3_extractor_features_and_autoencoder_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    mock_proc = SimpleNamespace(image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225])

    def _fake_load(self: DINOv3Extractor) -> tuple[_MockDINOv3Model, SimpleNamespace]:
        m = _MockDINOv3Model(hidden_size=32, num_registers=4)
        m.eval()
        m._native_num_registers = 4  # type: ignore[attr-defined]
        self._apply_patch_stride(m)
        self._configure_register_pruning(m)
        return m, mock_proc

    monkeypatch.setattr(DINOv3Extractor, "_load_model", _fake_load)

    ds_cfg = DatasetConfig(image_size=(128, 128), batch_size=2)
    dv3_cfg = DINOv3ExtractorConfig(
        model_name="mock/dinov3-small",
        stride=8,
        layers=(2, 4),
        prune_registers=True,
        mean_centering_alpha=0.5,
        plain_last_hidden_state=False,
    )
    device = torch.device("cpu")
    extractor = DINOv3Extractor(ds_cfg, dv3_cfg, device=device, stride_factor=4)

    # (128 - 16) // 8 + 1 = 15 -> aligned down to multiple of 4 => 12x12 patches
    assert extractor.spatial_shape == (12, 12)
    assert extractor.out_channels == 64  # 32 * 2 layers
    assert extractor.is_unit_range is False

    rng = np.random.default_rng(11)
    imgs = rng.integers(0, 255, size=(2, 128, 128, 3), dtype=np.uint8)
    feats = extractor.extract_batch(imgs)
    assert feats.shape == (2, 64, 12, 12)
    assert feats.dtype == torch.float32
    norms = torch.linalg.vector_norm(feats, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    # Check RoPE received dummy pixel dimensions matching (h_p * patch_size)
    model_obj, _ = extractor._components
    assert model_obj.embeddings.rope_embeddings.last_hw == (12 * 16, 12 * 16)

    # Autoencoder roundtrip with DINOv3 feature maps (use_sigmoid=False)
    ae_cfg = AutoencoderConfig(
        latent_dim=16,
        base_channels=16,
        num_stages=2,
        loss_type="l2",
        epochs=2,
        denoise_prob=0.5,
    )
    ae = RawAutoencoderModel(
        in_channels=extractor.out_channels,
        config=ae_cfg,
        device=device,
        batch_size=2,
        use_sigmoid=extractor.is_unit_range,
    )
    losses = ae.fit(imgs, extractor)
    assert len(losses) == 2
    scores, amaps, recons = ae.predict_batch(imgs, extractor, target_hw=(128, 128))
    assert scores.shape == (2,)
    assert amaps.shape == (2, 128, 128)
    assert recons.shape == (2, 128, 128, 3) and recons.dtype == np.uint8


def test_dinov3_cli_and_config_validation(tmp_path: Path) -> None:
    data_root = _create_synthetic_mvtec(tmp_path)
    args = build_parser().parse_args(
        [
            "--data-dir",
            str(data_root),
            "--extractor",
            "dinov3",
            "--image-size",
            "256",
            "256",
            "--num-stages",
            "3",
            "--dinov3-stride",
            "14",
            "--dinov3-layers",
            "6",
            "12",
            "--dinov3-prune-registers",
            "--dinov3-mean-center-alpha",
            "0.5",
            "--device",
            "cpu",
        ]
    )
    cfg = PipelineConfig.from_args(**vars(args))
    cfg.validate()
    assert cfg.extractor_name == "dinov3"
    assert cfg.extractors.dinov3.stride == 14
    assert cfg.extractors.dinov3.layers == (6, 12)
    assert cfg.extractors.dinov3.prune_registers is True
    assert cfg.extractors.dinov3.mean_centering_alpha == pytest.approx(0.5)

    # Grayscale rejected for DINOv3
    gray_cfg = PipelineConfig(
        dataset=DatasetConfig(root_dir=data_root, grayscale=True, image_size=(256, 256)),
        extractor_name="dinov3",
        autoencoder=AutoencoderConfig(num_stages=3),
        device="cpu",
    )
    with pytest.raises(ValueError, match="RGB"):
        gray_cfg.validate()

    # Too many AE stages for DINOv3 patch grid rejected
    deep_cfg = PipelineConfig(
        dataset=DatasetConfig(root_dir=data_root, image_size=(256, 256)),
        extractor_name="dinov3",
        autoencoder=AutoencoderConfig(num_stages=4),
        device="cpu",
    )
    with pytest.raises(ValueError, match="patch grid"):
        deep_cfg.validate()


def test_wta_sparsity_spatial_and_lifetime_exactness() -> None:
    torch.manual_seed(0)
    b, ch, hb, wb = 4, 8, 16, 16
    # Strictly distinct positive activations per slot to verify exact winner counts
    z = (torch.rand((b, ch, hb, wb), dtype=torch.float32) + 0.1).requires_grad_(True)
    wta = WTASparsity2d(num_channels=ch, spatial_window=4, lifetime_sparsity=0.25)
    wta.train()

    out = wta(z)
    assert out.shape == z.shape

    # Each 4x4 window must contain at most 1 non-zero winner
    blocks = out.unfold(2, 4, 4).unfold(3, 4, 4)  # Shape: (B, C, 4, 4, 4, 4)
    per_block_nz = (blocks > 0.0).sum(dim=(-1, -2))
    assert int(per_block_nz.max().item()) <= 1

    # Lifetime sparsity across N_slots = 4 * 4 * 4 = 64 -> k = ceil(64 * 0.25) = 16 per channel
    per_channel_nz = (out > 0.0).sum(dim=(0, 2, 3))
    assert torch.all(per_channel_nz == 16)
    assert bool(wta.threshold_initialized.item()) is True
    assert bool((wta.running_threshold > 0.0).all().item())

    # Verify gradients flow exclusively through active winners
    out.sum().backward()
    assert z.grad is not None
    assert torch.isfinite(z.grad).all()
    inactive = out.detach() == 0.0
    assert torch.all(z.grad[inactive] == 0.0)


def test_wta_eval_batch_size_independence() -> None:
    torch.manual_seed(3)
    net = WTAConvAutoencoder(
        in_channels=3,
        base_channels=8,
        latent_dim=16,
        num_stages=3,
        spatial_window=4,
        lifetime_sparsity=0.25,
    )
    x = torch.rand((4, 3, 64, 64), dtype=torch.float32)
    net.train()
    _ = net(x)
    assert bool(net.wta.threshold_initialized.item()) is True

    net.eval()
    with torch.inference_mode():
        out_single = net(x[:1])
        out_batch = net(x)
    assert out_single.shape == (1, 3, 64, 64)
    assert torch.allclose(out_single, out_batch[:1], atol=1e-6)


def test_wta_ae_pipeline_checkpoint_and_dcae_alias(tmp_path: Path) -> None:
    data_root = _create_synthetic_mvtec(tmp_path / "data")
    out_base = tmp_path / "results"

    cfg = PipelineConfig(
        dataset=DatasetConfig(root_dir=data_root, image_size=(64, 64), batch_size=2, num_workers=1),
        model_name="wta_ae",
        autoencoder=AutoencoderConfig(
            latent_dim=16,
            base_channels=8,
            num_stages=3,
            loss_type="l2",
            epochs=2,
            gaussian_sigma=1.0,
        ),
        wta=WTAConfig(spatial_window=2, lifetime_sparsity=0.25, eval_threshold_scale=0.8),
        output=OutputConfig(
            base_dir=out_base,
            experiment_name="wta_smoke",
            save_visualizations=False,
        ),
        device="cpu",
    )
    payload = run_pipeline(cfg)
    ckpt_path = out_base / "wta_smoke" / "weights" / "model.pt"
    assert ckpt_path.is_file()

    saved = json.loads((out_base / "wta_smoke" / "metrics.json").read_text(encoding="utf-8"))
    assert saved["hyperparams"]["model"] == "wta_ae"
    assert saved["hyperparams"]["wta_spatial_window"] == 2
    assert saved["hyperparams"]["wta_lifetime_sparsity"] == pytest.approx(0.25)

    reload_cfg = PipelineConfig(
        dataset=cfg.dataset,
        model_name="wta_ae",
        autoencoder=AutoencoderConfig(
            latent_dim=16,
            base_channels=8,
            num_stages=3,
            loss_type="l2",
            epochs=2,
            gaussian_sigma=1.0,
            load_weights=ckpt_path,
        ),
        wta=cfg.wta,
        output=OutputConfig(
            base_dir=out_base,
            experiment_name="wta_smoke_reload",
            save_visualizations=False,
        ),
        device="cpu",
    )
    reloaded_payload = run_pipeline(reload_cfg)
    assert reloaded_payload["metrics"]["image_auroc"] == pytest.approx(
        payload["metrics"]["image_auroc"]
    )

    reloaded_model = WTAAutoencoderModel(
        in_channels=3,
        config=reload_cfg.autoencoder,
        device=torch.device("cpu"),
        wta_config=cfg.wta,
        batch_size=2,
    )
    reloaded_model.load(ckpt_path)
    assert bool(reloaded_model.net.wta.threshold_initialized.item()) is True

    # Backward-compatible 'autoencoder' alias resolves cleanly to DCAE RawAutoencoderModel
    alias_cfg = PipelineConfig(
        dataset=cfg.dataset,
        model_name="autoencoder",
        autoencoder=AutoencoderConfig(latent_dim=16, base_channels=8, num_stages=3, epochs=1),
        device="cpu",
    )
    alias_cfg.validate()
    alias_model = get_model(alias_cfg, in_channels=3, device=torch.device("cpu"))
    assert type(alias_model) is RawAutoencoderModel


def test_cosine_loss_error_map_and_feature_space_guards(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Identical tensors -> cosine distance 0.0
    a = torch.tensor([[[[1.0, 0.0], [0.0, 3.0]], [[0.0, 2.0], [4.0, 0.0]]]])
    assert float(_cosine_loss(a, a).item()) == pytest.approx(0.0, abs=1e-6)
    err_same = _compute_raw_error_map(a, a, "cosine")
    assert err_same.shape == (1, 1, 2, 2)
    assert torch.allclose(err_same, torch.zeros_like(err_same), atol=1e-6)

    # Orthogonal tensors -> cosine distance 1.0
    orth_a = torch.tensor([[[[1.0]], [[0.0]]]])
    orth_b = torch.tensor([[[[0.0]], [[1.0]]]])
    assert float(_cosine_loss(orth_a, orth_b).item()) == pytest.approx(1.0, abs=1e-6)
    assert float(_compute_raw_error_map(orth_a, orth_b, "cosine").item()) == pytest.approx(
        1.0, abs=1e-6
    )

    # Opposite tensors -> cosine distance 2.0
    assert float(_cosine_loss(orth_a, -orth_a).item()) == pytest.approx(2.0, abs=1e-6)

    # bfloat16 finiteness including all-zero tensors
    zeros_bf16 = torch.zeros((2, 16, 8, 8), dtype=torch.bfloat16)
    rand_bf16 = torch.randn((2, 16, 8, 8), dtype=torch.bfloat16)
    assert torch.isfinite(_cosine_loss(zeros_bf16, zeros_bf16))
    assert torch.isfinite(_cosine_loss(rand_bf16, rand_bf16))
    assert torch.isfinite(_compute_raw_error_map(zeros_bf16, rand_bf16, "cosine")).all()

    # texture_damping must be ignored when use_sigmoid=False (feature space)
    device = torch.device("cpu")
    feat_x = torch.randn((2, 12, 16, 16), dtype=torch.float32)
    cfg_damped = AutoencoderConfig(
        latent_dim=8,
        base_channels=8,
        num_stages=2,
        loss_type="cosine",
        texture_damping=5.0,
        gaussian_sigma=0.0,
        guided_filter_radius=0,
    )
    cfg_undamped = AutoencoderConfig(
        latent_dim=8,
        base_channels=8,
        num_stages=2,
        loss_type="cosine",
        texture_damping=0.0,
        gaussian_sigma=0.0,
        guided_filter_radius=0,
    )
    m_damped = RawAutoencoderModel(12, cfg_damped, device=device, use_sigmoid=False)
    m_undamped = RawAutoencoderModel(12, cfg_undamped, device=device, use_sigmoid=False)
    m_undamped.net.load_state_dict(m_damped.net.state_dict())
    m_damped.net.eval()
    m_undamped.net.eval()
    with torch.inference_mode():
        _, em_damped = m_damped._score_batch_tensor(feat_x, target_hw=None, apply_calibration=False)
        _, em_undamped = m_undamped._score_batch_tensor(
            feat_x, target_hw=None, apply_calibration=False
        )
    assert torch.allclose(em_damped, em_undamped, atol=1e-6)

    # Guard warning when loss_floor >= 1/C for feature-space L2
    rng = np.random.default_rng(7)
    raw_u8 = rng.integers(0, 255, size=(2, 32, 32, 3), dtype=np.uint8)
    ext = RawPixelExtractor(DatasetConfig(image_size=(32, 32)), RawExtractorConfig(), device)
    warn_cfg = AutoencoderConfig(
        latent_dim=8,
        base_channels=8,
        num_stages=2,
        loss_type="l2",
        epochs=1,
        loss_floor=0.5,
        guided_filter_radius=0,
    )
    warn_model = RawAutoencoderModel(64, warn_cfg, device=device, batch_size=2, use_sigmoid=False)
    # Use a 64-channel dummy extractor that caches? Or direct fit with 3 channels and loss_floor=0.5
    warn_model_3 = RawAutoencoderModel(3, warn_cfg, device=device, batch_size=2, use_sigmoid=False)
    warn_model_3.fit(raw_u8, ext)
    captured = capsys.readouterr().out
    assert "loss_floor=" in captured and "1/C" in captured
    _ = warn_model


def test_guided_filter_edge_preservation_and_cli(tmp_path: Path) -> None:
    # Step edge in guide image (left=0.0, right=1.0) paired with matching step in src + spike
    guide = torch.zeros((1, 3, 64, 64), dtype=torch.float32)
    guide[:, :, :, 32:] = 1.0
    src = torch.zeros((1, 1, 64, 64), dtype=torch.float32)
    src[:, :, :, 32:] = 1.0

    # Zero radius is an exact identity no-op
    assert torch.equal(_guided_filter_2d(guide, src, radius=0, eps=0.01), src)

    # Guided filter preserves the step transition better than unconstrained box blur
    filtered = _guided_filter_2d(guide, src, radius=4, eps=1e-3)
    unconstrained = torch.nn.functional.avg_pool2d(src, kernel_size=9, stride=1, padding=4)
    assert filtered.shape == src.shape
    assert torch.isfinite(filtered).all()
    leakage_gf = float(filtered[:, :, :, :32].max().item())
    leakage_box = float(unconstrained[:, :, :, :32].max().item())
    assert leakage_gf < leakage_box

    # Grayscale + mismatched guide spatial resolution
    gray_guide = torch.rand((2, 1, 32, 32), dtype=torch.float32)
    src_up = torch.rand((2, 1, 64, 64), dtype=torch.float32)
    out_gray = _guided_filter_2d(gray_guide, src_up, radius=4, eps=0.01)
    assert out_gray.shape == (2, 1, 64, 64)
    assert torch.isfinite(out_gray).all() and float(out_gray.min().item()) >= 0.0

    # subsample=2 fast path triggered on >=512x512 inputs
    big_guide = torch.rand((1, 3, 512, 512), dtype=torch.float32)
    big_src = torch.rand((1, 1, 512, 512), dtype=torch.float32)
    out_big = _guided_filter_2d(big_guide, big_src, radius=8, eps=0.01)
    assert out_big.shape == (1, 1, 512, 512)
    assert torch.isfinite(out_big).all()

    # CLI flags and validation
    data_root = _create_synthetic_mvtec(tmp_path)
    args = build_parser().parse_args(
        [
            "--data-dir",
            str(data_root),
            "--loss",
            "cosine",
            "--guided-filter-radius",
            "6",
            "--guided-filter-eps",
            "0.02",
            "--device",
            "cpu",
        ]
    )
    cfg = PipelineConfig.from_args(**vars(args))
    cfg.validate()
    assert cfg.autoencoder.loss_type == "cosine"
    assert cfg.autoencoder.guided_filter_radius == 6
    assert cfg.autoencoder.guided_filter_eps == pytest.approx(0.02)

    for bad_ae in (
        AutoencoderConfig(guided_filter_radius=-1),
        AutoencoderConfig(guided_filter_eps=0.0),
    ):
        with pytest.raises(ValueError):
            PipelineConfig(
                dataset=DatasetConfig(root_dir=data_root),
                autoencoder=bad_ae,
                device="cpu",
            ).validate()


def test_dinov3_feature_caching_and_fullres_calibration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    mock_proc = SimpleNamespace(image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225])
    forward_calls = {"samples": 0}

    def _fake_load(self: DINOv3Extractor) -> tuple[_MockDINOv3Model, SimpleNamespace]:
        m = _MockDINOv3Model(hidden_size=16, num_registers=2)
        m.eval()
        m._native_num_registers = 2  # type: ignore[attr-defined]
        orig_forward = m.forward

        def _counting_forward(
            pixel_values: torch.Tensor, output_hidden_states: bool = False
        ) -> object:
            forward_calls["samples"] += int(pixel_values.shape[0])
            return orig_forward(pixel_values, output_hidden_states=output_hidden_states)

        m.forward = _counting_forward  # type: ignore[method-assign]
        self._apply_patch_stride(m)
        self._configure_register_pruning(m)
        return m, mock_proc

    monkeypatch.setattr(DINOv3Extractor, "_load_model", _fake_load)

    device = torch.device("cpu")
    raw_ext = RawPixelExtractor(DatasetConfig(image_size=(64, 64)), RawExtractorConfig(), device)
    assert raw_ext.cache_features_for_training is False

    ds_cfg = DatasetConfig(image_size=(128, 128), batch_size=2)
    dv3_cfg = DINOv3ExtractorConfig(model_name="mock/dinov3-cache", stride=16)
    extractor = DINOv3Extractor(ds_cfg, dv3_cfg, device=device, stride_factor=2)
    assert extractor.cache_features_for_training is True

    rng = np.random.default_rng(19)
    imgs = rng.integers(0, 255, size=(4, 128, 128, 3), dtype=np.uint8)

    ae_cfg = AutoencoderConfig(
        latent_dim=8,
        base_channels=8,
        num_stages=2,
        loss_type="cosine",
        epochs=4,
        gaussian_sigma=2.0,
        guided_filter_radius=4,
        loss_floor=0.0,
    )
    ae = RawAutoencoderModel(
        in_channels=extractor.out_channels,
        config=ae_cfg,
        device=device,
        batch_size=2,
        use_sigmoid=extractor.is_unit_range,
    )

    recorded_calib_calls: list[tuple[tuple[int, int] | None, tuple[int, ...] | None]] = []
    orig_score_fn = ae._score_batch_tensor

    def _spy_score(
        x: torch.Tensor,
        target_hw: tuple[int, int] | None,
        apply_calibration: bool = True,
        guide_rgb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not apply_calibration:
            recorded_calib_calls.append(
                (target_hw, tuple(guide_rgb.shape) if guide_rgb is not None else None)
            )
        return orig_score_fn(
            x, target_hw=target_hw, apply_calibration=apply_calibration, guide_rgb=guide_rgb
        )

    monkeypatch.setattr(ae, "_score_batch_tensor", _spy_score)

    losses = ae.fit(imgs, extractor)
    assert len(losses) == 4
    # Despite 4 epochs + calibration, the frozen ViT processed each of the 4 images only ONCE
    assert forward_calls["samples"] == 4
    # Calibration executed at full pixel resolution (128, 128) with matching RGB guidance
    assert len(recorded_calib_calls) == 2
    assert all(
        thw == (128, 128) and gshape == (2, 3, 128, 128)
        for thw, gshape in recorded_calib_calls
    )


def test_wta_density_diagnostics_and_results_extractor_column(tmp_path: Path) -> None:
    # 1) Exact density tracking on WTASparsity2d and non-persistent state_dict
    torch.manual_seed(0)
    wta = WTASparsity2d(num_channels=4, spatial_window=4, lifetime_sparsity=0.25)
    assert "train_density" not in " ".join(wta.state_dict().keys())

    z = torch.rand((2, 4, 16, 16), dtype=torch.float32) + 0.1
    wta.train()
    out_train = wta(z)
    # 4x4 window -> 16 slots, 2*4*4 = 32 slots/ch, k=8 -> 8*4 / (2*4*16*16) = 32/2048 = 1/64
    expected_train = float((out_train > 0.0).float().mean().item())
    wta.eval()
    with torch.inference_mode():
        out_eval = wta(z)
    expected_eval = float((out_eval > 0.0).float().mean().item())

    stats = wta.get_density_stats()
    assert stats["train_active_density"] == pytest.approx(expected_train, abs=1e-6)
    assert stats["eval_active_density"] == pytest.approx(expected_eval, abs=1e-6)
    assert stats["threshold_mean"] > 0.0

    # 2) End-to-end wta_ae run writes wta_diagnostics + extractor into metrics.json
    data_root = _create_synthetic_mvtec(tmp_path / "data")
    res_dir = tmp_path / "results"
    cfg = PipelineConfig(
        dataset=DatasetConfig(root_dir=data_root, image_size=(64, 64), batch_size=2, num_workers=1),
        model_name="wta_ae",
        autoencoder=AutoencoderConfig(
            latent_dim=16,
            base_channels=8,
            num_stages=3,
            loss_type="l2",
            epochs=2,
            gaussian_sigma=1.0,
        ),
        wta=WTAConfig(spatial_window=2, lifetime_sparsity=0.25, eval_threshold_scale=0.8),
        output=OutputConfig(
            base_dir=res_dir,
            experiment_name="carpet_wta_ae_fullres_l2_s3_c8_z16",
            save_visualizations=False,
        ),
        device="cpu",
    )
    run_pipeline(cfg)

    saved = json.loads(
        (res_dir / "carpet_wta_ae_fullres_l2_s3_c8_z16" / "metrics.json").read_text(
            encoding="utf-8"
        )
    )
    assert saved["extractor"] == "raw"
    assert "wta_diagnostics" in saved
    assert 0.0 < saved["wta_diagnostics"]["train_active_density"] < 1.0
    assert 0.0 < saved["wta_diagnostics"]["eval_active_density"] < 1.0

    # Add an incomplete dinov3 folder to test extractor inference + Ext leaderboard column
    (res_dir / "carpet_dinov3_cosine_s3_c128_z64").mkdir(parents=True)
    _, records, _ = scan_results(res_dir, include_incomplete=True)
    by_name = {r.experiment_name: r for r in records}
    wta_rec = by_name["carpet_wta_ae_fullres_l2_s3_c8_z16"]
    assert wta_rec.extractor == "raw"
    assert wta_rec.wta_train_density == pytest.approx(
        saved["wta_diagnostics"]["train_active_density"]
    )
    assert wta_rec.wta_eval_density == pytest.approx(
        saved["wta_diagnostics"]["eval_active_density"]
    )
    dino_rec = by_name["carpet_dinov3_cosine_s3_c128_z64"]
    assert dino_rec.extractor == "dinov3"
    assert dino_rec.loss_type == "cosine"

    table = format_leaderboard_table(records)
    assert "Ext" in table
    assert "raw" in table and "dinov3" in table

    with (res_dir / "all_experiments_metrics.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert "extractor" in rows[0]
    assert "wta_train_density" in rows[0]
    assert "wta_eval_density" in rows[0]


def test_dinov3_load_model_survives_broken_auto_image_processor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import ModuleType

    mock_model = _MockDINOv3Model(hidden_size=16, num_registers=2)

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(_name: str) -> _MockDINOv3Model:
            return mock_model

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoModel = _FakeAutoModel  # type: ignore[attr-defined]

    def _broken_getattr(name: str) -> object:
        if name == "AutoImageProcessor":
            raise ModuleNotFoundError(
                "Could not import module 'AutoImageProcessor' (operator torchvision::nms)"
            )
        raise AttributeError(name)

    fake_transformers.__getattr__ = _broken_getattr  # type: ignore[method-assign]
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    ds_cfg = DatasetConfig(image_size=(64, 64), batch_size=2)
    dv3_cfg = DINOv3ExtractorConfig(model_name="mock/dinov3-fallback", stride=16)
    extractor = DINOv3Extractor(ds_cfg, dv3_cfg, device=torch.device("cpu"), stride_factor=2)
    loaded_model, loaded_proc = extractor._load_model()
    assert loaded_model is mock_model
    assert loaded_proc is None


def test_l1_grad_loss_luminance_edges_and_l1_unchanged() -> None:
    torch.manual_seed(21)
    x = torch.rand((2, 3, 32, 32), dtype=torch.float32)
    assert float(_l1_grad_loss(x, x).item()) == pytest.approx(0.0, abs=1e-6)

    # bfloat16 finiteness
    bf_a = torch.rand((2, 3, 32, 32), dtype=torch.bfloat16)
    bf_b = torch.rand((2, 3, 32, 32), dtype=torch.bfloat16)
    assert torch.isfinite(_l1_grad_loss(bf_a, bf_b))
    grad_bf_err = _compute_raw_error_map(bf_a, bf_b, "l1_grad")
    assert grad_bf_err.dtype == torch.float32
    assert torch.isfinite(grad_bf_err).all()

    # Low-contrast structural scratch: small RGB amplitude but sharp edge discontinuity
    bg = torch.full((1, 3, 64, 64), 0.5, dtype=torch.float32)
    orig = bg.clone()
    orig[:, :, 31:33, 16:48] = 0.58
    l1_only = _compute_raw_error_map(bg, orig, "l1")
    l1_expected = (orig.float() - bg.float()).abs().mean(dim=1, keepdim=True)
    assert torch.allclose(l1_only, l1_expected, atol=1e-7)

    l1_grad_err = _compute_raw_error_map(bg, orig, "l1_grad", grad_weight=2.0)
    assert l1_grad_err.shape == (1, 1, 64, 64)
    edge_peak = float(l1_grad_err[:, :, 29:35, 16:48].max().item())
    bg_corner = float(l1_grad_err[:, :, :10, :10].mean().item())
    assert edge_peak > 0.04
    assert bg_corner == pytest.approx(0.0, abs=1e-6)
    # Directional gradient halo detects adjacent boundary pixels where L1 is zero
    assert float(l1_grad_err[:, :, 30, 24].item()) > 0.01
    assert float(l1_only[:, :, 30, 24].item()) == pytest.approx(0.0, abs=1e-6)

    # Edge-orientation flip (same pixel values histogram, inverted gradient sign)
    step_a = torch.full((1, 3, 32, 32), 0.45, dtype=torch.float32)
    step_a[:, :, :, 16:] = 0.55
    step_b = torch.full((1, 3, 32, 32), 0.55, dtype=torch.float32)
    step_b[:, :, :, 16:] = 0.45
    assert float(_l1_grad_loss(step_a, step_b, grad_weight=2.0).item()) > float(
        torch.nn.functional.l1_loss(step_a, step_b).item() * 0.35
    )


def test_riad_disjoint_masks_exact_partition_and_non_divisible_shapes() -> None:
    device = torch.device("cpu")
    for h, w in ((64, 64), (67, 71)):
        for patch_size in (8, 16):
            for num_masks in (3, 4, 9):
                for shift in ((0, 0), (3, 5)):
                    masks = _build_riad_disjoint_masks(
                        h,
                        w,
                        patch_size=patch_size,
                        num_masks=num_masks,
                        device=device,
                        shift_hw=shift,
                    )
                    assert masks.shape == (num_masks, 1, h, w)
                    assert masks.dtype == torch.float32
                    unique_vals = torch.unique(masks)
                    assert all(float(v) in (0.0, 1.0) for v in unique_vals)
                    assert torch.all(masks.sum(dim=0) == 1.0)

    # M=4 strided tiling guarantees all 4 cardinal neighbors of masked cell are unmasked
    masks_4 = _build_riad_disjoint_masks(
        64, 64, patch_size=8, num_masks=4, device=device, shift_hw=(0, 0)
    )
    for m_idx in range(4):
        cell_grid = masks_4[m_idx, 0, ::8, ::8]  # Shape: (8, 8) coarse cells
        for r in range(1, 7):
            for c in range(1, 7):
                if float(cell_grid[r, c].item()) == 1.0:
                    assert float(cell_grid[r - 1, c].item()) == 0.0
                    assert float(cell_grid[r + 1, c].item()) == 0.0
                    assert float(cell_grid[r, c - 1].item()) == 0.0
                    assert float(cell_grid[r, c + 1].item()) == 0.0


def test_riad_cannot_copy_input_defect_and_e2e_pipeline(tmp_path: Path) -> None:
    class _IdentityNet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.use_sigmoid = True
            self.register_buffer("calibrated", torch.zeros(1, dtype=torch.bool))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    device = torch.device("cpu")
    riad_cfg = AutoencoderConfig(
        latent_dim=8,
        base_channels=8,
        num_stages=2,
        loss_type="l1_grad",
        grad_loss_weight=2.0,
        riad_patch_sizes=(16,),
        riad_num_masks=4,
    )
    id_model = RawAutoencoderModel(3, riad_cfg, device=device, batch_size=1)
    id_model.net = _IdentityNet()

    x = torch.full((1, 3, 64, 64), 0.2, dtype=torch.float32)
    x[:, :, 16:32, 16:32] = 0.95
    expected_fill = x.mean(dim=(2, 3), keepdim=True).expand(1, 3, 16, 16)
    with torch.inference_mode():
        recon, err = id_model._forward_riad_eval(x)
    assert torch.allclose(recon[:, :, 16:32, 16:32], expected_fill, atol=1e-6)
    assert float(err[:, :, 16:32, 16:32].mean().item()) > 0.3

    # CLI flags and validation
    data_root = _create_synthetic_mvtec(tmp_path / "data")
    args = build_parser().parse_args(
        [
            "--data-dir",
            str(data_root),
            "--loss",
            "l1_grad",
            "--grad-loss-weight",
            "2.5",
            "--riad-patch-sizes",
            "8",
            "16",
            "--riad-num-masks",
            "4",
            "--device",
            "cpu",
        ]
    )
    cfg_cli = PipelineConfig.from_args(**vars(args))
    cfg_cli.validate()
    assert cfg_cli.autoencoder.loss_type == "l1_grad"
    assert cfg_cli.autoencoder.grad_loss_weight == pytest.approx(2.5)
    assert cfg_cli.autoencoder.riad_patch_sizes == (8, 16)
    assert cfg_cli.autoencoder.riad_num_masks == 4

    for bad_ae in (
        AutoencoderConfig(grad_loss_weight=-0.1),
        AutoencoderConfig(riad_num_masks=1),
        AutoencoderConfig(riad_patch_sizes=(1,)),
    ):
        with pytest.raises(ValueError):
            PipelineConfig(
                dataset=DatasetConfig(root_dir=data_root),
                autoencoder=bad_ae,
                device="cpu",
            ).validate()

    with pytest.raises(ValueError, match="extractor='raw'"):
        PipelineConfig(
            dataset=DatasetConfig(root_dir=data_root, image_size=(256, 256)),
            extractor_name="dinov3",
            autoencoder=AutoencoderConfig(num_stages=3, riad_patch_sizes=(8,)),
            device="cpu",
        ).validate()

    # Deterministic _riad_corrupt_batch
    corrupt_a = _riad_corrupt_batch(x, (16,), num_masks=4, prob=1.0, seed=99)
    corrupt_b = _riad_corrupt_batch(x, (16,), num_masks=4, prob=1.0, seed=99)
    assert torch.equal(corrupt_a, corrupt_b)

    # End-to-end smoke run with l1_grad + multi-scale RIAD
    out_base = tmp_path / "results"
    exp_name = "carpet_dcae_fullres_l1_grad_s3_c8_z16_ep4_drop0.0_gfr4_riad8-16"
    e2e_cfg = PipelineConfig(
        dataset=DatasetConfig(root_dir=data_root, image_size=(64, 64), batch_size=2, num_workers=1),
        model_name="dcae",
        autoencoder=AutoencoderConfig(
            latent_dim=16,
            base_channels=8,
            num_stages=3,
            loss_type="l1_grad",
            grad_loss_weight=2.0,
            epochs=4,
            gaussian_sigma=1.0,
            spatial_dropout=0.0,
            denoise_prob=1.0,
            texture_damping=0.0,
            guided_filter_radius=4,
            riad_patch_sizes=(8, 16),
            riad_num_masks=4,
        ),
        output=OutputConfig(
            base_dir=out_base,
            experiment_name=exp_name,
            save_visualizations=False,
        ),
        device="cpu",
    )
    payload = run_pipeline(e2e_cfg)
    losses = payload["epoch_losses"]
    assert len(losses) == 4
    assert losses[-1] < losses[0]
    assert payload["calibration"]["calibrated"] is True

    saved = json.loads((out_base / exp_name / "metrics.json").read_text(encoding="utf-8"))
    assert saved["hyperparams"]["loss_type"] == "l1_grad"
    assert saved["hyperparams"]["grad_loss_weight"] == pytest.approx(2.0)
    assert saved["hyperparams"]["riad_patch_sizes"] == [8, 16]
    assert saved["hyperparams"]["riad_num_masks"] == 4

    parsed = parse_experiment_name_hyperparams(exp_name)
    assert parsed["loss_type"] == "l1_grad"
    assert parsed["riad_patch_sizes"] == "8-16"

    _, records, _ = scan_results(out_base)
    assert len(records) == 1
    assert records[0].loss_type == "l1_grad"
    assert records[0].grad_loss_weight == pytest.approx(2.0)
    assert records[0].riad_patch_sizes == "8-16"


def test_resolve_amp_settings_by_gpu_capability(monkeypatch: pytest.MonkeyPatch) -> None:
    # CPU or disabled AMP always uses float32
    assert _resolve_amp_settings(True, torch.device("cpu")) == (False, torch.float32)
    assert _resolve_amp_settings(False, torch.device("cuda", 0)) == (False, torch.float32)

    # Ampere/Hopper (sm_80+) with native bf16 selects bfloat16
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (8, 0))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)
    assert _resolve_amp_settings(True, torch.device("cuda", 0)) == (True, torch.bfloat16)

    # Turing/Volta (sm_75) without native bf16 selects float16 even if emulated bf16 is True
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (7, 5))
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda including_emulation=True: including_emulation,
    )
    assert _resolve_amp_settings(True, torch.device("cuda", 0)) == (True, torch.float16)

    # Pascal (sm_61) disables AMP cleanly
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (6, 1))
    assert _resolve_amp_settings(True, torch.device("cuda", 0)) == (False, torch.float32)


def test_peak_channel_l1_boosts_hue_swap_over_mean_l1() -> None:
    # 1-channel hue difference: mean=0.10, max=0.30 -> 50/50 blend gives 0.20 (2x boost)
    x_hue = torch.zeros((1, 3, 8, 8), dtype=torch.float32)
    x_hat_hue = torch.zeros((1, 3, 8, 8), dtype=torch.float32)
    x_hat_hue[:, 2, :, :] = 0.30

    err_mean_only = _compute_raw_error_map(x_hat_hue, x_hue, "l1")
    err_peak_blend = _compute_raw_error_map(x_hat_hue, x_hue, "l1", channel_max_weight=0.5)
    assert float(err_mean_only.mean().item()) == pytest.approx(0.10, abs=1e-6)
    assert float(err_peak_blend.mean().item()) == pytest.approx(0.20, abs=1e-6)

    # Achromatic white glare (equal across RGB): peak blend equals channel-mean (0.60)
    x_glare = torch.zeros((1, 3, 8, 8), dtype=torch.float32)
    x_hat_glare = torch.full((1, 3, 8, 8), 0.60, dtype=torch.float32)
    assert float(
        _compute_raw_error_map(x_hat_glare, x_glare, "l1", channel_max_weight=0.5).mean().item()
    ) == pytest.approx(0.60, abs=1e-6)

    # Grayscale (1-channel) tensors are unaffected by channel_max_weight
    x_gray = torch.zeros((1, 1, 8, 8), dtype=torch.float32)
    x_hat_gray = torch.full((1, 1, 8, 8), 0.25, dtype=torch.float32)
    assert float(
        _compute_raw_error_map(x_hat_gray, x_gray, "l1", channel_max_weight=0.5).mean().item()
    ) == pytest.approx(0.25, abs=1e-6)


def test_spatial_calibration_64x64_suppresses_local_high_variance_glare() -> None:
    class _FixedReconNet(torch.nn.Module):
        def __init__(self, spatial_size: int) -> None:
            super().__init__()
            self.use_sigmoid = True
            self.register_buffer("err_mean", torch.zeros(1, dtype=torch.float32))
            self.register_buffer("err_std", torch.ones(1, dtype=torch.float32))
            self.register_buffer("err_p99", torch.zeros(1, dtype=torch.float32))
            self.register_buffer("calibrated", torch.zeros(1, dtype=torch.bool))
            self.register_buffer(
                "normal_mu_map",
                torch.zeros((1, 1, spatial_size, spatial_size), dtype=torch.float32),
            )
            self.register_buffer(
                "normal_std_map",
                torch.ones((1, 1, spatial_size, spatial_size), dtype=torch.float32),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Reconstruct zeros so error amplitude directly equals input pixel values
            return torch.zeros_like(x)

    device = torch.device("cpu")
    n_train = 8
    # Train split: top-left quadrant has high glare variance across images (0.0 .. 0.30),
    # bottom-right quadrant (smooth cable jacket) is tightly constant (~0.01)
    train_u8 = np.full((n_train, 64, 64, 3), 3, dtype=np.uint8)
    glare_vals = np.linspace(0, 80, n_train, dtype=np.uint8)
    for i, v in enumerate(glare_vals):
        train_u8[i, :16, :16, :] = v

    ext = RawPixelExtractor(DatasetConfig(image_size=(64, 64)), RawExtractorConfig(), device)

    # New settings: 64x64 grid, 85/15 spatial/global blend, z_shift=0.5
    cfg_new = AutoencoderConfig(
        latent_dim=8,
        base_channels=8,
        num_stages=2,
        loss_type="l1",
        l1_channel_max_weight=0.5,
        calib_spatial_size=64,
        calib_spatial_weight=0.85,
        calib_z_shift=0.5,
        texture_damping=0.0,
        gaussian_sigma=0.0,
        guided_filter_radius=0,
    )
    m_new = RawAutoencoderModel(3, cfg_new, device=device, batch_size=4)
    m_new.net = _FixedReconNet(spatial_size=64)
    m_new.calibrate(train_u8, ext)

    # Probe tensor: moderate error (0.055) on smooth jacket vs large glare error (0.28) in top-left
    probe = torch.zeros((1, 3, 64, 64), dtype=torch.float32)
    probe[:, :, 48:, 48:] = 0.055
    probe[:, :, :16, :16] = 0.28
    with torch.inference_mode():
        _, score_new = m_new._score_batch_tensor(probe, target_hw=(64, 64), apply_calibration=True)
    smooth_new = float(score_new[0, 0, 52:60, 52:60].mean().item())
    glare_new = float(score_new[0, 0, 4:12, 4:12].mean().item())
    assert smooth_new > glare_new

    # Legacy settings (50/50 blend, z_shift=1.5) allow global std to dilute the smooth jacket
    cfg_old = AutoencoderConfig(
        latent_dim=8,
        base_channels=8,
        num_stages=2,
        loss_type="l1",
        l1_channel_max_weight=0.0,
        calib_spatial_size=16,
        calib_spatial_weight=0.5,
        calib_z_shift=1.5,
        texture_damping=0.0,
        gaussian_sigma=0.0,
        guided_filter_radius=0,
    )
    m_old = RawAutoencoderModel(3, cfg_old, device=device, batch_size=4)
    m_old.net = _FixedReconNet(spatial_size=16)
    m_old.calibrate(train_u8, ext)
    with torch.inference_mode():
        _, score_old = m_old._score_batch_tensor(probe, target_hw=(64, 64), apply_calibration=True)
    smooth_old = float(score_old[0, 0, 52:60, 52:60].mean().item())
    glare_old = float(score_old[0, 0, 4:12, 4:12].mean().item())
    assert glare_old >= smooth_old


def test_legacy_16x16_checkpoint_loads_and_recalibrates(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_root = _create_synthetic_mvtec(tmp_path / "data")
    out_base = tmp_path / "results"

    # Train and save a checkpoint with 16x16 calibration buffers and legacy scoring settings
    train_cfg = PipelineConfig(
        dataset=DatasetConfig(root_dir=data_root, image_size=(64, 64), batch_size=2, num_workers=1),
        autoencoder=AutoencoderConfig(
            latent_dim=16,
            base_channels=8,
            num_stages=3,
            loss_type="l1",
            epochs=2,
            gaussian_sigma=1.0,
            l1_channel_max_weight=0.0,
            calib_spatial_size=16,
            calib_spatial_weight=0.5,
            calib_z_shift=1.5,
        ),
        output=OutputConfig(
            base_dir=out_base,
            experiment_name="train_16",
            save_visualizations=False,
        ),
        device="cpu",
    )
    run_pipeline(train_cfg)
    ckpt_16 = out_base / "train_16" / "weights" / "model.pt"
    assert ckpt_16.is_file()

    # Craft a strict legacy copy whose meta lacks new scoring keys
    legacy_ckpt = tmp_path / "legacy_model.pt"
    raw_ckpt = torch.load(ckpt_16, map_location="cpu", weights_only=True)
    for k in (
        "calib_spatial_size",
        "l1_channel_max_weight",
        "calib_spatial_weight",
        "calib_z_shift",
    ):
        raw_ckpt["meta"].pop(k, None)
    torch.save(raw_ckpt, legacy_ckpt)

    # 1) Load legacy 16x16 checkpoint into 64x64 model WITHOUT recalibrate -> resizes & warns
    capsys.readouterr()
    reload_only_cfg = PipelineConfig(
        dataset=train_cfg.dataset,
        autoencoder=AutoencoderConfig(
            latent_dim=16,
            base_channels=8,
            num_stages=3,
            loss_type="l1",
            epochs=2,
            gaussian_sigma=1.0,
            load_weights=legacy_ckpt,
            recalibrate=False,
        ),
        output=OutputConfig(
            base_dir=out_base,
            experiment_name="reload_64_norecal",
            save_visualizations=False,
        ),
        device="cpu",
    )
    reload_payload = run_pipeline(reload_only_cfg)
    out_text = capsys.readouterr().out
    assert "--recalibrate" in out_text
    assert reload_payload["calibration"]["calibrated"] is True
    assert reload_payload["calibration"]["calib_spatial_size"] == 64

    # 2) Load legacy 16x16 checkpoint WITH recalibrate=True -> recomputes 64x64 stats
    recal_cfg = PipelineConfig(
        dataset=train_cfg.dataset,
        autoencoder=AutoencoderConfig(
            latent_dim=16,
            base_channels=8,
            num_stages=3,
            loss_type="l1",
            epochs=2,
            gaussian_sigma=1.0,
            load_weights=legacy_ckpt,
            recalibrate=True,
        ),
        output=OutputConfig(
            base_dir=out_base,
            experiment_name="reload_64_recal",
            save_visualizations=False,
        ),
        device="cpu",
    )
    recal_payload = run_pipeline(recal_cfg)
    assert recal_payload["epoch_losses"] == []
    assert recal_payload["calibration"]["calibrated"] is True
    assert recal_payload["calibration"]["calib_spatial_size"] == 64
    assert recal_payload["hyperparams"]["calib_spatial_size"] == 64
    assert recal_payload["hyperparams"]["calib_spatial_weight"] == pytest.approx(0.85)
    assert recal_payload["hyperparams"]["calib_z_shift"] == pytest.approx(0.5)
    assert recal_payload["hyperparams"]["recalibrate"] is True

    # CLI flags & validation bounds
    args = build_parser().parse_args(
        [
            "--data-dir",
            str(data_root),
            "--l1-channel-max-weight",
            "0.4",
            "--calib-spatial-size",
            "32",
            "--calib-spatial-weight",
            "0.9",
            "--calib-z-shift",
            "0.25",
            "--recalibrate",
            "--device",
            "cpu",
        ]
    )
    cfg_cli = PipelineConfig.from_args(**vars(args))
    cfg_cli.validate()
    assert cfg_cli.autoencoder.l1_channel_max_weight == pytest.approx(0.4)
    assert cfg_cli.autoencoder.calib_spatial_size == 32
    assert cfg_cli.autoencoder.calib_spatial_weight == pytest.approx(0.9)
    assert cfg_cli.autoencoder.calib_z_shift == pytest.approx(0.25)
    assert cfg_cli.autoencoder.recalibrate is True

    for bad_ae in (
        AutoencoderConfig(l1_channel_max_weight=1.1),
        AutoencoderConfig(calib_spatial_size=0),
        AutoencoderConfig(calib_spatial_weight=-0.1),
        AutoencoderConfig(calib_z_shift=-0.1),
    ):
        with pytest.raises(ValueError):
            PipelineConfig(
                dataset=DatasetConfig(root_dir=data_root),
                autoencoder=bad_ae,
                device="cpu",
            ).validate()


def test_mvtec_dataset_sanity_check_warns_on_gaps_and_swapped_categories(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from src.dataset import EXPECTED_MVTEC_COUNTS, _check_mvtec_split_sanity

    # 1. Exact official counts for carpet (000..279) produce zero warnings
    full_train = [Path(f"{i:03d}.png") for i in range(280)]
    full_test = [(Path(f"good_{i:03d}.png"), None, 0, "good") for i in range(28)] + [
        (Path(f"def_{i:03d}.png"), Path(f"def_{i:03d}_mask.png"), 1, "hole") for i in range(89)
    ]
    assert _check_mvtec_split_sanity("carpet", full_train, full_test) == []
    assert capsys.readouterr().out == ""

    # 2. Truncated carpet with numbering gap (000..030 + 130..174 = 76) warns on both count & gap
    truncated_train = [Path(f"{i:03d}.png") for i in list(range(31)) + list(range(130, 175))]
    warns_trunc = _check_mvtec_split_sanity("carpet", truncated_train, full_test)
    out_trunc = capsys.readouterr().out
    assert len(warns_trunc) == 2
    assert "found train=76" in out_trunc
    assert "expected train=280" in out_trunc
    assert "missing 99 index(es) in 0..174 (first gap: 31..129)" in out_trunc

    # 3. Swapped directory: carpet's (280, 117, 89) inside 'cable' flags possible swap with 'carpet'
    warns_swap = _check_mvtec_split_sanity("cable", full_train, full_test)
    out_swap = capsys.readouterr().out
    assert len(warns_swap) == 1
    assert "expected train=224, test=150, gt=92" in out_swap
    assert "match category 'carpet'" in out_swap

    # 4. Official totals match MVTec AD specification (3629 train, 1725 test, 1258 defective)
    assert len(EXPECTED_MVTEC_COUNTS) == 15
    assert sum(v[0] for v in EXPECTED_MVTEC_COUNTS.values()) == 3629
    assert sum(v[1] for v in EXPECTED_MVTEC_COUNTS.values()) == 1725
    assert sum(v[2] for v in EXPECTED_MVTEC_COUNTS.values()) == 1258


def test_heatmap_pixel_threshold_wiring_and_edge_cases(tmp_path: Path) -> None:
    from src.metrics import compute_metrics_with_curves
    from src.visualization import _resolve_heatmap_scale, save_diagnostic_samples

    # 1. compute_metrics_with_curves exposes finite pixel_optimal_threshold
    masks = np.zeros((2, 16, 16), dtype=np.uint8)
    masks[1, 6:10, 6:10] = 1
    amaps = np.full((2, 16, 16), 0.1, dtype=np.float32)
    amaps[1, 6:10, 6:10] = 2.0
    metrics, _ = compute_metrics_with_curves(
        labels=np.array([0, 1], dtype=np.int32),
        image_scores=np.array([0.1, 2.0], dtype=np.float32),
        masks=masks,
        anomaly_maps=amaps,
        defect_types=["good", "crack"],
    )
    assert "pixel_optimal_threshold" in metrics
    assert np.isfinite(metrics["pixel_optimal_threshold"])
    assert metrics["pixel_optimal_threshold"] > 0.1

    # 2. _resolve_heatmap_scale handles small defects, extreme outliers, and degenerate thresholds
    small_defect = np.zeros((2, 64, 64), dtype=np.float32)
    small_defect[1, 0:2, 0:2] = 5.0  # < 0.1% of pixels -> p995 == 0.0 < px_th
    px_th, vmax = _resolve_heatmap_scale(small_defect, optimal_threshold=1.0, pixel_threshold=2.0)
    assert px_th == pytest.approx(2.0)
    assert vmax == pytest.approx(3.0)  # 1.5 * px_th

    outlier_map = np.full((2, 64, 64), 20.0, dtype=np.float32)
    px_th, vmax = _resolve_heatmap_scale(outlier_map, optimal_threshold=1.0, pixel_threshold=2.0)
    assert px_th == pytest.approx(2.0)
    assert vmax == pytest.approx(5.0)  # capped at 2.5 * px_th

    zero_map = np.zeros((2, 16, 16), dtype=np.float32)
    px_th_z, vmax_z = _resolve_heatmap_scale(zero_map, optimal_threshold=0.0, pixel_threshold=0.0)
    assert px_th_z == pytest.approx(1.0)
    assert vmax_z == pytest.approx(1.5)

    px_th_nan, vmax_nan = _resolve_heatmap_scale(
        zero_map, optimal_threshold=0.8, pixel_threshold=float("nan")
    )
    assert px_th_nan == pytest.approx(0.8)
    assert vmax_nan == pytest.approx(1.2)

    # 3. save_diagnostic_samples renders normal, all-zero, all-above, and neg/NaN maps cleanly
    imgs = np.full((4, 16, 16, 3), 128, dtype=np.uint8)
    recons = np.full((4, 16, 16, 3), 120, dtype=np.uint8)
    gt = np.zeros((4, 16, 16), dtype=np.uint8)
    edge_maps = np.zeros((4, 16, 16), dtype=np.float32)
    edge_maps[0, 4:8, 4:8] = 2.5  # normal with contour
    # edge_maps[1] is all-zero
    edge_maps[2, :, :] = 3.0  # all-above threshold
    edge_maps[3, 0:4, 0:4] = -0.5  # negative
    edge_maps[3, 4:8, 4:8] = float("nan")  # NaN
    edge_maps[3, 8:12, 8:12] = 2.0

    saved = save_diagnostic_samples(
        images=imgs,
        masks=gt,
        reconstructions=recons,
        anomaly_maps=edge_maps,
        image_scores=np.array([2.5, 0.0, 3.0, 2.0], dtype=np.float32),
        defect_types=["good", "good", "crack", "crack"],
        output_dir=tmp_path,
        optimal_threshold=1.0,
        max_samples=4,
        pixel_threshold=1.5,
    )
    assert len(saved) == 4
    assert all(p.is_file() and p.stat().st_size > 0 for p in saved)


def test_memory_unit_2d_addressing_shrinkage_gradients_and_convex_hull() -> None:
    from src.models.mem_ae import MemoryUnit2d

    torch.manual_seed(0)
    # 1. Shape & finiteness under float32, bfloat16, and float16
    unit = MemoryUnit2d(
        num_slots=16, dim=8, temperature=0.1, shrink_thres=0.05, entropy_weight=0.01
    )
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        z = torch.randn((2, 8, 4, 4), dtype=dt)
        unit.eval()
        out = unit(z)
        assert out.shape == z.shape
        assert out.dtype == dt
        assert torch.isfinite(out).all()
        assert unit.consume_auxiliary_loss() is None

    # 2. Convex-hull projection: bounded prototypes in [0, 1] block extreme OOD query (-100)
    hull_unit = MemoryUnit2d(
        num_slots=4, dim=6, temperature=0.1, shrink_thres=0.0025, entropy_weight=0.0
    )
    with torch.no_grad():
        hull_unit.memory.copy_(torch.linspace(0.0, 1.0, 24, dtype=torch.float32).view(4, 6))
    hull_unit.eval()
    ood_query = torch.full((1, 6, 3, 3), -100.0, dtype=torch.float32)
    z_hat_ood = hull_unit(ood_query)
    assert float(z_hat_ood.min().item()) >= -1e-6
    assert float(z_hat_ood.max().item()) <= 1.0 + 1e-6

    # 3. Hard shrinkage fallback: shrink_thres=0.99 leaves finite non-zero output
    fallback_unit = MemoryUnit2d(
        num_slots=8, dim=4, temperature=0.5, shrink_thres=0.99, entropy_weight=0.0
    )
    fallback_unit.eval()
    z_fb = fallback_unit(torch.randn((1, 4, 2, 2), dtype=torch.float32))
    assert torch.isfinite(z_fb).all()
    assert float(z_fb.abs().sum().item()) > 0.0

    # 4. Gradients flow to both z and memory; consume_auxiliary_loss clears itself
    unit.train()
    unit.zero_grad(set_to_none=True)
    z_req = torch.randn((2, 8, 4, 4), dtype=torch.float32, requires_grad=True)
    z_out = unit(z_req)
    aux = unit.consume_auxiliary_loss()
    assert aux is not None
    assert float(aux.item()) > 0.0
    assert unit.consume_auxiliary_loss() is None
    total = z_out.sum() + aux
    total.backward()
    assert z_req.grad is not None and float(z_req.grad.abs().sum().item()) > 0.0
    assert unit.memory.grad is not None and float(unit.memory.grad.abs().sum().item()) > 0.0


def test_mem_ae_eval_batch_independence_and_e2e_pipeline(tmp_path: Path) -> None:
    from src.__main__ import build_parser
    from src.config import MemAEConfig
    from src.models.mem_ae import MemAutoencoderModel, MemConvAutoencoder
    from src.results import export_results_csvs, scan_results

    # 1. Eval batch independence
    net = MemConvAutoencoder(
        in_channels=3,
        base_channels=8,
        latent_dim=8,
        num_stages=2,
        spatial_dropout=0.1,
        num_slots=16,
        temperature=0.1,
        shrink_thres=0.0025,
        entropy_weight=0.0002,
    )
    net.eval()
    x_batch = torch.rand((3, 3, 16, 16), dtype=torch.float32)
    with torch.inference_mode():
        out_full = net(x_batch)
        out_single = net(x_batch[:1])
    assert torch.allclose(out_full[:1], out_single, atol=1e-6)

    # 2. End-to-end run_pipeline with model_name="mem_ae"
    data_root = _create_synthetic_mvtec(tmp_path / "data")
    out_base = tmp_path / "results"
    exp_name = "carpet_mem_ae_fullres_l1_s3_c8_z8_ep2"
    cfg = PipelineConfig(
        dataset=DatasetConfig(
            root_dir=data_root,
            category="carpet",
            image_size=(64, 64),
            batch_size=2,
            num_workers=1,
        ),
        extractor_name="raw",
        model_name="mem_ae",
        autoencoder=AutoencoderConfig(
            latent_dim=8,
            base_channels=8,
            num_stages=3,
            loss_type="l1",
            epochs=2,
            denoise_prob=0.5,
            spatial_dropout=0.1,
            texture_damping=0.0,
            gaussian_sigma=1.0,
            guided_filter_radius=0,
            save_weights=True,
        ),
        mem_ae=MemAEConfig(
            num_slots=16,
            temperature=0.1,
            shrink_thres=0.0025,
            entropy_weight=0.0002,
        ),
        output=OutputConfig(
            base_dir=out_base,
            experiment_name=exp_name,
            save_visualizations=False,
        ),
        device="cpu",
    )
    payload = run_pipeline(cfg)
    assert "mem_diagnostics" in payload
    mem_diag = payload["mem_diagnostics"]
    assert np.isfinite(mem_diag["eval_effective_k"])
    assert 0.0 < mem_diag["eval_active_slots_ratio"] <= 1.0

    metrics_file = out_base / exp_name / "metrics.json"
    assert metrics_file.is_file()
    saved_json = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert "mem_diagnostics" in saved_json
    assert saved_json["hyperparams"]["mem_num_slots"] == 16

    # 3. Checkpoint save/load exact state-dict parity (including memory and 64x64 buffers)
    ckpt_path = out_base / exp_name / "weights" / "model.pt"
    assert ckpt_path.is_file()
    loaded_model = MemAutoencoderModel(
        in_channels=3,
        config=cfg.autoencoder,
        mem_config=cfg.mem_ae,
        device=torch.device("cpu"),
        batch_size=2,
    )
    loaded_model.load(ckpt_path)
    assert loaded_model.net.normal_mu_map.shape == (1, 1, 64, 64)
    assert loaded_model.net.normal_std_map.shape == (1, 1, 64, 64)
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert torch.allclose(
        loaded_model.net.memory_unit.memory,
        raw_ckpt["state_dict"]["memory_unit.memory"],
    )

    # 4. results.py scan + CSV export of mem_* columns
    _, records, _ = scan_results(out_base)
    assert len(records) == 1
    rec = records[0]
    assert rec.model == "mem_ae"
    assert rec.mem_num_slots == 16
    assert rec.mem_shrink_thres == pytest.approx(0.0025)
    assert rec.mem_effective_k == pytest.approx(mem_diag["eval_effective_k"])
    assert rec.mem_active_slots_ratio == pytest.approx(mem_diag["eval_active_slots_ratio"])

    exp_csv, _ = export_results_csvs(out_base)
    with exp_csv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["mem_num_slots"] == "16"
    assert float(rows[0]["mem_effective_k"]) == pytest.approx(
        mem_diag["eval_effective_k"], abs=1e-4
    )

    # 5. CLI & MemAEConfig validation
    args = build_parser().parse_args(
        [
            "--data-dir",
            str(data_root),
            "--model",
            "mem_ae",
            "--mem-slots",
            "256",
            "--mem-temperature",
            "0.08",
            "--mem-shrink-thres",
            "0.005",
            "--mem-entropy-weight",
            "0.0005",
            "--device",
            "cpu",
        ]
    )
    cfg_cli = PipelineConfig.from_args(**vars(args))
    cfg_cli.validate()
    assert cfg_cli.model_name == "mem_ae"
    assert cfg_cli.mem_ae.num_slots == 256
    assert cfg_cli.mem_ae.temperature == pytest.approx(0.08)
    assert cfg_cli.mem_ae.shrink_thres == pytest.approx(0.005)
    assert cfg_cli.mem_ae.entropy_weight == pytest.approx(0.0005)

    for bad_mem in (
        MemAEConfig(num_slots=1),
        MemAEConfig(temperature=0.0),
        MemAEConfig(shrink_thres=1.0),
        MemAEConfig(entropy_weight=-0.1),
    ):
        with pytest.raises(ValueError):
            PipelineConfig(
                dataset=DatasetConfig(root_dir=data_root),
                model_name="mem_ae",
                mem_ae=bad_mem,
                device="cpu",
            ).validate()


def test_wta_sparsity_non_divisible_spatial_dims_and_eval_scale_reload(tmp_path: Path) -> None:
    import math

    torch.manual_seed(0)
    # 1. Prime, odd, and rectangular full-res bottleneck shapes stay strictly sparse
    cases = [
        (31, 31, 2, 0.2),
        (31, 31, 4, 0.2),
        (13, 13, 4, 0.2),
        (7, 7, 4, 0.2),
        (5, 5, 4, 0.2),
        (13, 21, 4, 0.2),
    ]
    b, ch = 2, 6
    for h_b, w_b, win, lifetime in cases:
        wta = WTASparsity2d(num_channels=ch, spatial_window=win, lifetime_sparsity=lifetime)
        wta.train()
        z = (torch.rand((b, ch, h_b, w_b), dtype=torch.float32) + 0.1).requires_grad_(True)
        out = wta(z)
        assert out.shape == z.shape

        # Pad output with 0 on bottom/right and verify <= 1 winner per win x win block
        pad_h = (win - (h_b % win)) % win
        pad_w = (win - (w_b % win)) % win
        out_pad = torch.nn.functional.pad(out, (0, pad_w, 0, pad_h))
        blocks = out_pad.unfold(2, win, win).unfold(3, win, win)
        assert int((blocks > 0.0).sum(dim=(-1, -2)).max().item()) <= 1

        # Exact lifetime winner count per channel: ceil(B * ceil(H_b/win) * ceil(W_b/win) * life)
        n_slots = b * math.ceil(h_b / win) * math.ceil(w_b / win)
        expected_k = max(1, math.ceil(n_slots * lifetime))
        per_channel_nz = (out > 0.0).sum(dim=(0, 2, 3))
        assert torch.all(per_channel_nz == expected_k)

        out.sum().backward()
        assert z.grad is not None
        assert torch.all(z.grad[out.detach() == 0.0] == 0.0)

    # Verify channels_last 4D input works cleanly without stride errors
    wta_cl = WTASparsity2d(num_channels=ch, spatial_window=4, lifetime_sparsity=0.2)
    wta_cl.train()
    z_cl = (torch.rand((2, ch, 13, 13), dtype=torch.float32) + 0.1).contiguous(
        memory_format=torch.channels_last
    )
    out_cl = wta_cl(z_cl)
    assert out_cl.shape == (2, ch, 13, 13)
    assert torch.isfinite(out_cl).all()

    # 2. Reloading a wta_ae checkpoint with a different --wta-eval-scale succeeds cleanly
    ae_cfg = AutoencoderConfig(latent_dim=8, base_channels=8, num_stages=2, loss_type="l1")
    wta_train = WTAConfig(spatial_window=4, lifetime_sparsity=0.2, eval_threshold_scale=0.8)
    m_train = WTAAutoencoderModel(
        in_channels=3, config=ae_cfg, wta_config=wta_train, device=torch.device("cpu")
    )
    ckpt = tmp_path / "wta_model.pt"
    m_train.save(ckpt)

    wta_tuned = WTAConfig(spatial_window=4, lifetime_sparsity=0.2, eval_threshold_scale=0.5)
    m_reload = WTAAutoencoderModel(
        in_channels=3, config=ae_cfg, wta_config=wta_tuned, device=torch.device("cpu")
    )
    m_reload.load(ckpt)
    assert m_reload.net.wta.eval_threshold_scale == pytest.approx(0.5)


def test_wta_b1_b2_bounded_activation_and_lean_decoder_bridge() -> None:
    """Fix B1 clamps pre-WTA activations via Hardtanh; Fix B2 adds Dropout2d + 1x1 bridge."""
    from src.config import AutoencoderConfig, PipelineConfig, WTAConfig
    from src.models.wta_ae import WTAConvAutoencoder

    net_default = WTAConvAutoencoder(
        in_channels=3,
        base_channels=8,
        latent_dim=16,
        num_stages=2,
        spatial_window=2,
        spatial_dropout=0.2,
    )
    assert any(isinstance(m, torch.nn.Dropout2d) for m in net_default.bottleneck_proj)
    assert isinstance(net_default.bottleneck_proj[-1], torch.nn.Hardtanh)
    assert net_default.bottleneck_proj[-1].min_val == 0.0
    assert net_default.bottleneck_proj[-1].max_val == 2.0
    dec_conv = net_default.decoder_proj[0]
    assert isinstance(dec_conv, torch.nn.Conv2d)
    assert dec_conv.kernel_size == (1, 1)

    net_nodrop = WTAConvAutoencoder(
        in_channels=3,
        base_channels=8,
        latent_dim=16,
        num_stages=2,
        spatial_window=2,
        spatial_dropout=0.0,
    )
    assert not any(isinstance(m, torch.nn.Dropout2d) for m in net_nodrop.bottleneck_proj)

    net_nodrop.eval()
    x = torch.randn(2, 3, 16, 16) * 50.0
    with torch.no_grad():
        enc = net_nodrop.encoder_stages(x)
        pre_wta = net_nodrop.bottleneck_proj(enc)
    assert float(pre_wta.min().item()) >= 0.0
    assert float(pre_wta.max().item()) <= 2.0 + 1e-6

    with pytest.raises(ValueError, match="activation_cap"):
        PipelineConfig(
            model_name="wta_ae",
            autoencoder=AutoencoderConfig(num_stages=2),
            wta=WTAConfig(activation_cap=-0.1),
        ).validate()

    with pytest.raises(ValueError, match="decoder_kernel"):
        PipelineConfig(
            model_name="wta_ae",
            autoencoder=AutoencoderConfig(num_stages=2),
            wta=WTAConfig(decoder_kernel=5),
        ).validate()


def test_wta_legacy_3x3_checkpoint_compatibility(tmp_path: Path) -> None:
    """Legacy checkpoints (missing wta_decoder_kernel) load cleanly with kernel=3, cap=0.0."""
    from src.config import AutoencoderConfig, WTAConfig
    from src.models.wta_ae import WTAAutoencoderModel

    ae_cfg = AutoencoderConfig(
        base_channels=8,
        latent_dim=16,
        num_stages=2,
        spatial_dropout=0.1,
        epochs=1,
    )
    legacy_wta = WTAConfig(
        spatial_window=2,
        lifetime_sparsity=0.2,
        activation_cap=0.0,
        decoder_kernel=3,
    )
    model_legacy = WTAAutoencoderModel(
        in_channels=3, config=ae_cfg, wta_config=legacy_wta, device=torch.device("cpu")
    )
    assert isinstance(model_legacy.net.bottleneck_proj[-1], torch.nn.ReLU)
    legacy_dec_conv = model_legacy.net.decoder_proj[0]
    assert isinstance(legacy_dec_conv, torch.nn.Conv2d)
    assert legacy_dec_conv.kernel_size == (3, 3)

    ckpt_path = tmp_path / "legacy_wta.pt"
    model_legacy.save(ckpt_path)

    # Simulate an older checkpoint saved before wta_decoder_kernel / wta_activation_cap existed.
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    payload["meta"].pop("wta_decoder_kernel", None)
    payload["meta"].pop("wta_activation_cap", None)
    torch.save(payload, ckpt_path)

    default_wta = WTAConfig(spatial_window=2, lifetime_sparsity=0.2)
    model_default = WTAAutoencoderModel(
        in_channels=3, config=ae_cfg, wta_config=default_wta, device=torch.device("cpu")
    )
    with pytest.raises(ValueError, match="wta_decoder_kernel=3"):
        model_default.load(ckpt_path)

    model_reload = WTAAutoencoderModel(
        in_channels=3, config=ae_cfg, wta_config=legacy_wta, device=torch.device("cpu")
    )
    model_reload.load(ckpt_path)
    model_reload.net.eval()
    with torch.no_grad():
        out = model_reload.net(torch.rand(1, 3, 16, 16))
    assert out.shape == (1, 3, 16, 16)


def test_synthetic_defects_examples_visualization_and_results_ignore(tmp_path: Path) -> None:
    """One preview per defect type is generated cleanly and ignored by results scanning."""
    x = torch.rand(2, 3, 64, 64, dtype=torch.float32) * 0.8 + 0.1
    examples = generate_synthetic_defect_examples(x, seed=42)
    expected_names = [
        "grid_masking",
        "dark_streak",
        "bright_streak",
        "color_jitter_patch",
        "cutpaste",
        "gaussian_noise_patch",
        "gaussian_stain_dark",
        "gaussian_stain_bright",
    ]
    assert [name for name, _ in examples] == expected_names
    for _name, corrupted in examples:
        assert corrupted.shape == (1, 3, 64, 64)
        assert float(corrupted.min().item()) >= float(x.min().item()) - 1e-6
        assert float(corrupted.max().item()) <= float(x.max().item()) + 1e-6
        assert float((corrupted - x[:1]).abs().max().item()) > 0.0

    # Single-image CutPaste fallback (B=1) also selects a distinct source offset.
    single_examples = generate_synthetic_defect_examples(x[:1], seed=42)
    cutpaste_single = dict(single_examples)["cutpaste"]
    assert float((cutpaste_single - x[:1]).abs().max().item()) > 0.0

    # RIAD mode generates one example per patch size.
    riad_examples = generate_synthetic_defect_examples(x, seed=42, riad_patch_sizes=(8, 16))
    assert [name for name, _ in riad_examples] == ["riad_mask_k8", "riad_mask_k16"]
    for _name, corrupted in riad_examples:
        assert corrupted.shape == (1, 3, 64, 64)
        assert float((corrupted - x[:1]).abs().max().item()) > 0.0

    # Pipeline omits synthetic_defects/ when denoise_prob=0.0; results ignores both paths.
    data_root = _create_synthetic_mvtec(tmp_path / "mvtec", category="carpet")
    out_base = tmp_path / "results"
    cfg_nodenoise = PipelineConfig(
        dataset=DatasetConfig(root_dir=data_root, image_size=(64, 64), batch_size=2, num_workers=1),
        autoencoder=AutoencoderConfig(
            latent_dim=8,
            base_channels=8,
            num_stages=2,
            epochs=1,
            denoise_prob=0.0,
        ),
        output=OutputConfig(
            base_dir=out_base,
            experiment_name="no_denoise",
            max_vis_samples=2,
        ),
        device="cpu",
    )
    run_pipeline(cfg_nodenoise)
    exp_dir = out_base / "no_denoise"
    assert not (exp_dir / "synthetic_defects").exists()

    # Add nested and top-level synthetic_defects/ folders; inspect_results_folders must ignore both.
    nested_synth = exp_dir / "synthetic_defects"
    nested_synth.mkdir()
    (nested_synth / "01_grid_masking.png").write_bytes(b"png")
    top_synth = out_base / "synthetic_defects"
    top_synth.mkdir()
    (top_synth / "01_grid_masking.png").write_bytes(b"png")

    inv = inspect_results_folders(out_base)
    names = [entry.folder_name for entry in inv]
    assert "synthetic_defects" not in names
    assert names == ["no_denoise"]
    assert inv[0].num_heatmaps == 2


def test_cli_preview_synthetic_defects_single_and_all(tmp_path: Path) -> None:
    """CLI --preview-synthetic-defects exports previews cleanly without training."""
    from src.__main__ import main as cli_main

    data_root = tmp_path / "mvtec"
    _create_synthetic_mvtec(data_root, category="bottle")
    _create_synthetic_mvtec(data_root, category="carpet")

    out_single = tmp_path / "results_single"
    cli_main(
        [
            "--data-dir",
            str(data_root),
            "--category",
            "bottle",
            "--output-dir",
            str(out_single),
            "--image-size",
            "64",
            "64",
            "--device",
            "cpu",
            "--preview-synthetic-defects",
        ]
    )
    bottle_dir = out_single / "synthetic_defects" / "bottle"
    expected_pngs = [
        "01_grid_masking.png",
        "02_dark_streak.png",
        "03_bright_streak.png",
        "04_color_jitter_patch.png",
        "05_cutpaste.png",
        "06_gaussian_noise_patch.png",
        "07_gaussian_stain_dark.png",
        "08_gaussian_stain_bright.png",
    ]
    assert sorted(p.name for p in bottle_dir.glob("*.png")) == expected_pngs
    assert not (bottle_dir / "metrics.json").exists()
    assert inspect_results_folders(out_single) == []

    out_all_riad = tmp_path / "results_all_riad"
    cli_main(
        [
            "--data-dir",
            str(data_root),
            "--category",
            "all",
            "--output-dir",
            str(out_all_riad),
            "--image-size",
            "64",
            "64",
            "--device",
            "cpu",
            "--riad-patch-sizes",
            "8",
            "16",
            "--preview-sample-index",
            "1",
            "--preview-synthetic-defects",
        ]
    )
    for cat in ("bottle", "carpet"):
        cat_dir = out_all_riad / "synthetic_defects" / cat
        assert sorted(p.name for p in cat_dir.glob("*.png")) == [
            "01_riad_mask_k8.png",
            "02_riad_mask_k16.png",
        ]



