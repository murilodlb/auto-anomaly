"""Memory-Augmented Convolutional Autoencoder (Gong et al., ICCV 2019)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from src.config import AutoencoderConfig, MemAEConfig
from src.models.dcae import RawAutoencoderModel


class MemoryUnit2d(torch.nn.Module):
    """Cosine-similarity memory addressing with differentiable hard shrinkage.

    Example shape flow for 1024x1024 input downsampled by 2^5=32 (H_b=W_b=32, Z=64, K=512):
      Input z:            (B, 64, 32, 32)
      queries (flat):     (B * 1024, 64)      [N_q = B * H_b * W_b spatial queries]
      memory matrix:      (512, 64)           [K=512 learnable prototype vectors of dim Z=64]
      sim / att_weight:   (B * 1024, 512)     [cosine(q, m) / temperature -> softmax]
      att_sparse:         (B * 1024, 512)     [hard shrinkage + safe row renormalization]
      z_hat_flat:         (B * 1024, 64)      [convex combination of memory prototypes]
      Output z_hat:       (B, 64, 32, 32)
    """

    def __init__(
        self,
        num_slots: int = 512,
        dim: int = 64,
        temperature: float = 0.1,
        shrink_thres: float = 0.0025,
        entropy_weight: float = 0.0002,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        if num_slots < 2:
            raise ValueError(f"num_slots must be >= 2, got {num_slots}")
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0.0, got {temperature}")
        if not (0.0 <= shrink_thres < 1.0):
            raise ValueError(f"shrink_thres must be in [0.0, 1.0), got {shrink_thres}")
        if entropy_weight < 0.0:
            raise ValueError(f"entropy_weight must be >= 0.0, got {entropy_weight}")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0.0, got {eps}")

        self.num_slots = num_slots
        self.dim = dim
        self.temperature = temperature
        self.shrink_thres = shrink_thres
        self.entropy_weight = entropy_weight
        self.eps = eps

        self.memory = torch.nn.Parameter(
            torch.empty((num_slots, dim), dtype=torch.float32)
        )  # Shape: (K, Z)
        self.reset_parameters()

        # Non-persistent runtime attributes (excluded from state_dict for clean checkpoints)
        self._last_entropy_loss: torch.Tensor | None = None
        self._train_entropy_sum: torch.Tensor = torch.zeros((), dtype=torch.float64)
        self._train_steps: int = 0
        self._train_used_slots: torch.Tensor = torch.zeros((num_slots,), dtype=torch.bool)
        self._eval_entropy_sum: torch.Tensor = torch.zeros((), dtype=torch.float64)
        self._eval_steps: int = 0
        self._eval_used_slots: torch.Tensor = torch.zeros((num_slots,), dtype=torch.bool)

    def reset_parameters(self) -> None:
        """Initialize memory prototypes uniformly in [-1/sqrt(dim), 1/sqrt(dim)]."""
        stdv = 1.0 / math.sqrt(self.dim)
        with torch.no_grad():
            self.memory.uniform_(-stdv, stdv)

    def reset_diagnostics(self, mode: str = "all") -> None:
        """Reset zero-sync entropy and slot-usage accumulators for 'train', 'eval', or 'all'."""
        if mode in {"train", "all"}:
            self._train_entropy_sum = torch.zeros((), dtype=torch.float64)
            self._train_steps = 0
            self._train_used_slots = torch.zeros((self.num_slots,), dtype=torch.bool)
        if mode in {"eval", "all"}:
            self._eval_entropy_sum = torch.zeros((), dtype=torch.float64)
            self._eval_steps = 0
            self._eval_used_slots = torch.zeros((self.num_slots,), dtype=torch.bool)
        if mode not in {"train", "eval", "all"}:
            raise ValueError(
                f"Unknown diagnostics reset mode {mode!r}; expected 'train', 'eval', or 'all'"
            )

    def get_diagnostics(self) -> dict[str, float]:
        """Return average addressing entropy, effective slot count exp(H), and active slot ratio."""
        if self._train_steps > 0:
            train_ent = float(self._train_entropy_sum.item()) / float(self._train_steps)
            train_eff_k = math.exp(train_ent)
            train_used = float(self._train_used_slots.float().mean().item())
        else:
            train_ent = float("nan")
            train_eff_k = float("nan")
            train_used = float("nan")

        if self._eval_steps > 0:
            eval_ent = float(self._eval_entropy_sum.item()) / float(self._eval_steps)
            eval_eff_k = math.exp(eval_ent)
            eval_used = float(self._eval_used_slots.float().mean().item())
        else:
            eval_ent = float("nan")
            eval_eff_k = float("nan")
            eval_used = float("nan")

        return {
            "train_avg_entropy": train_ent,
            "train_effective_k": train_eff_k,
            "train_active_slots_ratio": train_used,
            "eval_avg_entropy": eval_ent,
            "eval_effective_k": eval_eff_k,
            "eval_active_slots_ratio": eval_used,
        }

    def consume_auxiliary_loss(self) -> torch.Tensor | None:
        """Return and immediately clear the latest entropy regularization tensor."""
        loss = self._last_entropy_loss
        self._last_entropy_loss = None
        return loss

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # Shape: z is (B, Z, H_b, W_b)
        b, z_ch, h_b, w_b = z.shape
        z_f32 = z.float()  # Shape: (B, Z, H_b, W_b)
        queries = z_f32.permute(0, 2, 3, 1).reshape(-1, z_ch)  # Shape: (N_q, Z), N_q = B*H_b*W_b

        mem_f32 = self.memory.float()  # Shape: (K, Z)
        q_norm = torch.nn.functional.normalize(
            queries, p=2.0, dim=-1, eps=1e-6
        )  # Shape: (N_q, Z)
        m_norm = torch.nn.functional.normalize(
            mem_f32, p=2.0, dim=-1, eps=1e-6
        )  # Shape: (K, Z)
        sim = torch.matmul(q_norm, m_norm.t()) / self.temperature  # Shape: (N_q, K)
        att_weight = torch.nn.functional.softmax(sim, dim=-1)  # Shape: (N_q, K)

        if self.shrink_thres > 0.0:
            diff = att_weight - self.shrink_thres  # Shape: (N_q, K)
            w_hat = (
                torch.nn.functional.relu(diff) * att_weight
            ) / (torch.abs(diff) + self.eps)  # Shape: (N_q, K)
            w_sum = w_hat.sum(dim=-1, keepdim=True)  # Shape: (N_q, 1)
            att_sparse = torch.where(
                w_sum > 1e-8,
                w_hat / w_sum.clamp(min=1e-8),
                att_weight,
            )  # Shape: (N_q, K)
        else:
            att_sparse = att_weight  # Shape: (N_q, K)

        # Strictly convex combination of learned prototypes (NO residual skip from z)
        z_hat_flat = torch.matmul(att_sparse, mem_f32)  # Shape: (N_q, Z)
        z_hat = (
            z_hat_flat.view(b, h_b, w_b, z_ch).permute(0, 3, 1, 2).contiguous()
        )  # Shape: (B, Z, H_b, W_b)

        entropy = -(att_sparse * torch.log(att_sparse + self.eps)).sum(dim=-1).mean()  # Shape: ()
        if self.training and torch.is_grad_enabled() and self.entropy_weight > 0.0:
            self._last_entropy_loss = self.entropy_weight * entropy  # Shape: ()
        else:
            self._last_entropy_loss = None

        with torch.no_grad():
            ent_det = entropy.detach().to(torch.float64)  # Shape: ()
            batch_used = (att_sparse > 0.0).any(dim=0)  # Shape: (K,) bool
            if self.training:
                if self._train_entropy_sum.device != ent_det.device:
                    self._train_entropy_sum = self._train_entropy_sum.to(device=ent_det.device)
                if self._train_used_slots.device != batch_used.device:
                    self._train_used_slots = self._train_used_slots.to(device=batch_used.device)
                self._train_entropy_sum = self._train_entropy_sum + ent_det  # Shape: ()
                self._train_used_slots = self._train_used_slots | batch_used  # Shape: (K,)
                self._train_steps += 1
            else:
                if self._eval_entropy_sum.device != ent_det.device:
                    self._eval_entropy_sum = self._eval_entropy_sum.to(device=ent_det.device)
                if self._eval_used_slots.device != batch_used.device:
                    self._eval_used_slots = self._eval_used_slots.to(device=batch_used.device)
                self._eval_entropy_sum = self._eval_entropy_sum + ent_det  # Shape: ()
                self._eval_used_slots = self._eval_used_slots | batch_used  # Shape: (K,)
                self._eval_steps += 1

        return z_hat.to(z.dtype)  # Shape: (B, Z, H_b, W_b)


class MemConvAutoencoder(torch.nn.Module):
    """Symmetric 2D ConvAE with prototype memory addressing at the bottleneck.

    Example shape flow for H=W=1024, in_channels=3, base_channels=32, num_stages=5, latent_dim=64:
      Encoder stages 0..4: (B, 3, 1024, 1024) -> ... -> (B, 512, 32, 32)
      Query projection:    (B, 512, 32, 32) -> (B, 64, 32, 32)
      MemoryUnit2d:        (B,  64, 32, 32) -> (B, 64, 32, 32) [convex prototype read]
      Decoder proj:        (B,  64, 32, 32) -> (B, 512, 32, 32)
      Decoder stages:      (B, 512, 32, 32) -> ... -> (B, 3, 1024, 1024)
    """

    err_mean: torch.Tensor
    err_std: torch.Tensor
    err_p99: torch.Tensor
    calibrated: torch.Tensor
    normal_mu_map: torch.Tensor
    normal_std_map: torch.Tensor

    def __init__(
        self,
        in_channels: int,
        base_channels: int = 32,
        latent_dim: int = 64,
        num_stages: int = 5,
        spatial_dropout: float = 0.1,
        num_slots: int = 512,
        temperature: float = 0.1,
        shrink_thres: float = 0.0025,
        entropy_weight: float = 0.0002,
        use_sigmoid: bool = True,
        calib_spatial_size: int = 64,
    ) -> None:
        super().__init__()
        if num_stages < 1:
            raise ValueError(f"num_stages must be >= 1, got {num_stages}")
        if not (0.0 <= spatial_dropout < 1.0):
            raise ValueError(f"spatial_dropout must be in [0.0, 1.0), got {spatial_dropout}")
        if calib_spatial_size < 1:
            raise ValueError(f"calib_spatial_size must be >= 1, got {calib_spatial_size}")

        self.in_channels = in_channels
        self.base_channels = base_channels
        self.latent_dim = latent_dim
        self.num_stages = num_stages
        self.spatial_dropout = spatial_dropout
        self.use_sigmoid = use_sigmoid
        self.calib_spatial_size = calib_spatial_size

        # Persistent calibration buffers matching ConvAutoencoder state_dict contract
        self.register_buffer("err_mean", torch.zeros(1, dtype=torch.float32))  # Shape: (1,)
        self.register_buffer("err_std", torch.ones(1, dtype=torch.float32))  # Shape: (1,)
        self.register_buffer("err_p99", torch.zeros(1, dtype=torch.float32))  # Shape: (1,)
        self.register_buffer("calibrated", torch.zeros(1, dtype=torch.bool))  # Shape: (1,)
        self.register_buffer(
            "normal_mu_map",
            torch.zeros((1, 1, calib_spatial_size, calib_spatial_size), dtype=torch.float32),
        )  # Shape: (1, 1, S, S)
        self.register_buffer(
            "normal_std_map",
            torch.ones((1, 1, calib_spatial_size, calib_spatial_size), dtype=torch.float32),
        )  # Shape: (1, 1, S, S)

        stage_channels = [min(base_channels * (2**i), 512) for i in range(num_stages)]

        enc_layers: list[torch.nn.Module] = []
        ch_in = in_channels  # Shape at input: (B, C_in, H, W)
        for ch_out in stage_channels:
            enc_layers.extend(
                [
                    # Shape: (B, ch_in, H/2^i, W/2^i) -> (B, ch_out, H/2^(i+1), W/2^(i+1))
                    torch.nn.Conv2d(ch_in, ch_out, kernel_size=4, stride=2, padding=1, bias=False),
                    # Shape: (B, ch_out, H/2^(i+1), W/2^(i+1))
                    torch.nn.BatchNorm2d(ch_out),
                    # Shape: (B, ch_out, H/2^(i+1), W/2^(i+1))
                    torch.nn.LeakyReLU(0.2, inplace=True),
                ]
            )
            ch_in = ch_out  # Next stage channels: ch_out at H_b = H // 2**num_stages
        self.encoder_stages = torch.nn.Sequential(*enc_layers)

        self.query_proj = torch.nn.Sequential(
            # Shape: (B, stage_channels[-1], H_b, W_b) -> (B, latent_dim, H_b, W_b)
            torch.nn.Conv2d(ch_in, latent_dim, kernel_size=3, padding=1, bias=False),
            # Shape: (B, latent_dim, H_b, W_b)
            torch.nn.BatchNorm2d(latent_dim),
            # Shape: (B, latent_dim, H_b, W_b)
            torch.nn.LeakyReLU(0.2, inplace=True),
            # Shape: (B, latent_dim, H_b, W_b)
            torch.nn.Dropout2d(p=spatial_dropout),
            # Shape: (B, latent_dim, H_b, W_b) -> (B, latent_dim, H_b, W_b) full hypersphere
            torch.nn.Conv2d(latent_dim, latent_dim, kernel_size=1, bias=True),
        )

        # Shape: (B, latent_dim, H_b, W_b) -> (B, latent_dim, H_b, W_b) prototype read
        self.memory_unit = MemoryUnit2d(
            num_slots=num_slots,
            dim=latent_dim,
            temperature=temperature,
            shrink_thres=shrink_thres,
            entropy_weight=entropy_weight,
        )

        self.decoder_proj = torch.nn.Sequential(
            # Shape: (B, latent_dim, H_b, W_b) -> (B, stage_channels[-1], H_b, W_b)
            torch.nn.Conv2d(latent_dim, stage_channels[-1], kernel_size=3, padding=1, bias=False),
            # Shape: (B, stage_channels[-1], H_b, W_b)
            torch.nn.BatchNorm2d(stage_channels[-1]),
            # Shape: (B, stage_channels[-1], H_b, W_b)
            torch.nn.LeakyReLU(0.2, inplace=True),
        )

        dec_layers: list[torch.nn.Module] = []
        for idx in range(num_stages - 1, 0, -1):
            c_in = stage_channels[idx]
            c_out = stage_channels[idx - 1]
            dec_layers.extend(
                [
                    # Shape: (B, c_in, H_s, W_s) -> (B, c_out, 2*H_s, 2*W_s)
                    torch.nn.ConvTranspose2d(
                        c_in, c_out, kernel_size=4, stride=2, padding=1, bias=False
                    ),
                    # Shape: (B, c_out, 2*H_s, 2*W_s)
                    torch.nn.BatchNorm2d(c_out),
                    # Shape: (B, c_out, 2*H_s, 2*W_s)
                    torch.nn.LeakyReLU(0.2, inplace=True),
                ]
            )
        dec_layers.extend(
            [
                # Shape: (B, stage_channels[0], H/2, W/2) -> (B, in_channels, H, W)
                torch.nn.ConvTranspose2d(
                    stage_channels[0], in_channels, kernel_size=4, stride=2, padding=1, bias=True
                ),
                # Shape: (B, in_channels, H, W) in [0, 1] (Sigmoid) or unbounded (Identity)
                torch.nn.Sigmoid() if use_sigmoid else torch.nn.Identity(),
            ]
        )
        self.decoder_stages = torch.nn.Sequential(*dec_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Shape: x is (B, C_in, H, W)
        h_enc = self.encoder_stages(x)  # Shape: (B, C_last, H_b, W_b)
        z_query = self.query_proj(h_enc)  # Shape: (B, Z, H_b, W_b)
        z_mem = self.memory_unit(z_query)  # Shape: (B, Z, H_b, W_b) — no skip connection
        h_dec = self.decoder_proj(z_mem)  # Shape: (B, C_last, H_b, W_b)
        x_hat = self.decoder_stages(h_dec)  # Shape: (B, C_in, H, W)
        return x_hat


class MemAutoencoderModel(RawAutoencoderModel):
    """Training, inference, and anomaly scoring wrapper around MemConvAutoencoder."""

    def __init__(
        self,
        in_channels: int,
        config: AutoencoderConfig,
        device: torch.device,
        mem_config: MemAEConfig | None = None,
        batch_size: int = 16,
        seed: int = 42,
        use_sigmoid: bool = True,
    ) -> None:
        self.mem_config = mem_config if mem_config is not None else MemAEConfig()
        super().__init__(
            in_channels=in_channels,
            config=config,
            device=device,
            batch_size=batch_size,
            seed=seed,
            use_sigmoid=use_sigmoid,
        )

    def _build_network(self, in_channels: int, use_sigmoid: bool) -> Any:
        return MemConvAutoencoder(
            in_channels=in_channels,
            base_channels=self.config.base_channels,
            latent_dim=self.config.latent_dim,
            num_stages=self.config.num_stages,
            spatial_dropout=self.config.spatial_dropout,
            num_slots=self.mem_config.num_slots,
            temperature=self.mem_config.temperature,
            shrink_thres=self.mem_config.shrink_thres,
            entropy_weight=self.mem_config.entropy_weight,
            use_sigmoid=use_sigmoid,
            calib_spatial_size=self.config.calib_spatial_size,
        )

    def _auxiliary_loss(self) -> torch.Tensor | None:
        """Consume entropy regularization computed during the latest training forward pass."""
        return self.net.memory_unit.consume_auxiliary_loss()

    def _on_epoch_start(self, epoch: int) -> None:
        """Reset train memory diagnostics each epoch so final-epoch stats are reported."""
        _ = epoch
        self.net.memory_unit.reset_diagnostics(mode="train")

    def _checkpoint_meta(self) -> dict[str, Any]:
        return {
            "model_type": "mem_ae",
            "in_channels": self.in_channels,
            "base_channels": self.config.base_channels,
            "latent_dim": self.config.latent_dim,
            "num_stages": self.config.num_stages,
            "spatial_dropout": self.config.spatial_dropout,
            "use_sigmoid": self.net.use_sigmoid,
            "calib_spatial_size": int(
                getattr(self.net, "calib_spatial_size", self.config.calib_spatial_size)
            ),
            "l1_channel_max_weight": self.config.l1_channel_max_weight,
            "calib_spatial_weight": self.config.calib_spatial_weight,
            "calib_z_shift": self.config.calib_z_shift,
            "mem_num_slots": self.mem_config.num_slots,
            "mem_temperature": self.mem_config.temperature,
            "mem_shrink_thres": self.mem_config.shrink_thres,
            "mem_entropy_weight": self.mem_config.entropy_weight,
        }

    def _expected_checkpoint_meta(self) -> dict[str, Any]:
        return {
            "model_type": "mem_ae",
            "in_channels": self.in_channels,
            "base_channels": self.config.base_channels,
            "latent_dim": self.config.latent_dim,
            "num_stages": self.config.num_stages,
            "mem_num_slots": self.mem_config.num_slots,
        }

    def fit(self, train_images: np.ndarray, extractor: Any) -> list[float]:
        """Train MemAE and log prototype memory addressing diagnostics."""
        self.net.memory_unit.reset_diagnostics(mode="all")
        epoch_losses = super().fit(train_images, extractor)
        stats = self.net.memory_unit.get_diagnostics()
        print(
            f"[MemAE Diagnostics] train_eff_k={stats['train_effective_k']:.2f} | "
            f"eval_calib_eff_k={stats['eval_effective_k']:.2f} | "
            f"train_used={stats['train_active_slots_ratio']:.1%} | "
            f"eval_used={stats['eval_active_slots_ratio']:.1%}",
            flush=True,
        )
        return epoch_losses
