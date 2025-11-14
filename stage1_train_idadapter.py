#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Sana Sprint (Diffusers) training WITHOUT pipeline.
- LoRA on transformer + IP-Adapter-like identity branch from CLIP-ViT image features
- (Optional) SMPL projector branch
- Image-to-image noise prediction with SCM schedule

Extras:
  * W&B online logging (scalars + row-aligned images via Table)
  * tqdm progress & periodic prints
  * Periodic checkpoints via accelerate.save_state, auto-resume
"""

import os
import re
import json
import random
import argparse
from dataclasses import dataclass, asdict
from typing import Optional, Tuple, List
import shutil

from numpy import dtype
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import functional as TF
from PIL import Image

from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from tqdm.auto import tqdm

from diffusers import DPMSolverMultistepScheduler
from diffusers.models import AutoencoderDC, SanaTransformer2DModel
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

LOGGER = get_logger(__name__)

# ------------------------------
# Small utils
# ------------------------------
def _first_existing(path_list: List[str]) -> Optional[str]:
    for p in path_list:
        if p and os.path.isfile(p):
            return p
    return None

def tensor_to_pil01(x: torch.Tensor) -> Image.Image:
    x = (x.clamp(0, 1) * 255.0).to(torch.uint8).cpu()
    return transforms.ToPILImage()(x)

def unnorm_minus1_1_to_pil(x: torch.Tensor) -> Image.Image:
    x = (x * 0.5 + 0.5).clamp(0, 1)
    return tensor_to_pil01(x)

# ------------------------------
# SquarePad (pad 短边到正方形)
# ------------------------------
class SquarePad:
    def __init__(self, fill=0):
        self.fill = fill
    def __call__(self, img):
        w, h = img.size
        if w == h:
            return img
        s = max(w, h)
        pad_left  = (s - w) // 2
        pad_right = s - w - pad_left
        pad_top   = (s - h) // 2
        pad_bottom= s - h - pad_top
        return TF.pad(img, padding=(pad_left, pad_top, pad_right, pad_bottom), fill=self.fill)

# ------------------------------
# Dataset
# ------------------------------
class SUSTech1KDatasetImages(Dataset):
    """
    Returns tensors in [-1,1]:
      - rgb_img:  [3,H,W]  (GT target)
      - smpl_img: [3,H,W]  (structure/pose hint)
      - ref_img:  [3,H,W]  (identity appearance)
    """

    def __init__(
        self,
        rgb_root: str,
        smpl_root: str,
        bbox_root: str,
        partition_path: str,
        image_size: int = 256,
        is_train: bool = True,
        seed: int = 42,
        normalize_mean=(0.5, 0.5, 0.5),
        normalize_std=(0.5, 0.5, 0.5),
        prefer_diff_view_ref: bool = True,
        verbose_bad_bbox: bool = False,
    ):
        super().__init__()
        self.rgb_root = rgb_root
        self.smpl_root = smpl_root
        self.bbox_root = bbox_root
        self.image_size = image_size
        self.prefer_diff_view_ref = prefer_diff_view_ref
        self.verbose_bad_bbox = verbose_bad_bbox

        random.seed(seed)

        with open(partition_path, "r") as f:
            partition = json.load(f)
        split_ids = partition["TRAIN_SET"] if is_train else partition["TEST_SET"]

        rgb_ids = set(os.listdir(rgb_root)) if os.path.isdir(rgb_root) else set()
        smpl_ids = set(os.listdir(smpl_root)) if os.path.isdir(smpl_root) else set()
        bbox_ids = set(os.listdir(bbox_root)) if os.path.isdir(bbox_root) else set()
        valid_ids = [pid for pid in split_ids if (pid in rgb_ids and pid in smpl_ids and pid in bbox_ids)]

        self.samples = []
        self.ref_pool = {}

        exts_rgb = (".jpg", ".jpeg", ".png")
        for pid in valid_ids:
            rgb_pid = os.path.join(rgb_root, pid)
            smpl_pid = os.path.join(smpl_root, pid)
            bbox_pid = os.path.join(bbox_root, pid)

            types = [d for d in sorted(os.listdir(rgb_pid)) if os.path.isdir(os.path.join(rgb_pid, d))]
            for typ in types:
                rgb_typ = os.path.join(rgb_pid, typ)
                smpl_typ = os.path.join(smpl_pid, typ)
                bbox_typ = os.path.join(bbox_pid, typ)
                if not (os.path.isdir(smpl_typ) and os.path.isdir(bbox_typ)):
                    continue

                views = [d for d in sorted(os.listdir(rgb_typ)) if os.path.isdir(os.path.join(rgb_typ, d))]
                for view in views:
                    rgb_view = os.path.join(rgb_typ, view)
                    smpl_view = os.path.join(smpl_typ, view)
                    bbox_view = os.path.join(bbox_typ, view)
                    if not (os.path.isdir(smpl_view) and os.path.isdir(bbox_view)):
                        continue

                    rgb_imgs = sorted(
                        os.path.join(rgb_view, fn)
                        for fn in os.listdir(rgb_view)
                        if os.path.splitext(fn)[1].lower() in exts_rgb
                    )
                    if not rgb_imgs:
                        continue

                    for rgb_path in rgb_imgs:
                        stem = os.path.splitext(os.path.basename(rgb_path))[0]
                        smpl_path = _first_existing([
                            os.path.join(smpl_view, f"{stem}.png"),
                            os.path.join(smpl_view, f"{stem}.jpg"),
                            os.path.join(smpl_view, f"{stem}.jpeg"),
                        ])
                        bbox_path = os.path.join(bbox_view, f"{stem}.txt")

                        self.samples.append({
                            "rgb": rgb_path,
                            "smpl": smpl_path,
                            "bbox": bbox_path,
                            "id": pid,
                            "typ": typ,
                            "view": view,
                            "stem": stem,
                        })
                        self.ref_pool.setdefault((pid, typ), []).append(
                            {"rgb": rgb_path, "bbox": bbox_path, "view": view, "stem": stem}
                        )

        if len(self.samples) == 0:
            raise RuntimeError("No valid samples found. Check roots/partition.")

        pad_fill = 0
        self.transform = transforms.Compose(
            [
                SquarePad(fill=pad_fill),
                transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize(normalize_mean, normalize_std),
            ]
        )

    # ---------- BBox helpers ----------
    @staticmethod
    def _tokens_from_line(line: str) -> List[float]:
        nums = re.findall(r"[-+]?\d*\.?\d+", line)
        return [float(x) for x in nums[:4]]

    def _read_bbox(self, bbox_txt_path: str, W: int, H: int) -> Optional[Tuple[int, int, int, int]]:
        if not (bbox_txt_path and os.path.isfile(bbox_txt_path)):
            return None
        try:
            with open(bbox_txt_path, "r") as f:
                raw = None
                for ln in f:
                    ln = ln.strip()
                    if not ln:
                        continue
                    if re.search(r"\d", ln):
                        raw = ln
                        break
                if raw is None:
                    return None

            vals = self._tokens_from_line(raw)
            if len(vals) < 4:
                return None
            x, y, a, b = vals

            # normalized (cx, cy, w, h) in [0,1]
            if 0 <= x <= 1 and 0 <= y <= 1 and 0 <= a <= 1 and 0 <= b <= 1:
                cx, cy, ww, hh = x * W, y * H, a * W, b * H
                x1 = int(round(cx - ww / 2))
                y1 = int(round(cy - hh / 2))
                w = int(round(ww))
                h = int(round(hh))
                return self._clip_bbox(x1, y1, w, h, W, H)

            # x1 y1 x2 y2
            if a > x and b > y and a <= W and b <= H:
                x1, y1, x2, y2 = int(round(x)), int(round(y)), int(round(a)), int(round(b))
                return self._clip_bbox(x1, y1, x2 - x1, y2 - y1, W, H)

            # default: x y w h
            x1, y1 = int(round(x)), int(round(y))
            w, h = int(round(a)), int(round(b))
            return self._clip_bbox(x1, y1, w, h, W, H)

        except Exception:
            return None

    @staticmethod
    def _clip_bbox(x: int, y: int, w: int, h: int, W: int, H: int) -> Optional[Tuple[int, int, int, int]]:
        x = max(0, x); y = max(0, y)
        if w <= 0 or h <= 0:
            return None
        x2 = min(W, x + w); y2 = min(H, y + h)
        w = max(1, x2 - x); h = max(1, y2 - y)
        return (x, y, w, h)

    def _crop_by_bbox(self, img: Image.Image, bbox_txt_path: Optional[str]) -> Image.Image:
        W, H = img.size
        bbox = self._read_bbox(bbox_txt_path, W, H)
        if bbox is None:
            return img
        x, y, w, h = bbox
        return img.crop((x, y, x + w, y + h))

    # ---------- Dataset API ----------
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        it = self.samples[index]

        # target RGB
        rgb_img = Image.open(it["rgb"]).convert("RGB")
        rgb_img_c = self._crop_by_bbox(rgb_img, it.get("bbox"))

        # SMPL condition
        smpl_img = None
        try:
            if it.get("smpl"):
                smpl_img = Image.open(it["smpl"]).convert("RGB")
        except Exception:
            smpl_img = None
        smpl_img_c = self._crop_by_bbox(smpl_img, it.get("bbox")) if smpl_img is not None else rgb_img_c.copy()

        # ref image (prefer different view & frame)
        pool = self.ref_pool[(it["id"], it["typ"])]
        ref_rgb_path, ref_bbox_path = it["rgb"], it.get("bbox")
        if len(pool) > 1:
            candidates = [p for p in pool if p["stem"] != it["stem"] and p["view"] != it["view"]]
            if not candidates:
                candidates = [p for p in pool if p["stem"] != it["stem"]]
            if candidates:
                cand = random.choice(candidates)
                ref_rgb_path, ref_bbox_path = cand["rgb"], cand.get("bbox", ref_bbox_path)

        ref_img = Image.open(ref_rgb_path).convert("RGB")
        ref_img_c = self._crop_by_bbox(ref_img, ref_bbox_path)

        return {
            "rgb_img": self.transform(rgb_img_c),
            "smpl_img": self.transform(smpl_img_c),
            "ref_img": self.transform(ref_img_c),
        }

# ------------------------------
# IP-Adapter style projectors
# ------------------------------
class IPImageProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 2304, num_tokens: int = 8):
        super().__init__()
        self.num_tokens = num_tokens
        hidden = max(out_dim, in_dim)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, out_dim), nn.SiLU(),
            nn.Linear(out_dim, out_dim)
        )
        self.token_embed = nn.Parameter(torch.zeros(num_tokens, out_dim))
        nn.init.normal_(self.token_embed, std=0.02)

    def forward(self, img_emb: torch.Tensor) -> torch.Tensor:
        base = self.proj(img_emb)  # [B, out_dim]
        return base.unsqueeze(1) + self.token_embed[None, :, :]  # [B, T, D]

class ImageToCaptionProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 2304, num_tokens: int = 4):
        super().__init__()
        self.num_tokens = num_tokens
        hidden = max(out_dim, in_dim)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, out_dim), nn.SiLU(),
            nn.Linear(out_dim, out_dim)
        )
        self.token_embed = nn.Parameter(torch.zeros(num_tokens, out_dim))
        nn.init.normal_(self.token_embed, std=0.02)

    def forward(self, img_emb: torch.Tensor) -> torch.Tensor:
        base = self.proj(img_emb)
        return base.unsqueeze(1) + self.token_embed[None, :, :]

# ------------------------------
# LoRA setup via PEFT backend
# ------------------------------
def setup_lora_adapters(
    transformer,
    text_encoder=None,
    *,
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.0,
    adapter_name: str = "id_lora",
    target_modules: Optional[List[str]] = None,
    init_lora_weights: str = "gaussian",
):
    try:
        from peft import LoraConfig
    except Exception as e:
        raise RuntimeError("PEFT 未安装：请先 `pip install peft>=0.11`.") from e

    if target_modules is None:
        target_modules = ["to_q", "to_k", "to_v", "to_out.0"]

    lora_cfg = LoraConfig(
        r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
        target_modules=target_modules, init_lora_weights=init_lora_weights,
    )

    if hasattr(transformer, "add_adapter"):
        transformer.add_adapter(lora_cfg, adapter_name=adapter_name)
    else:
        raise AttributeError("transformer 不支持 add_adapter（缺少 PeftAdapterMixin）")

    if hasattr(transformer, "set_adapters"):
        transformer.set_adapters([adapter_name])

    # 只训练 LoRA
    for n, p in transformer.named_parameters():
        p.requires_grad = ("lora" in n.lower())

    if text_encoder is not None and hasattr(text_encoder, "add_adapter"):
        try:
            text_encoder.add_adapter(lora_cfg, adapter_name=adapter_name)
            if hasattr(text_encoder, "set_adapters"):
                text_encoder.set_adapters([adapter_name])
            for n, p in text_encoder.named_parameters():
                p.requires_grad = ("lora" in n.lower())
        except Exception as e:
            LOGGER.warning(f"text_encoder LoRA 跳过：{e}")

    return adapter_name

# ------------------------------
# Config
# ------------------------------
@dataclass
class TrainConfig:
    model_id: str = "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers"
    out_dir: str = "./output_sana_ipadapter"
    image_size: int = 512
    batch_size: int = 2
    grad_accum_steps: int = 1
    max_steps: int = 200000
    lr: float = 1e-4
    weight_decay: float = 0.0
    mixed_precision: Optional[str] = "bf16"
    seed: int = 347

    # conditioning
    caption_channels: int = 2304
    txt_len: int = 0
    id_tokens: int = 8
    smpl_tokens: int = 4
    use_smpl_tokens: bool = True

    # SCM / scheduler params
    max_timesteps: float = 1.57080
    guidance_scale: float = 4.5

    # LoRA
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0

    # logging
    log_every: int = 100
    vis_every: int = 500
    vis_n: int = 4
    wandb_project: str = "gait-vt"   # 你项目名
    wandb_run_name: Optional[str] = None
    wandb_off: bool = False

    # checkpointing
    ckpt_dir: str = "./output_sana_ipadapter/ckpts"
    save_every: int = 1000
    keep_last: int = 3
    resume: Optional[str] = None  # None | "auto" | "/path/to/ckpt_dir/step_xxxxxx"
    
    # ★ NEW: 采样与噪声尺度
    sigma_data: float = 0.5
    logit_mean: float = 0.2
    logit_std: float = 1.6

# ------------------------------
# Checkpoint helpers
# ------------------------------
def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def _list_step_dirs(ckpt_dir: str) -> List[str]:
    if not os.path.isdir(ckpt_dir):
        return []
    cand = []
    for name in os.listdir(ckpt_dir):
        full = os.path.join(ckpt_dir, name)
        if os.path.isdir(full) and name.startswith("step_"):
            try:
                _ = int(name.split("_")[-1])
                cand.append(full)
            except Exception:
                pass
    cand.sort(key=lambda d: int(os.path.basename(d).split("_")[-1]))
    return cand

def _latest_ckpt(ckpt_dir: str) -> Optional[str]:
    lst = _list_step_dirs(ckpt_dir)
    return lst[-1] if lst else None

def _prune_old_ckpts(ckpt_dir: str, keep_last: int):
    lst = _list_step_dirs(ckpt_dir)
    if len(lst) <= keep_last:
        return
    for d in lst[:-keep_last]:
        try:
            shutil.rmtree(d)
        except Exception:
            pass

# ★ NEW: Sana-Sprint 的角度采样（先在 σ 域采样，再映射到角度）
def compute_density_for_timestep_sampling_scm(
    batch_size: int,
    logit_mean: float = 0.2,
    logit_std: float = 1.6,
    sigma_data: float = 0.5,
    device: torch.device = torch.device("cpu"),
):
    """
    与官方 train_sana_sprint_diffusers 一致：
      sigma ~ LogNormal(mean=logit_mean, std=logit_std) （注意这里 mean/std 是对 log(sigma) 的正态）
      u = atan(sigma / sigma_data)
    返回：角度 u \in (0, pi/2)
    """
    sigma = torch.randn(batch_size, device=device) * logit_std + logit_mean  # N(mean, std)
    sigma = sigma.exp()  # LogNormal
    u = torch.atan(sigma / float(sigma_data))
    return u  # shape: [B]


# ---------------- Inference-like Visualization ----------------
@torch.no_grad()
def sample_inference_like(
    accelerator: Accelerator,
    transformer: SanaTransformer2DModel,
    vae: AutoencoderDC,
    scheduler: DPMSolverMultistepScheduler,
    id_proj: IPImageProjector,
    smpl_proj: Optional[ImageToCaptionProjector],
    clip_model: CLIPVisionModelWithProjection,
    clip_proc: CLIPImageProcessor,
    batch: dict,
    cfg: TrainConfig,
    model_dtype: torch.dtype,
):
    device = accelerator.device

    transformer_unwrapped = accelerator.unwrap_model(transformer)
    was_train = transformer_unwrapped.training
    transformer_unwrapped.eval()
    vae.eval()
    clip_model.eval()

    try:
        rgb = batch["rgb_img"].to(device)
        smpl = batch["smpl_img"].to(device)
        ref = batch["ref_img"].to(device)

        B = min(cfg.vis_n, rgb.shape[0])
        rgb, smpl, ref = rgb[:B], smpl[:B], ref[:B]

        ref_pils = [unnorm_minus1_1_to_pil(ref[i]) for i in range(B)]
        ref_inputs = clip_proc(images=ref_pils, return_tensors="pt").to(device)
        ref_feat = clip_model(**ref_inputs).image_embeds

        if cfg.use_smpl_tokens and smpl_proj is not None:
            smpl_pils = [unnorm_minus1_1_to_pil(smpl[i]) for i in range(B)]
            smpl_inputs = clip_proc(images=smpl_pils, return_tensors="pt").to(device)
            smpl_feat = clip_model(**smpl_inputs).image_embeds
        else:
            smpl_feat = None

        id_tokens = id_proj(ref_feat.to(next(id_proj.parameters()).dtype))
        if cfg.use_smpl_tokens and smpl_proj is not None and smpl_feat is not None:
            smpl_tokens = smpl_proj(smpl_feat.to(next(smpl_proj.parameters()).dtype))
            cond_tokens = torch.cat([id_tokens, smpl_tokens], dim=1)
        else:
            cond_tokens = id_tokens
        cond_tokens = cond_tokens.to(model_dtype)

        if cfg.txt_len > 0:
            txt_tokens = torch.zeros(B, cfg.txt_len, cfg.caption_channels, device=device, dtype=model_dtype)
            cond_tokens = torch.cat([txt_tokens, cond_tokens], dim=1)

        enc_mask = torch.ones(B, cond_tokens.shape[1], device=device, dtype=torch.long)

        timesteps, _ = retrieve_timesteps(
            scheduler,
            num_inference_steps=cfg.sample_steps,
            device=device,
            max_timesteps=cfg.sample_max_timesteps,
            intermediate_timesteps=cfg.sample_intermediate_t,
        )
        timesteps = timesteps[:-1]

        sigma_data = scheduler.config.sigma_data
        vae_scale = 2 ** (len(vae.config.encoder_block_out_channels) - 1)
        H = cfg.image_size // vae_scale
        W = cfg.image_size // vae_scale
        latent_ch = transformer_unwrapped.config.in_channels

        latents = torch.randn(B, latent_ch, H, W, device=device, dtype=torch.float32) * sigma_data

        if bool(getattr(transformer_unwrapped.config, "guidance_embeds", False)):
            g_scale = cfg.guidance_scale * float(getattr(transformer_unwrapped.config, "guidance_embeds_scale", 1.0))
            guidance = torch.full((B,), g_scale, device=device, dtype=model_dtype)
        else:
            guidance = None

        for t in timesteps:
            timestep = t.expand(B).to(device)
            latents_model_input = latents / sigma_data

            scm = torch.sin(timestep) / (torch.cos(timestep) + torch.sin(timestep))
            s = scm.view(B, 1, 1, 1)
            latent_model_input = latents_model_input * torch.sqrt(s**2 + (1.0 - s) ** 2)

            out = transformer_unwrapped(
                hidden_states=latent_model_input.to(model_dtype),
                encoder_hidden_states=cond_tokens,
                encoder_attention_mask=enc_mask,
                guidance=guidance,
                timestep=scm,
                return_dict=False,
            )
            eps_prime = out[0] if isinstance(out, (tuple, list)) else out.sample

            eps = ((1.0 - 2.0 * s) * latent_model_input +
                   (1.0 - 2.0 * s + 2.0 * s**2) * eps_prime) / torch.sqrt(s**2 + (1.0 - s) ** 2)
            eps = eps.float() * sigma_data

            latents, denoised = scheduler.step(eps, timestep, latents, return_dict=False)

        latents = denoised / sigma_data
        latents = (latents / vae.config.scaling_factor).to(vae.dtype)
        imgs = vae.decode(latents, return_dict=False)[0].float().clamp(-1, 1)

        gt_pils = [unnorm_minus1_1_to_pil(rgb[i]) for i in range(B)]
        ref_out = [unnorm_minus1_1_to_pil(ref[i]) for i in range(B)]
        smpl_out = [unnorm_minus1_1_to_pil(smpl[i]) for i in range(B)]
        pred_pils = [unnorm_minus1_1_to_pil(imgs[i]) for i in range(B)]

        return ref_out, smpl_out, gt_pils, pred_pils

    finally:
        transformer_unwrapped.train(was_train)
        vae.eval()
        clip_model.eval()

# ------------------------------
# Training
# ------------------------------
def train(cfg: TrainConfig, data_args):
    # --- force W&B online ---
    if not cfg.wandb_off:
        os.environ["WANDB_MODE"] = "online"

    accelerator = Accelerator(
        mixed_precision=cfg.mixed_precision,
        gradient_accumulation_steps=cfg.grad_accum_steps,
        log_with=None if cfg.wandb_off else "wandb",
    )
    set_seed(cfg.seed)
    _ensure_dir(cfg.out_dir)
    _ensure_dir(cfg.ckpt_dir)

    if not cfg.wandb_off:
        tracker_config = asdict(cfg).copy()
        # *** FIX: init_kwargs 必须是 dict，不能为 None ***
        init_kwargs = {"wandb": {}}
        if cfg.wandb_run_name:
            init_kwargs["wandb"]["name"] = cfg.wandb_run_name
        accelerator.init_trackers(
            project_name=cfg.wandb_project,
            config=tracker_config,
            init_kwargs=init_kwargs,
        )

    # 1) Models
    LOGGER.info("Loading VAE / Transformer / Scheduler / CLIP...")
    vae = AutoencoderDC.from_pretrained(cfg.model_id, subfolder="vae")
    transformer = SanaTransformer2DModel.from_pretrained(cfg.model_id, subfolder="transformer")
    scheduler = DPMSolverMultistepScheduler.from_pretrained(cfg.model_id, subfolder="scheduler")

    vae.requires_grad_(False).eval()

    # LoRA for Transformer
    _ = setup_lora_adapters(
        transformer,
        r=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        adapter_name="id_lora",
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    if hasattr(transformer, "enable_adapters"):
        transformer.enable_adapters()

    # CLIP vision encoder (frozen)
    clip_model = CLIPVisionModelWithProjection.from_pretrained("pretrained_weights/clip-image")
    clip_model.requires_grad_(False).eval()
    clip_proc = CLIPImageProcessor.from_pretrained("pretrained_weights/clip-image")

    # Projectors (trainable)
    id_proj = IPImageProjector(
        in_dim=clip_model.config.projection_dim,
        out_dim=cfg.caption_channels,
        num_tokens=cfg.id_tokens,
    )
    smpl_proj = ImageToCaptionProjector(
        in_dim=clip_model.config.projection_dim,
        out_dim=cfg.caption_channels,
        num_tokens=cfg.smpl_tokens,
    ) if cfg.use_smpl_tokens else None

    # Optimizer (train only LoRA + projectors)
    params = list(filter(lambda p: p.requires_grad, transformer.parameters())) + list(id_proj.parameters())
    if smpl_proj is not None:
        params += list(smpl_proj.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.999))

    # 2) Data
    train_set = SUSTech1KDatasetImages(
        rgb_root=data_args.rgb_root,
        smpl_root=data_args.smpl_root,
        bbox_root=data_args.bbox_root,
        partition_path=data_args.partition,
        image_size=cfg.image_size,
        is_train=True,
    )
    train_loader = DataLoader(
        train_set, batch_size=cfg.batch_size, shuffle=True,
        num_workers=8, pin_memory=True, drop_last=True
    )
    

    # 3) Prepare with accelerate
    if smpl_proj is not None:
        transformer, id_proj, smpl_proj, vae, clip_model, optimizer, train_loader = accelerator.prepare(
            transformer, id_proj, smpl_proj, vae, clip_model, optimizer, train_loader
        )
    else:
        transformer, id_proj, vae, clip_model, optimizer, train_loader = accelerator.prepare(
            transformer, id_proj, vae, clip_model, optimizer, train_loader
        )

    # --- DDP-safe access to dtype/config ---
    transformer_unwrapped = accelerator.unwrap_model(transformer)
    try:
        model_dtype = transformer_unwrapped.dtype
    except AttributeError:
        try:
            model_dtype = next(transformer.parameters()).dtype
        except StopIteration:
            model_dtype = torch.float32

    guidance_embeds_enabled = bool(getattr(transformer_unwrapped.config, "guidance_embeds", False))
    guidance_scale_in_model = float(getattr(transformer_unwrapped.config, "guidance_embeds_scale", 1.0))

    scaling_factor = vae.config.scaling_factor
    # sigma_data = scheduler.config.sigma_data =0.5
    # New Modified
    sigma_data = float(cfg.sigma_data) # =0.5
    # scaling_factor = vae.config.scaling_factor

    # ---- (Optional) resume ----
    global_step = 0
    if cfg.resume:
        ckpt_path = None
        if cfg.resume == "auto":
            ckpt_path = _latest_ckpt(cfg.ckpt_dir)
        elif os.path.isdir(cfg.resume):
            ckpt_path = cfg.resume
        if ckpt_path:
            accelerator.print(f"Resuming from checkpoint: {ckpt_path}")
            accelerator.load_state(ckpt_path)
            try:
                global_step = int(os.path.basename(ckpt_path).split("_")[-1])
            except Exception:
                global_step = 0
        else:
            accelerator.print("Requested resume but no checkpoint found; starting fresh.")

    # Train
    transformer.train()
    id_proj.train()
    if smpl_proj is not None:
        smpl_proj.train()

    pbar = tqdm(total=cfg.max_steps, initial=global_step, disable=not accelerator.is_main_process, desc="training")

    while global_step < cfg.max_steps:
        for batch in train_loader:
            if global_step >= cfg.max_steps:
                break

            with accelerator.accumulate(transformer):
                rgb = batch["rgb_img"].to(accelerator.device)    # [-1,1]
                smpl = batch["smpl_img"].to(accelerator.device)  # [-1,1]
                ref  = batch["ref_img"].to(accelerator.device)   # [-1,1]

                # --- VAE encode ---
                with torch.no_grad():
                    z = vae.encode(rgb).latent  # [B, 32, H/8, W/8]
                    z = z * scaling_factor * sigma_data

                # # --- SCM timestep & noise ---
                # B = z.shape[0]
                # t = torch.rand(B, device=z.device) * cfg.max_timesteps
                # noise = torch.randn_like(z) * sigma_data
                # cos_t = torch.cos(t).view(B, 1, 1, 1)
                # sin_t = torch.sin(t).view(B, 1, 1, 1)
                # x_t = cos_t * z + sin_t * noise
                
                # --- SCM timestep & noise (official sampling) ---
                B = z.shape[0]
                # ★ NEW: 使用 LogNormal→角度 的采样（与官方一致）
                t = compute_density_for_timestep_sampling_scm(
                        batch_size=B,
                        logit_mean=cfg.logit_mean,
                        logit_std=cfg.logit_std,
                        sigma_data=sigma_data,
                        device=z.device,
                )  # shape [B]
                noise = torch.randn_like(z) * sigma_data
                cos_t = torch.cos(t).view(B, 1, 1, 1)
                sin_t = torch.sin(t).view(B, 1, 1, 1)
                x_t = cos_t * z + sin_t * noise

                latents_model_input = x_t / sigma_data
                scm = (sin_t / (cos_t + sin_t)).view(B)
                s = scm.view(B, 1, 1, 1)
                latent_model_input = latents_model_input * torch.sqrt(s ** 2 + (1 - s) ** 2)

                # --- CLIP -> tokens ---
                with torch.no_grad():
                    # ref_inputs  = CLIPImageProcessor.from_pretrained("pretrained_weights/clip-image")(images=[unnorm_minus1_1_to_pil(ref[i])  for i in range(B)], return_tensors="pt").to(accelerator.device)
                    # smpl_inputs = CLIPImageProcessor.from_pretrained("pretrained_weights/clip-image")(images=[unnorm_minus1_1_to_pil(smpl[i]) for i in range(B)], return_tensors="pt").to(accelerator.device)
                    ref_pils  = [unnorm_minus1_1_to_pil(ref[i])  for i in range(B)]
                    smpl_pils = [unnorm_minus1_1_to_pil(smpl[i]) for i in range(B)]
                    ref_inputs  = clip_proc(images=ref_pils,  return_tensors="pt").to(accelerator.device)
                    smpl_inputs = clip_proc(images=smpl_pils, return_tensors="pt").to(accelerator.device)
                    ref_feat  = clip_model(**ref_inputs).image_embeds
                    smpl_feat = clip_model(**smpl_inputs).image_embeds

                id_tokens = id_proj(ref_feat)
                if cfg.use_smpl_tokens and smpl_proj is not None:
                    smpl_tokens = smpl_proj(smpl_feat)
                    cond_tokens = torch.cat([id_tokens, smpl_tokens], dim=1)
                else:
                    cond_tokens = id_tokens

                if cfg.txt_len > 0:
                    txt_tokens = torch.zeros(B, cfg.txt_len, cfg.caption_channels, device=cond_tokens.device, dtype=model_dtype)
                    cond_tokens = torch.cat([txt_tokens, cond_tokens], dim=1)

                enc_mask = torch.ones(B, cond_tokens.shape[1], device=cond_tokens.device, dtype=torch.long)

                if guidance_embeds_enabled:
                    guidance_val = cfg.guidance_scale * guidance_scale_in_model
                    guidance_arg = torch.full((B,), guidance_val, device=latent_model_input.device, dtype=model_dtype)
                else:
                    guidance_arg = None

                # --- Denoiser ---
                eps_hat_prime = transformer(
                    hidden_states=latent_model_input.to(model_dtype),
                    encoder_hidden_states=cond_tokens.to(model_dtype),
                    timestep=scm,
                    guidance=guidance_arg,
                    encoder_attention_mask=enc_mask,
                ).sample

                eps_hat = (
                    (1 - 2 * s) * latent_model_input + (1 - 2 * s + 2 * s ** 2) * eps_hat_prime
                ) / torch.sqrt(s ** 2 + (1 - s) ** 2)
                eps_hat = eps_hat.float() * sigma_data

                # --- Loss & step ---
                loss = F.mse_loss(eps_hat, noise)
                accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            global_step += 1

            # --- prints & scalars ---
            if accelerator.is_main_process and (global_step % cfg.log_every == 0):
                LOGGER.info(f"[step {global_step}] loss={loss.item():.6f}")
                accelerator.log({"train/loss": loss.item()}, step=global_step)

            # --- visualization ---
            if (not cfg.wandb_off) and accelerator.is_main_process and (global_step % cfg.vis_every == 0):
                with torch.no_grad():
                    den_latents = (x_t - sin_t * eps_hat) / torch.clamp(cos_t, min=1e-6)
                    pred_img = vae.decode((den_latents / sigma_data) / scaling_factor, return_dict=False)[0].float()
                    gt_img   = vae.decode((z          / sigma_data) / scaling_factor, return_dict=False)[0].float()
                    pred_img = pred_img.clamp(-1, 1)
                    gt_img   = gt_img.clamp(-1, 1)

                n_show = min(cfg.vis_n, B)
                ref_list  = [unnorm_minus1_1_to_pil(ref[i])     for i in range(n_show)]
                smpl_list = [unnorm_minus1_1_to_pil(smpl[i])    for i in range(n_show)]
                gt_list   = [unnorm_minus1_1_to_pil(gt_img[i])  for i in range(n_show)]
                pred_list = [unnorm_minus1_1_to_pil(pred_img[i])for i in range(n_show)]

                try:
                    import wandb
                    table = wandb.Table(columns=["step", "idx", "ref", "smpl", "gt", "pred"])
                    for i in range(n_show):
                        table.add_data(
                            int(global_step), int(i),
                            wandb.Image(ref_list[i]),
                            wandb.Image(smpl_list[i]),
                            wandb.Image(gt_list[i]),
                            wandb.Image(pred_list[i]),
                        )
                    wandb.log({"viz/table": table}, step=global_step)
                except Exception as e:
                    LOGGER.warning(f"W&B table log failed: {e}")

                # local dump
                try:
                    img_dir = os.path.join(cfg.out_dir, "images")
                    os.makedirs(img_dir, exist_ok=True)
                    for i in range(n_show):
                        base = os.path.join(img_dir, f"step{global_step:06d}_{i:02d}")
                        ref_list[i].save(  base + "_ref.jpg")
                        smpl_list[i].save( base + "_smpl.jpg")
                        gt_list[i].save(   base + "_gt.jpg")
                        pred_list[i].save( base + "_pred.jpg")
                except Exception as e:
                    LOGGER.warning(f"local image save failed: {e}")

            # --- periodic checkpoint ---
            if accelerator.is_main_process and (cfg.save_every > 0) and (global_step % cfg.save_every == 0):
                step_dir = os.path.join(cfg.ckpt_dir, f"step_{global_step:06d}")
                accelerator.print(f"Saving checkpoint to: {step_dir}")
                accelerator.save_state(step_dir)
                try:
                    with open(os.path.join(cfg.ckpt_dir, "latest.txt"), "w") as f:
                        f.write(step_dir)
                except Exception:
                    pass
                _prune_old_ckpts(cfg.ckpt_dir, cfg.keep_last)

            pbar.update(1)

    # Save adapters & projectors (final)
    if accelerator.is_main_process:
        LOGGER.info("Saving adapters and projectors...")
        transformer_unwrapped = accelerator.unwrap_model(transformer)
        save_dir = os.path.join(cfg.out_dir, "adapters_final")
        os.makedirs(save_dir, exist_ok=True)
        transformer_unwrapped.save_pretrained(save_dir)  # includes PEFT adapter
        torch.save(id_proj.state_dict(), os.path.join(cfg.out_dir, "ip_image_projector.pt"))
        if cfg.use_smpl_tokens and smpl_proj is not None:
            torch.save(smpl_proj.state_dict(), os.path.join(cfg.out_dir, "smpl_image_projector.pt"))

    if not cfg.wandb_off:
        accelerator.end_training()

# ------------------------------
# CLI
# ------------------------------
def build_argparser():
    p = argparse.ArgumentParser()

    # data
    p.add_argument("--rgb-root", type=str, required=True)
    p.add_argument("--smpl-root", type=str, required=True)
    p.add_argument("--bbox-root", type=str, required=True)
    p.add_argument("--partition", type=str, required=True)

    # model
    p.add_argument("--model-id", type=str, default="Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers")

    # train
    p.add_argument("--output-dir", type=str, default="./output_sana_ipadapter")
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--mixed-precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])

    # conditioning
    p.add_argument("--caption-channels", type=int, default=2304)
    p.add_argument("--txt-len", type=int, default=0)
    p.add_argument("--id-tokens", type=int, default=8)
    p.add_argument("--smpl-tokens", type=int, default=4)
    p.add_argument("--use-smpl-tokens", action="store_true")

    # scm/scheduler
    p.add_argument("--max-timesteps", type=float, default=1.57080)
    p.add_argument("--guidance-scale", type=float, default=4.5)

    # logging
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--vis-every", type=int, default=500)
    p.add_argument("--vis-n", type=int, default=1)
    p.add_argument("--wandb-project", type=str, default="gait-vt")
    p.add_argument("--wandb-run-name", type=str, default=None)
    p.add_argument("--wandb-off", action="store_true")

    # checkpointing
    p.add_argument("--ckpt-dir", type=str, default="./output_sana_ipadapter/ckpts")
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--keep-last", type=int, default=1)
    p.add_argument("--resume", type=str, default=None)  # None | auto | /path/to/step_xxxxxx
    
    # ★ NEW: SCM 采样分布
    p.add_argument("--sigma_data", type=float, default=0.5)
    p.add_argument("--logit_mean", type=float, default=0.2)
    p.add_argument("--logit_std", type=float, default=1.6)

    return p

def main():
    args = build_argparser().parse_args()

    cfg = TrainConfig(
        model_id=args.model_id,
        out_dir=args.output_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_steps=args.max_steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        mixed_precision=None if args.mixed_precision == "no" else args.mixed_precision,
        seed=args.seed,
        caption_channels=args.caption_channels,
        txt_len=args.txt_len,
        id_tokens=args.id_tokens,
        smpl_tokens=args.smpl_tokens,
        use_smpl_tokens=args.use_smpl_tokens,
        max_timesteps=args.max_timesteps,
        guidance_scale=args.guidance_scale,
        log_every=args.log_every,
        vis_every=args.vis_every,
        vis_n=args.vis_n,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        wandb_off=args.wandb_off,
        ckpt_dir=args.ckpt_dir,
        save_every=args.save_every,
        keep_last=args.keep_last,
        resume=args.resume,
        sigma_data=args.sigma_data,
        logit_mean=args.logit_mean,
        logit_std=args.logit_std,
    )

    class _Data: pass
    data = _Data()
    data.rgb_root = args.rgb_root
    data.smpl_root = args.smpl_root
    data.bbox_root = args.bbox_root
    data.partition = args.partition

    train(cfg, data)

if __name__ == "__main__":
    main()
