#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os, re, argparse, random
from typing import Optional, Tuple, List
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.transforms import functional as TF

from accelerate import Accelerator
from diffusers import DPMSolverMultistepScheduler
from diffusers.models import AutoencoderDC, SanaTransformer2DModel
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection


# ---------------- utils（与训练一致） ----------------
class SquarePad:
    def __init__(self, fill=0): self.fill = fill
    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == h: return img
        s = max(w, h)
        pl = (s - w) // 2
        pr = s - w - pl
        pt = (s - h) // 2
        pb = s - h - pt
        return TF.pad(img, padding=(pl, pt, pr, pb), fill=self.fill)

def _tokens_from_line(line: str) -> List[float]:
    nums = re.findall(r"[-+]?\d*\.?\d+", line)
    return [float(x) for x in nums[:4]]

def _clip_bbox(x: int, y: int, w: int, h: int, W: int, H: int) -> Optional[Tuple[int,int,int,int]]:
    x = max(0, x); y = max(0, y)
    if w <= 0 or h <= 0: return None
    x2 = min(W, x + w); y2 = min(H, y + h)
    w = max(1, x2 - x); h = max(1, y2 - y)
    return (x, y, w, h)

def read_bbox_file(bbox_txt_path: Optional[str], W: int, H: int) -> Optional[Tuple[int,int,int,int]]:
    if not (bbox_txt_path and os.path.isfile(bbox_txt_path)): return None
    try:
        raw = None
        with open(bbox_txt_path, "r") as f:
            for ln in f:
                ln = ln.strip()
                if not ln: continue
                if any(ch.isdigit() for ch in ln):
                    raw = ln; break
        if raw is None: return None
        x, y, a, b = _tokens_from_line(raw)

        # normalized cx,cy,w,h
        if 0 <= x <= 1 and 0 <= y <= 1 and 0 <= a <= 1 and 0 <= b <= 1:
            cx, cy, ww, hh = x * W, y * H, a * W, b * H
            x1 = int(round(cx - ww/2)); y1 = int(round(cy - hh/2))
            w  = int(round(ww));        h  = int(round(hh))
            return _clip_bbox(x1, y1, w, h, W, H)

        # x1 y1 x2 y2
        if a > x and b > y and a <= W and b <= H:
            x1, y1, x2, y2 = int(round(x)), int(round(y)), int(round(a)), int(round(b))
            return _clip_bbox(x1, y1, x2 - x1, y2 - y1, W, H)

        # x y w h
        x1, y1 = int(round(x)), int(round(y))
        w, h   = int(round(a)), int(round(b))
        return _clip_bbox(x1, y1, w, h, W, H)
    except Exception:
        return None

def crop_by_bbox(img: Image.Image, bbox_txt_path: Optional[str]) -> Image.Image:
    W, H = img.size
    bb = read_bbox_file(bbox_txt_path, W, H)
    if bb is None: return img
    x, y, w, h = bb
    return img.crop((x, y, x + w, y + h))

def tensor_to_pil01(x: torch.Tensor) -> Image.Image:
    x = (x.clamp(0,1) * 255.0).to(torch.uint8).cpu()
    return transforms.ToPILImage()(x)

def unnorm_minus1_1_to_pil(x: torch.Tensor) -> Image.Image:
    x = (x * 0.5 + 0.5).clamp(0,1)
    return tensor_to_pil01(x)

def latest_step_dir(ckpt_root: str) -> Optional[str]:
    if not os.path.isdir(ckpt_root): return None
    cand = []
    for name in os.listdir(ckpt_root):
        p = os.path.join(ckpt_root, name)
        if os.path.isdir(p) and name.startswith("step_"):
            try: cand.append((int(name.split("_")[-1]), p))
            except: pass
    cand.sort(key=lambda x: x[0])
    return cand[-1][1] if cand else None


# ------------- Projectors & LoRA（与训练相同） -------------
class IPImageProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 2304, num_tokens: int = 8):
        super().__init__()
        hidden = max(out_dim, in_dim)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, out_dim), nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.token_embed = nn.Parameter(torch.zeros(num_tokens, out_dim))
        nn.init.normal_(self.token_embed, std=0.02)
    def forward(self, img_emb: torch.Tensor) -> torch.Tensor:
        base = self.proj(img_emb)
        return base.unsqueeze(1) + self.token_embed[None, :, :]

class ImageToCaptionProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 2304, num_tokens: int = 4):
        super().__init__()
        hidden = max(out_dim, in_dim)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, out_dim), nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.token_embed = nn.Parameter(torch.zeros(num_tokens, out_dim))
        nn.init.normal_(self.token_embed, std=0.02)
    def forward(self, img_emb: torch.Tensor) -> torch.Tensor:
        base = self.proj(img_emb)
        return base.unsqueeze(1) + self.token_embed[None, :, :]

def setup_lora_adapters(transformer, r=8, lora_alpha=16, lora_dropout=0.0, adapter_name="id_lora"):
    from peft import LoraConfig
    lcfg = LoraConfig(
        r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
        target_modules=["to_q","to_k","to_v","to_out.0"],
        init_lora_weights="gaussian",
    )
    transformer.add_adapter(lcfg, adapter_name=adapter_name)
    if hasattr(transformer, "set_adapters"):
        transformer.set_adapters([adapter_name])
    return adapter_name


# ---------------- main（单步 SCM 与训练完全一致） ----------------
def main():
    ap = argparse.ArgumentParser()
    # 必填输入（未裁剪）
    ap.add_argument("--rgb", type=str, required=True)
    ap.add_argument("--smpl", type=str, required=True)
    ap.add_argument("--bbox", type=str, required=True, help="对应 rgb 的 bbox txt")
    ap.add_argument("--smpl-bbox", type=str, default=None, help="如不提供，默认与 --bbox 相同")

    # 模型与权重
    ap.add_argument("--model-id", type=str, default="pretrained_weights/sana")
    ap.add_argument("--ckpt-root", type=str, default="./runs/sana_ipadapter_bs4_imgs512_accumulate4/ckpts")
    ap.add_argument("--ckpt-dir", type=str, default=None, help="可直接指定 step_xxxxxx 目录")
    ap.add_argument("--clip-path", type=str, default="pretrained_weights/clip-image")

    # 与训练配置相同的超参（没有 steps）
    ap.add_argument("--image-size", type=int, default=512)
    ap.add_argument("--caption-channels", type=int, default=2304)
    ap.add_argument("--id-tokens", type=int, default=8)
    ap.add_argument("--smpl-tokens", type=int, default=4)
    ap.add_argument("--use-smpl-tokens", action="store_true")  # 训练时用了就加上
    ap.add_argument("--txt-len", type=int, default=0)
    ap.add_argument("--max-timesteps", type=float, default=1.57080)
    ap.add_argument("--guidance-scale", type=float, default=4.5)
    ap.add_argument("--mixed-precision", type=str, default="bf16", choices=["no","fp16","bf16"])
    ap.add_argument("--seed", type=int, default=1234)

    ap.add_argument("--out", type=str, default="./samples/test_single.png")
    args = ap.parse_args()

    if args.smpl_bbox is None:
        args.smpl_bbox = args.bbox

    # Accelerator（与训练相同精度）
    mp = None if args.mixed_precision == "no" else args.mixed_precision
    accelerator = Accelerator(mixed_precision=mp)
    device = accelerator.device
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # 1) 模型骨干
    vae = AutoencoderDC.from_pretrained(args.model_id, subfolder="vae")
    transformer = SanaTransformer2DModel.from_pretrained(args.model_id, subfolder="transformer")
    scheduler = DPMSolverMultistepScheduler.from_pretrained(args.model_id, subfolder="scheduler")  # 仅取 sigma_data

    # LoRA 适配器（必须先挂上再 load_state）
    setup_lora_adapters(transformer, r=8, lora_alpha=16, lora_dropout=0.0, adapter_name="id_lora")

    # 冻结 CLIP，与训练一致
    clip_model = CLIPVisionModelWithProjection.from_pretrained(args.clip_path)
    clip_model.requires_grad_(False).eval()
    clip_proc = CLIPImageProcessor.from_pretrained(args.clip_path)

    # projector
    id_proj = IPImageProjector(clip_model.config.projection_dim, args.caption_chapters if hasattr(args,"caption_chapters") else args.caption_channels, args.id_tokens)
    smpl_proj = ImageToCaptionProjector(clip_model.config.projection_dim, args.caption_channels, args.smpl_tokens) if args.use_smpl_tokens else None

    # 假优化器（为了让 accelerate.load_state 恢复 projector/LoRA）
    trainable = [p for p in transformer.parameters() if p.requires_grad] + list(id_proj.parameters())
    if smpl_proj is not None:
        trainable += list(smpl_proj.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)

    # 准备并加载 checkpoint
    if smpl_proj is not None:
        transformer, id_proj, smpl_proj, vae, clip_model, optimizer = accelerator.prepare(
            transformer, id_proj, smpl_proj, vae, clip_model, optimizer
        )
    else:
        transformer, id_proj, vae, clip_model, optimizer = accelerator.prepare(
            transformer, id_proj, vae, clip_model, optimizer
        )

    ckpt_dir = args.ckpt_dir or latest_step_dir(args.ckpt_root)
    assert ckpt_dir and os.path.isdir(ckpt_dir), f"未找到 checkpoint：{args.ckpt_dir or args.ckpt_root}"
    accelerator.print(f"[Load] {ckpt_dir}")
    accelerator.load_state(ckpt_dir)

    transformer.eval(); id_proj.eval()
    if smpl_proj is not None: smpl_proj.eval()
    vae.eval()

    # 与训练一致的图像预处理
    norm = transforms.Normalize((0.5,)*3, (0.5,)*3)
    to_tensor = transforms.ToTensor()
    pad_resize = transforms.Compose([
        SquarePad(fill=0),
        transforms.Resize((args.image_size, args.image_size), interpolation=transforms.InterpolationMode.BILINEAR),
    ])
    def prep_tensor(img_path: str, bbox_txt: Optional[str]) -> torch.Tensor:
        img = Image.open(img_path).convert("RGB")
        img = crop_by_bbox(img, bbox_txt)
        img = pad_resize(img)
        ten = to_tensor(img)
        ten = norm(ten)
        return ten

    # B=1 batch
    rgb = prep_tensor(args.rgb, args.bbox).unsqueeze(0).to(device)   # [-1,1]
    smpl = prep_tensor(args.smpl, args.smpl_bbox).unsqueeze(0).to(device)

    # CLIP 条件：严格复刻训练做法（先反归一化为 PIL 再进 CLIP）
    with torch.no_grad():
        ref_inputs  = clip_proc(images=[unnorm_minus1_1_to_pil(rgb[0])],  return_tensors="pt").to(device)
        smpl_inputs = clip_proc(images=[unnorm_minus1_1_to_pil(smpl[0])], return_tensors="pt").to(device)
        ref_feat  = clip_model(**ref_inputs).image_embeds
        smpl_feat = clip_model(**smpl_inputs).image_embeds

    id_tokens = id_proj(ref_feat)
    if args.use_smpl_tokens and smpl_proj is not None:
        smpl_tokens = smpl_proj(smpl_feat)
        cond_tokens = torch.cat([id_tokens, smpl_tokens], dim=1)
    else:
        cond_tokens = id_tokens

    if args.txt_len > 0:
        zeros_txt = torch.zeros(1, args.txt_len, cond_tokens.shape[-1],
                                device=cond_tokens.device, dtype=cond_tokens.dtype)
        cond_tokens = torch.cat([zeros_txt, cond_tokens], dim=1)

    enc_mask = torch.ones(1, cond_tokens.shape[1], device=device, dtype=torch.long)

    # DDP-safe dtype & guidance
    trans_unwrap = accelerator.unwrap_model(transformer)
    model_dtype = next(transformer.parameters()).dtype
    guidance_enabled = bool(getattr(trans_unwrap.config, "guidance_embeds", False))
    guidance_scale_in_model = float(getattr(trans_unwrap.config, "guidance_embeds_scale", 1.0))
    guidance_arg = (torch.full((1,), args.guidance_scale * guidance_scale_in_model,
                               device=device, dtype=cond_tokens.dtype)
                    if guidance_enabled else None)

    # 训练同式：VAE encode → 乘 scaling_factor*sigma_data
    scaling_factor = vae.config.scaling_factor
    sigma_data = scheduler.config.sigma_data

    with torch.no_grad():
        z = vae.encode(rgb).latent
        z = z * scaling_factor * sigma_data

        # 采样一次 t（与训练一致：U[0, max_timesteps]）
        t = torch.rand(1, device=device) * float(args.max_timesteps)
        cos_t = torch.cos(t).view(1,1,1,1)
        sin_t = torch.sin(t).view(1,1,1,1)

        noise = torch.randn_like(z) * sigma_data
        x_t = cos_t * z + sin_t * noise

        latents_model_input = x_t / sigma_data
        scm = (sin_t / (cos_t + sin_t)).view(1)               # [B]
        s = scm.view(1,1,1,1)
        denom = torch.sqrt(s ** 2 + (1 - s) ** 2)
        latent_model_input = latents_model_input * denom

        eps_hat_prime = transformer(
            hidden_states=latent_model_input.to(model_dtype),
            encoder_hidden_states=cond_tokens.to(model_dtype),
            timestep=scm,                        # 关键：传 s（与训练完全一致）
            guidance=guidance_arg,
            encoder_attention_mask=enc_mask,
        ).sample

        eps_hat = ((1 - 2*s) * (x_t / sigma_data) + (1 - 2*s + 2*s**2) * eps_hat_prime) / denom
        eps_hat = eps_hat.float() * sigma_data

        den_latents = (x_t - sin_t * eps_hat) / torch.clamp(cos_t, min=1e-6)

        img = vae.decode((den_latents / sigma_data) / scaling_factor, return_dict=False)[0].float()
        img = img.clamp(-1, 1)
        out_pil = unnorm_minus1_1_to_pil(img[0])
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        out_pil.save(args.out)
        accelerator.print(f"[Save] {args.out}")

if __name__ == "__main__":
    main()