#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os, re, json, argparse, random
from typing import Optional, Tuple, List, Dict, Union
from PIL import Image

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.transforms import functional as TF
from tqdm.auto import tqdm

import inspect
from accelerate import Accelerator
# from diffusers import DPMSolverMultistepScheduler  # 只用来取 sigma_data
from diffusers.schedulers import SCMScheduler
from diffusers.models import AutoencoderDC, SanaTransformer2DModel
from transformers import CLIPVisionModelWithProjection, CLIPImageProcessor

# ---------------- utils（与训练一致） ----------------
class SquarePad:
    def __init__(self, fill=0): self.fill = fill
    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == h: return img
        s = max(w, h)
        pl = (s - w) // 2; pr = s - w - pl
        pt = (s - h) // 2; pb = s - h - pt
        return TF.pad(img, padding=(pl, pt, pr, pb), fill=self.fill)

def _tokens_from_line(line: str):
    nums = re.findall(r"[-+]?\d*\.?\d+", line)
    return [float(x) for x in nums[:4]]

def _clip_bbox(x, y, w, h, W, H):
    x = max(0, x); y = max(0, y)
    if w <= 0 or h <= 0: return None
    x2 = min(W, x + w); y2 = min(H, y + h)
    return (x, y, max(1, x2 - x), max(1, y2 - y))

def read_bbox_file(bbox_txt_path: Optional[str], W: int, H: int):
    if not (bbox_txt_path and os.path.isfile(bbox_txt_path)): return None
    try:
        raw = None
        with open(bbox_txt_path, "r") as f:
            for ln in f:
                ln = ln.strip()
                if ln and any(ch.isdigit() for ch in ln):
                    raw = ln; break
        if raw is None: return None
        x, y, a, b = _tokens_from_line(raw)
        if 0 <= x <= 1 and 0 <= y <= 1 and 0 <= a <= 1 and 0 <= b <= 1:
            cx, cy, ww, hh = x*W, y*H, a*W, b*H
            return _clip_bbox(int(round(cx - ww/2)), int(round(cy - hh/2)), int(round(ww)), int(round(hh)), W, H)
        if a > x and b > y and a <= W and b <= H:
            return _clip_bbox(int(round(x)), int(round(y)), int(round(a-x)), int(round(b-y)), W, H)
        return _clip_bbox(int(round(x)), int(round(y)), int(round(a)), int(round(b)), W, H)
    except Exception:
        return None

def crop_by_bbox(img: Image.Image, bbox_txt: Optional[str]) -> Image.Image:
    W, H = img.size
    bb = read_bbox_file(bbox_txt, W, H)
    if bb is None: return img
    x, y, w, h = bb
    return img.crop((x, y, x+w, y+h))

def tensor_to_pil01(x: torch.Tensor) -> Image.Image:
    x = (x.clamp(0,1)*255).to(torch.uint8).cpu()
    return transforms.ToPILImage()(x)

def unnorm_minus1_1_to_pil(x: torch.Tensor) -> Image.Image:
    return tensor_to_pil01((x*0.5+0.5).clamp(0,1))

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

# ---------------- Projectors（与训练一致） ----------------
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
    def forward(self, img_emb):  # [B, Din] -> [B, T, Dout]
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
    def forward(self, img_emb):
        base = self.proj(img_emb)
        return base.unsqueeze(1) + self.token_embed[None, :, :]

def setup_lora_adapters(tfm, r=8, lora_alpha=16, lora_dropout=0.0, name="id_lora"):
    from peft import LoraConfig
    lcfg = LoraConfig(
        r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
        target_modules=["to_q","to_k","to_v","to_out.0"],
        init_lora_weights="gaussian",
    )
    tfm.add_adapter(lcfg, adapter_name=name)
    if hasattr(tfm, "set_adapters"): tfm.set_adapters([name])
    if hasattr(tfm, "enable_adapters"): tfm.enable_adapters()
    return name

# ---------------- 数据索引 + 分组：确保 ref/smpl 不同 (typ,view) ----------------
def index_groups(rgb_root, smpl_root, bbox_root, partition_path, is_train, exts=(".jpg",".jpeg",".png")):
    with open(partition_path, "r") as f:
        part = json.load(f)
    split_ids = part["TRAIN_SET"] if is_train else part["TEST_SET"]

    rgb_ids  = set(os.listdir(rgb_root))  if os.path.isdir(rgb_root)  else set()
    smpl_ids = set(os.listdir(smpl_root)) if os.path.isdir(smpl_root) else set()
    bbox_ids = set(os.listdir(bbox_root)) if os.path.isdir(bbox_root) else set()
    valid_ids = [pid for pid in split_ids if (pid in rgb_ids and pid in smpl_ids and pid in bbox_ids)]

    id2groups: Dict[str, Dict[Tuple[str,str], List[Dict]]] = {}
    for pid in valid_ids:
        id2groups[pid] = {}
        rgb_pid, smpl_pid, bbox_pid = (os.path.join(rgb_root,pid),
                                       os.path.join(smpl_root,pid),
                                       os.path.join(bbox_root,pid))
        types = [d for d in sorted(os.listdir(rgb_pid)) if os.path.isdir(os.path.join(rgb_pid, d))]
        for typ in types:
            rgb_typ, smpl_typ, bbox_typ = (os.path.join(rgb_pid,typ),
                                           os.path.join(smpl_pid,typ),
                                           os.path.join(bbox_pid,typ))
            if not (os.path.isdir(smpl_typ) and os.path.isdir(bbox_typ)): continue
            views = [d for d in sorted(os.listdir(rgb_typ)) if os.path.isdir(os.path.join(rgb_typ, d))]
            for view in views:
                rgb_view, smpl_view, bbox_view = (os.path.join(rgb_typ,view),
                                                  os.path.join(smpl_typ,view),
                                                  os.path.join(bbox_typ,view))
                if not (os.path.isdir(smpl_view) and os.path.isdir(bbox_view)): continue
                frames = []
                for fn in sorted(os.listdir(rgb_view)):
                    if os.path.splitext(fn)[1].lower() not in exts: continue
                    stem = os.path.splitext(fn)[0]
                    rgb_path = os.path.join(rgb_view, fn)
                    smpl_path = None
                    for ext in (".png",".jpg",".jpeg"):
                        p = os.path.join(smpl_view, f"{stem}{ext}")
                        if os.path.isfile(p): smpl_path = p; break
                    bbox_path = os.path.join(bbox_view, f"{stem}.txt")
                    frames.append(dict(stem=stem, rgb=rgb_path, smpl=smpl_path, bbox=bbox_path,
                                       id=pid, typ=typ, view=view))
                if frames:
                    id2groups[pid][(typ,view)] = frames
    return id2groups

def pick_ref_smpl_pair(groups: Dict[Tuple[str,str], List[Dict]]):
    keys = list(groups.keys())
    if len(keys) == 0: return None
    if len(keys) == 1:
        frames = groups[keys[0]]
        if len(frames) < 2: return None
        ref, smpl = random.sample(frames, 2)
        return ref, smpl
    ref_k, smpl_k = random.sample(keys, 2)
    ref = random.choice(groups[ref_k])
    smpl = random.choice(groups[smpl_k])
    return ref, smpl

# ---------------- 单次“一步 SCM”推理（无 scheduler.step） ----------------
@torch.no_grad()
def infer_one_1step_img2img(
    ref_img: torch.Tensor, smpl_img: torch.Tensor,
    transformer, vae, clip_model, clip_proc, id_proj, smpl_proj,
    max_timesteps: float, guidance_scale: float,
    out_base: str, device: torch.device, sigma_data: float
):
    # 条件 token
    ref_inputs  = clip_proc(images=[unnorm_minus1_1_to_pil(ref_img[0])],  return_tensors="pt").to(device)
    smpl_inputs = clip_proc(images=[unnorm_minus1_1_to_pil(smpl_img[0])], return_tensors="pt").to(device)
    ref_feat  = clip_model(**ref_inputs).image_embeds
    smpl_feat = clip_model(**smpl_inputs).image_embeds

    id_tokens   = id_proj(ref_feat)
    cond_tokens = torch.cat([id_tokens, smpl_proj(smpl_feat)], dim=1) if smpl_proj is not None else id_tokens
    # cond_tokens = smpl_proj(smpl_feat) if smpl_proj is not None else id_tokens

    B = 1
    enc_mask = torch.ones(B, cond_tokens.shape[1], device=device, dtype=torch.long)

    model_dtype = next(transformer.parameters()).dtype
    guidance_enabled = bool(getattr(transformer.config, "guidance_embeds", False))
    gs_in_model = float(getattr(transformer.config, "guidance_embeds_scale", 1.0))
    guidance_arg = torch.full((B,), guidance_scale * gs_in_model, device=device, dtype=cond_tokens.dtype) if guidance_enabled else None

    scaling_factor = vae.config.scaling_factor

    # Encode smpl RGB -> z
    z = vae.encode(ref_img).latent + vae.encode(smpl_img).latent
    # z = vae.encode(ref_img).latent
    z = z * scaling_factor * sigma_data

    # 采样单个 t（与训练一致）
    t = torch.rand(B, device=device) * float(max_timesteps)
    cos_t = torch.cos(t).view(B,1,1,1)
    sin_t = torch.sin(t).view(B,1,1,1)

    # 加噪得到 x_t
    noise = torch.randn_like(z) * sigma_data
    x_t = cos_t * z + sin_t * noise

    # 构造 transformer 输入
    latents_model_input = x_t / sigma_data
    s = (sin_t / (cos_t + sin_t))                  # [B,1,1,1]
    denom = torch.sqrt(s**2 + (1 - s)**2)
    latent_model_input = latents_model_input * denom

    # 预测一次 eps'
    eps_hat_prime = transformer(
        hidden_states=latent_model_input.to(model_dtype),
        encoder_hidden_states=cond_tokens.to(model_dtype),
        encoder_attention_mask=enc_mask,
        guidance=guidance_arg,
        timestep=s.view(B).to(model_dtype),
    ).sample

    # 还原 eps（训练同式）并反推 ẑ
    eps_hat = ((1 - 2*s) * (x_t / sigma_data) + (1 - 2*s + 2*s**2) * eps_hat_prime) / denom
    eps_hat = eps_hat.float() * sigma_data

    z_pred = (x_t - sin_t * eps_hat) / torch.clamp(cos_t, min=1e-6)

    # 解码
    pred = vae.decode((z_pred / sigma_data) / scaling_factor, return_dict=False)[0].float().clamp(-1,1)

    # 保存
    os.makedirs(os.path.dirname(out_base), exist_ok=True)
    unnorm_minus1_1_to_pil(ref_img[0]).save(out_base + "_ref.jpg")
    unnorm_minus1_1_to_pil(smpl_img[0]).save(out_base + "_smpl.jpg")
    unnorm_minus1_1_to_pil(pred[0]).save(out_base + "_pred.jpg")
    
def _filter_kwargs(fn, **kwargs):
    sig = inspect.signature(fn).parameters
    return {k: v for k, v in kwargs.items() if k in sig}

def retrieve_timesteps(
    scheduler,
    num_inference_steps: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
    timesteps: Optional[List[int]] = None,
    sigmas: Optional[List[float]] = None,
    **kwargs,
):
    """
    与 SanaSprintPipeline 接口一致，但会过滤掉 scheduler 不认识的 kwargs（例如 max_timesteps / intermediate_timesteps）。
    """
    if timesteps is not None and sigmas is not None:
        raise ValueError("Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values")

    if timesteps is not None:
        accepts_timesteps = "timesteps" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accepts_timesteps:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__} does not support custom `timesteps`."
            )
        scheduler.set_timesteps(timesteps=timesteps, device=device, **_filter_kwargs(scheduler.set_timesteps, **kwargs))
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    elif sigmas is not None:
        accept_sigmas = "sigmas" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accept_sigmas:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__} does not support custom `sigmas`."
            )
        scheduler.set_timesteps(sigmas=sigmas, device=device, **_filter_kwargs(scheduler.set_timesteps, **kwargs))
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    else:
        # 这里会自动过滤掉 max_timesteps / intermediate_timesteps 等不被支持的 kwargs
        scheduler.set_timesteps(num_inference_steps, device=device, **_filter_kwargs(scheduler.set_timesteps, **kwargs))
        timesteps = scheduler.timesteps

    return timesteps, num_inference_steps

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
    
@torch.no_grad()
def infer_one_1step_img2img2(
    ref_img: torch.Tensor,
    smpl_img: torch.Tensor,
    transformer,
    vae,
    clip_model,
    clip_proc,
    id_proj,
    smpl_proj,
    max_timesteps: float,
    guidance_scale: float,
    out_base: str,
    device: torch.device,
    sigma_data: float,
    scheduler,
    num_inference_steps: int = 2,
    intermediate_timesteps: float = 1.3,
):
    """
    纯噪声起步的 Sana-Sprint 采样版本：
      - 不再用 compute_density_for_timestep_sampling_scm
      - scheduler 用自己的 timesteps
      - transformer 用从 timesteps 推出来的 SCM 标量 s
    """
    # ===== 1. 条件 token（跟你原来一样） =====
    ref_inputs  = clip_proc(images=[unnorm_minus1_1_to_pil(ref_img[0])],  return_tensors="pt").to(device)
    smpl_inputs = clip_proc(images=[unnorm_minus1_1_to_pil(smpl_img[0])], return_tensors="pt").to(device)
    ref_feat  = clip_model(**ref_inputs).image_embeds
    smpl_feat = clip_model(**smpl_inputs).image_embeds

    id_tokens = id_proj(ref_feat)                                                   # [B, T_id, C]
    if smpl_proj is not None:
        smpl_tokens = smpl_proj(smpl_feat)                                          # [B, T_smpl, C]
        cond_tokens = torch.cat([id_tokens, smpl_tokens], dim=1)                    # [B, T, C]
    else:
        cond_tokens = id_tokens
    B = cond_tokens.shape[0]

    enc_mask = torch.ones(B, cond_tokens.shape[1], device=device, dtype=torch.long)

    # ===== 2. guidance（跟训练时逻辑一致） =====
    model_dtype = next(transformer.parameters()).dtype
    guidance_enabled = bool(getattr(transformer.config, "guidance_embeds", False))
    gs_in_model = float(getattr(transformer.config, "guidance_embeds_scale", 1.0))
    if guidance_enabled:
        guidance_arg = torch.full(
            (B,),
            guidance_scale * gs_in_model,
            device=device,
            dtype=cond_tokens.dtype,
        )
    else:
        guidance_arg = None

    # ===== 3. timesteps：完全照 scheduler 的节奏 =====
    timesteps, num_inference_steps = retrieve_timesteps(
        scheduler,
        num_inference_steps=num_inference_steps,
        device=device,
        timesteps=None,
        sigmas=None,
        max_timesteps=max_timesteps,
        intermediate_timesteps=intermediate_timesteps,
    )
    # 官方 SanaSprint 会把最后一个时间点去掉（最后一步只用 denoised）
    timesteps = timesteps[:-1]

    # ===== 4. 纯噪声 latent 初始化 =====
    height, width = ref_img.shape[2], ref_img.shape[3]
    latent_channels = transformer.config.in_channels
    if hasattr(vae.config, "encoder_block_out_channels"):
        vae_scale_factor = 2 ** (len(vae.config.encoder_block_out_channels) - 1)
    else:
        vae_scale_factor = 32  # Sana-Sprint 默认 32，下不下行你可以 print 一下 config 确认

    latents = torch.randn(
        B,
        latent_channels,
        height // vae_scale_factor,
        width // vae_scale_factor,
        device=device,
        dtype=torch.float32,
    ) * sigma_data

    # ===== 5. scheduler.step 的额外参数（eta / generator） =====
    def _prepare_extra_step_kwargs(scheduler_obj):
        extra = {}
        sig = set(inspect.signature(scheduler_obj.step).parameters.keys())
        if "eta" in sig:
            extra["eta"] = 0.0
        if "generator" in sig:
            extra["generator"] = None
        return extra

    extra_step_kwargs = _prepare_extra_step_kwargs(scheduler)

    # ===== 6. 去噪循环：核心修正在这里 =====
    transformer_dtype = transformer.dtype
    denoised_like = None

    for t in timesteps:
        # 6.1 scheduler 的 timestep：直接用 scheduler.timesteps
        timestep = t.expand(B).to(device)            # [B]

        # 6.2 x_t / sigma_data
        latents_model_input = latents / sigma_data   # [B, C, H', W']

        # 6.3 从 scheduler 的 timestep 推出 SCM 标量 s
        scm_timestep = torch.sin(timestep) / (torch.cos(timestep) + torch.sin(timestep))  # [B]
        s = scm_timestep.view(-1, 1, 1, 1)                                              # [B,1,1,1]

        denom = torch.sqrt(s**2 + (1 - s) ** 2)
        latent_model_input = latents_model_input * denom

        # 6.4 进 transformer：timestep 传的是 scm_timestep（即 s），而不是 scheduler 的 t
        noise_pred = transformer(
            hidden_states=latent_model_input.to(dtype=transformer_dtype),
            encoder_hidden_states=cond_tokens.to(dtype=transformer_dtype),
            encoder_attention_mask=enc_mask,
            guidance=guidance_arg,
            timestep=scm_timestep.to(dtype=transformer_dtype),
            return_dict=False,
        )[0]

        # 6.5 从 trigflow 输出还原回 eps 形式（跟训练完全一致）
        noise_pred = (
            (1 - 2 * s) * latent_model_input
            + (1 - 2 * s + 2 * s**2) * noise_pred
        ) / denom
        noise_pred = noise_pred.float() * sigma_data

        # 6.6 scheduler 往前走一步：这里的 timestep 是 scheduler 的 t
        latents, denoised = scheduler.step(
            noise_pred,
            timestep,
            latents,
            return_dict=False,
            **extra_step_kwargs,
        )

        # 有的 scheduler 会额外给“去噪后的 latent”
        denoised_like = denoised

    # ===== 7. 解码成图 =====
    if denoised_like is None:
        denoised_like = latents

    latents = denoised_like / sigma_data
    latents = (latents / vae.config.scaling_factor).to(vae.dtype)
    pred = vae.decode(latents, return_dict=False)[0].float().clamp(-1, 1)

    # ===== 8. 保存可视化 =====
    os.makedirs(os.path.dirname(out_base), exist_ok=True)
    unnorm_minus1_1_to_pil(ref_img[0]).save(out_base + "_ref.jpg")
    unnorm_minus1_1_to_pil(smpl_img[0]).save(out_base + "_smpl.jpg")
    unnorm_minus1_1_to_pil(pred[0]).save(out_base + "_pred.jpg")


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    # 数据
    ap.add_argument("--rgb-root",  type=str, required=True)
    ap.add_argument("--smpl-root", type=str, required=True)
    ap.add_argument("--bbox-root", type=str, required=True)
    ap.add_argument("--partition", type=str, required=True)

    # 模型与权重
    ap.add_argument("--model-id",  type=str, default="pretrained_weights/sana")
    ap.add_argument("--ckpt-root", type=str, default="./runs/sana_ipadapter_bs4_imgs512_accumulate4/ckpts")
    ap.add_argument("--ckpt-dir",  type=str, default=None)
    ap.add_argument("--clip-path", type=str, default="pretrained_weights/clip-image")

    # 与训练一致的通道/尺寸/超参
    ap.add_argument("--image-size",       type=int,   default=512)
    ap.add_argument("--caption-channels", type=int,   default=2304)
    ap.add_argument("--id-tokens",        type=int,   default=8)
    ap.add_argument("--smpl-tokens",      type=int,   default=4)
    ap.add_argument("--use-smpl-tokens",  action="store_true")
    ap.add_argument("--txt-len",          type=int,   default=0)
    ap.add_argument("--max-timesteps",    type=float, default=1.57080)
    ap.add_argument("--guidance-scale",   type=float, default=4.5)
    ap.add_argument("--mixed-precision",  type=str,   default="bf16", choices=["no","fp16","bf16"])
    ap.add_argument("--seed",             type=int,   default=347)

    # 采样策略（保持你的需求）
    ap.add_argument("--num-ids",          type=int,   default=20)
    ap.add_argument("--trials-per-id",    type=int,   default=2)
    ap.add_argument("--out-dir",          type=str,   default="./runs/batch_img2img_1step")
    args = ap.parse_args()

    random.seed(args.seed); torch.manual_seed(args.seed)

    # 数据索引（TEST_SET）
    id2groups = index_groups(args.rgb_root, args.smpl_root, args.bbox_root, args.partition, is_train=False)
    valid_ids = [pid for pid,g in id2groups.items() if len(g) > 0]
    if not valid_ids:
        raise RuntimeError("TEST_SET 下无可用样本。")
    pick_ids = random.sample(valid_ids, k=min(args.num_ids, len(valid_ids)))

    # Accelerator & 模型
    mp = None if args.mixed_precision == "no" else args.mixed_precision
    accelerator = Accelerator(mixed_precision=mp)
    device = accelerator.device

    vae = AutoencoderDC.from_pretrained(args.model_id, subfolder="vae")
    transformer = SanaTransformer2DModel.from_pretrained(args.model_id, subfolder="transformer")
    # 只为拿到 sigma_data（与训练一致）
    # scheduler = DPMSolverMultistepScheduler.from_pretrained(args.model_id, subfolder="scheduler")
    scheduler = SCMScheduler.from_pretrained(args.model_id, subfolder="scheduler")
    sigma_data = float(scheduler.config.sigma_data)

    # LoRA 结构（与训练一致）
    setup_lora_adapters(transformer, r=8, lora_alpha=16, lora_dropout=0.0, name="id_lora")

    # CLIP
    clip_model = CLIPVisionModelWithProjection.from_pretrained(args.clip_path)
    clip_model.requires_grad_(False).eval()
    clip_proc  = CLIPImageProcessor.from_pretrained(args.clip_path)

    # Projectors
    id_proj   = IPImageProjector(clip_model.config.projection_dim, args.caption_channels, args.id_tokens)
    smpl_proj = ImageToCaptionProjector(clip_model.config.projection_dim, args.caption_channels, args.smpl_tokens) \
                if args.use_smpl_tokens else None

    # 假优化器以便 load_state
    trainable = [p for p in transformer.parameters() if p.requires_grad] + list(id_proj.parameters())
    if smpl_proj is not None: trainable += list(smpl_proj.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)

    # prepare + load ckpt
    if smpl_proj is not None:
        transformer, id_proj, smpl_proj, vae, clip_model, optimizer = accelerator.prepare(
            transformer, id_proj, smpl_proj, vae, clip_model, optimizer
        )
    else:
        transformer, id_proj, vae, clip_model, optimizer = accelerator.prepare(
            transformer, id_proj, vae, clip_model, optimizer
        )

    ckpt_dir = args.ckpt_dir or latest_step_dir(args.ckpt_root)
    assert ckpt_dir and os.path.isdir(ckpt_dir), f"未找到 ckpt：{args.ckpt_dir or args.ckpt_root}"
    accelerator.print(f"[Load] {ckpt_dir}")
    accelerator.load_state(ckpt_dir)

    transformer.eval(); id_proj.eval()
    if smpl_proj is not None: smpl_proj.eval()
    vae.eval()

    # 预处理（与训练一致）
    pad_resize = transforms.Compose([
        SquarePad(fill=0),
        transforms.Resize((args.image_size, args.image_size), interpolation=transforms.InterpolationMode.BILINEAR),
    ])
    to_tensor = transforms.ToTensor()
    norm = transforms.Normalize((0.5,)*3, (0.5,)*3)

    def prep_tensor(img_path: str, bbox_txt: Optional[str]) -> torch.Tensor:
        img = Image.open(img_path).convert("RGB")
        img = crop_by_bbox(img, bbox_txt)
        img = pad_resize(img)
        return norm(to_tensor(img))

    # 推理
    pbar = tqdm(pick_ids, desc="IDs")
    for pid in pbar:
        groups = id2groups[pid]
        pair = pick_ref_smpl_pair(groups)
        if pair is None: continue
        ref, smpl = pair  # ref/smpl 不同 (typ,view) 或同组不同帧

        ref_t  = prep_tensor(ref["rgb"],  ref["bbox"]).unsqueeze(0).to(device)
        smpl_t = prep_tensor(smpl["smpl"] if smpl["smpl"] else smpl["rgb"], smpl["bbox"]).unsqueeze(0).to(device)

        save_dir  = os.path.join(args.out_dir, pid, f"{ref['typ']}_ref_{ref['view']}_vs_{smpl['typ']}_smpl_{smpl['view']}")
        os.makedirs(save_dir, exist_ok=True)

        for k in range(1, args.trials_per_id + 1):
            torch.manual_seed(args.seed + hash((pid, ref['typ'], ref['view'], ref['stem'], smpl['typ'], smpl['view'], smpl['stem'], k)) % (2**31-1))
            base = os.path.join(save_dir, f"{smpl['stem']}_try{k:02d}")
            # infer_one_1step_img2img(
            #     ref_t, smpl_t,
            #     transformer, vae, clip_model, clip_proc, id_proj, smpl_proj,
            #     max_timesteps=args.max_timesteps, guidance_scale=args.guidance_scale,
            #     out_base=base, device=device, sigma_data=sigma_data,
            #     # scheduler=scheduler  # <== 传入 scheduler
            # )
            infer_one_1step_img2img2(
                ref_t, smpl_t,
                transformer, vae, clip_model, clip_proc, id_proj, smpl_proj,
                max_timesteps=args.max_timesteps, guidance_scale=args.guidance_scale,
                out_base=base, device=device, sigma_data=sigma_data,
                scheduler=scheduler,  # <== 传入 scheduler
                num_inference_steps=2
            )
            # 可选：保存 smpl 对应 rgb 作对照
            try:
                gt_t = prep_tensor(smpl["rgb"], smpl["bbox"]).unsqueeze(0).to(device)
                tensor_to_pil01((gt_t[0]*0.5+0.5).clamp(0,1)).save(base + "_gt.jpg")
            except Exception:
                pass

    accelerator.print(f"[Done] 输出目录：{args.out_dir}")

if __name__ == "__main__":
    main()