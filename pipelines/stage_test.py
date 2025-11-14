#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
import os
import random
import re
import sys
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from PIL import Image
from accelerate import Accelerator
from diffusers import SCMScheduler
from diffusers.models import AutoencoderDC, SanaTransformer2DModel
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

# Import pipeline from same directory
# Add current directory to path for imports
_current_dir = os.path.dirname(os.path.abspath(__file__))
if _current_dir not in sys.path:
    sys.path.insert(0, _current_dir)

from pipeline import SanaSprintImageConditionedPipeline


# ---------------- utils ----------------
class SquarePad:
    def __init__(self, fill: int = 0):
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == h:
            return img
        s = max(w, h)
        pl = (s - w) // 2
        pr = s - w - pl
        pt = (s - h) // 2
        pb = s - h - pt
        return transforms.functional.pad(img, padding=(pl, pt, pr, pb), fill=self.fill)


def _tokens_from_line(line: str):
    nums = re.findall(r"[-+]?\\d*\\.?\\d+", line)
    return [float(x) for x in nums[:4]]


def _clip_bbox(x, y, w, h, W, H):
    x = max(0, x)
    y = max(0, y)
    if w <= 0 or h <= 0:
        return None
    x2 = min(W, x + w)
    y2 = min(H, y + h)
    return (x, y, max(1, x2 - x), max(1, y2 - y))


def read_bbox_file(bbox_txt_path: Optional[str], W: int, H: int):
    if not (bbox_txt_path and os.path.isfile(bbox_txt_path)):
        return None
    try:
        raw = None
        with open(bbox_txt_path, "r") as f:
            for ln in f:
                ln = ln.strip()
                if ln and any(ch.isdigit() for ch in ln):
                    raw = ln
                    break
        if raw is None:
            return None
        x, y, a, b = _tokens_from_line(raw)
        if 0 <= x <= 1 and 0 <= y <= 1 and 0 <= a <= 1 and 0 <= b <= 1:
            cx, cy, ww, hh = x * W, y * H, a * W, b * H
            return _clip_bbox(
                int(round(cx - ww / 2)),
                int(round(cy - hh / 2)),
                int(round(ww)),
                int(round(hh)),
                W,
                H,
            )
        if a > x and b > y and a <= W and b <= H:
            return _clip_bbox(
                int(round(x)), int(round(y)), int(round(a - x)), int(round(b - y)), W, H
            )
        return _clip_bbox(int(round(x)), int(round(y)), int(round(a)), int(round(b)), W, H)
    except Exception:
        return None


def crop_by_bbox(img: Image.Image, bbox_txt: Optional[str]) -> Image.Image:
    W, H = img.size
    bb = read_bbox_file(bbox_txt, W, H)
    if bb is None:
        return img
    x, y, w, h = bb
    return img.crop((x, y, x + w, y + h))


def latest_step_dir(ckpt_root: str) -> Optional[str]:
    if not os.path.isdir(ckpt_root):
        return None
    cand = []
    for name in os.listdir(ckpt_root):
        p = os.path.join(ckpt_root, name)
        if os.path.isdir(p) and name.startswith("step_"):
            try:
                cand.append((int(name.split("_")[-1]), p))
            except Exception:
                pass
    cand.sort(key=lambda x: x[0])
    return cand[-1][1] if cand else None


def index_groups(
    rgb_root,
    smpl_root,
    bbox_root,
    partition_path,
    is_train,
    exts=(".jpg", ".jpeg", ".png"),
):
    with open(partition_path, "r") as f:
        part = json.load(f)
    split_ids = part["TRAIN_SET"] if is_train else part["TEST_SET"]

    rgb_ids = set(os.listdir(rgb_root)) if os.path.isdir(rgb_root) else set()
    smpl_ids = set(os.listdir(smpl_root)) if os.path.isdir(smpl_root) else set()
    bbox_ids = set(os.listdir(bbox_root)) if os.path.isdir(bbox_root) else set()
    valid_ids = [
        pid for pid in split_ids if (pid in rgb_ids and pid in smpl_ids and pid in bbox_ids)
    ]

    id2groups: Dict[str, Dict[Tuple[str, str], List[Dict]]] = {}
    for pid in valid_ids:
        id2groups[pid] = {}
        rgb_pid, smpl_pid, bbox_pid = (
            os.path.join(rgb_root, pid),
            os.path.join(smpl_root, pid),
            os.path.join(bbox_root, pid),
        )
        types = [
            d for d in sorted(os.listdir(rgb_pid)) if os.path.isdir(os.path.join(rgb_pid, d))
        ]
        for typ in types:
            rgb_typ, smpl_typ, bbox_typ = (
                os.path.join(rgb_pid, typ),
                os.path.join(smpl_pid, typ),
                os.path.join(bbox_pid, typ),
            )
            if not (os.path.isdir(smpl_typ) and os.path.isdir(bbox_typ)):
                continue
            views = [
                d for d in sorted(os.listdir(rgb_typ)) if os.path.isdir(os.path.join(rgb_typ, d))
            ]
            for view in views:
                rgb_view, smpl_view, bbox_view = (
                    os.path.join(rgb_typ, view),
                    os.path.join(smpl_typ, view),
                    os.path.join(bbox_typ, view),
                )
                if not (os.path.isdir(smpl_view) and os.path.isdir(bbox_view)):
                    continue
                frames = []
                for fn in sorted(os.listdir(rgb_view)):
                    if os.path.splitext(fn)[1].lower() not in exts:
                        continue
                    stem = os.path.splitext(fn)[0]
                    rgb_path = os.path.join(rgb_view, fn)
                    smpl_path = None
                    for ext in (".png", ".jpg", ".jpeg"):
                        p = os.path.join(smpl_view, f"{stem}{ext}")
                        if os.path.isfile(p):
                            smpl_path = p
                            break
                    bbox_path = os.path.join(bbox_view, f"{stem}.txt")
                    frames.append(
                        dict(
                            stem=stem,
                            rgb=rgb_path,
                            smpl=smpl_path,
                            bbox=bbox_path,
                            id=pid,
                            typ=typ,
                            view=view,
                        )
                    )
                if frames:
                    id2groups[pid][(typ, view)] = frames
    return id2groups


def pick_ref_smpl_pair(groups: Dict[Tuple[str, str], List[Dict]]):
    keys = list(groups.keys())
    if len(keys) == 0:
        return None
    if len(keys) == 1:
        frames = groups[keys[0]]
        if len(frames) < 2:
            return None
        ref, smpl = random.sample(frames, 2)
        return ref, smpl
    ref_k, smpl_k = random.sample(keys, 2)
    ref = random.choice(groups[ref_k])
    smpl = random.choice(groups[smpl_k])
    return ref, smpl


class IPImageProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 2304, num_tokens: int = 8):
        super().__init__()
        hidden = max(out_dim, in_dim)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
            nn.SiLU(),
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
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.token_embed = nn.Parameter(torch.zeros(num_tokens, out_dim))
        nn.init.normal_(self.token_embed, std=0.02)

    def forward(self, img_emb):
        base = self.proj(img_emb)
        return base.unsqueeze(1) + self.token_embed[None, :, :]


def setup_lora_adapters(
    tfm: SanaTransformer2DModel,
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.0,
    name: str = "id_lora",
):
    from peft import LoraConfig

    lcfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        init_lora_weights="gaussian",
    )
    tfm.add_adapter(lcfg, adapter_name=name)
    if hasattr(tfm, "set_adapters"):
        tfm.set_adapters([name])
    if hasattr(tfm, "enable_adapters"):
        tfm.enable_adapters()
    return name


# ---------------- helper ----------------
def build_preprocessor(image_size: int):
    return transforms.Compose(
        [
            SquarePad(fill=0),
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
        ]
    )


def prep_image(
    img_path: str, bbox_txt: Optional[str], preprocessor: transforms.Compose
) -> Image.Image:
    img = Image.open(img_path).convert("RGB")
    img = crop_by_bbox(img, bbox_txt)
    return preprocessor(img)


def parse_args():
    ap = argparse.ArgumentParser()
    # 数据
    ap.add_argument("--rgb-root", type=str, required=True)
    ap.add_argument("--smpl-root", type=str, required=True)
    ap.add_argument("--bbox-root", type=str, required=True)
    ap.add_argument("--partition", type=str, required=True)

    # 模型与权重
    ap.add_argument("--model-id", type=str, default="pretrained_weights/sana")
    ap.add_argument(
        "--ckpt-root", type=str, default="./runs/sana_ipadapter_bs4_imgs512_accumulate4/ckpts"
    )
    ap.add_argument("--ckpt-dir", type=str, default=None)
    ap.add_argument("--clip-path", type=str, default="pretrained_weights/clip-image")

    # 结构与超参
    ap.add_argument("--image-size", type=int, default=512)
    ap.add_argument("--caption-channels", type=int, default=2304)
    ap.add_argument("--id-tokens", type=int, default=8)
    ap.add_argument("--smpl-tokens", type=int, default=4)
    ap.add_argument("--use-smpl-tokens", action="store_true")
    ap.add_argument("--max-timesteps", type=float, default=1.57080)
    ap.add_argument("--guidance-scale", type=float, default=4.5)
    ap.add_argument("--num-steps", type=int, default=2)
    ap.add_argument("--eta", type=float, default=0.0)
    ap.add_argument("--mixed-precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    ap.add_argument("--seed", type=int, default=347)

    # 采样策略
    ap.add_argument("--num-ids", type=int, default=20)
    ap.add_argument("--trials-per-id", type=int, default=2)
    ap.add_argument("--out-dir", type=str, default="./runs/stage_test_outputs")
    ap.add_argument("--save-inputs", action="store_true", help="保存 ref/smpl 输入图像")
    ap.add_argument("--save-gt", action="store_true", help="保存 smpl 对应 rgb 作为对照")
    return ap.parse_args()


# ---------------- main ----------------
def main():
    args = parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    id2groups = index_groups(
        args.rgb_root, args.smpl_root, args.bbox_root, args.partition, is_train=False
    )
    valid_ids = [pid for pid, g in id2groups.items() if len(g) > 0]
    if not valid_ids:
        raise RuntimeError("TEST_SET 下无可用样本。")
    pick_ids = random.sample(valid_ids, k=min(args.num_ids, len(valid_ids)))

    mp = None if args.mixed_precision == "no" else args.mixed_precision
    accelerator = Accelerator(mixed_precision=mp)
    device = accelerator.device

    # 模型
    vae = AutoencoderDC.from_pretrained(args.model_id, subfolder="vae")
    transformer = SanaTransformer2DModel.from_pretrained(args.model_id, subfolder="transformer")
    scheduler = SCMScheduler.from_pretrained(args.model_id, subfolder="scheduler")

    setup_lora_adapters(transformer, r=8, lora_alpha=16, lora_dropout=0.0, name="id_lora")

    clip_model = CLIPVisionModelWithProjection.from_pretrained(args.clip_path)
    clip_model.requires_grad_(False).eval()
    clip_proc = CLIPImageProcessor.from_pretrained(args.clip_path)

    id_proj = IPImageProjector(
        clip_model.config.projection_dim, args.caption_channels, args.id_tokens
    )
    smpl_proj = (
        ImageToCaptionProjector(
            clip_model.config.projection_dim, args.caption_channels, args.smpl_tokens
        )
        if args.use_smpl_tokens
        else None
    )

    trainable = [p for p in transformer.parameters() if p.requires_grad] + list(id_proj.parameters())
    if smpl_proj is not None:
        trainable += list(smpl_proj.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)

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

    transformer.eval()
    id_proj.eval()
    if smpl_proj is not None:
        smpl_proj.eval()
    vae.eval()
    clip_model.eval()

    pipe = SanaSprintImageConditionedPipeline(
        clip_model=clip_model,
        clip_image_processor=clip_proc,
        vae=vae,
        transformer=transformer,
        scheduler=scheduler,
        id_proj=id_proj,
        smpl_proj=smpl_proj,
    )
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=not accelerator.is_local_main_process)

    preprocessor = build_preprocessor(args.image_size)
    os.makedirs(args.out_dir, exist_ok=True)

    pbar = tqdm(pick_ids, desc="IDs", disable=not accelerator.is_local_main_process)
    for pid in pbar:
        groups = id2groups[pid]
        pair = pick_ref_smpl_pair(groups)
        if pair is None:
            continue
        ref, smpl = pair

        ref_img = prep_image(ref["rgb"], ref["bbox"], preprocessor)
        smpl_cond_path = smpl["smpl"] if smpl["smpl"] else smpl["rgb"]
        smpl_img = prep_image(smpl_cond_path, smpl["bbox"], preprocessor)

        save_dir = os.path.join(
            args.out_dir,
            pid,
            f"{ref['typ']}_ref_{ref['view']}_vs_{smpl['typ']}_smpl_{smpl['view']}",
        )
        if accelerator.is_local_main_process:
            os.makedirs(save_dir, exist_ok=True)

        for k in range(1, args.trials_per_id + 1):
            seed_val = args.seed + hash(
                (pid, ref["typ"], ref["view"], ref["stem"], smpl["typ"], smpl["view"], smpl["stem"], k)
            ) % (2**31 - 1)
            generator = torch.Generator(device=device)
            generator.manual_seed(seed_val)

            outputs = pipe(
                ref_image=ref_img,
                smpl_image=smpl_img if args.use_smpl_tokens else None,
                num_inference_steps=args.num_steps,
                guidance_scale=args.guidance_scale,
                height=args.image_size,
                width=args.image_size,
                max_timesteps=args.max_timesteps,
                eta=args.eta,
                generator=generator,
                output_type="pil",
                return_dict=True,
            )

            if not accelerator.is_local_main_process:
                continue

            base = os.path.join(save_dir, f"{smpl['stem']}_try{k:02d}")
            outputs.images[0].save(base + "_pred.jpg")

            if args.save_inputs:
                ref_img.save(base + "_ref.jpg")
                if args.use_smpl_tokens:
                    smpl_img.save(base + "_smpl.jpg")

            if args.save_gt:
                try:
                    gt_img = prep_image(smpl["rgb"], smpl["bbox"], preprocessor)
                    gt_img.save(base + "_gt.jpg")
                except Exception:
                    pass

    accelerator.print(f"[Done] 输出目录：{args.out_dir}")


if __name__ == "__main__":
    main()

