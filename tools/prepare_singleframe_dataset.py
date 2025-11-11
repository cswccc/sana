# tools/prepare_singleframe_dataset.py
import os
import argparse
from pathlib import Path
import json
import random

import numpy as np
import cv2
from tqdm import tqdm

import onnxruntime as ort

# 可选：CLIP 最近邻配对
try:
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

# COCO 17 keypoints skeleton edges
COCO_EDGES = [
    (5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),
    (11,13),(13,15),(12,14),(14,16),(0,1),(0,2),(1,3),(2,4)
]

def draw_skeleton(h, w, kpts, bg=(255,255,255)):
    """Draw simple skeleton on white canvas."""
    canvas = np.full((h, w, 3), bg, np.uint8)
    pts = []
    for i in range(kpts.shape[0]):
        x, y = int(kpts[i,0]), int(kpts[i,1])
        pts.append((x,y))
    # lines
    for a,b in COCO_EDGES:
        if a < len(pts) and b < len(pts):
            cv2.line(canvas, pts[a], pts[b], (0,0,0), 2, cv2.LINE_AA)
    # joints
    for (x,y) in pts:
        cv2.circle(canvas, (x,y), 3, (0,0,255), -1, cv2.LINE_AA)
    return canvas

def load_dwpose_session(model_path, device="cuda"):
    """Load DWPose ONNX and infer input shape (fallback 384x288)."""
    providers = ["CUDAExecutionProvider","CPUExecutionProvider"] if device=="cuda" and ort.get_device()=="GPU" else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(model_path, providers=providers)
    inp = sess.get_inputs()[0]
    in_name = inp.name
    shape = inp.shape
    try:
        H = int(shape[-2]) if isinstance(shape[-2], int) else 384
        W = int(shape[-1]) if isinstance(shape[-1], int) else 288
    except Exception:
        H, W = 384, 288
    return sess, in_name, H, W

def infer_dwpose(sess, in_name, H, W, img_bgr):
    h0, w0 = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(img_rgb, (W, H), interpolation=cv2.INTER_LINEAR)
    x = resized.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))[None, ...]  # 1x3xH xW

    outs = sess.run(None, {in_name: x})

    kpts = None

    # 情况A：一维边际输出 (1, K, Hmap) 和 (1, K, Wmap)
    if len(outs) >= 2:
        a, b = outs[0], outs[1]
        if a.ndim == 3 and b.ndim == 3 and a.shape[0] == 1 and b.shape[0] == 1:
            # 选择哪个是Y/哪个是X（较小的最后一维通常是Hmap）
            if a.shape[2] != b.shape[2]:
                # a: (1,K,Hm), b: (1,K,Wm)
                y_marg = a if a.shape[2] < b.shape[2] else b
                x_marg = b if a.shape[2] < b.shape[2] else a
                K = min(y_marg.shape[1], x_marg.shape[1])
                Hm, Wm = y_marg.shape[2], x_marg.shape[2]
                y_idx = y_marg[0, :K, :].argmax(axis=1)  # [K]
                x_idx = x_marg[0, :K, :].argmax(axis=1)  # [K]
                kpts = np.stack([x_idx, y_idx], axis=1).astype(np.float32)  # [K,2]
                # 映射回原图
                kpts[:, 0] = kpts[:, 0] * (w0 / float(Wm))
                kpts[:, 1] = kpts[:, 1] * (h0 / float(Hm))

    # 情况B：标准热图输出 (1, K, Hm, Wm)
    if kpts is None:
        for o in outs:
            if o.ndim == 4 and o.shape[0] == 1 and o.shape[1] >= 17:
                _, K, Hm, Wm = o.shape
                hm = o[0]  # [K,Hm,Wm]
                flat = hm.reshape(K, -1)
                idx = flat.argmax(axis=1)  # [K]
                y_idx = (idx // Wm).astype(np.float32)
                x_idx = (idx % Wm).astype(np.float32)
                kpts = np.stack([x_idx, y_idx], axis=1)
                kpts[:, 0] = kpts[:, 0] * (w0 / float(Wm))
                kpts[:, 1] = kpts[:, 1] * (h0 / float(Hm))
                break

    # 情况C：直接坐标 (1,K,2/3) 或扁平 (1,2K/3K)
    if kpts is None:
        for o in outs:
            if o.ndim == 3 and o.shape[0] == 1 and o.shape[2] in (2, 3):
                kpts = o[0, :, :2].astype(np.float32)
                # 若为归一化坐标，可在此乘以 w0/h0（多数是像素坐标，不需缩放）
                break
            if o.ndim == 2 and o.shape[0] == 1 and o.shape[1] % 2 == 0:
                K2 = o.shape[1] // 2
                kpts = o.reshape(1, K2, 2)[0].astype(np.float32)
                break

    if kpts is None:
        raise RuntimeError(f"Cannot parse DWPose outputs: {[tuple(o.shape) for o in outs]}")

    # 如果是 whole-body(133)，取前 17 个 COCO 身体关键点用于绘制骨架
    if kpts.shape[0] >= 17:
        kpts = kpts[:17]

    return kpts

def list_images(root, exts=(".jpg",".jpeg",".png",".bmp")):
    root = Path(root)
    return [p for p in root.rglob("*") if p.suffix.lower() in exts]

def ensure_dir(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)

def gen_poses(images_root: Path, poses_root: Path, dwpose_path: str, device="cuda", max_images=0):
    """Generate pose RGB images with DWPose; mirror folder structure."""
    sess, in_name, H, W = load_dwpose_session(dwpose_path, device)
    files = list_images(images_root)
    if max_images and max_images > 0:
        files = files[:max_images]
    if len(files) == 0:
        raise RuntimeError("No images found under images_root.")
    for p in tqdm(files, desc="DWPose"):
        rel = p.relative_to(images_root)
        out_p = poses_root / rel.with_suffix(".png")
        if out_p.exists():
            continue
        ensure_dir(out_p)
        img = cv2.imread(str(p))
        if img is None:
            print(f"[WARN] read fail: {p}")
            continue
        try:
            kpts = infer_dwpose(sess, in_name, H, W, img)
            pose_img = draw_skeleton(img.shape[0], img.shape[1], kpts)
            cv2.imwrite(str(out_p), pose_img)
        except Exception as e:
            print(f"[ERR] {p}: {e}")

def build_meta_self(images_root: Path, poses_root: Path, out_json: Path, max_images=0):
    """ref = self."""
    files = list_images(images_root)
    if max_images and max_images > 0:
        files = files[:max_images]
    items = []
    for img in tqdm(files, desc="meta(self)"):
        rel = img.relative_to(images_root)
        pose = (poses_root / rel).with_suffix(".png")
        if not pose.exists():
            continue
        items.append({
            "img_path": str(img.resolve()),
            "ref_img_path": str(img.resolve()),
            "pose_path": str(pose.resolve()),
        })
    ensure_dir(out_json)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
    return len(items)

def build_meta_random(images_root: Path, poses_root: Path, out_json: Path, max_images=0, seed=42):
    files = list_images(images_root)
    if max_images and max_images > 0:
        files = files[:max_images]
    rng = random.Random(seed)
    valid = []
    for img in files:
        rel = img.relative_to(images_root)
        pose = (poses_root / rel).with_suffix(".png")
        if pose.exists():
            valid.append(img)
    if not valid:
        raise RuntimeError("No valid pairs (pose missing).")
    items = []
    for img in tqdm(valid, desc="meta(random)"):
        # pick a different ref
        if len(valid) > 1:
            while True:
                ref = rng.choice(valid)
                if ref != img:
                    break
        else:
            ref = img
        pose = (poses_root / img.relative_to(images_root)).with_suffix(".png")
        items.append({
            "img_path": str(img.resolve()),
            "ref_img_path": str(ref.resolve()),
            "pose_path": str(pose.resolve()),
        })
    ensure_dir(out_json)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
    return len(items)

def clip_embed_batch(img_paths, model_dir, device):
    proc = CLIPImageProcessor()
    model = CLIPVisionModelWithProjection.from_pretrained(model_dir, local_files_only=True).to(device)
    feats = []
    with torch.no_grad():
        for p in tqdm(img_paths, desc="CLIP embed"):
            im = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            if im is None:
                feats.append(None)
                continue
            pil = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)  # keep channel order consistent for PIL? We'll use processor directly
            # Use processor on RGB array
            inputs = proc(images=im, return_tensors="pt").pixel_values.to(device)
            emb = model(inputs).image_embeds[0].float()
            feats.append(emb.cpu())
    # normalize
    feats = [f for f in feats if f is not None]
    if len(feats) == 0:
        raise RuntimeError("No valid CLIP features.")
    X = torch.stack(feats, 0)
    X = torch.nn.functional.normalize(X, dim=1)
    return X

def build_meta_clip_nn(images_root: Path, poses_root: Path, out_json: Path, clip_model_dir: str, device="cuda", max_images=0):
    if not HAS_TORCH:
        raise RuntimeError("PyTorch/transformers not available.")
    files = list_images(images_root)
    if max_images and max_images > 0:
        files = files[:max_images]
    # filter those with pose
    valid = []
    for img in files:
        rel = img.relative_to(images_root)
        pose = (poses_root / rel).with_suffix(".png")
        if pose.exists():
            valid.append(str(img.resolve()))
    if len(valid) == 0:
        raise RuntimeError("No valid pairs (pose missing).")
    dev = "cuda" if device=="cuda" and torch.cuda.is_available() else "cpu"
    # embed
    proc = CLIPImageProcessor()
    model = CLIPVisionModelWithProjection.from_pretrained(clip_model_dir, local_files_only=True).to(dev)
    feats = []
    with torch.no_grad():
        for p in tqdm(valid, desc="CLIP embed"):
            im = cv2.imread(p)
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            inputs = proc(images=im, return_tensors="pt").pixel_values.to(dev)
            emb = model(inputs).image_embeds[0].float()
            feats.append(emb.cpu())
    X = torch.stack(feats, 0)
    X = torch.nn.functional.normalize(X, dim=1)
    sims = X @ X.t()  # cosine similarities
    N = sims.size(0)
    items = []
    for i in tqdm(range(N), desc="meta(clip-nn)"):
        sims[i, i] = -1.0
        j = int(torch.argmax(sims[i]).item())
        img = valid[i]
        ref = valid[j]
        pose = str((poses_root / Path(img).relative_to(images_root)).with_suffix(".png").resolve())
        items.append({
            "img_path": img,
            "ref_img_path": ref,
            "pose_path": pose,
        })
    ensure_dir(out_json)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
    return len(items)

def main():
    parser = argparse.ArgumentParser(description="Prepare single-frame triplet dataset for SANA training.")
    parser.add_argument("--images-root", type=str, required=True, help="Root folder of RGB images (e.g., DeepFashion2/train/image)")
    parser.add_argument("--out-dir", type=str, default="./prepared_dataset", help="Output root dir (poses + meta.json)")
    parser.add_argument("--dwpose", type=str, default="./pretrained_weights/DWPose/dw-ll_ucoco_384.onnx", help="Path to DWPose ONNX")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda","cpu"], help="DWPose and CLIP device")
    parser.add_argument("--ref-strategy", type=str, default="self", choices=["self","random","clip-nn"], help="How to choose ref image")
    parser.add_argument("--clip-model-dir", type=str, default="./pretrained_weights/sd-image-variations-diffusers/image_encoder", help="CLIP Vision model dir (for clip-nn)")
    parser.add_argument("--max-images", type=int, default=0, help="Limit number of images (0 means all)")
    parser.add_argument("--meta-name", type=str, default="single_frame_meta.json", help="Output meta filename")
    args = parser.parse_args()

    images_root = Path(args.images_root)
    out_dir = Path(args.out_dir)
    poses_root = out_dir / "pose_rgb"
    out_meta = out_dir / args.meta_name

    out_dir.mkdir(parents=True, exist_ok=True)
    poses_root.mkdir(parents=True, exist_ok=True)

    print(f"[1/2] Generating pose images with DWPose...")
    gen_poses(images_root, poses_root, args.dwpose, device=args.device, max_images=args.max_images)

    print(f"[2/2] Building meta.json with ref strategy = {args.ref_strategy} ...")
    if args.ref_strategy == "self":
        n = build_meta_self(images_root, poses_root, out_meta, max_images=args.max_images)
    elif args.ref_strategy == "random":
        n = build_meta_random(images_root, poses_root, out_meta, max_images=args.max_images)
    else:
        n = build_meta_clip_nn(images_root, poses_root, out_meta, clip_model_dir=args.clip_model_dir, device=args.device, max_images=args.max_images)

    print(f"Done. Wrote {n} items to {out_meta}")
    print(f"Pose images under: {poses_root}")

if __name__ == "__main__":
    # 可选：直连镜像
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("DIFFUSERS_OFFLINE", None)
    main()
