import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("DIFFUSERS_OFFLINE", None)

import argparse, json
from pathlib import Path
from typing import List, Tuple
from tqdm import tqdm
import numpy as np
from PIL import Image
import cv2

from controlnet_aux import OpenposeDetector

# 可选：CLIP 最近邻
try:
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

# ========== 通用工具 ==========

import numpy as np, cv2
from PIL import Image


def foreground_mask_adaptive(arr: np.ndarray):
    # arr: HxWx3 RGB uint8
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # 粗判底色占比
    white_frac = (gray >= 245).mean()
    black_frac = (gray <= 10).mean()

    if white_frac > 0.7:
        # 白底：前景=非白
        fg = gray <= 230
        bg = "white"
    elif black_frac > 0.7:
        # 黑底：前景=非黑（亮/彩线）
        fg = gray >= 25
        bg = "black"
    else:
        # 不明显：用边缘近似前景
        edges = cv2.Canny(gray, 50, 150)
        fg = edges > 0
        bg = "mixed"

    return fg, bg

def ink_and_skel_from_mask(fg: np.ndarray):
    H, W = fg.shape
    ink = fg.mean()
    if fg.any():
        ys, xs = np.where(fg)
        y1, y2 = ys.min(), ys.max()
        x1, x2 = xs.min(), xs.max()
        sbox = ((y2 - y1 + 1) * (x2 - x1 + 1)) / float(H * W)
    else:
        sbox = 0.0
    return ink, sbox
def brightness_mean(pil_img: Image.Image) -> float:
    g = np.array(pil_img.convert("L"), dtype=np.uint8)
    return float(g.mean())

def sharpness_laplacian(pil_img: Image.Image) -> float:
    g = np.array(pil_img.convert("L"), dtype=np.uint8)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())

def person_area_ratio(box_xyxy, w, h) -> float:
    x1,y1,x2,y2 = box_xyxy
    area = max(0.0, (x2-x1)) * max(0.0, (y2-y1))
    return float(area) / float(w*h + 1e-6)

def skel_box_ratio(pose_pil: Image.Image, thr=252) -> float:
    """骨架最小外接矩形面积占比（衡量覆盖范围）"""
    arr = np.array(pose_pil.convert("RGB"), dtype=np.uint8)
    mask = (arr < thr).any(axis=2)  # 非白像素
    ys, xs = np.where(mask)
    if ys.size == 0:
        return 0.0
    y1, y2 = int(ys.min()), int(ys.max())
    x1, x2 = int(xs.min()), int(xs.max())
    box_area = float((y2 - y1 + 1) * (x2 - x1 + 1))
    H, W = arr.shape[:2]
    return box_area / float(H * W + 1e-6)
def list_images(root: Path, exts=(".jpg",".jpeg",".png",".bmp")) -> List[Path]:
    return [p for p in root.rglob("*") if p.suffix.lower() in exts]

def ensure_dir(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)

def ink_ratio(pil_img: Image.Image, thr=252) -> float:
    # 简单质量分：非白像素占比（白底骨架图上，非白≈骨架/关节点/文本）
    arr = np.array(pil_img.convert("RGB"), dtype=np.uint8)
    mask_nonwhite = np.any(arr < thr, axis=2)
    return float(mask_nonwhite.sum()) / float(mask_nonwhite.size)

# ========== YOLOX ONNX 人体检测（仅用于计数/筛样本） ==========
import onnxruntime as ort

def _letterbox(im, new_size=640, color=(114,114,114)):
    h, w = im.shape[:2]
    r = min(new_size / h, new_size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    pad_w, pad_h = new_size - nw, new_size - nh
    top, bottom = pad_h // 2, pad_h - pad_h // 2
    left, right = pad_w // 2, pad_w - pad_w // 2
    im_r = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    im_p = cv2.copyMakeBorder(im_r, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im_p, r, left, top

def _iou(box, boxes):
    inter_x1 = np.maximum(box[0], boxes[:,0])
    inter_y1 = np.maximum(box[1], boxes[:,1])
    inter_x2 = np.minimum(box[2], boxes[:,2])
    inter_y2 = np.minimum(box[3], boxes[:,3])
    inter = np.maximum(0, inter_x2 - inter_x1) * np.maximum(0, inter_y2 - inter_y1)
    area1 = (box[2]-box[0]) * (box[3]-box[1])
    area2 = (boxes[:,2]-boxes[:,0]) * (boxes[:,3]-boxes[:,1])
    union = area1 + area2 - inter + 1e-6
    return inter / union

def _nms(boxes, scores, iou_thr=0.45):
    idxs = scores.argsort()[::-1]
    keep = []
    while idxs.size > 0:
        i = idxs[0]
        keep.append(i)
        if idxs.size == 1:
            break
        ious = _iou(boxes[i], boxes[idxs[1:]])
        idxs = idxs[1:][ious < iou_thr]
    return np.array(keep, dtype=np.int32)

class YoloXPerson:
    def __init__(self, onnx_path, device="cuda", inp=640, conf=0.3, nms=0.45):
        so = ort.SessionOptions()
        # 如遇 GPU 内核问题可改为仅 CPU：providers=["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(
            onnx_path, sess_options=so,
            providers=(["CUDAExecutionProvider","CPUExecutionProvider"]
                       if device=="cuda" and ort.get_device()=="GPU"
                       else ["CPUExecutionProvider"])
        )
        self.inp_name = self.sess.get_inputs()[0].name
        self.inp = inp
        self.conf = conf
        self.nms = nms

    def __call__(self, img_bgr):
        im_p, r, dw, dh = _letterbox(img_bgr, self.inp)
        x = cv2.cvtColor(im_p, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = np.transpose(x, (2,0,1))[None, ...]
        pred = self.sess.run(None, {self.inp_name: x})[0].squeeze(0)  # [N,85]

        obj = 1 / (1 + np.exp(-pred[:,4]))
        cls = 1 / (1 + np.exp(-pred[:,5:]))
        scores = obj[:,None] * cls
        cls_ids = np.argmax(scores, axis=1)
        cls_scores = scores[np.arange(scores.shape[0]), cls_ids]
        keep = (cls_ids == 0) & (cls_scores >= self.conf)  # COCO person=0
        if not np.any(keep):
            return []

        boxes_cxywh = pred[keep, :4]
        scores_keep = cls_scores[keep]

        xyxy = np.zeros_like(boxes_cxywh)
        xyxy[:,0] = boxes_cxywh[:,0] - boxes_cxywh[:,2] / 2
        xyxy[:,1] = boxes_cxywh[:,1] - boxes_cxywh[:,3] / 2
        xyxy[:,2] = boxes_cxywh[:,0] + boxes_cxywh[:,2] / 2
        xyxy[:,3] = boxes_cxywh[:,1] + boxes_cxywh[:,3] / 2

        keep_idx = _nms(xyxy, scores_keep, self.nms)
        xyxy = xyxy[keep_idx]

        # 映射回原图
        xyxy[:,[0,2]] = (xyxy[:,[0,2]] - dw) / r
        xyxy[:,[1,3]] = (xyxy[:,[1,3]] - dh) / r
        h, w = img_bgr.shape[:2]
        xyxy[:,[0,2]] = np.clip(xyxy[:,[0,2]], 0, w-1)
        xyxy[:,[1,3]] = np.clip(xyxy[:,[1,3]], 0, h-1)

        return [tuple(map(float, b)) for b in xyxy]

# ========== 生成姿态 + 筛选 ==========
def gen_openpose_filtered(
    images_root: Path, poses_root: Path, device="cuda", hand_and_face=False,
    person_mode="skip_multi", yolox_path="", det_inp=640, det_conf=0.3, det_nms=0.45,
    min_person_area=0.10, min_ink=0.002, min_skel_box=0.10,
    min_sharpness=30.0, bright_low=20, bright_high=235,
    keep_limit=10000, max_images=0, save_rejects: str = ""
) -> List[Tuple[Path, Path]]:
    print(f"Loading OpenposeDetector (device={device}, hand_and_face={hand_and_face}) ...")
    detector = OpenposeDetector.from_pretrained("lllyasviel/Annotators").to(device)

    yolo = None
    if person_mode == "skip_multi":
        if yolox_path and Path(yolox_path).exists():
            try:
                yolo = YoloXPerson(yolox_path, device=device, inp=det_inp, conf=det_conf, nms=det_nms)
                print("YOLOX person detector loaded for single-person filtering.")
            except Exception as e:
                print(f"[WARN] YOLOX load failed ({e}), fallback keep_all.")
                person_mode = "keep_all"
        else:
            print("[WARN] YOLOX path not found, fallback keep_all.")
            person_mode = "keep_all"

    files = sorted(list_images(images_root))
    if max_images and max_images > 0:
        files = files[:max_images]
    if not files:
        raise RuntimeError("未在 images_root 下找到图片")

    kept, rejects = [], []
    kept_cnt = 0
    for p in tqdm(files, desc="OpenPose+Filter"):
        if keep_limit > 0 and kept_cnt >= keep_limit:
            break

        rel = p.relative_to(images_root)
        out_p = poses_root / rel.with_suffix(".png")
        ensure_dir(out_p)

        try:
            im = Image.open(p).convert("RGB")
            w, h = im.size
            # 亮度/清晰度先筛
            bmean = brightness_mean(im)
            if not (bright_low <= bmean <= bright_high):
                if save_rejects:
                    rejects.append({"path": str(p), "reason": "brightness", "bmean": bmean})
                continue
            sharp = sharpness_laplacian(im)
            if sharp < min_sharpness:
                if save_rejects:
                    rejects.append({"path": str(p), "reason": "sharpness", "sharp": sharp})
                continue

            # 单人筛选 + 人物面积
            use_yolo = bool(yolox_path and Path(yolox_path).exists())
            if use_yolo and yolo is None:
                try:
                    yolo = YoloXPerson(yolox_path, device=device, inp=det_inp, conf=det_conf, nms=det_nms)
                except Exception as e:
                    yolo = None

            main_box = None
            if yolo is not None:
                im_bgr = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
                boxes = yolo(im_bgr)
                if person_mode == "skip_multi":
                    if len(boxes) != 1:
                        if save_rejects:
                            rejects.append({"path": str(p), "reason": "person_count", "count": len(boxes)})
                        continue
                    main_box = boxes[0]
                else:
                    # keep_all: 不强制人数，但必须检测到人，且最大框面积达标
                    if len(boxes) == 0:
                        if save_rejects:
                            rejects.append({"path": str(p), "reason": "person_count", "count": 0})
                        continue
                    areas = [(x2 - x1) * (y2 - y1) for (x1, y1, x2, y2) in boxes]
                    main_box = boxes[int(np.argmax(areas))]

                area_ratio = person_area_ratio(main_box, w, h)
                if area_ratio < min_person_area:
                    if save_rejects:
                        rejects.append({"path": str(p), "reason": "person_area", "area": area_ratio})
                    continue
            # 姿态图生成
            pose = detector(im, hand_and_face=hand_and_face)
            arr = np.array(pose, dtype=np.uint8)
            H, W = arr.shape[:2]

            # 忽略边框少量噪点
            ignore = 4
            if H > 2 * ignore and W > 2 * ignore:
                arr_c = arr[ignore:-ignore, ignore:-ignore, :]
            else:
                arr_c = arr

            # 自适应前景掩码（白底/黑底/混合）
            fg, bg = foreground_mask_adaptive(arr_c)

            # 纯色空图拦截（白底或黑底）
            if bg == "white" and np.all(arr_c >= 250):
                if save_rejects:
                    rejects.append({"path": str(p), "reason": "all_white"})
                continue
            if bg == "black" and np.all(arr_c <= 5):
                if save_rejects:
                    rejects.append({"path": str(p), "reason": "all_black"})
                continue

            # 非背景“绝对像素数”阈值（比单纯比例更稳）
            non_bg_px = int(fg.sum())
            min_non_bg_px = max(1500, int(0.003 * H * W))  # 可调：1500 或 0.3%
            if non_bg_px < min_non_bg_px:
                if save_rejects:
                    rejects.append({"path": str(p), "reason": "non_bg_px", "count": non_bg_px, "bg": bg})
                continue

            # 再做比例阈值（双保险）
            ink, sbox = ink_and_skel_from_mask(fg)
            if ink < min_ink:
                if save_rejects:
                    rejects.append({"path": str(p), "reason": "ink", "ink": float(ink), "bg": bg})
                continue
            if sbox < min_skel_box:
                if save_rejects:
                    rejects.append({"path": str(p), "reason": "skel_box", "sbox": float(sbox), "bg": bg})
                continue

            # 保存
            pose.save(out_p)
            kept.append((p, out_p))
            kept_cnt += 1

        except Exception as e:
            if save_rejects:
                rejects.append({"path": str(p), "reason": "exception", "msg": str(e)})
            continue

    print(f"Kept {kept_cnt} samples after filtering.")
    if save_rejects:
        rej_path = Path(save_rejects)
        rej_path.parent.mkdir(parents=True, exist_ok=True)
        with open(rej_path, "w", encoding="utf-8") as f:
            json.dump(rejects, f, ensure_ascii=False, indent=2)
        print(f"Saved rejects -> {rej_path} ({len(rejects)})")

    return kept

# ========== 生成 meta ==========
def build_meta_self(pairs: List[Tuple[Path, Path]], out_json: Path):
    items = []
    for img_p, pose_p in pairs:
        items.append({
            "img_path": str(img_p.resolve()),
            "ref_img_path": str(img_p.resolve()),
            "pose_path": str(pose_p.resolve()),
        })
    ensure_dir(out_json)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
    print(f"Wrote {len(items)} items -> {out_json}")

def build_meta_random(pairs: List[Tuple[Path, Path]], out_json: Path, seed=42):
    import random
    rng = random.Random(seed)
    imgs = [str(img_p.resolve()) for img_p, _ in pairs]
    poses = [str(pose_p.resolve()) for _, pose_p in pairs]
    N = len(imgs)
    items = []
    for i in range(N):
        if N > 1:
            j = rng.randrange(N)
            if j == i:
                j = (j + 1) % N
        else:
            j = i
        items.append({
            "img_path": imgs[i],
            "ref_img_path": imgs[j],
            "pose_path": poses[i],
        })
    ensure_dir(out_json)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
    print(f"Wrote {len(items)} items -> {out_json}")

def build_meta_clip_nn(pairs: List[Tuple[Path, Path]], out_json: Path, clip_model_dir: str, device="cuda", batch=64):
    if not HAS_TORCH:
        raise RuntimeError("未安装 torch/transformers，无法使用 clip-nn")
    dev = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    proc = CLIPImageProcessor()
    model = CLIPVisionModelWithProjection.from_pretrained(Path(clip_model_dir), local_files_only=True).to(dev)

    imgs = [str(img_p.resolve()) for img_p, _ in pairs]
    poses = [str(pose_p.resolve()) for _, pose_p in pairs]

    feats = []
    with torch.no_grad():
        for i in tqdm(range(0, len(imgs), batch), desc="CLIP embed"):
            ims = [Image.open(p).convert("RGB") for p in imgs[i:i+batch]]
            px = proc(images=ims, return_tensors="pt").pixel_values.to(dev)
            emb = model(px).image_embeds.float().cpu()
            feats.append(emb)
    X = torch.cat(feats, 0)
    X = torch.nn.functional.normalize(X, dim=1)
    sims = X @ X.t()
    N = sims.size(0)

    items = []
    for i in tqdm(range(N), desc="meta(clip-nn)"):
        sims[i, i] = -1.0
        j = int(torch.argmax(sims[i]).item())
        items.append({
            "img_path": imgs[i],
            "ref_img_path": imgs[j],
            "pose_path": poses[i],
        })
    ensure_dir(out_json)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
    print(f"Wrote {len(items)} items -> {out_json}")

# ========== CLI ==========
def main():
    ap = argparse.ArgumentParser(description="Prepare single-frame dataset with ControlNet OpenPose (single-person & quality filter).")
    ap.add_argument("--images-root", type=str, required=True, help="DeepFashion2 图像根目录（如 .../train/image）")
    ap.add_argument("--out-dir", type=str, default="./prepared_dataset", help="输出根目录（poses + meta.json）")
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda","cpu"])
    ap.add_argument("--hand-and-face", action="store_true", help="是否检测手和脸（wholebody），质量更好但更慢")
    ap.add_argument("--yolox", type=str, default=None, help="YOLOX 人检 ONNX 路径")
    ap.add_argument("--det-inp", type=int, default=640)
    ap.add_argument("--det-conf", type=float, default=0.45)
    ap.add_argument("--det-nms", type=float, default=0.45)
    ap.add_argument("--person-mode", type=str, default="skip_multi", choices=["skip_multi","keep_all"])
    ap.add_argument("--min-ink", type=float, default=0.002, help="最小非白像素占比（骨架太少视为失败）")
    ap.add_argument("--keep-limit", type=int, default=10000, help="最多保留样本数（通过筛选后计数）")
    ap.add_argument("--max-images", type=int, default=0, help="仅遍历前 N 张原始图（0 表示全部）")
    ap.add_argument("--ref-strategy", type=str, default="self", choices=["self","random","clip-nn"])
    ap.add_argument("--clip-model-dir", type=str, default="C:/Users/DZQ\Desktop\dif-szpu\Moore-AnimateAnyone-master\pretrained_weights\image_encoder")
    ap.add_argument("--meta-name", type=str, default="single_frame_meta.json")
    ap.add_argument("--min-person-area", type=float, default=0.03, help="人物框/整图面积最小占比")
    ap.add_argument("--min-skel-box", type=float, default=0.10, help="骨架外接矩形面积最小占比")
    ap.add_argument("--min-sharpness", type=float, default=30.0, help="拉普拉斯方差阈值（清晰度）")
    ap.add_argument("--bright-low", type=int, default=20, help="灰度均值下限")
    ap.add_argument("--bright-high", type=int, default=235, help="灰度均值上限")
    # 可选：保存被拒样本，便于抽查
    ap.add_argument("--save-rejects", type=str, default="", help="保存被过滤样本信息到JSON（可选）")
    ap.add_argument("--skip-pose-generation", action="store_true", help="跳过姿态生成，直接从已有文件构建meta")

    args = ap.parse_args()

    images_root = Path(args.images_root)
    out_dir = Path(args.out_dir)
    poses_root = out_dir / "pose_openpose"
    out_meta = out_dir / args.meta_name

    out_dir.mkdir(parents=True, exist_ok=True)
    poses_root.mkdir(parents=True, exist_ok=True)

    if args.skip_pose_generation:
        print("[1/2] Skipping pose generation, rebuilding pairs from existing files ...")

        # 手动从现有文件中重建 pairs 列表
        pairs = []
        # 定义可能的原始图片扩展名
        IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

        # 遍历所有已经生成的骨架图
        for pose_p in tqdm(list(poses_root.rglob("*.png")), desc="Rebuilding pairs"):
            # 获取骨架图相对于其根目录的路径，例如 "00123.png"
            rel_path = pose_p.relative_to(poses_root)
            # 替换扩展名为空，准备匹配原始图片，例如 "00123"
            img_stem_path = images_root / rel_path.with_suffix('')

            found_img = False
            # 尝试不同的图片扩展名来找到对应的原始图片
            for ext in IMG_EXTS:
                original_img_p = Path(f"{img_stem_path}{ext}")
                if original_img_p.exists():
                    pairs.append((original_img_p, pose_p))
                    found_img = True
                    break

            if not found_img:
                print(f"[Warning] Could not find matching original image for pose: {pose_p}")

        print(f"Rebuilt {len(pairs)} pairs.")

    else:
        print("[1/2] Generating OpenPose images + filtering ...")
        pairs = gen_openpose_filtered(
            images_root=images_root,
            poses_root=poses_root,
            device=args.device,
            hand_and_face=args.hand_and_face,
            person_mode=args.person_mode,  # "skip_multi"
            yolox_path=args.yolox,
            det_inp=args.det_inp, det_conf=args.det_conf, det_nms=args.det_nms,
            min_person_area=args.min_person_area,
            min_ink=args.min_ink,
            min_skel_box=args.min_skel_box,
            min_sharpness=args.min_sharpness,
            bright_low=args.bright_low, bright_high=args.bright_high,
            keep_limit=args.keep_limit,
            max_images=args.max_images,
            save_rejects=args.save_rejects,
        )

    print(f"[2/2] Building meta.json ({args.ref_strategy}) ...")
    if args.ref_strategy == "self":
        build_meta_self(pairs, out_meta)
    elif args.ref_strategy == "random":
        build_meta_random(pairs, out_meta)
    else:
        build_meta_clip_nn(pairs, out_meta, clip_model_dir=args.clip_model_dir, device=args.device)

    print(f"Done.\n  meta:  {out_meta}\n  poses: {poses_root}\n  kept:  {len(pairs)}")

if __name__ == "__main__":
    main()
