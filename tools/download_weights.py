#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
download_sana_diffusers.py
用 huggingface_hub 一次性下载整个仓库：
Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers

用法示例：
  python download_sana_diffusers.py
  python download_sana_diffusers.py --local-dir ./pretrained_weights/sana
  python download_sana_diffusers.py --revision main
  # 只要 safetensors/模型配置等文件（可按需调整）
  python download_sana_diffusers.py --allow-patterns "*.safetensors" "*.json" "*.py"

如需私有仓库访问，在环境里设置：
  export HF_TOKEN=你的token
"""

import os
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download

DEFAULT_REPO = "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default=DEFAULT_REPO, help="HuggingFace 仓库ID")
    parser.add_argument("--revision", default=None, help="分支/Tag/Commit（默认拉最新）")
    parser.add_argument("--local-dir", default="./pretrained_weights/Sana_Sprint_1.6B_1024px_diffusers",
                        help="下载到的本地目录（非缓存目录）")
    parser.add_argument("--allow-patterns", nargs="*", default=None,
                        help="仅下载匹配的通配符（如 *.safetensors *.json），留空为全部")
    parser.add_argument("--ignore-patterns", nargs="*", default=None,
                        help="排除的通配符（如 *.bin *.ckpt）")
    parser.add_argument("--workers", type=int, default=8, help="并发下载线程数")
    args = parser.parse_args()

    # 1) 默认使用国内镜像（已设置则不覆盖）
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    # 2) 可选：从环境读取 HF_TOKEN（若仓库需要鉴权）
    token = os.environ.get("HF_TOKEN", None)

    # 3) 创建目标目录
    out_dir = Path(args.local_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Info] HF_ENDPOINT = {os.environ.get('HF_ENDPOINT')}")
    print(f"[Info] Repo        = {args.repo_id}")
    print(f"[Info] Revision    = {args.revision or '(latest)'}")
    print(f"[Info] Local dir   = {out_dir}")
    if args.allow_patterns:
        print(f"[Info] Allow       = {args.allow_patterns}")
    if args.ignore_patterns:
        print(f"[Info] Ignore      = {args.ignore_patterns}")

    # 4) 下载：snapshot_download 会把文件从缓存“快照”同步到 local_dir
    snapshot_path = snapshot_download(
        repo_id=args.repo_id,
        revision=args.revision,        # 可指定 "main"、tag 或 commit
        token=token,                   # 私有仓库需要
        allow_patterns=args.allow_patterns,
        ignore_patterns=args.ignore_patterns,
        resume_download=True,          # 断点续传
        local_dir=str(out_dir),        # 直接落盘到指定目录
        local_dir_use_symlinks=False,  # 复制实际文件（不使用软链接）
        max_workers=args.workers,
    )

    print(f"\n[Done] Snapshot at: {snapshot_path}")
    # 简单列出顶层文件
    try:
        from itertools import islice
        files = sorted(Path(snapshot_path).rglob("*"))
        preview = list(islice((p for p in files if p.is_file()), 0, 20))
        if preview:
            print("\n[Preview] 部分文件：")
            for p in preview:
                print(" -", p.relative_to(snapshot_path))
    except Exception:
        pass

if __name__ == "__main__":
    main()
