#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Demo script to test the custom SanaSprintImageConditionedPipeline with LoRA fine-tuned model
Supports both text-to-image (prompt) and image-conditioned generation
"""

import torch
import sys
import os

# Add pipelines directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'pipelines'))

from pipelines.pipeline import SanaSprintImageConditionedPipeline
from diffusers import AutoencoderDC, SanaTransformer2DModel, SCMScheduler
from transformers import Gemma2Model, GemmaTokenizerFast, CLIPVisionModelWithProjection, CLIPImageProcessor
from accelerate import Accelerator
from PIL import Image
import argparse
from typing import Optional


def latest_step_dir(ckpt_root: str) -> Optional[str]:
    """Find the latest step directory in checkpoint root."""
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


def setup_lora_adapters(
    transformer: SanaTransformer2DModel,
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.0,
    name: str = "id_lora",
):
    """Setup LoRA adapters on transformer."""
    from peft import LoraConfig

    lcfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        init_lora_weights="gaussian",
    )
    transformer.add_adapter(lcfg, adapter_name=name)
    if hasattr(transformer, "set_adapters"):
        transformer.set_adapters([name])
    if hasattr(transformer, "enable_adapters"):
        transformer.enable_adapters()
    return name


def load_image_conditioned_components(model_id: str):
    """Load CLIP model and projectors for image-conditioned generation."""
    pipelines_dir = os.path.join(os.path.dirname(__file__), 'pipelines')
    if pipelines_dir not in sys.path:
        sys.path.insert(0, pipelines_dir)
    from stage_test import IPImageProjector, ImageToCaptionProjector
    
    print("[Info] Loading CLIP model and projectors for image conditioning...")
    clip_model = CLIPVisionModelWithProjection.from_pretrained("pretrained_weights/clip-image")
    clip_image_processor = CLIPImageProcessor.from_pretrained("pretrained_weights/clip-image")
    
    # Create projectors
    id_proj = IPImageProjector(
        clip_model.config.projection_dim,
        out_dim=2304,  # caption_channels
        num_tokens=8
    )
    smpl_proj = ImageToCaptionProjector(
        clip_model.config.projection_dim,
        out_dim=2304,
        num_tokens=4
    )
    
    return clip_model, clip_image_processor, id_proj, smpl_proj


def main():
    parser = argparse.ArgumentParser(
        description="Test SanaSprintImageConditionedPipeline with LoRA",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:

1. Text-to-Image (using prompt):
   python test_sana_sprint_official.py \\
       --condition-type prompt \\
       --prompt "a tiny astronaut hatching from an egg on the moon" \\
       --model-id "pretrained_weights/sana" \\
       --lora-path "./output_sana_ipadapter/ckpts" \\
       --output "./samples/prompt_output.png"

2. Image-Conditioned (using reference and sample images):
   python test_sana_sprint_official.py \\
       --condition-type image \\
       --ref-image "./path/to/reference_image.jpg" \\
       --smpl-image "./path/to/sample_image.jpg" \\
       --model-id "pretrained_weights/sana" \\
       --lora-path "./output_sana_ipadapter/ckpts" \\
       --output "./samples/image_output.png"
        """
    )
    parser.add_argument(
        "--condition-type",
        type=str,
        choices=["prompt", "image"],
        required=True,
        help="Type of condition: 'prompt' for text-to-image, 'image' for image-conditioned generation",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="pretrained_weights/sana",
        help="Path to the pretrained model",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Text prompt for image generation (required if --condition-type is 'prompt')",
    )
    parser.add_argument(
        "--ref-image",
        type=str,
        default=None,
        help="Path to reference image (required if --condition-type is 'image')",
    )
    parser.add_argument(
        "--smpl-image",
        type=str,
        default=None,
        help="Path to sample image (optional, for image-conditioned generation)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./samples/output.png",
        help="Output image path",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=2,
        help="Number of inference steps",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=4.5,
        help="Guidance scale",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=1024,
        help="Image height",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1024,
        help="Image width",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run on",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["float32", "float16", "bfloat16"],
        help="Data type for model",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--lora-path",
        type=str,
        default=None,
        help="Path to LoRA checkpoint directory (optional, for fine-tuned model)",
    )
    parser.add_argument(
        "--lora-scale",
        type=float,
        default=1.0,
        help="LoRA scale (default: 1.0)",
    )
    
    args = parser.parse_args()
    
    # Validate condition-specific arguments
    if args.condition_type == "prompt":
        if args.prompt is None:
            parser.error("--prompt is required when --condition-type is 'prompt'")
    elif args.condition_type == "image":
        if args.ref_image is None:
            parser.error("--ref-image is required when --condition-type is 'image'")
        if not os.path.exists(args.ref_image):
            parser.error(f"Reference image not found: {args.ref_image}")
        if args.smpl_image and not os.path.exists(args.smpl_image):
            parser.error(f"Sample image not found: {args.smpl_image}")
    
    # Set random seed if provided
    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
    
    # Map dtype string to torch dtype
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map[args.dtype]
    
    print(f"[Info] Condition type: {args.condition_type}")
    print(f"[Info] Loading SanaSprintImageConditionedPipeline from {args.model_id}")
    print(f"[Info] Device: {args.device}, Dtype: {args.dtype}")
    if args.lora_path:
        print(f"[Info] LoRA checkpoint: {args.lora_path} (scale: {args.lora_scale})")
    
    # Load pipeline components
    try:
        print("[Info] Loading base model components...")
        vae = AutoencoderDC.from_pretrained(args.model_id, subfolder="vae")
        transformer = SanaTransformer2DModel.from_pretrained(args.model_id, subfolder="transformer")
        scheduler = SCMScheduler.from_pretrained(args.model_id, subfolder="scheduler")
        
        # Load text components (for prompt condition)
        tokenizer = None
        text_encoder = None
        if args.condition_type == "prompt":
            print("[Info] Loading text encoder components for prompt conditioning...")
            tokenizer = GemmaTokenizerFast.from_pretrained(args.model_id, subfolder="tokenizer")
            text_encoder = Gemma2Model.from_pretrained(args.model_id, subfolder="text_encoder")
        
        # Load image components (for image condition)
        clip_model = None
        clip_image_processor = None
        id_proj = None
        smpl_proj = None
        if args.condition_type == "image":
            clip_model, clip_image_processor, id_proj, smpl_proj = load_image_conditioned_components(args.model_id)
        
        # Load LoRA weights if provided (using Accelerator like stage_test.py)
        if args.lora_path:
            print(f"[Info] Loading LoRA weights from {args.lora_path} using Accelerator...")
            if os.path.isdir(args.lora_path):
                # Setup LoRA adapters first (required before loading weights)
                print("[Info] Setting up LoRA adapters...")
                adapter_name = setup_lora_adapters(transformer, r=8, lora_alpha=16, lora_dropout=0.0, name="id_lora")
                
                # Find the latest step directory if it's a checkpoint root
                ckpt_dir = latest_step_dir(args.lora_path)
                if ckpt_dir is None:
                    # If no step_* directories, use the path directly
                    ckpt_dir = args.lora_path
                else:
                    print(f"[Info] Found checkpoint directory: {os.path.basename(ckpt_dir)}")
                
                # Use Accelerator to load checkpoint (same as stage_test.py)
                print("[Info] Initializing Accelerator for checkpoint loading...")
                # Determine mixed precision from dtype
                mp = None
                if dtype == torch.bfloat16:
                    mp = "bf16"
                elif dtype == torch.float16:
                    mp = "fp16"
                
                accelerator = Accelerator(mixed_precision=mp)
                
                # Create dummy projectors to match training optimizer structure
                # These are needed to match the optimizer parameter groups from training
                import sys
                pipelines_dir = os.path.join(os.path.dirname(__file__), 'pipelines')
                if pipelines_dir not in sys.path:
                    sys.path.insert(0, pipelines_dir)
                from stage_test import IPImageProjector, ImageToCaptionProjector
                from transformers import CLIPVisionModelWithProjection
                
                # Load CLIP model to get projection dim (needed for projectors)
                clip_model_temp = CLIPVisionModelWithProjection.from_pretrained("pretrained_weights/clip-image")
                id_proj_dummy = IPImageProjector(
                    clip_model_temp.config.projection_dim, 
                    out_dim=2304,  # caption_channels from stage_test.py
                    num_tokens=8
                )
                # Also create smpl_proj to match training structure (if it was used)
                smpl_proj_dummy = ImageToCaptionProjector(
                    clip_model_temp.config.projection_dim,
                    out_dim=2304,
                    num_tokens=4
                )
                
                # Create optimizer with same structure as training (including smpl_proj)
                # This matches the parameter groups from training checkpoint
                trainable = [p for p in transformer.parameters() if p.requires_grad] + list(id_proj_dummy.parameters())
                trainable += list(smpl_proj_dummy.parameters())  # Include smpl_proj to match training
                optimizer = torch.optim.AdamW(trainable, lr=1e-4)
                
                # Prepare models with accelerator (same structure as stage_test.py with smpl_proj)
                transformer, id_proj_dummy, smpl_proj_dummy, optimizer = accelerator.prepare(
                    transformer, id_proj_dummy, smpl_proj_dummy, optimizer
                )
                
                # Load checkpoint - try accelerator.load_state first, fallback to manual loading
                assert ckpt_dir and os.path.isdir(ckpt_dir), f"Checkpoint directory not found: {ckpt_dir}"
                print(f"[Info] Loading checkpoint from: {ckpt_dir}")
                try:
                    accelerator.load_state(ckpt_dir)
                    print("[Info] Checkpoint loaded successfully using Accelerator")
                except (ValueError, KeyError) as e:
                    if "parameter group" in str(e) or "optimizer" in str(e).lower():
                        print(f"[Warning] Optimizer state mismatch, loading only model weights...")
                        # Load only model weights, skip optimizer
                        from safetensors.torch import load_file
                        import glob
                        
                        # Find model files
                        model_files = glob.glob(os.path.join(ckpt_dir, "model*.safetensors"))
                        if not model_files:
                            raise ValueError(f"No model files found in {ckpt_dir}")
                        
                        # Load all model shards
                        all_state = {}
                        for model_file in sorted(model_files):
                            shard_state = load_file(model_file)
                            all_state.update(shard_state)
                        
                        # Filter and load transformer weights only
                        transformer_state = {}
                        for k, v in all_state.items():
                            if k.startswith("transformer."):
                                new_key = k.replace("transformer.", "")
                                transformer_state[new_key] = v
                        
                        if transformer_state:
                            # Unwrap before loading
                            transformer_unwrapped = accelerator.unwrap_model(transformer)
                            transformer_unwrapped.load_state_dict(transformer_state, strict=False)
                            # Re-assign the unwrapped model
                            transformer = transformer_unwrapped
                            print("[Info] Transformer weights loaded successfully (skipped optimizer)")
                        else:
                            raise ValueError("No transformer weights found in checkpoint")
                    else:
                        raise
                
                # Unwrap the transformer from accelerator wrapper (if still wrapped)
                if hasattr(transformer, 'module'):  # Check if wrapped by accelerator
                    transformer = accelerator.unwrap_model(transformer)
                
                # Set transformer to eval mode
                transformer.eval()
                
                print("[Info] LoRA weights loaded successfully using Accelerator")
                
                # Verify LoRA adapter is active
                if hasattr(transformer, "active_adapters"):
                    active = transformer.active_adapters()
                    print(f"[Info] Active adapters: {active}")
                elif hasattr(transformer, "peft_config"):
                    print(f"[Info] LoRA adapters configured: {list(transformer.peft_config.keys())}")
            else:
                print(f"[Error] LoRA path is not a directory: {args.lora_path}")
        
        # Create pipeline with appropriate components
        print("[Info] Creating pipeline...")
        pipe = SanaSprintImageConditionedPipeline(
            vae=vae,
            transformer=transformer,
            scheduler=scheduler,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            clip_model=clip_model,
            clip_image_processor=clip_image_processor,
            id_proj=id_proj,
            smpl_proj=smpl_proj,
        )
        
        # Move pipeline to device
        pipe.to(args.device)
        if dtype != torch.float32:
            pipe = pipe.to(dtype=dtype)
        
        # Ensure text_encoder is on the correct device (if used)
        if hasattr(pipe, "text_encoder") and pipe.text_encoder is not None:
            text_encoder_device = next(pipe.text_encoder.parameters()).device
            if str(text_encoder_device) != args.device:
                print(f"[Warning] text_encoder is on {text_encoder_device}, moving to {args.device}")
                pipe.text_encoder.to(args.device)
        
        # Ensure clip_model is on the correct device (if used)
        if hasattr(pipe, "clip_model") and pipe.clip_model is not None:
            clip_model_device = next(pipe.clip_model.parameters()).device
            if str(clip_model_device) != args.device:
                print(f"[Warning] clip_model is on {clip_model_device}, moving to {args.device}")
                pipe.clip_model.to(args.device)
                # Also move to dtype if needed
                if dtype != torch.float32:
                    pipe.clip_model.to(dtype=dtype)
        
        # Ensure projectors are on the correct device (they are stored as attributes, not registered modules)
        if hasattr(pipe, "id_proj") and pipe.id_proj is not None:
            id_proj_device = next(pipe.id_proj.parameters()).device
            if str(id_proj_device) != args.device:
                print(f"[Warning] id_proj is on {id_proj_device}, moving to {args.device}")
                pipe.id_proj.to(args.device)
                if dtype != torch.float32:
                    pipe.id_proj.to(dtype=dtype)
        
        if hasattr(pipe, "smpl_proj") and pipe.smpl_proj is not None:
            smpl_proj_device = next(pipe.smpl_proj.parameters()).device
            if str(smpl_proj_device) != args.device:
                print(f"[Warning] smpl_proj is on {smpl_proj_device}, moving to {args.device}")
                pipe.smpl_proj.to(args.device)
                if dtype != torch.float32:
                    pipe.smpl_proj.to(dtype=dtype)
        
        # Set LoRA scale if provided
        if args.lora_path and args.lora_scale != 1.0:
            if hasattr(pipe, "set_adapters"):
                pipe.set_adapters(["id_lora"], adapter_weights=[args.lora_scale])
            elif hasattr(transformer, "set_adapters"):
                transformer.set_adapters(["id_lora"], adapter_weights=[args.lora_scale])
        
        print("[Info] Pipeline loaded successfully")
    except Exception as e:
        print(f"[Error] Failed to load pipeline: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Enable memory efficient attention if available
    try:
        pipe.enable_vae_slicing()
        print("[Info] VAE slicing enabled")
    except:
        pass
    
    try:
        pipe.enable_vae_tiling()
        print("[Info] VAE tiling enabled")
    except:
        pass
    
    # Generate image based on condition type
    print(f"\n[Info] Generating image with {args.condition_type} condition...")
    if args.condition_type == "prompt":
        print(f"[Info] Prompt: '{args.prompt}'")
    else:
        print(f"[Info] Reference image: {args.ref_image}")
        if args.smpl_image:
            print(f"[Info] Sample image: {args.smpl_image}")
    print(f"[Info] Steps: {args.num_steps}, Guidance: {args.guidance_scale}")
    print(f"[Info] Resolution: {args.width}x{args.height}")
    
    try:
        with torch.no_grad():
            # Load images if using image condition
            ref_image = None
            smpl_image = None
            if args.condition_type == "image":
                ref_image = Image.open(args.ref_image).convert("RGB")
                if args.smpl_image:
                    smpl_image = Image.open(args.smpl_image).convert("RGB")
            
            # Call pipeline with appropriate arguments
            if args.condition_type == "prompt":
                images = pipe(
                    prompt=args.prompt,
                    num_inference_steps=args.num_steps,
                    guidance_scale=args.guidance_scale,
                    height=args.height,
                    width=args.width,
                    output_type="pil",
                ).images
            else:  # image condition
                pipe_kwargs = {
                    "ref_image": ref_image,
                    "num_inference_steps": args.num_steps,
                    "guidance_scale": args.guidance_scale,
                    "height": args.height,
                    "width": args.width,
                    "output_type": "pil",
                }
                if smpl_image is not None:
                    pipe_kwargs["smpl_image"] = smpl_image
                
                images = pipe(**pipe_kwargs).images
        
        # Save image
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        images[0].save(args.output)
        print(f"\n[Success] Image saved to: {args.output}")
        
        # Display image info
        print(f"[Info] Image size: {images[0].size}")
        print(f"[Info] Image mode: {images[0].mode}")
        
    except Exception as e:
        print(f"[Error] Generation failed: {e}")
        import traceback
        traceback.print_exc()
        return


if __name__ == "__main__":
    main()
