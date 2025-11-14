#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Demo script to test the official SanaSprintPipeline (text-to-image)
"""

import torch
from diffusers import SanaSprintPipeline
from PIL import Image
import argparse
import os


def main():
    parser = argparse.ArgumentParser(description="Test official SanaSprintPipeline")
    parser.add_argument(
        "--model-id",
        type=str,
        default="pretrained_weights/sana",
        help="Path to the pretrained model",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="a tiny astronaut hatching from an egg on the moon",
        help="Text prompt for image generation",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./samples/official_sana_test.png",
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
    
    args = parser.parse_args()
    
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
    
    print(f"[Info] Loading SanaSprintPipeline from {args.model_id}")
    print(f"[Info] Device: {args.device}, Dtype: {args.dtype}")
    
    # Load pipeline
    try:
        pipe = SanaSprintPipeline.from_pretrained(
            args.model_id,
            torch_dtype=dtype,
        )
        pipe.to(args.device)
        print("[Info] Pipeline loaded successfully")
    except Exception as e:
        print(f"[Error] Failed to load pipeline: {e}")
        return
    
    # Check scheduler type and configuration
    print("\n" + "="*60)
    print("[Scheduler Information]")
    print("="*60)
    
    scheduler = pipe.scheduler
    print(f"Scheduler class: {type(scheduler).__name__}")
    print(f"Scheduler module: {type(scheduler).__module__}")
    print(f"Scheduler full name: {type(scheduler).__qualname__}")
    
    # Check scheduler config
    if hasattr(scheduler, 'config'):
        config = scheduler.config
        print(f"\nScheduler config attributes:")
        for key in dir(config):
            if not key.startswith('_'):
                try:
                    value = getattr(config, key)
                    # Skip methods and large objects
                    if not callable(value) and not isinstance(value, (list, dict, torch.Tensor)) or isinstance(value, (int, float, str, bool, type(None))):
                        print(f"  {key}: {value}")
                except:
                    pass
    
    # Check if scheduler has specific methods
    print(f"\nScheduler methods check:")
    print(f"  has 'step' method: {hasattr(scheduler, 'step')}")
    print(f"  has 'set_timesteps' method: {hasattr(scheduler, 'set_timesteps')}")
    
    # Check step method signature
    if hasattr(scheduler, 'step'):
        import inspect
        sig = inspect.signature(scheduler.step)
        print(f"  step() signature: {sig}")
        
        # Check return value
        print(f"\nTesting scheduler.step() return value:")
        try:
            # Set timesteps first
            scheduler.set_timesteps(2)
            # Create dummy inputs for testing
            dummy_timestep = scheduler.timesteps[0] if hasattr(scheduler, 'timesteps') else 0
            dummy_shape = (1, 4, 32, 32)  # Typical latent shape
            dummy_model_output = torch.randn(dummy_shape, device=args.device, dtype=dtype)
            dummy_sample = torch.randn(dummy_shape, device=args.device, dtype=dtype)
            
            # Test step with return_dict=False
            result = scheduler.step(
                dummy_model_output,
                dummy_timestep,
                dummy_sample,
                return_dict=False
            )
            print(f"  return_dict=False: returns {type(result)} with {len(result) if isinstance(result, tuple) else 'N/A'} values")
            if isinstance(result, tuple):
                for i, val in enumerate(result):
                    print(f"    [{i}]: {type(val).__name__}, shape={val.shape if hasattr(val, 'shape') else 'N/A'}")
            
            # Test step with return_dict=True
            result_dict = scheduler.step(
                dummy_model_output,
                dummy_timestep,
                dummy_sample,
                return_dict=True
            )
            print(f"  return_dict=True: returns {type(result_dict).__name__}")
            if hasattr(result_dict, '__dict__'):
                print(f"    Attributes: {list(result_dict.__dict__.keys())}")
            elif hasattr(result_dict, '_fields'):  # NamedTuple
                print(f"    Fields: {result_dict._fields}")
                
        except Exception as e:
            print(f"  Error testing step(): {e}")
    
    # Check if it's SCMScheduler or DPMSolverMultistepScheduler
    scheduler_class_name = type(scheduler).__name__
    print(f"\nScheduler type check:")
    print(f"  Is SCMScheduler: {scheduler_class_name == 'SCMScheduler'}")
    print(f"  Is DPMSolverMultistepScheduler: {scheduler_class_name == 'DPMSolverMultistepScheduler'}")
    
    # Check prediction_type
    if hasattr(scheduler, 'config') and hasattr(scheduler.config, 'prediction_type'):
        print(f"  prediction_type: {scheduler.config.prediction_type}")
    
    # Check sigma_data
    if hasattr(scheduler, 'config') and hasattr(scheduler.config, 'sigma_data'):
        print(f"  sigma_data: {scheduler.config.sigma_data}")
    
    print("="*60 + "\n")
    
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
    
    print(f"\n[Info] Generating image with prompt: '{args.prompt}'")
    print(f"[Info] Steps: {args.num_steps}, Guidance: {args.guidance_scale}")
    print(f"[Info] Resolution: {args.width}x{args.height}")
    
    # Generate image
    try:
        with torch.no_grad():
            images = pipe(
                prompt=args.prompt,
                num_inference_steps=args.num_steps,
                guidance_scale=args.guidance_scale,
                height=args.height,
                width=args.width,
                output_type="pil",
            ).images
        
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
