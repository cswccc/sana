# CUDA_VISIBLE_DEVICES=0 python ./pipelines/infer_sana_ipadapter_selfref.py \
#   --ckpt-root ./runs/sana_ipadapter_bs4_imgs512_accumulate4/ckpts \
#   --model-id pretrained_weights/sana \
#   --clip-path pretrained_weights/clip-image \
#   --rgb ./test/rgb.jpg \
#   --bbox ./test/bbox.txt \
#   --smpl ./test/smpl.jpg \
#   --smpl-bbox ./demo/bbox_smpl.txt \
#   --image-size 512 --steps 25 --guidance-scale 4.5 --mixed-precision bf16 \
#   --out ./samples/selfref_latest.png

# single
  # CUDA_VISIBLE_DEVICES=0 accelerate launch ./pipelines/infer_sana_ipadapter_selfref.py \
  # --rgb ./test/rgb.jpg \
  # --smpl ./test/smpl.jpg \
  # --bbox ./test/bbox.txt \
  # --smpl-bbox ./demo/bbox_smpl.txt \
  # --model-id pretrained_weights/sana \
  # --ckpt-root ./runs/sana_ipadapter_bs4_imgs512_accumulate4/ckpts \
  # --clip-path pretrained_weights/clip-image \
  # --image-size 512 \
  # --use-smpl-tokens --id-tokens 8 --smpl-tokens 4 \
  # --caption-channels 2304 --txt-len 0 \
  # --max-timesteps 1.57080 --guidance-scale 4.5 \
  # --mixed-precision bf16 \
  # --seed 1234 \
  # --out ./samples/recon_single.png

# CUDA_VISIBLE_DEVICES=0 accelerate launch ./pipelines/stage1_test_batch.py \
#   --rgb-root data/scf/SUSTech1K-seq \
#   --smpl-root data/scf/SUSTech1K-seq-smplx-rendered-mesh \
#   --bbox-root data/scf/SUSTech1K-seq-bbox \
#   --partition data/SUSTech1K.json \
#   --model-id pretrained_weights/sana \
#   --ckpt-root ./runs/sana_ipadapter_bs4_imgs512_accumulate4/ckpts \
#   --clip-path pretrained_weights/clip-image \
#   --image-size 512 \
#   --use-smpl-tokens --id-tokens 8 --smpl-tokens 4 \
#   --caption-channels 2304 --txt-len 0 \
#   --max-timesteps 1.57080 --guidance-scale 4.5 \
#   --mixed-precision bf16 \
#   --num-ids 20 --trials-per-id 2 \
#   --out-dir ./samples/batch \
#   --strict-diff-view

  # CUDA_VISIBLE_DEVICES=0 accelerate launch pipelines/stage1_test_batch.py \
  # --rgb-root data/scf/SUSTech1K-seq \
  # --smpl-root data/scf/SUSTech1K-seq-smplx-rendered-mesh \
  # --bbox-root data/scf/SUSTech1K-seq-bbox \
  # --partition data/SUSTech1K.json \
  # --model-id pretrained_weights/sana \
  # --ckpt-root ./runs/sana_ipadapter_bs4_imgs512_accumulate4/ckpts \
  # --clip-path pretrained_weights/clip-image \
  # --image-size 512 \
  # --use-smpl-tokens --id-tokens 8 --smpl-tokens 4 \
  # --guidance-scale 4.5 \
  # --num-ids 20 --trials-per-id 2 \
  # --out-dir ./samples/batch_noise3

  # CUDA_VISIBLE_DEVICES=0 accelerate launch pipelines/stage1_test_batch.py \
  # --rgb-root data/scf/SUSTech1K-seq \
  # --smpl-root data/scf/SUSTech1K-seq-smplx-rendered-mesh \
  # --bbox-root data/scf/SUSTech1K-seq-bbox \
  # --partition data/SUSTech1K.json \
  # --model-id pretrained_weights/sana \
  # --ckpt-root ./runs/sana_ipadapter_bs4_imgs512_accumulate4/ckpts \
  # --clip-path pretrained_weights/clip-image \
  # --image-size 512 \
  # --use-smpl-tokens --id-tokens 8 --smpl-tokens 4 \
  # --guidance-scale 4.5 \
  # --num-ids 20 --trials-per-id 2 \
  # --num-steps 30 \
  # --out-dir ./samples/batch_noise2

  CUDA_VISIBLE_DEVICES=0 accelerate launch pipelines/stage1_test_batch.py \
  --rgb-root data/scf/SUSTech1K-seq \
  --smpl-root data/scf/SUSTech1K-seq-smplx-rendered-mesh \
  --bbox-root data/scf/SUSTech1K-seq-bbox \
  --partition data/SUSTech1K.json \
  --model-id pretrained_weights/sana \
  --ckpt-root ./runs/sana_ipadapter_bs16_imgs512_accumulate4_new_timestep/ckpts \
  --clip-path pretrained_weights/clip-image \
  --image-size 512 \
  --use-smpl-tokens --id-tokens 8 --smpl-tokens 4 \
  --guidance-scale 4.5 \
  --num-ids 20 --trials-per-id 2 \
  --out-dir ./samples/output_newt2

  # CUDA_VISIBLE_DEVICES=0 accelerate launch pipelines/stage_test.py \
  #   --rgb-root data/scf/SUSTech1K-seq \
  #   --smpl-root data/scf/SUSTech1K-seq-smplx-rendered-mesh \
  #   --bbox-root data/scf/SUSTech1K-seq-bbox \
  #   --partition data/SUSTech1K.json \
  #   --model-id pretrained_weights/sana \
  #   --ckpt-root ./runs/sana_ipadapter_bs16_imgs512_accumulate4_new_timestep/ckpts \
  #   --clip-path pretrained_weights/clip-image \
  #   --image-size 512 \
  #   --use-smpl-tokens --id-tokens 8 --smpl-tokens 4 \
  #   --guidance-scale 4.5 \
  #   --num-steps 2 \
  #   --num-ids 20 --trials-per-id 2 \
  #   --out-dir ./samples/output_newt --save-inputs --save-gt