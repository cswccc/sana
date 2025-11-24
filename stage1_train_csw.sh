#  CUDA_VISIBLE_DEVICES=1,2,3,4 accelerate launch stage1_train_idadapter.py \
#   --rgb-root data/scf/SUSTech1K-seq \
#   --smpl-root data/scf/SUSTech1K-seq-smplx-rendered-mesh \
#   --bbox-root data/scf/SUSTech1K-seq-bbox \
#   --partition data/SUSTech1K.json \
#   --model-id pretrained_weights/sana \
#   --output-dir ./runs/sana_ipadapter \
#   --image-size 256 --batch-size 2 --max-steps 20000 \
#   --lr 1e-4 --mixed-precision bf16 \
#   --use-smpl-tokens --id-tokens 8 --smpl-tokens 4 \
#   --wandb-project gait-vt \
#   --save-every 1000 --ckpt-dir ./runs/sana_ipadapter/ckpts --resume auto

# img-size 512
#  CUDA_VISIBLE_DEVICES=1,2,3,4 accelerate launch stage1_train_idadapter.py \
#   --rgb-root data/scf/SUSTech1K-seq \
#   --smpl-root data/scf/SUSTech1K-seq-smplx-rendered-mesh \
#   --bbox-root data/scf/SUSTech1K-seq-bbox \
#   --partition data/SUSTech1K.json \
#   --model-id pretrained_weights/sana \
#   --output-dir ./runs/sana_ipadapter_512 \
#   --image-size 512 --batch-size 2 --max-steps 20000 \
#   --lr 1e-4 --mixed-precision bf16 \
#   --use-smpl-tokens --id-tokens 8 --smpl-tokens 4 \
#   --wandb-project gait-vt \
#   --save-every 1000

# batch-size 16
# CUDA_VISIBLE_DEVICES=1,2,3,4 accelerate launch stage1_train_idadapter.py \
#   --rgb-root data/scf/SUSTech1K-seq \
#   --smpl-root data/scf/SUSTech1K-seq-smplx-rendered-mesh \
#   --bbox-root data/scf/SUSTech1K-seq-bbox \
#   --partition data/SUSTech1K.json \
#   --model-id pretrained_weights/sana \
#   --output-dir ./runs/sana_ipadapter_bs16_imgs256 \
#   --image-size 256 --batch-size 16 --grad-accum-steps 4 --max-steps 20000 \
#   --lr 1e-4 --mixed-precision bf16 \
#   --use-smpl-tokens --id-tokens 8 --smpl-tokens 4 \
#   --wandb-project gait-vt \
#   --save-every 1000

# batch-size 16 image-size 512 grad-accum-steps 4
# CUDA_VISIBLE_DEVICES=1,2,3,4 accelerate launch stage1_train_idadapter.py \
#   --rgb-root data/scf/SUSTech1K-seq \
#   --smpl-root data/scf/SUSTech1K-seq-smplx-rendered-mesh \
#   --bbox-root data/scf/SUSTech1K-seq-bbox \
#   --partition data/SUSTech1K.json \
#   --model-id pretrained_weights/sana \
#   --output-dir ./runs/sana_ipadapter_bs16_imgs512_accumulate4_new_timestep \
#   --image-size 512 --batch-size 16 --grad-accum-steps 4 --max-steps 60000 \
#   --lr 1e-4 --mixed-precision bf16 \
#   --use-smpl-tokens --id-tokens 8 --smpl-tokens 4 \
#   --wandb-project gait-vt \
#   --vis-n 4 --save-every 1000 --ckpt-dir ./runs/sana_ipadapter_bs16_imgs512_accumulate4_new_timestep/ckpts --resume auto

# batch-size 16 image-size 512 grad-accum-steps 4 resume
  CUDA_VISIBLE_DEVICES=1,2,3,4 accelerate launch stage1_train.py \
  --rgb-root data/scf/SUSTech1K-seq \
  --smpl-root data/scf/SUSTech1K-seq-smplx-rendered-mesh \
  --bbox-root data/scf/SUSTech1K-seq-bbox \
  --partition data/SUSTech1K.json \
  --model-id pretrained_weights/sana \
  --output-dir ./runs/sana_ipadapter_bs16_imgs512_accumulate4_new_timestep_new_train \
  --image-size 512 --batch-size 16 --grad-accum-steps 4 --max-steps 60000 \
  --lr 1e-4 --mixed-precision bf16 \
  --use-smpl-tokens --id-tokens 8 --smpl-tokens 4 \
  --wandb-project gait-vt \
  --vis-n 4 --save-every 1000