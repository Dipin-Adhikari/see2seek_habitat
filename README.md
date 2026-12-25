# See2Seek: PPO Image-Goal Navigation Agent in Habitat

PPO-trained recurrent ImageNav agent built on Habitat (`habitat-sim 0.3.3`, `habitat-lab 0.3.3`) with frozen DINOv2 ViT-B/14 and frozen CLIP ViT-B encoders.

## Architecture
- **Observation branch**: RGB `224x224x3` -> frozen DINOv2 ViT-B/14 (`eval()`, `no_grad()`, no augmentation) -> patch tokens `16x16x768` & CLS `768`
  - Spatial CNN (trainable, configured in `configs/model.yaml`): `1x1 Conv (768->128)` + `ELU` + `3x3 Conv stride 2 (128->32)` -> flatten -> L2 norm (`1568-d`)
  - CLS head (trainable): `Linear(768->64)` + `ELU` -> L2 norm (`64-d`)
- **Goal & action branch**:
  - Goal image `224x224x3` -> frozen CLIP ViT-B (`open_clip`, L2 norm, `512-d`)
  - Previous action -> `nn.Embedding(5, 32)` (`0=move_forward`, `1=turn_left`, `2=turn_right`, `3=stop`, `4=no_action`)
- **Fusion & Policy**:
  - Concat `[spatial 1568, cls 64, clip_goal 512, prev_action 32] = 2176-d`
  - 2-layer GRU (`hidden_size=512`, resets at episode boundaries)
  - Actor `Linear(512->4)` + Critic `Linear(512->1)`
- **Actions**: `move_forward` 0.25 m, `turn_left`/`turn_right` 30 deg, `stop` (success within 1.0 m). No pose, GPS/compass, or episodic memory.

## Usage (inside `conda activate see2seek-hab`)

### 1. Milestone 1 Smoke Test
```bash
python scripts/smoke_test.py --data-root /path/to/data
```

### 2. Debug Training on Laptop (MX330 2 GB VRAM)
```bash
python scripts/train.py \
  --profile configs/profiles/laptop_debug.yaml \
  --data-root data
```

### 3. Full Training on RTX 4090 Workstation (HM3D + Gibson)
```bash
python scripts/train.py \
  --profile configs/profiles/workstation_4090.yaml \
  --data-root /path/to/data
```
Switch rollout buffer storage mode via CLI override:
- Option A (default, cached `fp16` features): `--override ppo.buffer.storage_mode=features`
- Option B (raw `uint8` frames, recomputed under `no_grad`): `--override ppo.buffer.storage_mode=images`

Resume from a trainable-only checkpoint:
```bash
python scripts/train.py \
  --profile configs/profiles/workstation_4090.yaml \
  --data-root /path/to/data \
  --resume checkpoints/latest.pt
```

### 4. Held-Out Validation & SPL Cross-Check
```bash
python scripts/eval.py \
  --checkpoint checkpoints/best.pt \
  --data-root /path/to/data \
  --num-episodes 100
```

### 5. Run Full Test Suite
```bash
python -m unittest discover -s tests -p "test_*.py" -v
```
