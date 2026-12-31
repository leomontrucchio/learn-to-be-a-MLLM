# Project Instructions (`learn-to-be-a-MLLM`)

Machine-wide GPU, storage, security, and autonomous-loop rules are inherited from `~/.config/agents/AGENTS.md`.

## Environment & Dependencies
- Always run scripts via `uv run ...` (configured in `pyproject.toml` with the explicit PyTorch `cu126` index and `deepseek-vl2`).
- Keep `transformers<4.48`, `attrdict3` (excluding legacy `attrdict`), `xformers`, and `mslk` (from `pytorch-cu126`) intact so `deepseek-vl2` stays compatible with Python 3.12 and PyTorch 2.x.

## Running & Experiment Tracking
- Training: `CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset_name loco --mllm deepseek ...`
- Inference & evaluation: `CUDA_VISIBLE_DEVICES=0 uv run python infer.py --dataset_name loco --mllm deepseek ...`
- Pipeline script: `PYTHON_BIN="uv run python" ./run_pipeline.sh`
- W&B: `train.py` defaults to `--wandb_mode disabled`. Use `--wandb_mode online` for real experiments, and keep `--wandb_mode disabled` for smoke tests and debugging runs.
- Log all meaningful runs in `EXPERIMENTS.md`.

## Repo Paths
- `datasets/` -> `~/data` (`mvtec_loco` is at `./datasets/mvtec_loco`, READ-ONLY).
- `checkpoints/`, `results/`, `wandb/` -> `~/runs/learn-to-be-a-MLLM/{checkpoints,results,wandb}` (gitignored).
