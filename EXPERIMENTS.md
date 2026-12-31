# Experiment Log (`learn-to-be-a-MLLM`)

Shared handoff diary across coding agents (Claude Code, Codex, Antigravity). Update this file after every meaningful experiment or milestone.

## Current Status
- **Active branch**: `main`
- **Current objective**: _Describe the active research goal or experiment queue here._
- **Next step**: _What the next agent/session should run or investigate._
- **Blockers / open questions**: None.

## Experiment Table

| ID | Date | Branch / Commit | MLLM & Blocks | Class(es) | Hypothesis / Change | Global I-AUROC | Global sPRO@30% | Struct I-AUROC | Logic I-AUROC | W&B / Artifacts | Status / Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E000 | — | — | `deepseek` `Both_LLM` | `breakfast_box` | Baseline (`layers 0 1`, `pe_alpha 0.1`, 50 ep) | — | — | — | — | — | Template row |

## Detailed Notes

### E000 — Baseline template
- **Command**:
  ```bash
  CUDA_VISIBLE_DEVICES=0 uv run python train.py --dataset_name loco --mllm deepseek --class_name breakfast_box --students_blocks Both_LLM --layers 0 1 --label ds_llm_pe010 --wandb_mode online
  CUDA_VISIBLE_DEVICES=0 uv run python infer.py --dataset_name loco --mllm deepseek --class_name breakfast_box --students_blocks Both_LLM --llm_layers 0 1 --label ds_llm_pe010
  ```
- **Observations**: _Key takeaways, failure modes, and next action._
