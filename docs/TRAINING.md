# Matched-budget adaptation

Use a Linux CUDA environment with the pinned, patched FastWAM checkout and its dependencies. Set absolute paths before launching. The base checkpoint's auxiliary Wan components and text encoder must be available as required by FastWAM.

```bash
export EMBODIED_ROOT=/path/to/workspace
export WAM_INITIAL_CHECKPOINT=/path/to/libero_optional_idm_2cam224.pt
export WAM_ROBUST_TRAIN_VARIANT=mixed
export WAM_ROBUST_TRAIN_OUTPUT=/path/to/new-output
export PYTHONPATH="$EMBODIED_ROOT/repos/FastWAM/src:${PYTHONPATH:-}"
python src/train.py task=libero_optional_idm_2cam224_1e-4 data=libero_2cam_lerobot_v30   'data.train.dataset_dirs=[/path/to/libero_spatial_no_noops_lerobot]'   data.train.val_set_proportion=0.1 data.train.use_text_embed_cache=false   +data.train.pretrained_norm_stats=/path/to/libero_optional_idm_2cam224_dataset_stats.json   model.redirect_common_files=false model.skip_dit_load_from_pretrain=true model.load_text_encoder=true   model.compile_training_denoise=false train_scope=action_expert strict_checkpoint_load=true   batch_size=1 num_workers=2 max_steps=2000 gradient_accumulation_steps=4   learning_rate=3e-6 log_every=10 save_every=2000 eval_every=0 seed=7   "output_dir=$WAM_ROBUST_TRAIN_OUTPUT"
```

Repeat with `WAM_ROBUST_TRAIN_VARIANT=clean` using the same data/checkpoint/seed/budget and a fresh output directory. Repeat both arms for seed 42. The portable wrapper saves final standalone weights; it does not promise exact optimizer-state resume. The original large-GPU runs used Accelerate/DeepSpeed; use upstream's launcher configuration when memory requires it.

For native evaluation, `src/evaluate.py` requires environment variables `WAM_ROBUSTNESS_OUTPUT`, `WAM_MATCHED_PROTOCOL` (the absolute path to `configs/evaluation_protocol.json`), `WAM_ROBUSTNESS_MODE=first_frame`, and `WAM_ROBUSTNESS_VARIANT=clean` or `mixed`. The output directory must contain `checkpoint_choice.json` with `variant`, absolute `checkpoint`, and its `checkpoint_sha256`. This explicit choice prevents silently evaluating a different weight file. Pass the native FastWAM `sim_libero` Hydra options: `ckpt`, `EVALUATION.action_infer_mode=first_frame`, `EVALUATION.num_trials=7`, `EVALUATION.replan_steps=10`, `EVALUATION.num_inference_steps=10`, `EVALUATION.num_steps_wait=30`, and `EVALUATION.visualize_future_video=false`. All ten tasks and both declared conditions are evaluated automatically.
