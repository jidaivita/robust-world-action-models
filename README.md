# Robust Action-Specialist Adaptation under Visual Corruptions

**视觉扰动下世界动作模型的动作专家鲁棒适配**

This project studies whether an existing world-action model can improve closed-loop manipulation under visual corruption by adapting its action specialist while keeping the pretrained video specialist frozen. The focus is label-preserving observation augmentation and fair, equal-budget evaluation.

## Technical contribution

- **Temporal and multi-camera consistency:** use one brightness factor across each video clip and both cameras; inject pixel noise using an independent random generator. Keep action labels, proprioception, prompts and padding unchanged.
- **Scoped adaptation:** initialize from the published FastWAM checkpoint before optimizer creation, freeze video-expert parameters, and verify training/validation episode separation and the intended update scope.
- **Matched experiments:** compare clean and mixed-augmentation training at exactly 2,000 updates; preserve task/initial-state identities and the same inference settings in both arms.

## Results

| Training seed | Clean-trained policy under noise | Mixed-trained policy under noise | Change |
|---|---:|---:|---:|
| 42 | 32/70 | 51/70 | +27.1 pp |
| 7 | 31/70 | 45/70 | +20.0 pp |

The two training seeds share the same 70 scenes. Evaluation uses `first_frame` action inference and Gaussian observation noise with sigma 18 in uint8 units. The matched noise comparisons pass the initial-render checks. Clean-condition success counts are also retained (67→69 and 67→68), but those comparisons contain render-gate exceptions and are not clean causal evidence of improved retention. Per-task regressions remain in the released rows.

## Setup and training

```bash
python scripts/summarize_results.py
# In the installed PyTorch environment:
python scripts/check_augmentation.py
python scripts/install_upstream.py --destination /path/to/workspace/repos/FastWAM
```

Install dependencies from that pinned FastWAM checkout. Obtain the upstream FastWAM/Wan components, `libero_optional_idm_2cam224.pt`, its normalization statistics, LIBERO assets and the LIBERO-fastwam dataset from their original distributors. [Training commands](docs/TRAINING.md) use an external workspace and avoid embedding machine-specific paths.

Core reading: `src/wam_robust_training_data.py` → `src/train_wam_partial.py` / `src/train.py` → `src/evaluate.py`. `patches/FastWAM.patch` contains the native integration changes at the recorded upstream revision. `configs/` contains the original training/evaluation contracts.

This is action-specialist adaptation of FastWAM, not world-model pretraining. Its positive result is limited to the stated corruption and inference setup; it does not establish general real-world robustness. [Attribution](THIRD_PARTY_NOTICES.md) · [release scope](docs/RELEASE.md).
