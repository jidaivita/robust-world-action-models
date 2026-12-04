"""Native FastWAM trainer, action-only scope, pinned initialization and episode audit."""
import json
import logging
import os
from pathlib import Path

import hydra
from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch

from fastwam.runtime import build_datasets, _resolve_train_device, _mixed_precision_to_model_dtype
from fastwam.trainer import Wan22Trainer
from fastwam.utils.config_resolvers import register_default_resolvers
from fastwam.utils.logging_config import setup_logging
from fastwam.utils import misc

root=Path(os.environ['EMBODIED_ROOT'])
register_default_resolvers()

@hydra.main(version_base='1.3',config_path=str(root/'repos/FastWAM/configs'),config_name='train')
def main(cfg):
 out=Path(cfg.output_dir);out.mkdir(parents=True,exist_ok=True)
 misc.register_work_dir(str(out));setup_logging(log_level=logging.INFO)
 from omegaconf import open_dict
 with open_dict(cfg.data):
  cfg.data.val=OmegaConf.create(OmegaConf.to_container(cfg.data.train,resolve=True))
  cfg.data.val.is_training_set=False
 OmegaConf.save(cfg,out/'config.yaml',resolve=True)
 model=instantiate(cfg.model,model_dtype=_mixed_precision_to_model_dtype(cfg.mixed_precision),device=_resolve_train_device())
 checkpoint=Path(os.environ['WAM_INITIAL_CHECKPOINT'])
 # Initialize BEFORE DeepSpeed creates FP32 master weights and optimizer states.
 model.load_checkpoint(checkpoint,strict=True)
 (out/'checkpoint_validation.json').write_text(json.dumps({'checkpoint':str(checkpoint),**model.checkpoint_validation},indent=2))
 train,val=build_datasets(cfg.data)
 def episodes(ds):
  return {str(x.root):list(map(int,x.episodes)) for x in ds.lerobot_dataset.multi_dataset._datasets}
 tr,va=episodes(train),episodes(val)
 assert tr.keys()==va.keys()
 assert all(not(set(tr[k])&set(va[k])) for k in tr),'Episode split leakage'
 audit={'train_episodes':tr,'validation_episodes':va,'train_frames':len(train),'validation_frames':len(val),
        'normalization':'frozen published checkpoint statistics; not recomputed on our validation split',
        'scope':'This is a held-out fine-tuning split, not data unseen during original pretraining.'}
 (out/'dataset_split.json').write_text(json.dumps(audit,indent=2))
 trainer=Wan22Trainer(model,train,val,cfg=cfg)
 assert not any(p.requires_grad for p in model.mot.mixtures['video'].parameters())
 trainer.train()

if __name__=='__main__':main()
