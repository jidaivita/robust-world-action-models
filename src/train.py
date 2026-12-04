"""Portable matched-budget trainer; keep upstream video weights frozen."""
import collections, json, os
from pathlib import Path
import train_wam_partial as native
from wam_robust_training_data import RobustTrainingDataset,augmentation_spec,audit_sample
variant=os.environ['WAM_ROBUST_TRAIN_VARIANT'];assert variant in ['clean','mixed']
out=Path(os.environ['WAM_ROBUST_TRAIN_OUTPUT']);out.mkdir(parents=True,exist_ok=True)
original=native.build_datasets
def datasets(cfg):
    tr,va=original(cfg)
    audit=[audit_sample(tr._get(i),i,variant)for i in range(8)]
    (out/'augmentation_audit.json').write_text(json.dumps({'samples':audit,'variant':variant,'validation_augmented':False},indent=2))
    return RobustTrainingDataset(tr,variant),va
class FinalWeightsTrainer(native.Wan22Trainer):
    def __init__(self,*args,**kwargs):
        c=kwargs['cfg'];assert int(c.seed)in [7,42] and int(c.max_steps)==2000
        assert int(c.batch_size)==1 and int(c.gradient_accumulation_steps)==4
        assert float(c.learning_rate)==3e-6 and int(c.eval_every)==0
        super().__init__(*args,**kwargs)
    def save_checkpoint(self):
        if getattr(self,'_last_saved_step',None)==self.global_step:return self._last_saved_info
        assert self.global_step==self.max_steps==2000
        self.accelerator.wait_for_everyone()
        weights=self._save_weights_checkpoint(f'step_{self.global_step:06d}')if self.accelerator.is_main_process else None
        self.accelerator.wait_for_everyone();self._last_saved_step=self.global_step
        self._last_saved_info={'weights_path':weights,'state_path':None};return self._last_saved_info
native.build_datasets=datasets;native.Wan22Trainer=FinalWeightsTrainer
if __name__=='__main__':native.main()
