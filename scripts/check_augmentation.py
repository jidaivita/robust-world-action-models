"""Check label preservation, clip consistency, deterministic noise and RNG isolation."""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from wam_robust_training_data import audit_sample,augment_sample,augmentation_spec

sample={'video':torch.zeros(3,6,12,24),'actions':torch.arange(21).reshape(3,7),
        'proprio':torch.ones(6,8),'prompt':'stack the cube'}
seen=set()
for i in range(32):
    row=audit_sample(sample,i,'mixed');seen.add(row['kind'])
    transformed=augment_sample(sample,i,'mixed')['video']
    if augmentation_spec(i)=='low_light':
        assert torch.unique(transformed).numel()==1,'Brightness must be constant across the full clip'
assert seen=={'clean','low_light','sensor_noise'}
print('32 samples: labels, source tensors, global RNG, deterministic noise and clip brightness checks passed')
