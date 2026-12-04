"""Training-only clip-consistent photometric augmentation with unchanged control labels."""
import hashlib
import torch
from torch.utils.data import Dataset


def augmentation_spec(index, seed=20261203):
    digest = hashlib.sha256(f'{seed}:{int(index)}'.encode()).digest()
    choice = digest[0] % 4
    return 'clean' if choice < 2 else ('low_light' if choice == 2 else 'sensor_noise')


def augment_sample(sample, index, variant, seed=20261203):
    assert variant in ('clean', 'mixed')
    if variant == 'clean':
        return sample
    kind = augmentation_spec(index, seed)
    if kind == 'clean':
        return sample
    video = sample['video']
    assert video.device.type == 'cpu' and video.ndim == 4 and video.shape[0] == 3
    assert torch.isfinite(video).all() and video.min() >= -1.001 and video.max() <= 1.001
    gen = torch.Generator(device='cpu').manual_seed((seed * 1000003 + int(index)) % (2**63 - 1))
    x = (video + 1.0) * 0.5
    if kind == 'low_light':
        factor = 0.30 + 0.50 * torch.rand((), generator=gen).item()
        x = x * factor  # One factor per entire multi-camera clip, no lighting flicker.
    else:
        sigma = (8.0 + 16.0 * torch.rand((), generator=gen).item()) / 255.0
        x = x + torch.randn(x.shape, generator=gen, dtype=x.dtype) * sigma
    return {**sample, 'video': x.clamp(0.0, 1.0) * 2.0 - 1.0}


class RobustTrainingDataset(Dataset):
    def __init__(self, base, variant, seed=20261203):
        self.base = base
        self.variant = variant
        self.augmentation_seed = seed
    def __len__(self):
        return len(self.base)
    def __getattr__(self, name):
        if name == 'base':
            raise AttributeError(name)
        return getattr(self.base, name)
    def __getitem__(self, index):
        # Native public __getitem__ silently substitutes a random index on an error.
        # Require the requested sample; fail explicitly instead of changing the split/sample.
        sample = self.base._get(index)
        return augment_sample(sample, index, self.variant, self.augmentation_seed)


def audit_sample(sample, index, variant):
    video_before = sample['video'].clone()
    rng_before = torch.random.get_rng_state().clone()
    result = augment_sample(sample, index, variant)
    again = augment_sample(sample, index, variant)
    assert torch.equal(result['video'], again['video'])
    assert torch.equal(video_before, sample['video'])
    assert torch.equal(rng_before, torch.random.get_rng_state())
    assert result.keys() == sample.keys()
    for key in sample:
        if key != 'video':
            assert result[key] is sample[key], key
    assert result['video'].shape == sample['video'].shape
    kind = 'clean' if variant == 'clean' else augmentation_spec(index)
    if kind == 'clean':
        assert torch.equal(result['video'], video_before)
    return {'index': int(index), 'kind': kind, 'video_shape': list(video_before.shape),
        'video_min': float(result['video'].min()), 'video_max': float(result['video'].max()),
        'pixel_mean_abs_change': float((result['video'] - video_before).abs().mean()),
        'non_video_fields_identical': True, 'global_rng_unchanged': True, 'deterministic': True}
