"""Deterministic observation perturbations; never change actions or simulator state."""
import numpy as np

CONDITIONS = {
    'clean': {'kind': 'identity'},
    'low_light': {'kind': 'brightness', 'factor': 0.45},
    'sensor_noise': {'kind': 'gaussian', 'sigma_uint8': 18.0},
}


def perturb_rgb(rgb, condition, *, task_id, initial_state_id, control_step, camera_id, seed):
    assert rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[-1] == 3
    spec = CONDITIONS[condition]
    if spec['kind'] == 'identity':
        return rgb.copy()
    x = rgb.astype(np.float32)
    if spec['kind'] == 'brightness':
        x = x * spec['factor']
    else:
        # Local generator: model/simulator RNG state is not consumed by perturbations.
        rng = np.random.default_rng(np.random.SeedSequence(
            [seed, task_id, initial_state_id, control_step, camera_id]))
        x = x + rng.normal(0.0, spec['sigma_uint8'], size=x.shape)
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def audit():
    x = np.arange(16 * 16 * 3, dtype=np.uint16).reshape(16, 16, 3).astype(np.uint8)
    before = x.copy()
    args = dict(task_id=2, initial_state_id=30, control_step=40, camera_id=0, seed=20261203)
    global_before = np.random.get_state()
    clean = perturb_rgb(x, 'clean', **args)
    light = perturb_rgb(x, 'low_light', **args)
    noise = perturb_rgb(x, 'sensor_noise', **args)
    assert np.array_equal(clean, x) and not np.shares_memory(clean, x)
    assert np.array_equal(x, before)
    assert np.array_equal(light, np.rint(x.astype(np.float32) * 0.45).astype(np.uint8))
    assert np.array_equal(noise, perturb_rgb(x, 'sensor_noise', **args))
    assert not np.array_equal(noise, perturb_rgb(x, 'sensor_noise', **{**args, 'control_step': 41}))
    assert not np.array_equal(noise, perturb_rgb(x, 'sensor_noise', **{**args, 'camera_id': 1}))
    assert all(a.dtype == np.uint8 and a.shape == x.shape for a in (clean, light, noise))
    global_after = np.random.get_state()
    assert global_before[0] == global_after[0]
    assert np.array_equal(global_before[1], global_after[1]) and global_before[2:] == global_after[2:]
    return {'passed': True, 'checks': ['clean_identity', 'input_immutable', 'brightness_exact',
            'noise_determinism', 'time_and_camera_specific_noise', 'shape_and_dtype', 'global_rng_unchanged']}


if __name__ == '__main__':
    import json
    print(json.dumps(audit()))
