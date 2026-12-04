"""Fixed closed-loop robustness test around the unchanged native FastWAM LIBERO rollout."""
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from PIL import Image
from wam_visual_perturbations import CONDITIONS, audit, perturb_rgb

root = Path(os.environ['EMBODIED_ROOT'])
out = Path(os.environ['WAM_ROBUSTNESS_OUTPUT'])
out.mkdir(parents=True, exist_ok=True)
protocol_path = Path(os.environ['WAM_MATCHED_PROTOCOL'])
protocol = json.loads(protocol_path.read_text())
mode = os.environ['WAM_ROBUSTNESS_MODE']
variant = os.environ['WAM_ROBUSTNESS_VARIANT']
assert variant in protocol['variants']
selection = json.loads((out / 'checkpoint_choice.json').read_text())
assert selection['variant'] == variant
assert mode in protocol['modes'] and protocol['conditions'] == CONDITIONS
assert protocol['scope'] == 'fixed_closed_loop_robustness_test_not_official_LIBERO_Plus'
assert not (out / 'run_identity.json').exists(), 'Existing run: inspect before restarting; never overwrite outcomes.'
experiment = root / 'repos/FastWAM/experiments/libero'
sys.path.insert(0, str(experiment))
spec = importlib.util.spec_from_file_location('portfolio_wam_robust_eval', experiment / 'eval_libero_single.py')
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

identity = {'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'job_id': os.environ.get('SLURM_JOB_ID'), 'variant': variant, 'checkpoint_choice': selection, 'mode': mode, 'protocol': protocol,
    'protocol_sha256': hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
    'gpu': torch.cuda.get_device_name(0), 'torch_version': torch.__version__,
    'source_hashes': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__), Path(__file__).with_name('wam_visual_perturbations.py'), experiment / 'eval_libero_single.py']},
    'transform_audit': audit()}
(out / 'run_identity.json').write_text(json.dumps(identity, indent=2))

original_image = module.get_libero_image
original_episode = module.run_single_episode
original_task = module.run_single_task
original_predict = module._predict_action_chunk
original_load = module._load_model_checkpoint
context = {}
calls = []
completed_tasks = []


class CountedEnvironment:
    def __init__(self, env):
        self.env = env
    def __getattr__(self, name):
        return getattr(self.env, name)
    def reset(self, *args, **kwargs):
        context['control_step'] = 0
        return self.env.reset(*args, **kwargs)
    def step(self, action):
        result = self.env.step(action)
        context['control_step'] += 1
        return result


def images(obs):
    raw = original_image(obs)
    transformed = {key: perturb_rgb(rgb, context['condition'], task_id=context['task_id'],
        initial_state_id=context['initial_state_id'], control_step=context['control_step'],
        camera_id=i, seed=protocol['perturbation_seed']) for i, (key, rgb) in enumerate(raw.items())}
    if not context.get('saved_input'):
        raw_image = np.concatenate(list(raw.values()), axis=1)
        model_image = np.concatenate(list(transformed.values()), axis=1)
        context['raw_first_observation'] = raw_image
        context['model_first_observation'] = model_image
        context['saved_input'] = True
        context['first_observed_proprio'] = module._extract_sim_state(obs).tolist()
    return transformed


def load(model, checkpoint):
    assert str(Path(checkpoint).resolve()) == selection['checkpoint']
    original_load(model, checkpoint)
    digest = hashlib.sha256()
    with open(checkpoint, 'rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    assert digest.hexdigest() == selection['checkpoint_sha256']
    (out / 'checkpoint_validation.json').write_text(json.dumps(
        {'checkpoint': checkpoint, **model.checkpoint_validation}, indent=2))


def predict(*args, **kwargs):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = original_predict(*args, **kwargs)
    torch.cuda.synchronize()
    row = {'condition': context['condition'], 'task_id': context['task_id'],
        'initial_state_id': context['initial_state_id'], 'control_step': context['control_step'],
        'call_index': len(calls), 'seconds': time.perf_counter() - start}
    calls.append(row)
    with (out / 'latency.jsonl').open('a') as f:
        f.write(json.dumps(row) + '\n')
    return result


def episode(*args, **kwargs):
    assert not args
    trial = kwargs['episode_idx']
    initial_id = protocol['initial_state_ids'][trial]
    task_id = int(kwargs['cfg'].EVALUATION.task_id)
    folder = out / context['condition'] / 'episodes' / f'task{task_id}_init{initial_id}'
    folder.mkdir(parents=True, exist_ok=True)
    assert not (folder / 'result.json').exists()
    context.update(task_id=task_id, initial_state_id=initial_id, control_step=0,
                   episode_folder=folder, saved_input=False)
    kwargs['env'] = CountedEnvironment(kwargs['env'])
    state = np.asarray(kwargs['initial_state'])
    # Reproducible model randomness for each paired case; environment already has seed 42.
    module.set_global_seed(protocol['model_seed'], get_worker_init_fn=False)
    start_call = len(calls)
    start = time.perf_counter()
    result = original_episode(**kwargs)
    torch.cuda.synchronize()
    wall_seconds = time.perf_counter() - start
    Image.fromarray(context.pop('raw_first_observation')).save(folder / 'raw_first_observation.png')
    Image.fromarray(context.pop('model_first_observation')).save(folder / 'model_first_observation.png')
    times = [x['seconds'] for x in calls[start_call:] if x['call_index'] >= 10]
    record = {'scope': protocol['scope'], 'mode': mode, 'variant': variant, 'condition': context['condition'],
        'first_observed_proprio': context['first_observed_proprio'],
        'task_id': task_id, 'initial_state_id': initial_id, 'native_trial_index': trial,
        'initial_state_sha256': hashlib.sha256(state.tobytes()).hexdigest(),
        'success': bool(result[0]), 'control_steps_including_settle': context['control_step'],
        'replay_frames': len(result[1]), 'inference_calls': len(calls) - start_call,
        'wall_seconds': wall_seconds, 'latency_warmup_excluded_calls_global': 10,
        'latency_mean_seconds': float(np.mean(times)) if times else None,
        'latency_p95_seconds': float(np.quantile(times, .95)) if times else None,
        'success_judge': 'unchanged native LIBERO env.step done flag',
        'video_scope': 'native rollout video records perturbed observations; raw first frame retained separately'}
    (folder / 'result.json').write_text(json.dumps(record, indent=2))
    print('ROBUST_EPISODE ' + json.dumps(record), flush=True)
    return result


def task(*args, **kwargs):
    assert not args
    states = kwargs['initial_states']
    assert max(protocol['initial_state_ids']) < len(states), 'No repeated or substituted initial states.'
    kwargs['initial_states'] = [states[i] for i in protocol['initial_state_ids']]
    result = original_task(**kwargs)
    result['initial_state_ids'] = protocol['initial_state_ids']
    result['condition'] = context['condition']
    result['mode'] = mode
    result['scope'] = protocol['scope']
    return result


def worker(**kwargs):
    assert int(kwargs['cfg'].EVALUATION.num_trials) == len(protocol['initial_state_ids'])
    for condition in protocol['condition_order']:
        context['condition'] = condition
        for task_id in protocol['tasks']:
            current = {**kwargs, 'output_root': out / condition}
            path, result = module._run_task_to_file(**current, suite_name='libero_spatial',
                                                    task_id=task_id, worker_id=None)
            completed_tasks.append({'condition': condition, 'task_id': task_id,
                                    'successes': result['successes'], 'result_file': str(path)})
            (out / 'progress.json').write_text(json.dumps({'completed_tasks': completed_tasks}, indent=2))


module.get_libero_image = images
module._load_model_checkpoint = load
module._predict_action_chunk = predict
module.run_single_episode = episode
module.run_single_task = task
module._run_worker_loop = worker
os.environ['LIBERO_WORKER_MODE'] = '1'

import hydra
from omegaconf import OmegaConf


@hydra.main(version_base='1.3', config_path=str(root / 'repos/FastWAM/configs'), config_name='sim_libero')
def main(cfg):
    assert cfg.EVALUATION.action_infer_mode == mode
    assert str(Path(cfg.ckpt).resolve()) == selection['checkpoint']
    assert module._get_max_steps(cfg.EVALUATION.task_suite_name) == protocol['max_control_steps_after_settle']
    assert int(cfg.EVALUATION.replan_steps) == protocol['replan_steps']
    assert int(cfg.EVALUATION.num_inference_steps) == protocol['action_solver_steps']
    assert int(cfg.EVALUATION.num_steps_wait) == protocol['settle_steps']
    assert not cfg.EVALUATION.get('visualize_future_video', False)
    OmegaConf.save(cfg, out / 'resolved_config.yaml', resolve=True)
    module.eval_single_process.__wrapped__(cfg)
    assert len(completed_tasks) == len(protocol['tasks']) * len(protocol['condition_order'])
    (out / 'complete.json').write_text(json.dumps({'complete': True,
        'episodes': len(protocol['tasks']) * len(protocol['condition_order']) * len(protocol['initial_state_ids']),
        'completed_tasks': completed_tasks, 'finished_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}, indent=2))


if __name__ == '__main__':
    main()
