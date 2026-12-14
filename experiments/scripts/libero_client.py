# Release adaptation: portable paths and optional media I/O; scientific method unchanged.
"""Select task/state IDs and optionally trace local placements in the simulator."""
from dataclasses import asdict
import json
import logging
import os
from pathlib import Path
import random
import runpy
import sys
from rts_paths import OPENPI, configure_video_saving

import numpy as np
from libero.libero import benchmark

diag = None
if os.environ.get("RTS_DIAG"):
    import moka_diagnostics as diag

from local_success import EpisodeTrace, LocalSuccessConfig, PLACEMENT_TASKS, sample_frame

configure_video_saving()

MODE = os.environ['LIBERO_EVAL_MODE']
LOCAL_CONFIG = json.loads(os.environ.get('LIBERO_LOCAL_SUCCESS', 'null'))
LOCAL_CONFIG = LocalSuccessConfig(**LOCAL_CONFIG) if LOCAL_CONFIG is not None else None
trace_config = json.loads(os.environ.get('LIBERO_LOCAL_TRACE', 'null'))
TRACE_CONFIG = LOCAL_CONFIG
if TRACE_CONFIG is None and trace_config is not None:
    TRACE_CONFIG = LocalSuccessConfig(**trace_config)
if TRACE_CONFIG is not None and MODE != 'memory':
    raise ValueError('Placement tracing requires memory mode')
SEED = int(os.environ['LIBERO_EVAL_SEED'])
TASKS = [int(value) for value in os.environ['LIBERO_EVAL_TASKS'].split(',')]
STATES = [int(value) for value in os.environ['LIBERO_EVAL_STATES'].split(',')]
PLACEMENT_TASK = PLACEMENT_TASKS[TASKS[0]] if TRACE_CONFIG is not None else None
PLACEMENT_GOALS = PLACEMENT_TASK.goals if PLACEMENT_TASK is not None else ()
active_task = None
current_env = None
memory_client = None
original_benchmarks = benchmark.get_benchmark_dict


class SelectedSuite:
    def __init__(self, original):
        self.original = original
        self.n_tasks = len(TASKS)

    def get_task(self, selected_id):
        global active_task
        active_task = TASKS[selected_id]
        task = self.original.get_task(active_task)
        logging.info('[libero] task_id=%d task_name=%s instruction=%s bddl=%s',
                     active_task, task.name, task.language, task.bddl_file)
        if PLACEMENT_TASK is not None and task.name != PLACEMENT_TASK.name:
            raise ValueError(f'Placement task mismatch: expected {PLACEMENT_TASK.name}, got {task.name}')
        return task

    def get_task_init_states(self, selected_id):
        states = self.original.get_task_init_states(TASKS[selected_id])
        return [states[index] for index in STATES]


def selected_benchmarks():
    factories = dict(original_benchmarks())
    original_factory = factories['libero_10']
    factories['libero_10'] = lambda: SelectedSuite(original_factory())
    return factories


benchmark.get_benchmark_dict = selected_benchmarks

if MODE in ('stable', 'memory'):
    from libero.libero.envs.env_wrapper import ControlEnv
    from openpi_client.websocket_client_policy import WebsocketClientPolicy
    from robosuite.utils.binding_utils import MjRenderContext

    original_render = MjRenderContext.__init__
    original_init = ControlEnv.__init__
    original_reset = ControlEnv.reset
    original_set_state = ControlEnv.set_init_state
    original_infer = WebsocketClientPolicy.infer

    def render_init(self, sim, *args, **kwargs):
        sim.model.vis.quality.offsamples = 0
        original_render(self, sim, *args, **kwargs)

    def env_init(self, *args, **kwargs):
        np.random.seed(SEED)
        random.seed(SEED)
        original_init(self, *args, **kwargs)
        self._stable_task = active_task
        self._stable_episode_order = -1

    def single_reset(self):
        np.random.seed(SEED)
        random.seed(SEED)
        self.seed(SEED)
        return original_reset(self)

    def reset(self):
        if diag:
            diag.align_resets(self, single_reset, STATES)
        return single_reset(self)

    def set_state(self, initial_state):
        global current_env
        result = original_set_state(self, initial_state)
        self._stable_episode_order += 1
        self._stable_state = STATES[self._stable_episode_order]
        self._stable_first_call = True
        if MODE == 'memory':
            self._memory_done = False
            self._local_trace = None
        current_env = self
        return result

    def infer(self, obs):
        global memory_client
        if '_episode_end' in obs:
            return original_infer(self, obs)
        if MODE == 'memory':
            memory_client = self
        env = current_env
        metadata = [SEED, env._stable_task, env._stable_state, env._stable_first_call]
        if TRACE_CONFIG is not None and env._stable_first_call:
            # The official evaluator packs both gripper qpos values last. At the
            # first inference its observation already includes all dummy steps.
            env._local_trace = EpisodeTrace(sample_frame(
                env.env, obs['observation/state'][-2:], PLACEMENT_GOALS))
        if globals().get("diag"):
            diag.query(env, obs)
        result = original_infer(self, dict(obs, _episode_key=metadata))
        if globals().get("diag"):
            diag.prefix(env, result)
            diag.block(env, result)
        if TRACE_CONFIG is not None:
            env._local_trace.start_chunk(len(result['actions']))
        env._stable_first_call = False
        return result

    MjRenderContext.__init__ = render_init
    ControlEnv.__init__ = env_init
    ControlEnv.reset = reset
    ControlEnv.set_init_state = set_state
    WebsocketClientPolicy.infer = infer

    if MODE == 'memory':
        import imageio
        original_step = ControlEnv.step
        original_write_video = imageio.mimwrite

        def step(self, action):
            result = original_step(self, action)
            if globals().get("diag"):
                diag.step(self, action, result[0])
            self._memory_done = bool(result[2])
            if getattr(self, '_local_trace', None) is not None:
                self._local_trace.step(sample_frame(self.env, result[0]['robot0_gripper_qpos'], PLACEMENT_GOALS))
            return result

        def write_video(path, *args, **kwargs):
            env = current_env
            trace = getattr(env, '_local_trace', None)
            if trace is not None:
                path = Path(path)
                path = path.with_name(f'{path.stem}_state_{env._stable_state:02d}{path.suffix}')
            result = original_write_video(path, *args, **kwargs)
            if memory_client is not None and env is not None:
                # Official evaluator saves one video after each episode, including the last one.
                success = bool(getattr(env, '_memory_done', False))
                message = {'_episode_end': [env._stable_task, env._stable_state, success]}
                if trace is not None:
                    metadata, events, segments = trace.finish(TRACE_CONFIG, PLACEMENT_GOALS)
                    if LOCAL_CONFIG is not None:
                        message['_local_success'] = metadata
                    logging.info('[local_success] rollout: %s', json.dumps(dict(
                        task_id=env._stable_task, state_id=env._stable_state, env_success=success,
                        executed_steps=metadata['executed_steps'],
                        config=asdict(TRACE_CONFIG), objects=[goal[1] for goal in PLACEMENT_GOALS],
                        frames=[asdict(frame) for frame in trace.frames],
                        gripper_events=[asdict(event) for event in events], segments=segments,
                        executed_prefixes=trace.prefixes, predicted_chunk_lengths=trace.predicted_lengths,
                    )))
                if globals().get("diag"):
                    diag.finish(env)
                memory_client.infer(message)
            return result

        ControlEnv.step = step
        imageio.mimwrite = write_video

sys.argv[0] = str(OPENPI / 'examples/libero/main.py')
runpy.run_path(sys.argv[0], run_name='__main__')
