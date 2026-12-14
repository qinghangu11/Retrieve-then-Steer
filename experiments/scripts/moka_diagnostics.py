"""Opt-in task 8 traces. Replay a frozen episode memory with one masked query."""
import os
import json
from pathlib import Path

import numpy as np

ROOT = Path(os.environ["RTS_DIAG"])
SOURCE = os.environ.get("RTS_DIAG_SOURCE")
POINT = {27: 26, 31: 31}
FIELDS = ("keys", "actions", "chunk_indices", "recovered", "source_states")


def begin(adapter, memory_cls):
    state = adapter.episode[1]
    if SOURCE:
        with np.load(Path(SOURCE) / f"{state}_memory.npz") as data:
            mem = memory_cls(adapter.config['max_entries'], adapter.config)
            for field in FIELDS:
                setattr(mem, field, data[field])
            adapter.memories = {tuple(data['views'].tolist()): mem}


def commit(memory, count, state):
    prev = getattr(memory, 'source_states', np.array([], dtype=int))
    memory.source_states = np.r_[prev, np.full(count, state)][-memory.max_size:]
    assert len(memory.source_states) == len(memory)


def before(adapter, memory, views, rng, key):
    import jax
    state = adapter.episode[1]
    if POINT.get(state) != adapter.chunk_index:
        return
    assert not memory.config["phase_filter"]
    data = {field: getattr(memory, field) for field in FIELDS}
    data.update(views=views, rng=np.asarray(jax.random.key_data(rng)), query=key)
    name = f"{state}_memory.npz"
    np.savez(ROOT / name, **data)
    if SOURCE:
        with np.load(Path(SOURCE) / name) as prev:
            for k, v in data.items():
                np.testing.assert_array_equal(v, prev[k], err_msg=k)
    memory.trace_query = True


def ranked(memory, similarities, order, kept):
    memory.ranks = [(int(i), float(similarities[i]), bool(i in kept)) for i in order]


def report(memory, state, selected, weights, strength):
    rows = []
    idx = -1
    for i, sim, passed in memory.ranks:
        idx += int(passed)
        chosen = passed and idx in selected
        w = float(weights[list(selected).index(idx)]) if chosen and strength else 0.
        rows.append(dict(index=i, source=int(memory.source_states[i]),
                         chunk=int(memory.chunk_indices[i]), recovered=bool(memory.recovered[i]),
                         similarity=sim, visual=passed, dtw=chosen, weight=w))
    result = dict(prior_weight=float(strength),
                  recovered_weight=sum(r['weight'] for r in rows if r['recovered']), top=rows)
    (ROOT / f"{state}_rank.json").write_text(json.dumps(result, indent=2))
    memory.trace_query = False


def query(env, obs):
    state = env._stable_state
    if state not in POINT:
        return
    if env._stable_first_call:
        env.diag_count = 0
        env.diag_steps = []
        env.diag_blocks = []
    if env.diag_count == POINT[state]:
        sim = env.env.sim
        data = dict(sim=sim.get_state().flatten(), ctrl=sim.data.ctrl.copy(),
                    warm=sim.data.qacc_warmstart.copy(), **obs)
        name = f"{state}_obs.npz"
        np.savez(ROOT / name, **data)
        if SOURCE:
            with np.load(Path(SOURCE) / name) as prev:
                for k, v in data.items():
                    np.testing.assert_array_equal(v, prev[k], err_msg=k)


def block(env, result):
    if env._stable_state in POINT:
        env.diag_blocks.append(result['actions'].copy())
        env.diag_count += 1


def step(env, action, obs):
    if getattr(env, '_stable_state', None) in POINT and not env._stable_first_call:
        env.diag_steps.append([*action, *obs['robot0_eef_pos'], *obs['robot0_gripper_qpos']])


def finish(env):
    if env._stable_state in POINT:
        np.savez(ROOT / f"{env._stable_state}_actions.npz",
                 blocks=env.diag_blocks, executed_xyz_qpos=env.diag_steps)


def prefix(env, result):
    """Replay logged controls up to the intervention, still advancing the policy RNG."""
    state = env._stable_state
    if SOURCE and env.diag_count < POINT[state]:
        if env.diag_count == 0:
            with np.load(Path(SOURCE) / f"{state}_actions.npz") as data:
                env.recorded = data["blocks"]
        result["actions"] = env.recorded[env.diag_count]


def align_resets(env, reset, states):
    # Hard resets change rendered pixels even at identical MuJoCo qpos/qvel.
    if SOURCE:
        target = states[env._stable_episode_order + 1]
        order = [i for i in range(32) if i not in {0, 3, 4, 12, 13}]
        previous = order.index(states[env._stable_episode_order]) if env._stable_episode_order >= 0 else -1
        for _ in range(previous + 1, order.index(target)):
            reset(env)
    elif os.environ.get("RTS_ALIGN_FULL") == "1":
        index = env._stable_episode_order + 1
        previous = states[index - 1] if index else -1
        for _ in range(previous + 1, states[index]):
            reset(env)


def mask(memory, similarities):
    exclude = memory.recovered.copy()
    if os.environ.get("RTS_MASK_SOURCE"):
        exclude &= memory.source_states == int(os.environ["RTS_MASK_SOURCE"])
    similarities[exclude] = -np.inf
