"""CPU coverage of event verification, executed-prefix admission and provenance."""

import ast
from contextlib import nullcontext, redirect_stderr
from dataclasses import asdict
import io
import json
import logging
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "experiments/scripts"
sys.path.insert(0, str(SCRIPTS))

import local_success as local
import run_libero


CONFIG = local.LocalSuccessConfig(pre_steps=2)


def frame(gap, on=(False, False), grasped=(False, False)):
    return local.Frame((gap / 2, -gap / 2), on, grasped)


def rollout(*, obj=1, old=False, grasp=True, transient=False):
    trace = local.EpisodeTrace(frame(0.075))
    for step in range(1, 23):
        if (step - 1) % local.REPLAN_STEPS == 0:
            trace.start_chunk(10)
        closed = 4 <= step <= 11
        on = [False, False]
        held = [False, False]
        on[obj] = old or (10 <= step <= 14 if transient else step >= 10)
        held[obj] = closed and grasp
        trace.step(frame(0.030 if closed else 0.075, tuple(on), tuple(held)))
    return trace


class EventTests(unittest.TestCase):
    def test_placement_verifies_second_pot_first_and_keeps_approach(self):
        trace = rollout()
        metadata, events, segments = trace.finish(CONFIG)
        self.assertEqual([(e.state, e.step, e.confirmed_step) for e in events],
                         [("closed", 4, 6), ("open", 12, 14)])
        self.assertEqual(segments, [dict(
            object_id="moka_pot_2", initial_on={"moka_pot_1": False, "moka_pot_2": False},
            close_step=4, release_step=12, grasp_confirmed_step=6, first_on_step=10,
            stable_on_start_step=13, confirmed_step=17, interval=[2, 17],
        )])
        self.assertEqual(metadata["prefixes"], [[1, 5], [6, 10], [11, 15], [16, 20], [21, 22]])
        self.assertEqual(trace.predicted_lengths, [10] * 5)

    def test_grasp_empty_transient_on_and_existing_on_are_rejected(self):
        for case in (dict(grasp=False), dict(transient=True), dict(old=True)):
            with self.subTest(case=case):
                metadata, events, segments = rollout(**case).finish(CONFIG)
                self.assertEqual(len(events), 2)
                self.assertEqual(metadata["intervals"], [])
                self.assertEqual(segments, [])

    def test_transient_on_resets_stability_counter(self):
        trace = rollout()
        trace.frames[15] = frame(0.075)
        _, _, segments = trace.finish(CONFIG)
        self.assertEqual(segments[0]["stable_on_start_step"], 16)
        self.assertEqual(segments[0]["confirmed_step"], 20)

    def test_single_frame_and_deadband_do_not_confirm_transition(self):
        sequence = [0.075] * 4 + [0.03, 0.06, 0.03, 0.03, 0.06, 0.075]
        self.assertEqual(list(local.gripper_events([frame(gap) for gap in sequence], CONFIG)), [])

    def test_next_approach_stays_after_previous_operation(self):
        trace = rollout()
        for step in range(23, 40):
            if (step - 1) % local.REPLAN_STEPS == 0:
                trace.start_chunk(10)
            closed = 23 <= step <= 29
            trace.step(frame(0.030 if closed else 0.075, on=(step >= 30, True), grasped=(closed, False)))
        _, _, segments = trace.finish(local.LocalSuccessConfig(pre_steps=20))
        self.assertEqual([s["object_id"] for s in segments], ["moka_pot_2", "moka_pot_1"])
        self.assertEqual([s["interval"] for s in segments], [[1, 17], [18, 35]])

    def test_new_close_ends_release_validation(self):
        trace = rollout()
        for step in range(15, 21):
            trace.frames[step] = frame(0.030, on=(False, True))
        self.assertEqual(trace.finish(CONFIG)[0]["intervals"], [])

    def test_sample_frame_uses_official_predicates_and_objects(self):
        env = SimpleNamespace(
            parsed_problem={"goal_state": [list(g) for g in reversed(local.ON_GOALS)] + [["turnon", "flat_stove_1"]]},
            robots=[SimpleNamespace(gripper="panda")],
            _eval_predicate=lambda goal: goal == local.ON_GOALS[0],
            get_object=lambda name: name,
            _check_grasp=lambda gripper, obj: (gripper, obj) == ("panda", "moka_pot_2"),
        )
        observed = local.sample_frame(env, (0.03, -0.03))
        self.assertEqual(observed, local.Frame((0.03, -0.03), (True, False), (False, True)))
        self.assertEqual(observed.aperture, 0.06)

    def test_task_zero_uses_basket_containment_in_configured_order(self):
        goals = local.PLACEMENT_TASKS[0].goals
        predicates = []

        def evaluate(goal):
            predicates.append(goal)
            return goal == goals[1]

        env = SimpleNamespace(
            parsed_problem={"goal_state": [list(goal) for goal in reversed(goals)]},
            robots=[SimpleNamespace(gripper="panda")],
            _eval_predicate=evaluate, get_object=lambda name: name,
            _check_grasp=lambda gripper, obj: obj == "alphabet_soup_1",
        )
        self.assertEqual(local.sample_frame(env, (0.03, -0.03), goals),
                         local.Frame((0.03, -0.03), (False, True), (True, False)))
        self.assertEqual(predicates, list(goals))
        env.parsed_problem["goal_state"][0][0] = "on"
        with self.assertRaisesRegex(ValueError, "Unexpected BDDL"):
            local.sample_frame(env, (0.03, -0.03), goals)


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.buffer = [("base", None, None, i) for i in range(5)]
        self.metadata = rollout().finish(CONFIG)[0]

    def test_partial_crossing_and_missing_visual_keys(self):
        kept = local.admitted_records(self.buffer, False, True, self.metadata, 5)
        self.assertEqual([r[3] for r in kept], [1, 2])
        kept = local.admitted_records(self.buffer[2:], False, True, self.metadata, 5)
        self.assertEqual([r[3] for r in kept], [2])
        self.metadata["intervals"] = [[2, 22]]
        kept = local.admitted_records(self.buffer, False, True, self.metadata, 5)
        self.assertEqual([r[3] for r in kept], [1, 2, 3])

    def test_reject_inference_count_or_prefix_mismatch(self):
        with self.assertRaises(ValueError):
            local.admitted_records(self.buffer, False, True, self.metadata, 4)
        self.metadata["prefixes"][1] = [7, 10]
        with self.assertRaises(ValueError):
            local.admitted_records(self.buffer, False, True, self.metadata, 5)

    def test_failure_without_placement_and_legacy_commit(self):
        rejected = rollout(grasp=False).finish(CONFIG)[0]
        self.assertEqual(local.admitted_records(self.buffer, False, True, rejected, 5), [])
        self.assertEqual(local.admitted_records(self.buffer, False, True, None, 5), [])
        self.assertEqual(local.admitted_records(self.buffer, False, False, self.metadata, 5), [])
        for local_success in (False, True):
            self.assertIs(local.admitted_records(self.buffer, True, local_success, self.metadata, 5), self.buffer)

    def test_delay_filter_off_inclusive_limit_and_success_bypass(self):
        segment = self.metadata["segments"][0]
        delay = segment["confirmed_step"] - segment["first_on_step"]
        for threshold, expected in ((None, [1, 2]), (delay, [1, 2]), (delay - 1, [])):
            decisions = []
            kept = local.admitted_records(self.buffer, False, True, self.metadata, 5,
                                          max_placement_delay=threshold, decisions=decisions)
            self.assertEqual([record[3] for record in kept], expected)
            self.assertEqual(decisions[0]["delay"], delay)
            self.assertEqual(decisions[0]["kept_chunks"], len(expected))
            self.assertEqual(decisions[0]["rejected_chunks"], 2 - len(expected))
        self.assertIs(local.admitted_records(self.buffer, True, True, None, 5,
                                             max_placement_delay=0), self.buffer)

    def test_delay_filter_treats_each_segment_independently(self):
        segments = [
            dict(object_id="moka_pot_1", interval=[1, 10], first_on_step=3, confirmed_step=10),
            dict(object_id="moka_pot_2", interval=[11, 20], first_on_step=18, confirmed_step=20),
        ]
        self.metadata.update(segments=segments, intervals=[segment["interval"] for segment in segments])
        decisions = []
        kept = local.admitted_records(self.buffer, False, True, self.metadata, 5,
                                      max_placement_delay=3, decisions=decisions)
        self.assertEqual([record[3] for record in kept], [2, 3])
        self.assertEqual([decision["keep"] for decision in decisions], [False, True])

    def test_missing_timing_rejects_only_when_enabled(self):
        del self.metadata["segments"][0]["first_on_step"]
        decisions = []
        kept = local.admitted_records(self.buffer, False, True, self.metadata, 5,
                                      max_placement_delay=30, decisions=decisions)
        self.assertEqual(kept, [])
        self.assertEqual(decisions[0]["reason"], "missing_fields:first_on_step")
        self.assertEqual(len(local.admitted_records(self.buffer, False, True, self.metadata, 5)), 2)

    def test_task_zero_failure_admits_and_filters_using_its_object_id(self):
        goals = local.PLACEMENT_TASKS[0].goals
        metadata, _, segments = rollout().finish(CONFIG, goals)
        self.assertEqual(segments[0]["object_id"], "tomato_sauce_1")
        delay = segments[0]["confirmed_step"] - segments[0]["first_on_step"]
        for limit, count in ((None, 2), (delay, 2), (delay - 1, 0)):
            kept = local.admitted_records(self.buffer, False, True, metadata, 5,
                                          max_placement_delay=limit, goals=goals)
            self.assertEqual(len(kept), count)
        self.assertEqual(local.admitted_records(self.buffer, False, False, metadata, 5, goals=goals), [])


def load_hooks(script, names, namespace):
    path = SCRIPTS / script
    tree = ast.parse(path.read_text())
    hooks = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=hooks, type_ignores=[]), str(path), "exec"), namespace)


class ProtocolTests(unittest.TestCase):
    def test_simulator_hooks_exclude_wait_steps_and_forward_optional_metadata(self):
        expected = rollout()
        commits = []
        server = {"MEMORY": True, "lock": nullcontext()}
        load_hooks("stable_server.py", {"infer"}, server)
        policy = SimpleNamespace(_memory=SimpleNamespace(finish=lambda *args: commits.append(args)))

        def infer(conn, observation):
            if "_episode_end" in observation:
                return server["infer"](policy, observation)
            return {"actions": [None] * 10}

        def step(env, action):
            return ({"robot0_gripper_qpos": env.env.frame.qpos}, 0, False, {})

        def sample_frame(env, qpos, goals):
            self.assertEqual(qpos, env.frame.qpos)
            self.assertEqual(goals, local.ON_GOALS)
            return env.frame

        client = dict(
            MODE="memory", SEED=7, STATES=[12], LOCAL_CONFIG=CONFIG, TRACE_CONFIG=CONFIG,
            PLACEMENT_GOALS=local.ON_GOALS, EpisodeTrace=local.EpisodeTrace,
            current_env=None, memory_client=None, original_infer=infer, original_step=step,
            original_set_state=lambda env, state: None, original_write_video=lambda *a, **k: None,
            sample_frame=sample_frame, Path=Path, logging=logging, json=json, asdict=asdict,
        )
        load_hooks("libero_client.py", {"set_state", "infer", "step", "write_video"}, client)
        env = SimpleNamespace(_stable_episode_order=-1, _stable_task=8, env=SimpleNamespace(frame=expected.frames[0]))
        client["set_state"](env, None)
        for _ in range(10):
            client["step"](env, None)
        self.assertIsNone(env._local_trace)
        conn = SimpleNamespace(infer=lambda obs: client["infer"](conn, obs))
        for index, sample in enumerate(expected.frames[1:]):
            if index % local.REPLAN_STEPS == 0:
                conn.infer({"observation/state": env.env.frame.qpos})
            env.env.frame = sample
            client["step"](env, None)
        self.assertFalse(commits)
        client["write_video"]("rollout.mp4", [])
        self.assertEqual(commits, [(8, 12, False, expected.finish(CONFIG)[0])])
        client["LOCAL_CONFIG"] = None
        client["write_video"]("rollout.mp4", [])
        self.assertEqual(commits[-1], (8, 12, False, None))
        server["infer"](policy, {"_episode_end": [8, 13, True]})
        self.assertEqual(commits[-1], (8, 13, True, None))


def load_memory_for_cpu(np):
    """Use the production adapter with NumPy and a stand-in for the model RNG."""
    tree = ast.parse((SCRIPTS / "memory_policy.py").read_text())
    unavailable = {"einops", "jax", "jax.numpy", "openpi.models", "openpi.shared", "openpi.policies.policy"}
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.ImportFrom) and node.module in unavailable or
        isinstance(node, ast.Import) and node.names[0].name in unavailable
    )]
    rng = SimpleNamespace(normal=lambda key, shape, dtype: np.zeros(shape, dtype=dtype))
    namespace = {"jax": SimpleNamespace(random=rng), "jnp": np}
    exec(compile(tree, str(SCRIPTS / "memory_policy.py"), "exec"), namespace)
    return namespace


class MemoryTests(unittest.TestCase):
    def setUp(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is required for the CPU memory integration test")
        self.np = np
        self.ns = load_memory_for_cpu(np)
        self.view = ("base_0_rgb",)
        checkpoint_shape = SimpleNamespace(action_horizon=10, action_dim=32)
        sampler = lambda *args, **kwargs: np.zeros((1, 10, 32), dtype=np.float32)
        self.config = json.loads((ROOT / "experiments/resources/memory_configs/pi05_memory_dtw.json").read_text())
        with patch.dict(os.environ, LIBERO_MEMORY_CONFIG=json.dumps(self.config), LIBERO_MEMORY_VIEWS="base"):
            self.memory = self.ns["MemoryAdapter"](checkpoint_shape, sampler, local_success=True)

    def cache(self, state, task=8):
        self.memory.begin(task, state)
        self.memory.buffer[:] = [(self.view, [1, 0], self.np.full((10, 32), i), i) for i in range(5)]
        self.memory.chunk_index = 5

    def test_task_zero_memory_commit_uses_registered_goal_objects(self):
        self.memory.max_placement_delay = 7
        self.cache(0, task=0)
        metadata, _, _ = rollout().finish(CONFIG, local.PLACEMENT_TASKS[0].goals)
        result = self.memory.finish(0, 0, False, metadata)
        self.assertEqual(result["recovered_entries"], 2)
        self.assertEqual(self.memory.memories[self.view].chunk_indices.tolist(), [1, 2])

    def test_partial_failure_commits_only_two_full_predictions_after_episode(self):
        self.cache(0)
        self.assertFalse(self.memory.memories)
        result = self.memory.finish(8, 0, False, rollout().finish(CONFIG)[0])
        self.assertEqual(result["recovered_entries"], 2)
        self.assertEqual(result["successful_episodes"], 0)
        store = self.memory.memories[self.view]
        self.assertEqual(store.chunk_indices.tolist(), [1, 2])
        self.assertEqual(store.actions.shape, (2, 10, 32))
        self.assertEqual(store.recovered.tolist(), [True, True])

        self.cache(1)
        result = self.memory.finish(8, 1, False, rollout(grasp=False).finish(CONFIG)[0])
        self.assertEqual((result["recovered_entries"], result["memory_entries"]), (0, 2))
        self.cache(2)
        result = self.memory.finish(8, 2, True, rollout().finish(CONFIG)[0])
        self.assertEqual((result["recovered_entries"], result["memory_entries"], result["successful_episodes"]), (0, 7, 1))
        self.assertEqual(store.recovered.tolist(), [True, True] + [False] * 5)
        self.memory.local_success = False
        self.cache(3)
        result = self.memory.finish(8, 3, False, rollout().finish(CONFIG)[0])
        self.assertEqual((result["recovered_entries"], result["memory_entries"]), (0, 7))

    def test_counts_follow_visual_gate_dtw_and_actual_prior(self):
        np = self.np
        store = self.ns["SuccessfulMemory"](5, self.memory.config)
        zero = np.zeros((10, 32), dtype=np.float32)
        store.add([[0, 1], [1, 0]], [zero, zero], [0, 1], recovered=True)
        store.add([[1, 0]], [zero + 100], [2], recovered=True)
        store.add([[1, 0], [1, 0], [0, 1]], [zero, zero, zero], [3, 4, 5])
        self.assertEqual(store.chunk_indices.tolist(), [1, 2, 3, 4, 5])
        self.memory.memories[self.view] = store
        self.memory.encoders[self.view] = lambda obs: [[1.0, 0.0]]
        obs = SimpleNamespace(images={"base_0_rgb": None}, image_masks={})
        self.memory.begin(8, 0)
        self.memory.sample(None, obs)
        expected = dict(recovered_entries=0, recovered_pre_dtw=2, recovered_post_dtw=1,
                        recovered_in_prior=1, priors_with_recovered=1)
        self.assertEqual(self.memory.recovery_counts, expected)
        self.memory.config.update(t0_sim_ref=1.0, t0_gamma=4.0)
        self.memory.encoders[self.view] = lambda obs: [[1.0, 0.039]]
        self.memory.sample(None, obs)
        expected.update(recovered_pre_dtw=4, recovered_post_dtw=2)
        self.assertEqual(self.memory.recovery_counts, expected)


class LauncherTests(unittest.TestCase):
    def test_task_id_bddl_and_model_horizon_match_bundled_sources(self):
        base = ROOT / "openpi/third_party/libero/libero/libero"
        task_map = runpy.run_path(str(base / "benchmark/libero_suite_task_map.py"))["libero_task_map"]
        tree = ast.parse((base / "benchmark/__init__.py").read_text())
        orders = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "task_orders" for t in n.targets))
        self.assertEqual(task_map["libero_10"][orders[0][local.TASK_ID]], local.TASK_NAME)
        bddl = (base / "bddl_files/libero_10" / (local.TASK_NAME + ".bddl")).read_text().lower()
        self.assertIn("(:language " + local.TASK_INSTRUCTION + ")", bddl)
        for goal in local.ON_GOALS:
            self.assertIn("(" + " ".join(goal) + ")", bddl.split("(:goal", 1)[1])
        basket = local.PLACEMENT_TASKS[0]
        self.assertEqual(task_map["libero_10"][orders[0][0]], basket.name)
        bddl = (base / "bddl_files/libero_10" / (basket.name + ".bddl")).read_text().lower()
        self.assertIn("(:language " + basket.instruction + ")", bddl)
        for goal in basket.goals:
            self.assertIn("(" + " ".join(goal) + ")", bddl.split("(:goal", 1)[1])
        config = (ROOT / "openpi/src/openpi/training/config.py").read_text().split('name="pi05_libero"', 1)[1]
        self.assertIn("action_horizon=10", config.split("data=", 1)[0])

    def test_config_changes_admission_only_and_preserves_order(self):
        common = ["--checkpoint", "missing", "--tasks", "8", "--states", "4,1", "--dry-run"]
        dtw = run_libero.build_plan(run_libero.arguments(common + ["--method", "dtw"]))
        args = run_libero.arguments(common + ["--method", "dtw", "--local-success", "--local-pre-steps", "3"])
        local_plan = run_libero.public_plan(run_libero.build_plan(args))
        self.assertEqual(local_plan["memory_config"], dtw["memory_config"])
        self.assertEqual(local_plan["states"], [4, 1])
        self.assertEqual(local_plan["local_success_config"]["pre_steps"], 3)
        self.assertEqual(local_plan["moka_pot_task"]["id"], 8)
        self.assertEqual(local_plan["jobs"][0]["env"]["LIBERO_EVAL_STATES"], "4,1")
        self.assertIn("--args.replan-steps=5", local_plan["jobs"][0]["client"])
        self.assertEqual(dtw["jobs"][0]["env"]["LIBERO_LOCAL_SUCCESS"], "null")
        for extra in (["--method", "baseline", "--local-success"],
                      ["--method", "dtw", "--local-success", "--gripper-close-threshold", "0.078"],
                      ["--method", "dtw", "--local-max-placement-delay", "30"],
                      ["--method", "dtw", "--local-success", "--local-max-placement-delay", "-1"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run_libero.arguments(common + extra)
        filtered = run_libero.arguments(common + ["--method", "dtw", "--local-success",
                                                   "--local-max-placement-delay", "30"])
        self.assertEqual(filtered.local_config["max_placement_delay"], 30)

    def test_task_zero_trace_does_not_enable_admission(self):
        args = run_libero.arguments(
            ["--checkpoint", "missing", "--method", "dtw", "--tasks", "0", "--trace-local-placements"])
        plan = run_libero.public_plan(run_libero.build_plan(args))
        self.assertEqual(plan["jobs"][0]["env"]["LIBERO_LOCAL_SUCCESS"], "null")
        self.assertIsNotNone(plan["placement_trace_config"])

    def test_virtual_environment_symlink_is_used_as_given(self):
        link = ROOT / "test-venv/bin/python"
        original_resolve = type(link).resolve

        def resolve(path, *args, **kwargs):
            return Path(sys.executable) if path == link else original_resolve(path, *args, **kwargs)

        with patch.object(type(link), "resolve", resolve):
            args = run_libero.arguments(["--method", "baseline", "--checkpoint", "missing", "--policy-python", str(link)])
            self.assertEqual(args.policy_python, link)


if __name__ == "__main__":
    unittest.main()
