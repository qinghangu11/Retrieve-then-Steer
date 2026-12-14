"""Gripper-event segmentation and admission using only executed LIBERO steps."""

from dataclasses import dataclass
import math
from typing import Optional


TASK_ID = 8
TASK_NAME = "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove"
TASK_INSTRUCTION = "put both moka pots on the stove"
ON_GOALS = (
    ("on", "moka_pot_1", "flat_stove_1_cook_region"),
    ("on", "moka_pot_2", "flat_stove_1_cook_region"),
)


@dataclass(frozen=True)
class PlacementTask:
    name: str
    instruction: str
    goals: tuple


PLACEMENT_TASKS = {
    TASK_ID: PlacementTask(TASK_NAME, TASK_INSTRUCTION, ON_GOALS),
    0: PlacementTask(
        "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket",
        "put both the alphabet soup and the tomato sauce in the basket",
        (("in", "alphabet_soup_1", "basket_1_contain_region"),
         ("in", "tomato_sauce_1", "basket_1_contain_region")),
    ),
}
REPLAN_STEPS = 5
RECOVERY_COUNTERS = (
    "recovered_entries",
    "recovered_pre_dtw",
    "recovered_post_dtw",
    "recovered_in_prior",
    "priors_with_recovered",
)


@dataclass(frozen=True)
class LocalSuccessConfig:
    open_threshold: float = 0.065
    close_threshold: float = 0.045
    confirm_frames: int = 3
    pre_steps: int = 10
    stable_steps: int = 5
    max_placement_delay: Optional[int] = None

    def __post_init__(self):
        if not 0 <= self.close_threshold < self.open_threshold <= 0.08:
            raise ValueError("Use 0 <= close threshold < open threshold <= 0.08 meters")
        lengths = (self.confirm_frames, self.stable_steps, self.pre_steps)
        if any(type(length) is not int for length in lengths) or min(lengths[:2]) < 1 or self.pre_steps < 0:
            raise ValueError("Confirmation and stability lengths must be positive; pre-steps must be nonnegative")
        delay = self.max_placement_delay
        if delay is not None and (type(delay) is not int or delay < 0):
            raise ValueError("Maximum placement delay must be a nonnegative number of steps")


@dataclass(frozen=True)
class Frame:
    qpos: tuple
    on: tuple
    grasped: tuple

    @property
    def aperture(self):
        # Panda finger joints move in opposite signed directions when opening.
        return self.qpos[0] - self.qpos[1]


@dataclass(frozen=True)
class GripperEvent:
    state: str
    step: int
    confirmed_step: int


def gripper_events(frames, config):
    """Debounce the two aperture thresholds, retroactively marking the first frame."""
    state = pending = None
    for step, frame in enumerate(frames):
        aperture = frame.aperture
        observed = None
        if aperture >= config.open_threshold:
            observed = "open"
        elif aperture <= config.close_threshold:
            observed = "closed"
        if observed != pending:
            pending, start = observed, step
        if observed is None or observed == state or step - start + 1 < config.confirm_frames:
            continue
        if state is not None:
            yield GripperEvent(observed, start, step)
        state = observed


def placement_segments(frames, events, config, goals=ON_GOALS):
    """Return inclusive 1-based action intervals ending at stable placement."""
    segments = []
    previous_end = 0
    confirmed_objects = set()
    for i, (close, release) in enumerate(zip(events, events[1:])):
        if close.state != "closed":
            continue
        start = max(previous_end + 1, close.step - config.pre_steps)
        initial_on = frames[start - 1].on
        # Do not use the next grasp to complete verification of this release.
        stop = events[i + 2].step if i + 2 < len(events) else len(frames)
        grasp_runs = [0] * len(goals)
        grasp_steps = [None] * len(goals)
        for step in range(close.step, release.step):
            for obj, grasped in enumerate(frames[step].grasped):
                grasp_runs[obj] = grasp_runs[obj] + 1 if grasped else 0
                if grasp_runs[obj] == config.confirm_frames and grasp_steps[obj] is None:
                    grasp_steps[obj] = step
        eligible = [obj for obj, grasp_step in enumerate(grasp_steps)
                    if grasp_step is not None and not initial_on[obj] and obj not in confirmed_objects]
        previous_end = release.confirmed_step
        runs = [0] * len(goals)
        for step in range(release.step + 1, stop):
            frame = frames[step]
            for obj in eligible:
                on_and_released = frame.on[obj] and not frame.grasped[obj]
                runs[obj] = runs[obj] + 1 if on_and_released else 0
            placed = next((obj for obj in eligible if runs[obj] >= config.stable_steps), None)
            if placed is None or step < release.confirmed_step:
                continue
            confirmed_objects.add(placed)
            previous_end = step
            segments.append(dict(
                object_id=goals[placed][1],
                initial_on={goal[1]: on for goal, on in zip(goals, initial_on)},
                close_step=close.step,
                release_step=release.step,
                grasp_confirmed_step=grasp_steps[placed],
                first_on_step=next(s for s in range(start, step + 1) if frames[s].on[placed]),
                stable_on_start_step=step - runs[placed] + 1,
                confirmed_step=step,
                interval=[start, step],
            ))
            break
    return segments


class EpisodeTrace:
    """Frame zero is the observation after simulator warmup, before policy execution."""

    def __init__(self, initial_frame):
        self.frames = [initial_frame]
        self.prefixes = []
        self.predicted_lengths = []

    def start_chunk(self, predicted_length):
        start = len(self.frames)
        self.prefixes.append([start, start - 1])
        self.predicted_lengths.append(predicted_length)

    def step(self, frame):
        self.prefixes[-1][1] = len(self.frames)
        self.frames.append(frame)

    def finish(self, config, goals=ON_GOALS):
        events = list(gripper_events(self.frames, config))
        segments = placement_segments(self.frames, events, config, goals)
        metadata = dict(executed_steps=len(self.frames) - 1, prefixes=self.prefixes,
                        intervals=[segment["interval"] for segment in segments], segments=segments)
        return metadata, events, segments


def sample_frame(env, qpos, goals=ON_GOALS):
    """Read the BDDL goals and robosuite's bilateral finger contacts from the live simulator."""
    qpos = tuple(float(position) for position in qpos)
    if len(qpos) != 2 or not all(map(math.isfinite, qpos)):
        raise ValueError("Expected two finite Panda gripper joint positions")
    goal_state = env.parsed_problem["goal_state"]
    placement_predicates = {goal[0] for goal in goals}
    actual = {tuple(goal) for goal in goal_state if goal[0] in placement_predicates}
    if actual != set(goals):
        raise ValueError("Unexpected BDDL placement goals for local success")
    gripper = env.robots[0].gripper
    return Frame(qpos, tuple(bool(env._eval_predicate(goal)) for goal in goals),
                 tuple(bool(env._check_grasp(gripper, env.get_object(goal[1]))) for goal in goals))


def _placement_delay(segment, interval, goals):
    if not isinstance(segment, dict):
        return None, "missing_segment"
    required = {"object_id", "interval", "first_on_step", "confirmed_step"}
    missing = sorted(required - segment.keys())
    if missing:
        return None, "missing_fields:" + ",".join(missing)
    first, confirmed = segment["first_on_step"], segment["confirmed_step"]
    left, right = interval
    if (segment["interval"] != [left, right]
            or segment["object_id"] not in {goal[1] for goal in goals}
            or type(first) is not int or type(confirmed) is not int
            or not left <= first <= confirmed == right):
        return None, "invalid_placement_timing_or_segment"
    return confirmed - first, None


def admitted_records(buffer, success, local_success, metadata, chunk_count, *,
                     max_placement_delay=None, decisions=None, goals=ON_GOALS):
    if success:
        return buffer
    if not local_success or metadata is None:
        return []

    steps = metadata["executed_steps"]
    prefixes = metadata["prefixes"]
    intervals = metadata["intervals"]
    if type(steps) is not int or steps < 0 or len(prefixes) != chunk_count:
        raise ValueError("Local success trace does not match inference count")
    previous_end = 0
    for i, (start, end) in enumerate(prefixes):
        length = end - start + 1
        if (type(start) is not int or type(end) is not int or start != previous_end + 1
                or not 0 <= length <= REPLAN_STEPS
                or (length != REPLAN_STEPS and i != chunk_count - 1)):
            raise ValueError("Invalid executed prefix in local success trace")
        previous_end = end
    if previous_end != steps:
        raise ValueError("Local success prefixes do not cover the executed actions")

    previous_end = 0
    for start, end in intervals:
        if type(start) is not int or type(end) is not int or not previous_end < start <= end <= steps:
            raise ValueError("Invalid placement interval in local success trace")
        previous_end = end
    complete = [(i, start, end) for i, (start, end) in enumerate(prefixes)
                if end - start + 1 == REPLAN_STEPS]
    # Count only buffered records with visual keys, using their inference indices.
    buffered_indices = {record[3] for record in buffer}
    segments = metadata.get("segments")
    if not isinstance(segments, (list, tuple)):
        segments = ()
    kept_indices = set()
    for index, (left, right) in enumerate(intervals):
        candidates = {i for i, start, end in complete
                      if left <= start <= end <= right and i in buffered_indices}
        segment = segments[index] if index < len(segments) else None
        delay, issue = _placement_delay(segment, (left, right), goals)
        keep = max_placement_delay is None or (delay is not None and delay <= max_placement_delay)
        if keep:
            kept_indices.update(candidates)
        if decisions is not None:
            decisions.append(dict(
                segment_index=index, interval=[left, right],
                object_id=segment.get("object_id") if isinstance(segment, dict) else None,
                delay=delay, threshold=max_placement_delay, keep=keep,
                reason=("filter_disabled" if max_placement_delay is None else
                        issue or ("within_threshold" if keep else "delay_above_threshold")),
                candidate_chunks=len(candidates), kept_chunks=len(candidates) if keep else 0,
                rejected_chunks=0 if keep else len(candidates),
            ))
    return [record for record in buffer if record[3] in kept_indices]
