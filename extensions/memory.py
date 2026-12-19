import json
import logging
from dataclasses import dataclass
from typing import Optional

from .backtrack import capture_failure, record_progress
from .stop import DepthSettings, StopMemory, check_stop
from .subgoals import format_tasks, initial_tasks, review_subgoals
from .views import current_views, image_content, previous_views, read_reply


@dataclass(frozen=True)
class MemoryOptions:
    todo: bool = False
    second_chance: bool = False
    verify_subgoals: bool = False
    verify_stop: bool = False
    object_depth: Optional[DepthSettings] = None

    def __post_init__(self):
        if self.verify_subgoals and not self.todo:
            raise ValueError("Subgoal verification requires TODO memory")

    @classmethod
    def from_config(cls, config):
        flags = config.EVAL
        depth = None
        task_type = getattr(config, "TASK_TYPE", "VLN")
        verify_stop = getattr(flags, "USE_STOP_VERIFIER", False)
        if verify_stop and task_type == "OBJNAV":
            sensor = config.TASK_CONFIG.SIMULATOR.DEPTH_SENSOR
            depth = DepthSettings(
                minimum=sensor.MIN_DEPTH,
                maximum=sensor.MAX_DEPTH,
                normalized=getattr(sensor, "NORMALIZE_DEPTH", True),
                stop_distance=config.TASK_CONFIG.TASK.SUCCESS_DISTANCE,
            )
        return cls(
            todo=getattr(flags, "USE_TODO_LIST", False),
            second_chance=getattr(flags, "BACKTRACK_SECOND_CHANCE", False),
            verify_subgoals=getattr(flags, "USE_SUBGOAL_VERIFIER", False),
            verify_stop=verify_stop,
            object_depth=depth,
        )


class NavigationMemory:
    def __init__(self, options, generate, encode, logger=None):
        self.options = options
        self.generate = generate
        self.encode = encode
        self.logger = logger or logging.getLogger(__name__)
        self.reset()

    def reset(self, episode_id=None, instruction=""):
        self.episode_id = episode_id
        self.instruction = instruction
        self.tasks = None
        self.failed_path = None
        self.returning = False
        self.stop = StopMemory()
        self.todo_feedback = ""
        self.events = []

    def _record(self, kind, step, **details):
        event = dict(episode_id=self.episode_id, step=step, kind=kind, **details)
        self.events.append(event)
        self.logger.info("memory %s", json.dumps(event, default=str))

    def _ask(self, prompt, current, earlier):
        content = [{"type": "text", "text": self.instruction + "\n" + prompt}]
        content.extend(image_content(current, earlier, self.encode))
        try:
            raw = self.generate(
                messages=[{"role": "user", "content": content}],
                max_new_tokens=1024, temperature=0, use_la=True, retry_on_error=False,
            )
        except (TimeoutError, ConnectionError) as error:
            self.logger.warning("Memory request failed: %s", type(error).__name__)
            return {}
        return read_reply(raw)

    def _initialize(self, point):
        views = current_views(point.get("panorama_frames"))
        prompt = (
            "Use the initial panorama to split the instruction into ordered, observable "
            'subgoals. Return only JSON {"todos":[{"content":"..."}]}.'
        )
        reply = self._ask(prompt, views, {}) if views else {}
        self.tasks = initial_tasks(reply.get("todos"), self.instruction)
        self._record("initialize", point.get("step"), count=len(self.tasks))

    def planning_context(self, waypoints):
        if not waypoints:
            return []
        point = waypoints[-1]
        content = []
        notes = []
        if self.options.todo:
            if self.tasks is None:
                self._initialize(point)
            notes.append("TODO list\n" + format_tasks(self.tasks))
            notes.append(
                'In the same JSON, put "todo_updates" before "action". Use [] for no change. '
                'Operations use zero-based indices in order: {"op":"update","index":0,'
                '"status":"completed","result":"<visual evidence>"}, '
                '{"op":"rewrite","index":0,"content":"..."}, '
                '{"op":"add","content":"...","index":0} (omit index to append), '
                '{"op":"remove","index":0}. Refine only pending tasks. '
                "Allow out-of-order completion. Choose the action using the updated list. "
                "Keep the task evidence separate from the action explanation."
            )

        if self.failed_path is not None and not self.returning:
            path = self.failed_path
            notes.append(path.describe(point.get("heading")))
            content.extend(image_content({}, path.images, self.encode))
            self._record("replan", point.get("step"), waypoint=path.waypoint)
            self.failed_path = None

        if self.todo_feedback:
            notes.append(self.todo_feedback)
            self.todo_feedback = ""
        if self.stop.feedback:
            notes.append(self.stop.feedback)
            self.stop.feedback = ""
        if notes:
            content.append({"type": "text", "text": "\n".join(notes)})
        return content

    def apply_updates(self, waypoints, updates):
        if self.tasks is None or not updates or not waypoints:
            return
        point = waypoints[-1]
        step = point.get("step")
        current = {}
        earlier = {}
        if self.options.verify_subgoals:
            if not point.get("is_revisit"):
                current = current_views(point.get("panorama_frames"))
            earlier = previous_views([], waypoints[:-1], step)

        def review(requests):
            prompt = (
                "Check each subgoal independently. Earlier images can support a past event only. "
                "If uncertain, set supported to false. Use exact view names. Return JSON only "
                '{"checks":[{"index":0,"supported":true,"view":"left",'
                '"observation":"<visual evidence>"}]}.\n' + json.dumps(requests)
            )
            return self._ask(prompt, current, earlier)

        verifier = review if self.options.verify_subgoals else None
        views = set(current) | set(earlier)
        results = review_subgoals(self.tasks, updates, views, verifier)
        rejected = []
        for result in results:
            self._record("subgoal", step, **result)
            if result["reason"] not in ("verified", "recorded"):
                rejected.append(str(result["index"]))
        if rejected:
            indices = ", ".join(rejected)
            self.todo_feedback = f"Subgoals {indices} remain pending. Seek direct evidence."

    def observe_action(self, waypoints, action, image):
        if not self.options.second_chance or self.returning:
            return
        if action == 1 and waypoints:
            record_progress(waypoints[-1], image)

    def begin_backtrack(self, waypoints, index):
        if not self.options.second_chance:
            return
        self.failed_path = capture_failure(waypoints, index)
        self.returning = self.failed_path is not None
        if self.returning:
            self._record("backtrack", waypoints[-1].get("step"), waypoint=index,
                         direction=self.failed_path.direction, frames=len(self.failed_path.images))

    def arrived(self, waypoints):
        if self.returning:
            index = self.failed_path.waypoint
            del waypoints[index:]
        self.returning = False

    def timeout(self, step, stop_requested):
        if self.returning:
            self._record("backtrack_timeout", step, waypoint=self.failed_path.waypoint)
            self.failed_path = None
            self.returning = False
        if self.options.verify_stop and stop_requested:
            self._stop_result(step, "target_timeout", None, {})
            return False
        return stop_requested

    def _stop_result(self, step, reason, distance, reply):
        recovery = self.stop.decide(reason)
        accepted = recovery == "STOP"
        self._record("stop", step, reason=reason, distance_m=distance,
                     proposed=reply.get("decision"), view=reply.get("view"),
                     accepted=accepted, recovery=recovery, failures=self.stop.failures)
        return accepted

    def confirm_stop(self, frames, step):
        if not self.options.verify_stop:
            return True
        current = current_views(frames)
        if not current:
            return self._stop_result(step, "missing_view", None, {})

        depth = self.options.object_depth
        if depth is None:
            prompt = (
                "Verify the final position specified by the route, including spatial relations. "
                "Seeing a landmark alone is insufficient. Give at_endpoint (boolean), view "
                "and observation (concrete evidence of the endpoint)."
            )
        else:
            prompt = (
                f"Verify the target is visible and closer than {depth.stop_distance:g} m. "
                "Give visible (boolean), view and bbox_2d [left, top, right, bottom] "
                "normalized to 0..1000 in that current view."
            )
        prompt += (
            " Return JSON only. Include decision (STOP or CONTINUE). "
            "Use an exact current view name. If unsure, continue."
        )
        if self.tasks:
            prompt += "\nRoute progress\n" + format_tasks(self.tasks)
        reply = self._ask(prompt, current, {})
        reason, distance = check_stop(reply, current, depth)
        return self._stop_result(step, reason, distance, reply)
