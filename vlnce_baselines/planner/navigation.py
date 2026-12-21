"""Validation and safe fallback for Language-Action decisions."""

from dataclasses import dataclass, field
import re

from .json_utils import JsonObjectError, decode_json_object
from .memory import DEFAULT_MAX_TODO_ITEMS, clean_text


DIRECTIONS = ("forward", "left", "right", "behind")
_NAVIGATE_RE = re.compile(
    r"^(?:navigate\s+(?:to\s+)?)?(forward|left|right|behind)$"
)
_BACKTRACK_RE = re.compile(r"^backtrack\s+to\s+(?:waypoint\s*)?(\d+)$")


class PlannerDecisionError(RuntimeError):
    """No executable decision was obtained; the episode must not move blindly."""


@dataclass(frozen=True)
class PlanDecision:
    action: str
    direction: str = ""
    waypoint: int = None
    todo_updates: tuple = field(default_factory=tuple)
    progress_analysis: str = ""
    reasoning: str = ""
    error: str = ""
    retryable: bool = False

    @property
    def valid(self):
        return not self.error

    def to_dict(self):
        if not self.valid:
            raise PlannerDecisionError("Language planner rejected decision: " + self.error)
        if self.action == "BACKTRACK":
            return {
                "action": "BACKTRACK",
                "waypoint": self.waypoint,
                "progress_analysis": self.progress_analysis,
                "reasoning": self.reasoning,
            }
        return {
            "action": "NAVIGATE",
            "direction": self.direction,
            "progress_analysis": self.progress_analysis,
            "reasoning": self.reasoning,
        }


def _directions(allowed):
    if allowed is None:
        return DIRECTIONS
    if isinstance(allowed, str):
        raise ValueError("allowed_directions must be an iterable of direction names")
    values = {value.strip().lower() for value in allowed if isinstance(value, str)}
    selected = tuple(value for value in DIRECTIONS if value in values)
    return selected


def _text(value):
    return clean_text(value) if isinstance(value, str) else ""


def _fallback(reason, allowed):
    directions = _directions(allowed)
    direction = "forward" if "forward" in directions else next(iter(directions), "")
    return PlanDecision(
        action="NAVIGATE",
        direction=direction,
        progress_analysis="Language-planner output rejected",
        reasoning="Non-executable diagnostic candidate: " + reason,
        error=reason,
        retryable=True,
    )


def parse_navigation_decision(
    text,
    allowed_directions=DIRECTIONS,
    backtrack_ids=(),
    max_todo_items=DEFAULT_MAX_TODO_ITEMS,
):
    """Validate one LA reply and return a baseline-compatible decision."""
    if type(max_todo_items) is not int or max_todo_items < 1:
        raise ValueError("max_todo_items must be a positive integer")
    directions = _directions(allowed_directions)
    try:
        reply = decode_json_object(text)
    except JsonObjectError:
        return _fallback("invalid_json", directions)

    raw_action = reply.get("action")
    if not isinstance(raw_action, str):
        return _fallback("invalid_action", directions)
    action = " ".join(raw_action.strip().lower().split())
    progress = _text(reply.get("progress_analysis"))
    reasoning = _text(reply.get("reasoning"))

    navigate_match = _NAVIGATE_RE.fullmatch(action)
    backtrack_match = _BACKTRACK_RE.fullmatch(action)
    if navigate_match:
        direction = navigate_match.group(1)
        if direction not in directions:
            return _fallback("direction_not_allowed", directions)
    elif backtrack_match:
        # Compare bounded known IDs instead of converting untrusted giant integers.
        valid_ids = {str(value): value for value in backtrack_ids if type(value) is int and value >= 0}
        waypoint = valid_ids.get(backtrack_match.group(1).lstrip("0") or "0")
        if waypoint is None:
            return _fallback("backtrack_not_allowed", directions)
        return PlanDecision(
            action="BACKTRACK",
            waypoint=waypoint,
            todo_updates=_todo_updates(reply, max_todo_items),
            progress_analysis=progress,
            reasoning=reasoning,
        )
    else:
        return _fallback("invalid_action", directions)

    return PlanDecision(
        action="NAVIGATE",
        direction=direction,
        todo_updates=_todo_updates(reply, max_todo_items),
        progress_analysis=progress,
        reasoning=reasoning,
    )


def _todo_updates(reply, max_items):
    updates = reply.get("todo_updates", [])
    if not isinstance(updates, list):
        return ()
    return tuple(dict(item) for item in updates[:max_items] if isinstance(item, dict))
