"""Validate the existing VA contract without inventing a target or STOP action."""

import math

from .json_utils import JsonObjectError, decode_json_object
from .memory import clean_text
from .navigation import PlannerDecisionError


def parse_visual_response(text, width, height):
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError("Image dimensions must be positive integers")
    try:
        reply = decode_json_object(text)
    except JsonObjectError:
        raise PlannerDecisionError("invalid_visual_json") from None
    action = reply.get("action")
    if not isinstance(action, str) or action.upper() not in ("NAVIGATE", "STOP"):
        raise PlannerDecisionError("invalid_visual_action")
    coords = reply.get("bbox_2d")
    if (not isinstance(coords, list) or len(coords) != 4
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in coords)):
        raise PlannerDecisionError("invalid_visual_bbox")
    x1, y1, x2, y2 = coords
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise PlannerDecisionError("visual_bbox_out_of_bounds")
    if int(x1) >= int(x2) or int(y1) >= int(y2):
        raise PlannerDecisionError("visual_bbox_too_small")
    target = clean_text(reply.get("target"), 512)
    if not target:
        raise PlannerDecisionError("missing_visual_target")
    return {
        "action": action.upper(), "bbox_2d": [int(value) for value in coords],
        "target": target, "reasoning": clean_text(reply.get("reasoning")),
        "progress": clean_text(reply.get("progress")),
    }
