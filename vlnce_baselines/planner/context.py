"""Read-only validation of observations used for language planning."""

from .navigation import PlannerDecisionError


def ordered_panorama_frames(frames):
    """Require all four actual views and order them by their measured angle."""
    if not isinstance(frames, (list, tuple)) or len(frames) != 4:
        raise PlannerDecisionError("Four panorama views are required")
    by_angle = {}
    for frame in frames:
        if not isinstance(frame, dict):
            raise PlannerDecisionError("Invalid panorama frame")
        angle = frame.get("angle")
        if type(angle) is not int or angle not in (0, 90, 180, 270):
            raise PlannerDecisionError("Unknown panorama angle")
        if angle in by_angle or frame.get("rgb") is None:
            raise PlannerDecisionError("Duplicate angle or missing panorama image")
        by_angle[angle] = frame
    return [by_angle[angle] for angle in (0, 90, 180, 270)]
