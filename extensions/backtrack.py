from dataclasses import dataclass
from math import isfinite
from typing import Optional

from PIL import Image

from .views import DIRECTIONS, current_views, valid_image


ANGLES = {name: angle for angle, name in DIRECTIONS.items()}


def record_progress(point, image):
    if not valid_image(image):
        return

    moves = point.get("forward_moves", 0) + 1
    point["forward_moves"] = moves
    if moves % 3 != 0:
        return

    if isinstance(image, Image.Image):
        frame = image.copy()
    else:
        if image.dtype.kind == "f":
            image = (image * 255).astype("uint8")
        frame = Image.fromarray(image)
    frame.thumbnail((320, 240))
    frames = point.setdefault("progress_frames", [])
    if len(frames) == 3:
        frames.pop(1)
    frames.append(frame)


@dataclass
class FailedPath:
    waypoint: int
    direction: str
    heading: Optional[float]
    images: dict

    def describe(self, heading):
        text = (
            f"Replan at waypoint {self.waypoint}. The previous departure was {self.direction} "
            "in the earlier panorama. The failed views follow it in travel order. "
        )
        if self.heading is not None and heading is not None:
            offset = self.heading - heading
            if isfinite(offset):
                bearing = ANGLES[self.direction] + offset
                relative = (bearing + 180) % 360 - 180
                text += f"That exit is now at {relative:.0f} degrees (positive left). "
        return text + "Inspect why that route failed and choose a different route using the current views."


def capture_failure(waypoints, index):
    if type(index) is not int or not 0 <= index < len(waypoints) - 1:
        return None
    anchor = waypoints[index]
    direction = anchor.get("direction_decision")
    if direction not in DIRECTIONS.values():
        return None

    images = {}
    for name, frame in current_views(anchor.get("panorama_frames")).items():
        images["departure_" + name] = frame["rgb"].copy()

    trace = []
    for point in waypoints[index:]:
        if point.get("is_revisit"):
            continue
        image = point.get("dir_image")
        if not valid_image(image):
            image = point.get("init_image")
        if valid_image(image):
            trace.append(image)
        for frame in point.get("progress_frames", []):
            if valid_image(frame):
                trace.append(frame)

    count = min(len(trace), 6)
    stride = (len(trace) - 1) / max(1, count - 1)
    for i in range(count):
        position = round(i * stride)
        images[f"failed_{i}"] = trace[position].copy()

    return FailedPath(index, direction, anchor.get("heading"), images)
