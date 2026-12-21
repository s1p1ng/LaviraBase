"""Load actual agent/API definitions without optional simulation dependencies.

Only imports and unrelated definitions are excluded. The tested method bodies
come directly from the production source; no model endpoint is ever created.
"""

import ast
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from types import ModuleType, SimpleNamespace
from typing import Dict, List
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
package = ModuleType("vlnce_baselines")
package.__path__ = [str(ROOT / "vlnce_baselines")]
sys.modules.setdefault("vlnce_baselines", package)

from vlnce_baselines.planner import PlannerDecisionError, PlannerRuntime, PlannerSettings
from vlnce_baselines.planner.context import ordered_panorama_frames
from vlnce_baselines.planner.visual_response import parse_visual_response
from vlnce_baselines.utils import prompts


class FakeImage:
    def save(self, buffer, format=None):
        buffer.write(b"offline-image")


def execute_nodes(nodes, namespace, filename):
    module = ast.Module(body=nodes, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), filename, "exec"), namespace)
    return namespace


def load_api():
    filename = ROOT / "vlnce_baselines/utils/api.py"
    tree = ast.parse(filename.read_text(encoding="utf-8"))
    nodes = [node for node in tree.body if not (
        isinstance(node, ast.ImportFrom) and node.module in ("openai", "PIL", "habitat"))]
    namespace = {
        "OpenAI": Mock(), "logger": Mock(),
        "Image": SimpleNamespace(Image=FakeImage, fromarray=lambda array: FakeImage()),
    }
    return execute_nodes(nodes, namespace, str(filename))


API = load_api()
ModelAPIError = API["ModelAPIError"]


def main_namespace():
    return dict(
        vars(prompts),
        **{
            "os": os, "json": json, "re": re, "time": time,
            "List": List, "Dict": Dict, "Tensor": object, "Observations": object,
            "np": SimpleNamespace(ndarray=type("FakeArray", (), {}), uint8="uint8", sqrt=math.sqrt),
            "Image": SimpleNamespace(Image=FakeImage, fromarray=lambda array: FakeImage()),
            "logger": Mock(), "LaViRAVisualizer": object,
            "PlannerRuntime": PlannerRuntime, "PlannerSettings": PlannerSettings,
            "PlannerDecisionError": PlannerDecisionError, "ModelAPIError": ModelAPIError,
            "ordered_panorama_frames": ordered_panorama_frames,
            "parse_visual_response": parse_visual_response,
            "LaViRA_API": Mock(), "BaseTrainer": object,
            "baseline_registry": SimpleNamespace(register_trainer=lambda **kw: lambda cls: cls),
            "tqdm": lambda value: value,
        }
    )


def load_main_class(name):
    filename = ROOT / "vlnce_baselines/lavira_main.py"
    tree = ast.parse(filename.read_text(encoding="utf-8"))
    node = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    namespace = execute_nodes([node], main_namespace(), str(filename))
    return namespace[name]


def rollout_branch(fragment):
    filename = ROOT / "vlnce_baselines/lavira_main.py"
    source = filename.read_text(encoding="utf-8")
    tree = ast.parse(source)
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "LaViRA")
    rollout = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "rollout")
    lines = source.splitlines()
    matches = [node for node in ast.walk(rollout) if isinstance(node, ast.If)
               and fragment in lines[node.lineno - 1].strip()]
    if len(matches) != 1:
        raise AssertionError("Expected one production branch: " + fragment)
    return matches[0]


def make_agent(**settings):
    cls = load_main_class("VLMReasoningAgent")
    agent = cls.__new__(cls)
    agent.planner_settings = PlannerSettings(**settings)
    agent.planner = PlannerRuntime(agent.planner_settings)
    agent.model = Mock()
    agent.visualizer = Mock()
    agent.img_to_base64 = lambda image: "offline-image"
    return agent


def views():
    return [{"angle": angle, "rgb": FakeImage()} for angle in (0, 90, 180, 270)]


def waypoint(direction="left", x=0):
    return {
        "step": 1, "world_coords": (x, 0), "init_image": FakeImage(),
        "dir_image": FakeImage(), "description": "door", "direction_decision": direction,
        "panorama_frames": views(),
    }
