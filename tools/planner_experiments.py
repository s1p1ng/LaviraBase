"""Plan matched R2R evaluations without importing the evaluation stack."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "controlled_baseline": (False, False, True),
    "todo_only": (True, False, True),
    "backtrack_only": (False, True, True),
    "improved": (True, True, True),
    "legacy_baseline": (False, False, False),
}
MATCHED_GROUPS = tuple(GROUPS)[:4]
DEPENDENCIES = (
    "habitat", "habitat_sim", "habitat_baselines", "torch", "torchvision",
    "numpy", "PIL", "openai", "cv2", "fastdtw", "supervision", "skimage", "yaml",
)


def local_path(value):
    """Reject network paths; never contact a URL or inspect credentials."""
    text = os.fspath(value)
    if text.startswith(("\\\\", "//")) or "://" in text:
        raise ValueError("only local filesystem paths are supported")
    return Path(text)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def yaml_scalars(path):
    """Read simple indented scalar keys for existence probes, not full YAML.

    This deliberately does not instantiate YAML tags, import PyYAML, or execute
    config code. The supplied R2R configs use this subset for the probed keys.
    """
    values, parents = {}, []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        match = re.fullmatch(r"( *)([A-Za-z_][A-Za-z_0-9]*):\s*(.*?)\s*", line)
        if not match:
            continue
        indent, key, value = len(match[1]), match[2], match[3]
        while parents and parents[-1][0] >= indent:
            parents.pop()
        name = ".".join([item[1] for item in parents] + [key])
        if not value or value.startswith("#"):
            parents.append((indent, key))
        else:
            values[name] = value.split(" #", 1)[0].strip().strip("\"'")
    return values


def resolve_from(root, value):
    path = local_path(value)
    return path if path.is_absolute() else root / path


def r2r_paths(root, base, split):
    config = yaml_scalars(base)
    task_name = config.get("BASE_TASK_CONFIG_PATH", "")
    if not task_name or "r2r" not in Path(task_name).stem.lower():
        raise ValueError("base must reference an R2R task config; RxR is unsupported")
    task_path = resolve_from(root, task_name)
    task = yaml_scalars(task_path)
    if config.get("TASK_CONFIG.DATASET.TYPE", task.get("DATASET.TYPE")) != "VLN-CE-v1":
        raise ValueError("only the existing R2R VLN-CE-v1 task schema is supported")
    required = ("DATASET.DATA_PATH", "DATASET.SCENES_DIR", "TASK.NDTW.GT_PATH")
    if any(not task.get(key) for key in required):
        raise ValueError("R2R task config is missing dataset/scenes/ground-truth paths")
    paths = {"task_config": task_path}
    for label, key in (("episodes", required[0]), ("scenes", required[1]),
                       ("ground_truth", required[2])):
        value = config.get("TASK_CONFIG." + key, task[key])
        try:
            paths[label] = resolve_from(root, value.format(split=split))
        except (KeyError, ValueError):
            raise ValueError("unsupported R2R data path template") from None
    return paths


def build_plan(args, root=ROOT):
    root = local_path(root).resolve()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.tag):
        raise ValueError("--tag must be 1-64 letters/digits/underscores/hyphens")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.split):
        raise ValueError("invalid split name")
    if not 0 <= args.seed <= 2 ** 32 - 1:
        raise ValueError("--seed must be in [0, 2**32 - 1]")
    base = resolve_from(root, args.r2r_base)
    data_paths = r2r_paths(root, base, args.split)
    run_dir = resolve_from(root, args.output_root) / args.tag
    groups = list(MATCHED_GROUPS)
    if args.include_legacy:
        groups.append("legacy_baseline")
    commands = []
    # run_mp.py appends exp_name to each directory via string concatenation.
    prefix = run_dir.as_posix().rstrip("/") + "/"
    for group in groups:
        todo, backtrack, strict = GROUPS[group]
        config = base if args.r2r_base != "vlnce_baselines/config/r2r.yaml" else root / "configs/planner" / (group + ".yaml")
        if not config.is_file():
            raise ValueError("experiment configuration file is missing: " + str(config))
        experiment = args.tag + "_" + group
        overrides = {
            "TASK_CONFIG.SEED": args.seed,
            "TASK_CONFIG.DATASET.SPLIT": args.split,
            # get_config reloads TASK_CONFIG from BASE_TASK_CONFIG_PATH; trailing
            # overrides keep the effective data paths aligned with preflight.
            "TASK_CONFIG.DATASET.DATA_PATH": Path(data_paths["episodes"]).as_posix(),
            "TASK_CONFIG.DATASET.SCENES_DIR": Path(data_paths["scenes"]).as_posix(),
            "TASK_CONFIG.TASK.NDTW.GT_PATH": Path(data_paths["ground_truth"]).as_posix(),
            "EVAL.SPLIT": args.split,
            "EVAL.EPISODE_COUNT": -1,
            "NUM_ENVIRONMENTS": 1,
            "GPU_NUMBERS": args.workers,
            "PLANNER.TODO_LIST_MEMORY": todo,
            "PLANNER.SECOND_CHANCE_BACKTRACK": backtrack,
            "PLANNER.STRICT_DECISIONS": strict,
            "PLANNER.LA_TEMPERATURE": 0.7,
            "PLANNER.MAX_RETRIES": 2,
            "PLANNER.MAX_TODO_ITEMS": 12,
            "PLANNER.MAX_BACKTRACK_RECORDS": 8,
            "CHECKPOINT_FOLDER": prefix,
            "EVAL_CKPT_PATH_DIR": prefix,
            "RESULTS_DIR": prefix + "results/",
            "TENSORBOARD_DIR": prefix + "tensorboard/",
            "VIDEO_DIR": prefix + "video/",
            "RGB_SAVE_DIR": (run_dir / "rgb" / experiment).as_posix(),
        }
        argv = [sys.executable, str(root / "run_mp.py"), "--exp_name", experiment,
                "--run-type", "eval", "--nprocesses", str(args.workers),
                "--exp-config", str(config)]
        for key, value in overrides.items():
            argv.extend((key, str(value)))
        commands.append({"group": group, "output_dir": str(run_dir / experiment), "argv": argv})
    return {"root": str(root), "run_dir": str(run_dir), "tag": args.tag,
            "seed": args.seed, "split": args.split, "workers": args.workers,
            "base_config": str(base), "data_paths": {k: str(v) for k, v in data_paths.items()},
            "commands": commands}


def preflight(plan, required_paths=(), find_spec=importlib.util.find_spec):
    """Existence-only probes. No dependency imports, GPU/service/API requests."""
    dependencies = {}
    for name in DEPENDENCIES:
        try:
            dependencies[name] = find_spec(name) is not None
        except (ImportError, ValueError):
            dependencies[name] = False
    paths = dict(plan["data_paths"])
    paths["entrypoint"] = str(Path(plan["root"]) / "run_mp.py")
    for index, value in enumerate(required_paths):
        paths["additional_" + str(index + 1)] = str(resolve_from(Path(plan["root"]), value))
    found = {name: local_path(value).exists() for name, value in paths.items()}
    return {"dependencies_present": dependencies, "paths_present": found,
            "output_available": not local_path(plan["run_dir"]).exists(),
            "existence_checks_passed": all(dependencies.values()) and all(found.values())
            and not local_path(plan["run_dir"]).exists(),
            "limitations": "Existence only; no imports, CUDA, model weights completeness, credentials, or service connectivity were tested."}


def execute_plan(plan, runner=subprocess.run):
    run_dir = local_path(plan["run_dir"])
    # Reserve the whole tag atomically before any worker starts. No resume/overwrite.
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(exist_ok=False)
    (run_dir / "experiment_manifest.json").write_text(
        json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for command in plan["commands"]:
        runner(command["argv"], cwd=plan["root"], check=True, shell=False)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--tag", required=True, help="unique local experiment prefix; never reused")
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--workers", "--gpu-workers", type=positive_int, default=1)
    result.add_argument("--split", default="val_unseen")
    result.add_argument("--r2r-base", default="vlnce_baselines/config/r2r.yaml",
                        help="existing R2R YAML; custom bases receive explicit matched overrides")
    result.add_argument("--output-root", default="data/planner_experiments")
    result.add_argument("--include-legacy", action="store_true")
    result.add_argument("--required-path", action="append", default=[], help="additional local checkpoint/data existence probe")
    mode = result.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="explicitly launch real evaluation")
    mode.add_argument("--preflight", action="store_true", help="read-only local existence probes")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        plan = build_plan(args)
        if args.preflight:
            report = preflight(plan, args.required_path)
            print(json.dumps(report, indent=2))
            return 0 if report["existence_checks_passed"] else 1
        for command in plan["commands"]:
            print(("EXECUTE " if args.execute else "DRY-RUN ") + command["group"])
            print(subprocess.list2cmdline(command["argv"]) if os.name == "nt" else " ".join(shlex.quote(arg) for arg in command["argv"]))
        if args.execute:
            execute_plan(plan)
        return 0
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print("Experiment tooling error: " + str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
