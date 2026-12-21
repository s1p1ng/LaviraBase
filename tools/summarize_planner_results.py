"""Validate and aggregate real R2R per-episode worker results, offline."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import sys


METRICS = ("success", "spl", "ndtw", "path_length", "distance_to_goal",
           "steps_taken", "oracle_success", "sdtw")
UNIT_METRICS = {"success", "spl", "ndtw", "oracle_success", "sdtw"}


def local_path(value):
    text = os.fspath(value)
    if text.startswith(("\\\\", "//")) or "://" in text:
        raise ValueError("only local filesystem paths are supported")
    return Path(text)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key: " + key)
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError("non-finite JSON value: " + value)


def decode(text):
    return json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)


def contains_blocked(value):
    if isinstance(value, str):
        return value.strip().lower() in {"block", "blocked", "planner_blocked"}
    if isinstance(value, dict):
        return any((str(key).lower() in {"blocked", "is_blocked", "blocked_episodes"} and bool(item))
                   or contains_blocked(item) for key, item in value.items())
    if isinstance(value, list):
        return any(contains_blocked(item) for item in value)
    return False


def validate_record(record, episode):
    if not isinstance(record, dict) or contains_blocked(record):
        raise ValueError("invalid or blocked episode record: " + episode)
    for key in METRICS:
        value = record.get(key)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("missing/non-numeric/non-finite metric " + key + " for episode " + episode)
        if value < 0 or (key in UNIT_METRICS and value > 1):
            raise ValueError("out-of-range metric " + key + " for episode " + episode)
        if key in {"success", "oracle_success"} and value not in (0, 1):
            raise ValueError("success indicators must be 0 or 1")
        if key == "steps_taken" and value != int(value):
            raise ValueError("steps_taken must be integral")
    for value in record.values():
        if type(value) in (int, float) and not math.isfinite(value):
            raise ValueError("non-finite extra metric for episode " + episode)


def load_group(directory, split, expected_count):
    directory = local_path(directory)
    if not directory.is_dir():
        raise ValueError("group directory does not exist: " + str(directory))
    pattern = re.compile(r"stats_ep_ckpt_" + re.escape(split) + r"_r(\d+)_w(\d+)\.json")
    files = sorted(p for p in directory.rglob("stats_ep_ckpt_*.json") if pattern.fullmatch(p.name))
    if not files:
        raise ValueError("no matching per-episode worker statistics in " + str(directory))
    episodes, worlds, ranks = {}, set(), set()
    for path in files:
        match = pattern.fullmatch(path.name)
        rank, world = int(match[1]), int(match[2])
        if world < 1 or rank >= world or (rank, world) in ranks:
            raise ValueError("invalid or duplicate worker shard: " + str(path))
        ranks.add((rank, world))
        worlds.add(world)
        data = decode(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or contains_blocked(data):
            raise ValueError("invalid or blocked worker statistics: " + str(path))
        for episode, record in data.items():
            if not episode.strip():
                raise ValueError("empty episode ID")
            if episode in episodes:
                raise ValueError("duplicate episode ID across shards: " + episode)
            validate_record(record, episode)
            episodes[episode] = record
    if len(worlds) != 1:
        raise ValueError("inconsistent worker counts within group")
    # Core runtime outcome/diagnostic sidecars are checked independently of stats.
    sidecars = sorted({p for glob in ("*outcome*.json", "*outcome*.jsonl", "*failure*.json",
                                     "*failure*.jsonl", "planner_diagnostics*.json")
                       for p in directory.rglob(glob)})
    outcome_ids = set()
    actual_outcome_files = []
    outcome_pattern = re.compile(r"planner_outcomes_" + re.escape(split) + r"_r(\d+)_w(\d+)\.json")
    for path in sidecars:
        text = path.read_text(encoding="utf-8-sig")
        records = [decode(line) for line in text.splitlines() if line.strip()] if path.suffix == ".jsonl" else [decode(text)]
        if any(contains_blocked(record) for record in records):
            raise ValueError("blocked outcome record in " + str(path))
        match = outcome_pattern.fullmatch(path.name)
        if match:
            if (int(match[1]), int(match[2])) not in ranks:
                raise ValueError("outcome shard has no corresponding statistics shard")
            actual_outcome_files.append(path)
            outcomes = records[0]
            if not isinstance(outcomes, dict):
                raise ValueError("planner outcome shard must be keyed by episode ID")
            for episode, outcome in outcomes.items():
                if episode in outcome_ids:
                    raise ValueError("duplicate episode ID across outcome shards: " + episode)
                if not isinstance(outcome, dict) or outcome.get("status") != "covered":
                    raise ValueError("invalid planner outcome status for episode " + episode)
                outcome_ids.add(episode)
    if actual_outcome_files and outcome_ids != set(episodes):
        raise ValueError("planner outcome IDs differ from metric episode IDs")
    if len(episodes) != expected_count:
        raise ValueError("expected {} episodes, found {} in {}".format(expected_count, len(episodes), directory))
    return episodes, files, sidecars


def summarize(groups, split, expected_count):
    if type(expected_count) is not int or expected_count < 1:
        raise ValueError("expected_count must be a positive integer")
    if not groups or not re.fullmatch(r"[A-Za-z0-9_-]+", split):
        raise ValueError("provide groups and a valid split")
    result = {"split": split, "expected_count": expected_count, "groups": {}}
    reference_ids, directories, source_paths = None, set(), set()
    for name, directory in groups:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in result["groups"]:
            raise ValueError("invalid or duplicate group name")
        resolved = local_path(directory).resolve()
        if resolved in directories:
            raise ValueError("groups must use distinct directories")
        directories.add(resolved)
        episodes, files, sidecars = load_group(resolved, split, expected_count)
        resolved_sources = {path.resolve() for path in files}
        if source_paths & resolved_sources:
            raise ValueError("groups must not share worker statistics files")
        source_paths.update(resolved_sources)
        ids = set(episodes)
        if reference_ids is not None and ids != reference_ids:
            raise ValueError("episode ID sets differ across groups")
        reference_ids = ids
        means = {key: math.fsum(record[key] / expected_count for record in episodes.values()) for key in METRICS}
        result["groups"][name] = {"count": len(episodes), "means": means,
                                  "source_files": [str(p) for p in files],
                                  "checked_outcome_files": [str(p) for p in sidecars]}
    result["episode_ids"] = sorted(reference_ids)
    return result


def write_reports(report, prefix):
    prefix = local_path(prefix)
    paths = [Path(str(prefix) + suffix) for suffix in (".json", ".csv")]
    if any(path.exists() for path in paths):
        raise ValueError("report output already exists; choose a new prefix")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        with paths[0].open("x", encoding="utf-8") as stream:
            created.append(paths[0])
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        with paths[1].open("x", encoding="utf-8", newline="") as stream:
            created.append(paths[1])
            writer = csv.DictWriter(stream, fieldnames=("group", "count") + METRICS)
            writer.writeheader()
            for name, group in report["groups"].items():
                writer.writerow(dict(group=name, count=group["count"], **group["means"]))
    except Exception:
        for path in created:
            path.unlink()
        raise
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", action="append", required=True, metavar="NAME=DIR")
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--output-prefix", required=True, help="new local report path without extension")
    args = parser.parse_args(argv)
    try:
        groups = []
        for item in args.group:
            name, separator, directory = item.partition("=")
            if not separator or not directory:
                raise ValueError("--group must be NAME=DIR")
            groups.append((name, directory))
        report = summarize(groups, args.split, args.expected_count)
        for path in write_reports(report, args.output_prefix):
            print(path)
        return 0
    except (OSError, ValueError, OverflowError) as error:
        print("Results validation failed: " + str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
