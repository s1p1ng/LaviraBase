"""Isolated stdlib tests. All generated inputs and outputs live in tempfile."""

import contextlib
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import planner_experiments as experiments
from tools import summarize_planner_results as results


BASE = "BASE_TASK_CONFIG_PATH: habitat_extensions/config/r2r.yaml\n"
TASK = """SEED: 99
TASK:
  NDTW:
    GT_PATH: data/r2r/{split}_gt.json.gz
DATASET:
  TYPE: VLN-CE-v1
  DATA_PATH: data/r2r/{split}.json.gz
  SCENES_DIR: data/scenes/
"""


class TempCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()

    def write(self, relative, content):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path


class ExperimentTests(TempCase):
    def setUp(self):
        super().setUp()
        self.write("vlnce_baselines/config/r2r.yaml", BASE)
        self.write("habitat_extensions/config/r2r.yaml", TASK)
        self.write("run_mp.py", "raise AssertionError('must never launch during tests')\n")
        for group in experiments.GROUPS:
            self.write("configs/planner/" + group + ".yaml", BASE)

    def plan(self, *extra):
        args = experiments.parser().parse_args(["--tag", "trial_01", *extra])
        return experiments.build_plan(args, self.root)

    def overrides(self, command):
        argv = command["argv"]
        start = argv.index("--exp-config") + 2
        return dict(zip(argv[start::2], argv[start + 1::2]))

    def test_four_commands_have_matched_seed_budget_and_controlled_flags(self):
        plan = self.plan("--seed", "123")
        self.assertEqual([c["group"] for c in plan["commands"]], list(experiments.MATCHED_GROUPS))
        for command in plan["commands"]:
            values = self.overrides(command)
            self.assertEqual(values["TASK_CONFIG.SEED"], "123")
            self.assertEqual(values["PLANNER.STRICT_DECISIONS"], "True")
            for key, value in (("LA_TEMPERATURE", "0.7"), ("MAX_RETRIES", "2"),
                               ("MAX_TODO_ITEMS", "12"), ("MAX_BACKTRACK_RECORDS", "8")):
                self.assertEqual(values["PLANNER." + key], value)
            todo, backtrack, _ = experiments.GROUPS[command["group"]]
            self.assertEqual(values["PLANNER.TODO_LIST_MEMORY"], str(todo))
            self.assertEqual(values["PLANNER.SECOND_CHANCE_BACKTRACK"], str(backtrack))
            self.assertEqual(command["argv"][command["argv"].index("--nprocesses") + 1], "1")
            self.assertEqual(values["EVAL.EPISODE_COUNT"], "-1")
            self.assertEqual(Path(values["EVAL_CKPT_PATH_DIR"]) / ("trial_01_" + command["group"]), Path(command["output_dir"]))
            self.assertEqual(values["CHECKPOINT_FOLDER"], values["EVAL_CKPT_PATH_DIR"])
        self.assertFalse(Path(plan["run_dir"]).exists())

    def test_explicit_workers_and_optional_legacy(self):
        plan = self.plan("--workers", "3", "--include-legacy")
        self.assertEqual(len(plan["commands"]), 5)
        self.assertEqual(self.overrides(plan["commands"][-1])["PLANNER.STRICT_DECISIONS"], "False")
        self.assertEqual(self.overrides(plan["commands"][0])["GPU_NUMBERS"], "3")

    def test_custom_r2r_base_retained_with_explicit_overrides(self):
        custom = self.write("custom_r2r.yaml", BASE + "TASK_CONFIG:\n  DATASET:\n    DATA_PATH: custom/{split}.json.gz\n")
        plan = self.plan("--r2r-base", str(custom))
        self.assertEqual(Path(plan["data_paths"]["episodes"]), self.root / "custom/val_unseen.json.gz")
        for command in plan["commands"]:
            argv = command["argv"]
            self.assertEqual(argv[argv.index("--exp-config") + 1], str(custom))
            self.assertEqual(self.overrides(command)["PLANNER.LA_TEMPERATURE"], "0.7")
            self.assertEqual(Path(self.overrides(command)["TASK_CONFIG.DATASET.DATA_PATH"]),
                             self.root / "custom/val_unseen.json.gz")

    def test_rxr_base_rejected(self):
        custom = self.write("custom.yaml", "BASE_TASK_CONFIG_PATH: habitat_extensions/config/rxr.yaml\n")
        with self.assertRaisesRegex(ValueError, "R2R"):
            self.plan("--r2r-base", str(custom))

    def test_tag_traversal_negative_seed_and_remote_output_rejected(self):
        for options in (("--tag", "../escape"), ("--seed", "-1"),
                        ("--output-root", "//server/share"), ("--output-root", "https://example.invalid")):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.plan(*options)

    def test_preflight_only_checks_specs_and_local_existence(self):
        plan = self.plan()
        for label, path in plan["data_paths"].items():
            if label == "scenes":
                Path(path).mkdir(parents=True)
            elif label != "task_config":
                self.write(Path(path).relative_to(self.root), "fixture")
        before = set(self.root.rglob("*"))
        with mock.patch("builtins.__import__", wraps=__import__) as imports:
            report = experiments.preflight(plan, find_spec=lambda name: object())
        imported = {call[0][0].split(".")[0] for call in imports.call_args_list}
        self.assertFalse(imported & {"habitat", "torch", "openai"})
        self.assertTrue(report["existence_checks_passed"])
        self.assertEqual(before, set(self.root.rglob("*")))
        self.assertNotIn("fixture", json.dumps(report))

    def test_preflight_missing_dependency_data_and_output_collision(self):
        plan = self.plan()
        Path(plan["run_dir"]).mkdir(parents=True)
        report = experiments.preflight(plan, find_spec=lambda name: None)
        self.assertFalse(report["existence_checks_passed"])
        self.assertFalse(report["output_available"])
        self.assertFalse(report["paths_present"]["episodes"])

    def test_main_defaults_to_printing_without_execution(self):
        plan = self.plan()
        with mock.patch.object(experiments, "build_plan", return_value=plan), \
             mock.patch.object(experiments, "execute_plan") as execute, \
             contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(experiments.main(["--tag", "trial_01"]), 0)
        execute.assert_not_called()
        self.assertEqual(output.getvalue().count("DRY-RUN"), 4)
        self.assertFalse(Path(plan["run_dir"]).exists())

    def test_execute_reserves_tag_and_uses_argument_vectors_without_shell(self):
        plan = self.plan()
        runner = mock.Mock()
        experiments.execute_plan(plan, runner=runner)
        self.assertEqual(runner.call_count, 4)
        for call in runner.call_args_list:
            self.assertIsInstance(call[0][0], list)
            self.assertEqual(call[1], {"cwd": str(self.root), "check": True, "shell": False})
        manifest = json.loads((Path(plan["run_dir"]) / "experiment_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["seed"], 0)
        with self.assertRaises(FileExistsError):
            experiments.execute_plan(plan, runner=runner)
        self.assertEqual(runner.call_count, 4)

    def test_existing_tag_never_starts_even_first_worker(self):
        plan = self.plan()
        marker = self.write(Path(plan["run_dir"]).relative_to(self.root) / "keep.txt", "unchanged")
        runner = mock.Mock()
        with self.assertRaises(FileExistsError):
            experiments.execute_plan(plan, runner=runner)
        runner.assert_not_called()
        self.assertEqual(marker.read_text(), "unchanged")

    def test_failed_execution_stops_later_groups_and_preserves_reservation(self):
        plan = self.plan()
        runner = mock.Mock(side_effect=subprocess.CalledProcessError(1, ["fake"]))
        with self.assertRaises(subprocess.CalledProcessError):
            experiments.execute_plan(plan, runner=runner)
        self.assertEqual(runner.call_count, 1)
        self.assertTrue(Path(plan["run_dir"]).is_dir())

    def test_execute_flag_is_required_to_reach_execution(self):
        plan = self.plan()
        with mock.patch.object(experiments, "build_plan", return_value=plan), \
             mock.patch.object(experiments, "execute_plan") as execute, \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(experiments.main(["--tag", "trial_01", "--execute"]), 0)
        execute.assert_called_once_with(plan)

    def test_execute_and_preflight_are_mutually_exclusive_and_tag_required(self):
        for argv in ([], ["--tag", "trial", "--execute", "--preflight"], ["--tag", "trial", "--workers", "0"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                experiments.parser().parse_args(argv)


def metric(success=1, **updates):
    result = dict(success=success, spl=0.5 * success, ndtw=0.75, path_length=4.0,
                  distance_to_goal=1.0, steps_taken=10, oracle_success=1, sdtw=0.75 * success)
    result.update(updates)
    return result


class ResultTests(TempCase):
    def shard(self, group, data, rank=0, world=1, split="val_unseen", nested=""):
        return self.write(Path(group) / nested / "stats_ep_ckpt_{}_r{}_w{}.json".format(split, rank, world), json.dumps(data))

    def groups(self):
        self.shard("a", {"1": metric(), "2": metric(0)})
        self.shard("b", {"2": metric(), "1": metric()})
        return [(name, self.root / name) for name in ("a", "b")]

    def test_aggregates_raw_episodes_and_writes_real_json_csv(self):
        report = results.summarize(self.groups(), "val_unseen", 2)
        self.assertEqual(report["episode_ids"], ["1", "2"])
        self.assertEqual(report["groups"]["a"]["means"]["success"], 0.5)
        self.assertEqual(report["groups"]["a"]["means"]["spl"], 0.25)
        self.assertEqual(report["groups"]["b"]["means"]["success"], 1.0)
        paths = results.write_reports(report, self.root / "reports/result")
        self.assertEqual(json.loads(paths[0].read_text(encoding="utf-8")), report)
        with paths[1].open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[0]["success"], "0.5")
        self.assertEqual(rows[1]["count"], "2")

    def test_multiple_worker_shards_and_nested_directories(self):
        for group in ("a", "b"):
            self.shard(group, {"1": metric()}, 0, 2, nested="metrics")
            self.shard(group, {"2": metric(0)}, 1, 2, nested="metrics")
        report = results.summarize([(name, self.root / name) for name in ("a", "b")], "val_unseen", 2)
        self.assertEqual(len(report["groups"]["a"]["source_files"]), 2)

    def test_duplicate_episode_ids_across_workers_rejected(self):
        self.shard("a", {"1": metric()}, 0, 2)
        self.shard("a", {"1": metric()}, 1, 2)
        with self.assertRaisesRegex(ValueError, "duplicate episode"):
            results.summarize([("a", self.root / "a")], "val_unseen", 1)

    def test_duplicate_json_keys_rejected_before_collapsing_ids(self):
        path = self.shard("a", {})
        path.write_text('{"1":' + json.dumps(metric()) + ',"1":' + json.dumps(metric()) + '}')
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            results.summarize([("a", self.root / "a")], "val_unseen", 1)

    def test_count_mismatch_even_when_all_groups_share_same_partial_set(self):
        groups = self.groups()
        with self.assertRaisesRegex(ValueError, "expected 3"):
            results.summarize(groups, "val_unseen", 3)

    def test_exact_id_sets_required_not_just_equal_counts(self):
        groups = self.groups()
        self.shard("b", {"1": metric(), "3": metric()})
        with self.assertRaisesRegex(ValueError, "ID sets differ"):
            results.summarize(groups, "val_unseen", 2)

    def test_missing_nonnumeric_boolean_nonfinite_and_out_of_range_metrics(self):
        bad_records = [metric(spl="0.5"), metric(ndtw=True), metric(path_length=float("inf")),
                       metric(success=0.5), metric(spl=1.1), metric(path_length=-1),
                       metric(steps_taken=1.5), metric(extra=float("nan"))]
        missing = metric(); del missing["ndtw"]; bad_records.append(missing)
        for record in bad_records:
            with self.subTest(record=record):
                self.shard("a", {"1": record})
                with self.assertRaises(ValueError):
                    results.summarize([("a", self.root / "a")], "val_unseen", 1)

    def test_blocked_episode_and_json_jsonl_outcomes_rejected(self):
        self.shard("a", {"1": metric(outcome="blocked")})
        with self.assertRaisesRegex(ValueError, "blocked"):
            results.summarize([("a", self.root / "a")], "val_unseen", 1)
        self.shard("a", {"1": metric()})
        for filename, text in (("planner_outcomes.json", '{"episodes":{"2":{"status":"blocked"}}}'),
                               ("episode_outcomes.jsonl", '{"episode_id":"1","status":"ok"}\n{"episode_id":"2","outcome":"blocked"}\n'),
                               ("planner_diagnostics.json", '{"blocked_episodes":["2"]}')):
            with self.subTest(filename=filename):
                path = self.write(Path("a") / filename, text)
                with self.assertRaisesRegex(ValueError, "blocked outcome"):
                    results.summarize([("a", self.root / "a")], "val_unseen", 1)
                path.unlink()

    def test_nonblocked_outcome_sidecar_is_recorded(self):
        self.shard("a", {"1": metric(0)})
        self.write("a/planner_outcomes.json", '{"1":{"outcome":"completed","success":0}}')
        report = results.summarize([("a", self.root / "a")], "val_unseen", 1)
        self.assertEqual(len(report["groups"]["a"]["checked_outcome_files"]), 1)
        self.assertEqual(report["groups"]["a"]["means"]["success"], 0)

    def test_actual_core_outcome_filename_and_covered_schema_accepted(self):
        self.shard("a", {"1": metric(0)})
        path = self.write("a/planner_outcomes_val_unseen_r0_w1.json", json.dumps({
            "1": {"status": "covered", "error": "", "planner": {
                "settings": {"strict_decisions": True}, "stats": {"invalid_decisions": 1},
                "last_error": "", "backtrack_pending": False,
            }}
        }))
        report = results.summarize([("a", self.root / "a")], "val_unseen", 1)
        self.assertEqual(report["groups"]["a"]["checked_outcome_files"], [str(path)])

    def test_actual_blocked_outcome_refused_even_with_complete_metrics(self):
        self.shard("a", {"1": metric()})
        self.write("a/planner_outcomes_val_unseen_r0_w1.json", json.dumps({
            "1": {"status": "blocked", "error": "API retry limit", "planner": {}}
        }))
        with self.assertRaisesRegex(ValueError, "blocked outcome"):
            results.summarize([("a", self.root / "a")], "val_unseen", 1)

    def test_outcome_ids_statuses_and_worker_names_must_match_metrics(self):
        self.shard("a", {"1": metric()})
        for filename, data in (("planner_outcomes_val_unseen_r0_w1.json", {"2": {"status": "covered"}}),
                               ("planner_outcomes_val_unseen_r0_w1.json", {"1": {"status": "unknown"}}),
                               ("planner_outcomes_val_unseen_r1_w2.json", {"1": {"status": "covered"}})):
            with self.subTest(filename=filename, data=data):
                path = self.write(Path("a") / filename, json.dumps(data))
                with self.assertRaises(ValueError):
                    results.summarize([("a", self.root / "a")], "val_unseen", 1)
                path.unlink()

    def test_overlapping_groups_cannot_reuse_same_source_files(self):
        self.shard("parent/child", {"1": metric()})
        with self.assertRaisesRegex(ValueError, "share worker statistics"):
            results.summarize([("a", self.root / "parent"), ("b", self.root / "parent/child")], "val_unseen", 1)

    def test_empty_wrong_split_malformed_shard_and_invalid_worker_rejected(self):
        for filename, text in (("stats_ckpt_val_unseen.json", "{}"),
                               ("stats_ep_ckpt_val_seen_r0_w1.json", "{}"),
                               ("stats_ep_ckpt_val_unseen_r0_w1.json", "{"),
                               ("stats_ep_ckpt_val_unseen_r2_w2.json", "{}")):
            with self.subTest(filename=filename):
                path = self.write(Path("a") / filename, text)
                with self.assertRaises(ValueError):
                    results.summarize([("a", self.root / "a")], "val_unseen", 1)
                path.unlink()

    def test_duplicate_groups_directories_and_invalid_count_rejected(self):
        groups = self.groups()
        for bad_groups, count in (([groups[0], groups[0]], 2),
                                  ([("a", groups[0][1]), ("b", groups[0][1])], 2),
                                  (groups, 0), (groups, True)):
            with self.subTest(groups=bad_groups, count=count), self.assertRaises(ValueError):
                results.summarize(bad_groups, "val_unseen", count)

    def test_reports_refuse_overwrite_and_validation_failure_creates_no_report(self):
        report = results.summarize(self.groups(), "val_unseen", 2)
        prefix = self.root / "reports/result"
        self.write("reports/result.csv", "keep")
        with self.assertRaises(ValueError):
            results.write_reports(report, prefix)
        self.assertFalse(Path(str(prefix) + ".json").exists())
        self.assertEqual(Path(str(prefix) + ".csv").read_text(), "keep")
        new_prefix = self.root / "never_created/result"
        with contextlib.redirect_stderr(io.StringIO()):
            code = results.main(["--group", "a=" + str(self.root / "a"), "--expected-count", "3", "--output-prefix", str(new_prefix)])
        self.assertEqual(code, 2)
        self.assertFalse(new_prefix.parent.exists())

    def test_report_output_remote_path_rejected(self):
        with self.assertRaisesRegex(ValueError, "local"):
            results.write_reports({}, "//server/share/report")


if __name__ == "__main__":
    unittest.main()
