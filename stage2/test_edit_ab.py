"""Stage 3A edit contracts, paired groups, verified state and frozen-input preflight."""

import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from zipfile import ZipFile

from . import edit_ab
from .colab_assets import collect_outputs, copy_and_verify
from .colab_grpo import SEEDS, ab_preflight, actor_rows
from .state_store import open_state, record_step, snapshot


def completion(arm, body):
    fence = "diff" if arm == "arm_diff" else "search_replace"
    return "<think>brief</think>\nOne edit.\n```" + fence + "\n" + body + "\n```\nDone."


def search(path, old, new):
    return path + "\n<<<<<<< SEARCH\n" + old + "\n=======\n" + new + "\n>>>>>>> REPLACE"


class EditContract(unittest.TestCase):
    def test_exact_lines_unique_match_and_indentation(self):
        files = {"src/time.py": b"def minutes():\n    value = 60\n    return value"}
        sample = search("src/time.py", "    value = 60\n    return value", "    return 61")
        diff = edit_ab.parse_edit("arm_sr", completion("arm_sr", sample), files)
        self.assertIn("-    value = 60\n", diff)
        self.assertIn("+    return 61\n\\ No newline at end of file\n", diff)
        for path, old, source, stage, detail in (
            ("src/time.py", "value = 60", files, "sr_match_fail", "no_match"),
            (
                "src/time.py",
                "    return value",
                {"src/time.py": b"    return value\n" * 2},
                "sr_match_fail",
                "multiple_matches",
            ),
            ("../time.py", "x", files, "path_violation", "unlisted_path"),
            ("public_tests/test_visible.py", "x", files, "path_violation", "unlisted_path"),
        ):
            with self.subTest(path=path, old=old), self.assertRaises(edit_ab.EditError) as err:
                edit_ab.parse_edit("arm_sr", completion("arm_sr", search(path, old, "x")), source)
            self.assertEqual((err.exception.stage, err.exception.detail), (stage, detail))

    def test_unique_closed_fence_and_thinking(self):
        body = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-foo\n+bar"
        good = completion("arm_diff", body)
        for text in (good, good.replace("```diff", "```patch"), good.replace("<think>", "")):
            self.assertEqual(edit_ab.parse_edit("arm_diff", text, {}), body + "\n")
        for text, stage in (
            (good.replace("</think>", ""), "unclosed_think"),
            (good.replace("```\nDone.", "Done."), "extract_fail"),
            (good + "\n```python\npass\n```", "extract_fail"),
            (good.replace("```diff", "```python"), "extract_fail"),
            ("<think>OK</think> no edit", "extract_fail"),
        ):
            with self.subTest(text=text), self.assertRaises(edit_ab.EditError) as err:
                edit_ab.parse_edit("arm_diff", text, {})
            self.assertEqual(err.exception.stage, stage)

    def test_actor_only_baseline_and_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            actor = Path(tmp) / "actor.zip"
            shutil.copyfile(Path(os.environ["FI_TRAIN_DIR"]) / actor.name, actor)
            with ZipFile(actor) as z:
                for arm in edit_ab.ARMS:
                    for row in actor_rows(actor, arm=arm):
                        seed = row["seed_id"]
                        allowed = [
                            n.split("/", 1)[1]
                            for n in z.namelist()
                            if n.startswith(seed + "/")
                            and n.endswith(".py")
                            and "/public_tests/" not in n
                        ]
                        self.assertIn("Current Healthy Baseline", row["content"])
                        self.assertIn(json.loads(z.read(seed + "/task.json"))["task"], row["content"])
                        self.assertIn(
                            "Allowed business source paths:\n" + "\n".join(allowed) + "\n",
                            row["content"],
                        )
                        self.assertNotIn("oracle_tests/", row["content"])

    def test_paired_summary_after_snapshot_readback(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "runs"
            work.mkdir()
            for arm, steps in edit_ab.ARMS.items():
                run = work / (arm + "-example")
                run.mkdir()
                with open_state(run / "run.sqlite") as con:
                    for step in range(1, steps + 1):
                        seed = SEEDS[(step - 1) % len(SEEDS)]
                        rows = []
                        for idx in range(4):
                            applied = step == 1 and idx == 0
                            result = dict(
                                reward=0.0 if applied else -1.0,
                                edit_stage="pass" if applied else "extract_fail",
                                edit_detail="",
                                applied=applied,
                                syntax_ok=applied,
                                import_ok=applied,
                                stop_reason="eos" if applied else "length",
                            )
                            rows.append(dict(seed=seed, completion="sample", result=result))
                        record_step(con, arm, step, rows, metadata={"step_seconds": 2.5})
                    summary = edit_ab.summarize(con, arm)
                    snapshot(con, run / (arm + ".zip"))
                receipt = dict(
                    mode=arm,
                    optimizer_steps=steps,
                    rollouts=steps * 4,
                    status="completed",
                    project_commit="f" * 40,
                    run_dir=run.name,
                    case_status="no_verified_candidate",
                    within_40gb_budget=True,
                    whole_gpu_peak_mib=40000,
                    experiment=summary,
                    model="same",
                    revision="a" * 40,
                    train_revision="b" * 40,
                    random_seed=42,
                    generation_backend="transformers",
                    gpu_name="G4",
                )
                (work / (arm + "_receipt.json")).write_text(json.dumps(receipt))
            archives = collect_outputs(work, modes=edit_ab.ARMS)
            checked = copy_and_verify(archives, Path(tmp) / "drive", modes=edit_ab.ARMS)
            for arm, result in checked.items():
                report = result["experiment"]
                self.assertEqual((report["nonzero_advantage_groups"], report["total_groups"]), (1, 8))
                self.assertEqual(report["mean_step_seconds"], 2.5)
                self.assertEqual(report["funnel"]["extract_fail"], 31)
                self.assertEqual(report["funnel"]["applied_ok"], 1)
                self.assertEqual(report["funnel"]["verified_positive"], 0)
                self.assertEqual(report["stops"], {"eos": 1, "length": 31})
                self.assertEqual(report["groups_per_seed"], dict.fromkeys(SEEDS, 2))
                self.assertIn(arm, edit_ab.comparison(checked))

    def test_frozen_wasi_and_factory_preflight(self):
        result = ab_preflight(Path(os.environ["FI_WORK_DIR"]))
        self.assertEqual(result["rewards"], {"arm_diff": 1.0, "arm_sr": 1.0})
        self.assertEqual((result["rci_exit"], result["source_count"], result["case_count"]), (0, 1, 3))


if __name__ == "__main__":
    unittest.main()
