"""CPU acceptance for the single-arm SR run, including the independent Case exports."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from . import edit_ab, sandbox, sr_review
from .colab_assets import collect_outputs, copy_and_verify
from .colab_grpo import actor_rows, score_group
from .state_store import open_state, record_step, sha, snapshot
from .test_edit_ab import search


def answer(path, old, new, label="python"):
    return (
        "<think>fixture</think>\nOne edit.\n```" + label + "\n" + search(path, old, new) + "\n```\nDone."
    )


class SingleArm(unittest.TestCase):
    def test_labels_noop_and_structure(self):
        src = {"src/duration.py": b"def minutes():\n    return 60\n"}
        old = "    return 60"
        good = answer("src/duration.py", old, "    return 61")
        expected = edit_ab.parse_edit("arm_sr", good.replace("```python", "```search_replace"), src)
        for label in ("search_replace", "python", "text", "", "fence", "diff", "arbitrary-label"):
            with self.subTest(label=label):
                self.assertEqual(
                    edit_ab.parse_edit("sr-24", good.replace("```python", "```" + label), src), expected
                )
        self.assertEqual(edit_ab.parse_edit("sr-24", good.replace("```", "~~~"), src), expected)
        for text, reason in (
            (answer("src/duration.py", old, old), "noop_edit"),
            (answer("src/duration.py", "return 60", "    return 61"), "sr_match_fail"),
            (answer("../duration.py", old, "    return 61"), "path_violation"),
            (good.replace(">>>>>>> REPLACE", ">> REPLACE"), "extract_fail"),
            (good.replace("=======", "=======\n======="), "extract_fail"),
            (good + "\n```text\nanother block\n```", "extract_fail"),
            (good.replace("```\nDone.", "~~~\nDone."), "extract_fail"),
            ("</think>no block", "extract_fail"),
            (good.replace("</think>", ""), "unclosed_think"),
        ):
            with self.subTest(reason=reason), self.assertRaises(edit_ab.EditError) as err:
                edit_ab.parse_edit("sr-24", text, src)
            self.assertEqual(err.exception.stage, reason)
        with self.assertRaises(edit_ab.EditError):
            edit_ab.parse_edit("arm_sr", good, src)

    def test_strict_promotion_minima(self):
        minimum = dict(
            nonzero_advantage_groups=19,
            positive_groups=10,
            applied_ok=58,
            verified_positive=22,
            positive_families=2,
        )
        self.assertEqual(sr_review.MINIMUM, minimum)
        self.assertTrue(sr_review.meets_minimum(minimum))
        for metric in minimum:
            with self.subTest(metric=metric):
                below = dict(minimum)
                below[metric] -= 1
                self.assertFalse(sr_review.meets_minimum(below))

    def test_all_positive_exports_and_readback(self):
        assets = Path(os.environ["FI_WORK_DIR"]).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp).resolve()
            # Link only the three immutable, prepared asset directories. All evidence is test-local.
            for name in ("train", "wasi", "export-tools"):
                if os.name == "nt":
                    import _winapi

                    _winapi.CreateJunction(str(assets / name), str(work / name))
                else:
                    (work / name).symlink_to(assets / name, target_is_directory=True)
            run = work / "sr-24-fixture"
            run.mkdir()
            imports = (
                "from __future__ import annotations",
                "import itertools as it",
                "from __future__ import annotations",
                "import re",
            )
            pos = {
                "termcolor": ("    result += RESET", "    result += ''"),
                "time": ('        ("mins", 60),', '        ("mins", 61),'),
            }
            with sandbox.Pool(work / "train", runtime=work / "wasi", workers=1) as pool:
                templates = {}
                prompts = actor_rows(work / "train/actor.zip", arm="sr-24")
                for prompt, seed, original in zip(prompts, edit_ab.SEEDS, imports, strict=True):
                    path = pool.seeds[seed].module
                    self.assertIn(
                        path,
                        prompt["content"].split("Allowed business source paths:\n")[1].split("\n\n")[0],
                    )
                    neutral = answer(path, original, original + "\n# fixture comment")
                    noop = answer(path, original, original)
                    if seed in pos:
                        hit = answer(path, *pos[seed])
                        texts = [hit, hit.replace("```python", "```text"), neutral, noop]
                        expected = [1.0, 1.0, 0.0, -1.0]
                    else:
                        texts, expected = [neutral, neutral, noop, noop], [0.0, 0.0, -1.0, -1.0]
                    group = score_group(
                        pool, [seed] * 4, texts, [[7]] * 4, [1] * 4, arm="sr-24", eos_ids=(7,)
                    )
                    self.assertEqual([row["result"]["reward"] for row in group], expected)
                    self.assertEqual(group[-1]["result"]["edit_stage"], "noop_edit")
                    templates[seed] = group
            with open_state(run / "run.sqlite") as con:
                for step in range(1, 25):
                    seed = edit_ab.SEEDS[(step - 1) % 4]
                    record_step(con, "sr-24", step, templates[seed], metadata={"step_seconds": 3.25})
                report = edit_ab.summarize(con, "sr-24")
                snapshot(con, run / "sr-24.zip")
            receipt = dict(
                mode="sr-24",
                status="completed",
                case_status="pending_cpu_review",
                project_commit="a" * 40,
                run_dir=run.name,
                optimizer_steps=24,
                rollouts=96,
                within_40gb_budget=True,
                whole_gpu_peak_mib=24576,
                experiment=report,
            )
            (work / "sr-24_receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
            files = collect_outputs(work, modes=edit_ab.SR_RUN)
            checked = copy_and_verify(files, work / "transport", modes=edit_ab.SR_RUN)["sr-24"]
            summary = checked["experiment"]
            self.assertEqual(
                (checked["steps"], checked["rollouts"], checked["integrity"]), ({"sr-24": 24}, 96, "ok")
            )
            self.assertEqual((summary["nonzero_advantage_groups"], summary["positive_groups"]), (24, 12))
            self.assertEqual(
                (summary["funnel"]["applied_ok"], summary["unique_applied_patches"]), (60, 6)
            )
            self.assertEqual(
                (summary["funnel"]["verified_positive"], summary["unique_positive_patches"]), (24, 2)
            )
            self.assertEqual(summary["funnel"]["noop_edit"], 36)
            self.assertEqual(set(summary["positive_seeds"]), {"termcolor", "time"})
            self.assertEqual(summary["mean_step_seconds"], 3.25)
            self.assertTrue(checked["promotion_100"])
            self.assertEqual(checked["independent_exports"], 2)
            self.assertEqual(summary["groups_per_seed"], dict.fromkeys(edit_ab.SEEDS, 6))
            with ZipFile(work / "transport/cases-and-receipts.zip") as z:
                proofs = [json.loads(z.read(n)) for n in z.namelist() if n.endswith("/receipt.json")]
                self.assertEqual({p["seed_id"] for p in proofs}, {"termcolor", "time"})
                self.assertEqual(len(proofs), 2)
                for p in proofs:
                    self.assertEqual((p["rci_exit"], p["source_count"], len(p["cases"])), (0, 1, 3))
                entries = {n: z.read(n) for n in z.namelist()}
            print(
                "SR24_CPU_PROOF",
                json.dumps(
                    dict(
                        rollouts=96,
                        groups=24,
                        applied=60,
                        unique_applied=6,
                        positive=24,
                        positive_groups=12,
                        nonzero_groups=24,
                        unique_positive=2,
                        positive_seeds=summary["positive_seeds"],
                        independent_rci_exits=[p["rci_exit"] for p in proofs],
                        case_documents=sum(len(p["cases"]) for p in proofs),
                        integrity=checked["integrity"],
                    ),
                    sort_keys=True,
                ),
            )
            # A complete ZIP transfer alone cannot certify a database positive with missing Case evidence.
            bundle = work / "cases-and-receipts.zip"
            missing = next(n for n in entries if n.endswith("/cases/case-2.json"))
            with ZipFile(bundle, "w") as z:
                for name, value in entries.items():
                    if name != missing:
                        z.writestr(name, value)
            bundle.with_suffix(".zip.sha256").write_text(
                sha(bundle) + "  " + bundle.name + "\n", encoding="ascii"
            )
            with self.assertRaisesRegex(ValueError, "[Cc]ase|evidence"):
                copy_and_verify(files, work / "incomplete-transfer", modes=edit_ab.SR_RUN)
