"""Offline acceptance of the two real split verifiers, evidence transfer and promotion-independent metrics."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from . import colab_grpo as grpo, edit_ab, formal_report as report, formal_store as store, sandbox
from .state_store import open_state, record_step, snapshot
from .test_sr24 import answer


class FormalContracts(unittest.TestCase):
    def test_frozen_notebook(self):
        import nbformat
        from .test_colab import ColabContract

        book = nbformat.read(grpo.ROOT / "notebooks/fi_stage3c_sr_100.ipynb", as_version=4)
        nbformat.validate(book)
        self.assertEqual(len(book.cells), 5)
        for cell in book.cells:
            self.assertFalse(cell.outputs)
            compile(cell.source, cell.id, "exec")
        self.assertNotIn("drive.mount", "".join(c.source for c in book.cells[1:]))
        self.assertLess(book.cells[0].source.index("drive.mount("), book.cells[0].source.index("git"))
        self.assertIn("timeout_ms=600_000", book.cells[0].source)
        self.assertNotIn("flush_and_unmount", "".join(c.source for c in book.cells))
        self.assertEqual(book.cells[0].source.count("drive.mount("), 1)
        self.assertNotIn("runtime_version", str(book.metadata))
        ColabContract().check_release_cell(book, "stage3c-sr100-v2")

    def test_interrupted_and_tampered_milestones(self):
        from .milestones import Archive, VerificationDirectory, archive_path

        with VerificationDirectory(dir=archive_path(tempfile.gettempdir())) as name:
            root = Path(name)
            local = root / "base.zip"
            local.write_bytes(b"frozen")
            store.sign(local)
            arc = Archive.select(root / "drive", "a" * 40)

            def make(target):
                target.write_bytes(b"frozen")
                store.sign(target)
                return {"fixture": True}

            arc.ensure("base", None, local, make)
            item = arc.entry("base")
            # Uncommitted transfers are invisible and unrelated parent digests never qualify for a skip.
            (arc.path / "commits" / "first-incomplete.part").write_text("interrupted")
            self.assertIsNone(arc.entry("first"))
            with self.assertRaises(ValueError):
                arc.ensure("base", "b" * 64, local, make)
            payload = arc.path / "objects" / item["sha256"] / local.name
            payload.write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                arc.ensure("base", None, local, make)

    def test_split_resume_and_evidence(self):
        assets = Path(os.environ["FI_WORK_DIR"]).resolve()
        ev = assets / "eval_unseen"
        with self.assertRaises(ValueError):
            sandbox.load_train(ev)
        with self.assertRaises(ValueError):
            grpo.actor_rows(assets / "train/actor.zip", split="eval_unseen")
        self.assertEqual(
            [
                r["seed_id"]
                for r in grpo.actor_rows(ev / "actor.zip", arm=edit_ab.SR24, split="eval_unseen")
            ],
            ["addict", "docopt"],
        )
        old = "                val.freeze(shouldFreeze)"
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp).resolve()
            raw, recovered, remote = tmp / "raw", tmp / "restored", tmp / "drive"
            raw.mkdir()
            with sandbox.Pool(ev, runtime=assets / "wasi", workers=1, split="eval_unseen") as pool:
                self.assertEqual(set(pool.seeds), {"addict", "docopt"})
                for seed in pool.seeds.values():
                    for node in seed.nodes:
                        self.assertEqual(pool.baseline(seed.key, nodes=[node])["status"], "pass")

                def score(seed, text):
                    return grpo.score_group(
                        pool, [seed], [text], [[7]], [3], arm=edit_ab.SR24, eos_ids=(7,)
                    )[0]

                seed = pool.seeds["addict"]
                pos = score("addict", answer(seed.module, old, "                pass"))
                comment = score(
                    "addict", answer(seed.module, old, "                pass  # same behavior")
                )
                self.assertEqual(pos["result"]["reward"], 1)
                self.assertEqual(pos["result"]["failed_nodes"], [seed.nodes[1]])
                self.assertEqual(comment["result"]["reward"], 1)
                neg = {s: score(s, "invalid") for s in pool.seeds}
            for run in ("base", "lora"):
                with open_state(tmp / (run + ".sqlite")) as con:
                    for step in range(1, 17):
                        seed = sandbox.EVAL_SEEDS[(step - 1) % 2]
                        group = [neg[seed]] * 4
                        if seed == "addict":
                            group = [pos, comment if run == "lora" else neg[seed], neg[seed], neg[seed]]
                        record_step(
                            con,
                            run,
                            step,
                            group,
                            metadata=report.pair_metadata(step, seed, "identical prompt"),
                        )
                    snapshot(con, raw / (run + ".zip"))
            with open_state(tmp / "train.sqlite") as con:
                for step in range(1, 101):
                    seed = edit_ab.SEEDS[(step - 1) % 4]
                    row = dict(neg["docopt"], seed=seed)
                    record_step(con, "sr-100", step, [row] * 4, metadata={"step_seconds": 1})
                    if step in (50, 100):
                        cp = tmp / f"checkpoint-{step}"
                        cp.mkdir()
                        for name in store.REQUIRED:
                            (cp / name).write_bytes(b"fixture")
                        (cp / "trainer_state.json").write_text(
                            json.dumps({"global_step": step, "max_steps": 100})
                        )
                        (cp / "adapter_config.json").write_text('{"peft_type":"LORA"}')
                        snap = snapshot(con, tmp / f"training-{step}.zip")
                        store.pack_checkpoint(cp, snap, raw / f"step-{step}.zip", step)
            receipts = {}
            for role in ("base", "first", "second", "lora"):
                receipts[role] = {
                    "status": "completed",
                    "gpu_name": "CPU fixture",
                    "whole_gpu_peak_mib": 20000,
                    "within_40gb_budget": True,
                    "device_samples": 20,
                    "device_sample_interval_ms": 200,
                    "generation_backend": "transformers",
                }
            store.seal_raw(raw, receipts, "a" * 40)
            store.transfer(store.RAW, raw, remote, recovered)
            dbs = store.open_raw(recovered, tmp / "dbs")
            self.assertEqual(dbs["sr-100"].is_file(), True)
            out = tmp / "review"
            out.mkdir()
            report.export_all(
                dbs,
                {"train": assets / "train", "eval_unseen": ev},
                assets / "wasi",
                assets / "export-tools",
                out,
            )
            store.transfer(("cases.zip",), out, remote, recovered)
            summary = report.readback(dbs, recovered / "cases.zip")
            self.assertEqual(summary["distinct_proofs"], 2)
            self.assertEqual(summary["eval"]["base"]["addict"]["hidden_positive"], 8)
            self.assertEqual(summary["eval"]["lora"]["addict"]["hidden_positive"], 16)
            self.assertEqual(summary["eval"]["lora"]["addict"]["ast_positive"], 1)
            self.assertEqual(summary["macro_delta"], 0.125)
            self.assertEqual(len(summary["training"]), 4)
            self.assertEqual(sum(x["total"] for x in summary["training"][0]["families"].values()), 100)
            with ZipFile(recovered / "cases.zip") as z:
                files = {n: z.read(n) for n in z.namelist()}
                docs = [json.loads(v) for n, v in files.items() if "/cases/case-" in n]
                self.assertEqual(len(docs), 6)
                self.assertTrue(
                    all(
                        x["extensions"]["fault_injector"]["dataset_url"].endswith("/eval_unseen")
                        for x in docs
                    )
                )
            with ZipFile(tmp / "incomplete.zip", "w") as z:
                for n, v in files.items():
                    if not n.endswith("case-2.json"):
                        z.writestr(n, v)
            with self.assertRaises(ValueError):
                report.readback(dbs, tmp / "incomplete.zip")
            with (remote / "step-50.zip").open("r+b") as f:
                f.write(b"BAD!")
            with self.assertRaises(ValueError):
                store.check_remote(store.RAW, raw, remote)
            print(
                "FORMAL_CPU_PROOF",
                json.dumps(
                    {
                        "phase1": "verified",
                        "phase2": "verified",
                        "unique_proofs": 2,
                        "rci_documents": 6,
                        "ast_positive": 1,
                        "macro_delta": 0.125,
                        "stale_case_rejected": True,
                        "damaged_checkpoint_rejected": True,
                    }
                ),
            )
