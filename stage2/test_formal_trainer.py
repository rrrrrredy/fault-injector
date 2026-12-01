"""An isolated CPU-only acceptance with real PEFT weights, Trainer, optimizer, scheduler and RNG."""

import json
import os
import random
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile

from . import formal_store as store, sandbox, formal, formal_report as report
from .milestones import Archive, PHASES, VerificationDirectory, archive_path
from .state_store import open_state, record_step, snapshot
from .edit_ab import SEEDS


def worker(root, role):
    import torch
    from peft import get_peft_model, LoraConfig
    from transformers import Trainer, TrainingArguments, TrainerCallback, set_seed

    if torch.version.cuda or torch.cuda.is_available():
        raise RuntimeError("This acceptance uses only the CPU wheel")
    torch.set_num_threads(1)
    set_seed(42)

    class Numeric(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(1, 1)

        def forward(self, x, labels):
            y = self.proj(x * (0.95 + 0.1 * torch.rand_like(x)))
            return {"loss": (y - labels).square().mean()}

    model = get_peft_model(Numeric(), LoraConfig(r=1, lora_alpha=1, target_modules=["proj"]))
    folder = root / role
    folder.mkdir()
    cp = None
    if role == "second":
        cp, db = store.unpack_checkpoint(root / "step-50.zip", folder / "restore", 50)
    else:
        db = folder / "state.sqlite"
    data = [{"x": torch.tensor([i / 10]), "labels": torch.tensor([i / 3])} for i in range(1, 9)]
    with (
        sandbox.Pool(Path(os.environ["FI_TRAIN_DIR"]), runtime=root, workers=1) as pool,
        open_state(db) as con,
    ):
        probe = pool.verify(SEEDS[50 % 4 if role == "second" else 0], "")
        assert probe["reset_matches"] and pool.root.exists()

        class Cursor(TrainerCallback):
            def on_step_end(self, args, state, control, **kwargs):
                n = state.global_step
                seed = SEEDS[(n - 1) % 4]
                rows = [
                    {
                        "seed": seed,
                        "completion": "numeric",
                        "result": {"reward": -1, "applied": False, "failed_nodes": []},
                    }
                ] * 4
                record_step(con, "sr-100", n, rows, metadata={"step_seconds": 1})
                if n == (50 if role == "first" else 100):
                    pool.close()
                    assert not pool.root.exists()
                    control.should_save = control.should_training_stop = True

            def on_save(self, args, state, control, **kwargs):
                if control.should_training_stop:
                    assert pool.closed and not pool.root.exists()
                n = state.global_step
                snap = snapshot(con, folder / f"train-{n}.zip")
                store.pack_checkpoint(
                    folder / "trainer" / f"checkpoint-{n}", snap, root / f"step-{n}.zip", n
                )

        args = TrainingArguments(
            output_dir=str(folder / "trainer"),
            max_steps=100,
            per_device_train_batch_size=1,
            save_strategy="steps",
            save_steps=50,
            save_only_model=False,
            report_to="none",
            use_cpu=True,
            disable_tqdm=True,
            learning_rate=0.03,
            label_names=["labels"],
            remove_unused_columns=False,
            seed=42,
        )
        trainer = Trainer(model=model, args=args, train_dataset=data, callbacks=[Cursor()])
        trainer.train(resume_from_checkpoint=str(cp) if cp else None)
        step = trainer.state.global_step
        assert step == (50 if role == "first" else 100)
    if role != "first":
        state = {k: v.detach().tolist() for k, v in model.named_parameters() if v.requires_grad}
        state["next_random"] = torch.rand(4).tolist()
        state["lr"] = trainer.lr_scheduler.get_last_lr()
        (folder / "final.json").write_text(json.dumps(state, sort_keys=True))


def evaluate_fixture(assets, raw, role, output):
    from .colab_grpo import score_group
    from .edit_ab import SR24
    from .test_sr24 import answer
    from safetensors.torch import load_file

    value = 0.0
    if role == "lora":
        cp, _ = store.unpack_checkpoint(raw / "step-100.zip", output.parent / "inference", 100)
        value = sum(float(t.sum()) for t in load_file(cp / "adapter_model.safetensors").values())
    with (
        sandbox.Pool(
            assets / "eval_unseen", split="eval_unseen", runtime=assets / "wasi", workers=1
        ) as pool,
        open_state(output.parent / (role + ".sqlite")) as con,
    ):
        old = "                val.freeze(shouldFreeze)"

        def score(seed, text):
            return score_group(pool, [seed], [text], [[7]], [3], arm=SR24, eos_ids=(7,))[0]

        negatives = {s: score(s, "invalid") for s in sandbox.EVAL_SEEDS}
        positives = [
            score("addict", answer(pool.seeds["addict"].module, old, "                pass" + comment))
            for comment in ("", "  # equivalent")
        ]
        assert all(v["result"]["reward"] == 1 for v in positives)
        for step in range(1, 17):
            seed = sandbox.EVAL_SEEDS[(step - 1) % 2]
            meta = report.pair_metadata(step, seed, "numeric paired fixture")
            rng = random.Random(meta["pair_seed"])
            rows = [negatives[seed]] * 4
            if seed == "addict":
                rows[:2] = positives
                if rng.random() < abs(value) % 1:
                    rows[2] = positives[0]
            record_step(con, role, step, rows, metadata=meta)
        snapshot(con, output)
    return value


def simulate(drive, assets, *, destroy):
    commit = "a" * 40
    arc = Archive.select(drive, commit)
    cloud_run = arc.path
    calls = []

    def new_vm():
        return VerificationDirectory(prefix="fi-3c-local-")

    vm = new_vm()

    def schedule(stop=None):
        root = Path(vm.name)
        raw = root / "raw"
        raw.mkdir(exist_ok=True)
        for role, name in PHASES.items():

            def create(target, role=role):
                calls.append(role)
                receipt = dict(
                    role=role,
                    status="completed",
                    gpu_name="CPU fixture",
                    whole_gpu_peak_mib=1,
                    within_40gb_budget=True,
                    device_samples=1,
                    device_sample_interval_ms=200,
                    frozen_revision=sandbox.TRAIN_REVISION,
                    generation_backend="transformers",
                )
                if role in ("base", "lora"):
                    value = evaluate_fixture(assets, raw, role, target)
                    receipt.update(
                        rollouts=64,
                        input_checkpoint_sha256=store.digest(raw / "step-100.zip")
                        if role == "lora"
                        else None,
                        fixture_value=value,
                    )
                else:
                    if role == "first" or destroy:
                        label = role if destroy else "continuous"
                        if role == "second":
                            shutil.copyfile(raw / "step-50.zip", root / "step-50.zip")
                            shutil.copyfile(
                                store.side(raw / "step-50.zip"), store.side(root / "step-50.zip")
                            )
                        subprocess.run(
                            [sys.executable, "-m", "stage2.test_formal_trainer", str(root), label],
                            check=True,
                        )
                    shutil.copyfile(root / name, target)
                    store.sign(target)
                    n = 50 if role == "first" else 100
                    receipt.update(
                        optimizer_steps=n,
                        rollouts=4 * n,
                        resumed_from_sha256=store.digest(raw / "step-50.zip")
                        if role == "second"
                        else None,
                    )
                return receipt

            arc.phase(role, raw, create)
            if role == stop:
                return
        arc.seal(raw)

    def discard_vm():
        nonlocal vm, arc
        old = Path(vm.name)
        vm.cleanup()
        assert not old.exists()
        vm = new_vm()
        assert not any(Path(vm.name).iterdir())
        arc = Archive.select(drive, commit)
        assert arc.path == cloud_run

    try:
        if destroy:
            schedule("first")
            assert calls == ["base", "first"]
            discard_vm()
        schedule()
        root = Path(vm.name)
        trajectory = (root / ("second" if destroy else "continuous") / "final.json").read_bytes()
        exports = []

        def review(interrupt=False):
            root = Path(vm.name)
            local = root / "review"
            local.mkdir(exist_ok=True)

            def action(kind, batch=None):
                if kind == "export":
                    if interrupt and len(exports) == 1:
                        raise InterruptedError("simulated VM loss during export")
                    exports.append(batch)
                return report.review_action(
                    kind,
                    local,
                    root / "raw",
                    {"train": assets / "train", "eval_unseen": assets / "eval_unseen"},
                    assets / "wasi",
                    assets / "export-tools",
                    batch,
                )

            return formal.finish_batches(arc, local, action, batch_size=1)

        if destroy:
            try:
                review(True)
            except InterruptedError:
                pass
            else:
                raise AssertionError("export interruption missing")
            discard_vm()
            schedule()
        result = review()
        assert len(exports) == len(set(exports)) == 2 and calls == list(PHASES)
        assert result["semantic_documents"] == 6 and result["distinct_proofs"] == 2
        assert Archive.select(drive, "b" * 40).path.parent != cloud_run.parent
        fresh = Archive.select(drive, commit, fresh=True)
        assert (
            fresh.path != cloud_run
            and fresh.entry("base") is None
            and Archive.select(drive, commit).path == fresh.path
        )
        return trajectory, result
    finally:
        vm.cleanup()


def main():
    if len(sys.argv) > 1:
        worker(Path(sys.argv[1]), sys.argv[2])
        return
    assets = Path(os.environ["FI_WORK_DIR"]).resolve()
    with VerificationDirectory(dir=archive_path(tempfile.gettempdir())) as directory:
        path = Path(directory)
        direct = simulate(path / "continuous-drive", assets, destroy=False)
        recovered = simulate(path / "recovered-drive", assets, destroy=True)
        assert direct == recovered, "Numerical state, RNG, or independently exported metrics differ"
    print(
        "FORMAL_TRAINER_CPU step=50->51->100 weights=identical lr=identical next_rng=identical pool_closed_before_save=true"
    )
    print(
        "V2_REMOTE_ONLY",
        json.dumps(
            dict(
                local_vm_trees_discarded=2,
                skipped_base=True,
                skipped_step50=True,
                skipped_finished_gpu_phases=True,
                unique_exports=2,
                semantic_documents=6,
                duplicate_exports=0,
                full_tables_identical=True,
                independent_run_isolation=True,
            )
        ),
    )


if __name__ == "__main__":
    main()
