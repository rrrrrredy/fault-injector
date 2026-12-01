"""An isolated CPU-only acceptance with real PEFT weights, Trainer, optimizer, scheduler and RNG."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from . import formal_store as store, sandbox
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
                rows = [{"seed": seed, "completion": "numeric", "result": {}}] * 4
                record_step(con, "sr-100", n, rows, metadata={"step_seconds": 1})
                if n == (50 if role == "first" else 100):
                    pool.close()
                    assert not pool.root.exists()
                    control.should_save = control.should_training_stop = True

            def on_save(self, args, state, control, **kwargs):
                if control.should_training_stop:
                    assert pool.closed and not pool.root.exists()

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
        snap = snapshot(con, folder / "train.zip")
    if role == "first":
        store.pack_checkpoint(folder / "trainer" / "checkpoint-50", snap, root / "step-50.zip", 50)
    else:
        state = {k: v.detach().tolist() for k, v in model.named_parameters() if v.requires_grad}
        state["next_random"] = torch.rand(4).tolist()
        state["lr"] = trainer.lr_scheduler.get_last_lr()
        (folder / "final.json").write_text(json.dumps(state, sort_keys=True))


def main():
    if len(sys.argv) > 1:
        worker(Path(sys.argv[1]), sys.argv[2])
        return
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        for role in ("continuous", "first", "second"):
            subprocess.run(
                [sys.executable, "-m", "stage2.test_formal_trainer", str(root), role], check=True
            )
        if (root / "continuous/final.json").read_bytes() != (root / "second/final.json").read_bytes():
            raise AssertionError("Restored CPU parameters, LR or next RNG draws differ")
        print(
            "FORMAL_TRAINER_CPU step=50->51->100 weights=identical lr=identical next_rng=identical processes=3 pool_closed_before_save=true"
        )


if __name__ == "__main__":
    main()
