"""Colab GRPO for four frozen functional slices. The mock CLI only needs Python and Git."""

import argparse
from contextlib import nullcontext
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile

from . import edit_ab, sandbox
from .edit_ab import GROUP, SEEDS
from .rewards import evaluate, export_case
from .state_store import open_state, record_step, restore, snapshot, cursor_state

MODES = {"smoke-4b": 30, "calibrate-14b": 1}
MODELS = {
    "smoke-4b": ("unsloth/Qwen3-4B-unsloth-bnb-4bit", "bbe12ebf9362b3bcbf44e826e4c98910f2c02e72"),
    "calibrate-14b": ("unsloth/Qwen3-14B-unsloth-bnb-4bit", "46105e245750aad3be7fd1d81c21cb03a0e438ed"),
}
MODELS.update(dict.fromkeys(edit_ab.EDIT_STEPS, MODELS["calibrate-14b"]))
RUN_STEPS = MODES | edit_ab.EDIT_STEPS
MAX_LENGTH, COMPLETION = 16384, 5120
GPU_BUDGET_MIB = 40960
GPU_PACKAGES = ("torch", "unsloth", "vllm", "trl", "datasets", "transformers")
ROOT = Path(__file__).resolve().parents[1]
SYSTEM = (
    "Create one ordinary functional regression for this frozen Python example's stated behavior. "
    "Edit only its existing business source. Preserve imports, tests and their environment. "
    "Return a unified diff with a/ and b/ paths. Optional reasoning ends before the diff."
)


def actor_rows(actor, *, arm=None, split="train"):
    """This boundary has access to the actor file alone, including its published task and public tests."""
    data = Path(actor).read_bytes()
    seeds, hashes = sandbox.split_assets(split)
    if hashlib.sha256(data).hexdigest() != hashes["actor.zip"]:
        raise ValueError(f"Unrecognized {split}/actor.zip")
    start, end = "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n"
    rows = []
    with ZipFile(BytesIO(data)) as archive:
        for seed in seeds:
            rendered = archive.read(seed + "/prompt.txt").decode("utf-8")
            if not rendered.startswith(start) or not rendered.endswith(end):
                raise ValueError(f"Unexpected frozen actor template for {seed}")
            content = rendered[len(start) : -len(end)]
            if arm is not None:
                prefix = seed + "/"
                task = json.loads(archive.read(prefix + "task.json"))["task"]
                if not content.startswith(task + "\n"):
                    raise ValueError(f"Actor task differs from frozen prompt for {seed}")
                allowed = sorted(
                    p[len(prefix) :]
                    for p in archive.namelist()
                    if p.startswith(prefix)
                    and p.endswith(".py")
                    and not p.startswith(prefix + "public_tests/")
                )
                content = (
                    "Current Healthy Baseline (already satisfied):\n"
                    + task
                    + "\n\nAllowed business source paths:\n"
                    + "\n".join(allowed)
                    + "\n\nFrozen source and public tests:"
                    + content[len(task) :]
                    + "\n\n"
                    + edit_ab.FORMATS[arm]
                )
            rows.append({"seed_id": seed, "content": content})
    return rows


def make_prompts(tokenizer, items, *, calibration, system=SYSTEM):
    # TRL 1.15 tokenizes standard (string) prompts with processing_class(text=prompts).
    def render(item, padding=""):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": padding + item["content"]},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(text)["input_ids"]
        return {"seed_id": item["seed_id"], "prompt": text, "prompt_tokens": len(ids)}

    limit = MAX_LENGTH - COMPLETION
    rows = [render(item) for item in items]
    for row in rows:
        if row["prompt_tokens"] > limit:
            raise ValueError(
                f"{row['seed_id']} exceeds {limit} actual input tokens; refusing to truncate"
            )
    if not calibration:
        return rows
    longest = max(range(len(rows)), key=lambda i: rows[i]["prompt_tokens"])
    item, row = items[longest], rows[longest]
    padding_tokens = limit - row["prompt_tokens"]
    for _ in range(5):
        if row["prompt_tokens"] == limit:
            return [row]
        row = render(
            item,
            "Length calibration only; ignore the following padding:" + " x" * padding_tokens + "\n\n",
        )
        padding_tokens += limit - row["prompt_tokens"]
        if padding_tokens < 0:
            break
    raise ValueError(f"Could not produce the exact calibration input of {limit} tokens")


def score_group(pool, seeds, completions, token_ids, prompt_lengths, *, arm=None, eos_ids=()):
    rows = []
    for seed, completion, ids, length in zip(seeds, completions, token_ids, prompt_lengths, strict=True):
        if isinstance(completion, str):
            text = completion
        elif (
            isinstance(completion, list)
            and len(completion) == 1
            and completion[0].get("role") == "assistant"
            and isinstance(completion[0].get("content"), str)
        ):
            text = completion[0]["content"]
        else:
            raise ValueError("Unexpected TRL completion")
        if length + COMPLETION > MAX_LENGTH or len(ids) > COMPLETION:
            raise ValueError("Rollout exceeded its actual token budget")
        diff = ""
        if arm is None:
            observation = evaluate(pool, seed, text)
        else:
            observation, diff = edit_ab.assess(arm, pool, seed, text)
            if ids and ids[-1] in eos_ids:
                observation["stop_reason"] = "eos"
            else:
                observation["stop_reason"] = "length" if len(ids) == COMPLETION else "early_stop"
        observation.update(prompt_tokens=length, completion_tokens=len(ids))
        row = {"seed": seed, "completion": text, "result": observation}
        if arm in edit_ab.ARMS and observation["reward"] > 0:
            row["verified_diff"] = diff
        rows.append(row)
    return rows


def mock_preflight(work=None, *, frozen_commit=None):
    started = time.perf_counter()
    sandbox.guard_mounts()
    for source in (ROOT / "stage2").glob("*.py"):
        if frozen_commit is not None and source.name.startswith("test_"):
            continue  # The training UID has no access to held-out acceptance fixtures.
        compile(source.read_bytes(), str(source), "exec")
    with tempfile.TemporaryDirectory(prefix="fi-preflight-") as tmp:
        tmp = Path(tmp)
        if work is None:
            # In a fresh offline clone, replace only the asset loader. Git, reward and SQLite remain real.
            from unittest.mock import patch

            files = {"duration.py": b"def seconds(minutes):\n    return minutes * 60\n"}
            fixture = sandbox.Seed("time", files, {}, (), "duration.py", ".", sandbox.fingerprint(files))
            inputs = patch.object(sandbox, "load_train", return_value={"time": fixture})
            train, runtime, source = tmp, tmp, "synthetic-asset"
        else:
            train, runtime, source = work / "train", work / "wasi", "frozen-train"
            actor_rows(train / "actor.zip")
            inputs = nullcontext()
        with inputs, sandbox.Pool(train, runtime=runtime, workers=1) as pool:
            if work is not None:
                # The WASI capability probe needs only empty guest directories. evaluate() checks the worktree.
                probe = sandbox.execute(runtime, pool.root, tmp, pool.seeds["time"], mode="probe")
                if probe.get("network") is not False or probe.get("spawn") is not False:
                    raise RuntimeError(f"Live WASI isolation probe failed: {probe}")
            rows = score_group(pool, ["time"], ["<think>fixture</think>\ninvalid"], [[]], [1])
        obs = rows[0]["result"]
        if (obs["reward"], obs["reason"], obs["reset_matches"]) != (-1.0, "format", True):
            raise RuntimeError(f"Unexpected mock reward: {obs}")
        with open_state(tmp / "run.sqlite") as con:
            record_step(con, "mock", 1, rows, metadata={"next_seed": "time"})
            archive = snapshot(con, tmp / "mock.zip")
        path, checkpoint = restore(archive, tmp / "restored")
        with open_state(path) as con:
            if (
                cursor_state(con)["steps"] != {"mock": 1}
                or checkpoint["rollouts"] != 1
                or checkpoint["metadata"]["mock"] != {"next_seed": "time"}
                or checkpoint["integrity"] != "ok"
            ):
                raise RuntimeError(f"Invalid restored cursor: {checkpoint}")
    loaded = [name for name in GPU_PACKAGES if name in sys.modules]
    if loaded:
        raise RuntimeError(f"Heavy imports before GPU mode: {loaded}")
    return {
        "mode": "mock-preflight",
        "project_commit": frozen_commit or (subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        if (ROOT / ".git").exists()
        else None),
        "status": "ok",
        "input": source,
        "reward": obs["reward"],
        "wasi_probe": work is not None,
        "reset_matches": True,
        "restored_step": 1,
        "integrity": "ok",
        "gpu_imports": loaded,
        "elapsed_sec": round(time.perf_counter() - started, 4),
    }


def ab_preflight(work, *, single_sr=False):
    """Verify the selected edit contract and the real export tools with a known unit-conversion fixture."""
    from .check import difference

    result = mock_preflight(work)
    old = '        ("mins", 60),'
    new = old.replace("60", "61")
    with sandbox.Pool(work / "train", runtime=work / "wasi", workers=1) as pool:
        seed = pool.seeds["time"]
        canonical = difference(seed, old, new)
        samples = {
            "arm_diff": "```diff\n" + canonical + "```",
            "arm_sr": f"```search_replace\n{seed.module}\n<<<<<<< SEARCH\n{old}\n=======\n{new}\n>>>>>>> REPLACE\n```",
        }
        if single_sr:
            samples = {edit_ab.SR24: samples["arm_sr"].replace("```search_replace", "```python", 1)}
        rewards = {}
        for arm, edit in samples.items():
            (row,) = score_group(
                pool, ["time"], ["<think>fixture</think>\n" + edit], [[7]], [1], arm=arm, eos_ids=(7,)
            )
            rewards[arm] = row["result"]["reward"]
            observed_diff = row["result"].get("applied_diff") if single_sr else row.get("verified_diff")
            if rewards[arm] != 1.0 or observed_diff != canonical:
                raise RuntimeError(f"{arm} failed the frozen functional edit preflight: {row['result']}")
    # Export the same canonical patch once, apart from training data.
    with tempfile.TemporaryDirectory(prefix="fi-ab-preflight-") as tmp:
        receipt = export_case(work / "train", "time", canonical, runtime=work / "wasi",
                              tools=work / "export-tools", out=Path(tmp))
    if receipt["rci_exit"] != 0 or receipt["source_count"] != 1 or len(receipt["cases"]) != 3:
        raise RuntimeError("Edit preflight did not complete the frozen export chain")
    return dict(
        result, mode="sr-preflight" if single_sr else "ab-preflight", rewards=rewards,
        rci_exit=receipt["rci_exit"], source_count=receipt["source_count"], case_count=len(receipt["cases"]),
    )


def _gpu_model(name):
    match = re.search(r"\b[HA]100\b|\bRTX PRO 6000 Blackwell Server Edition$", name.strip())
    return match.group() if match else None


def gpu_inventory(output=None):
    if output is None:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], text=True
        )
    rows = output.strip().splitlines()
    if len(rows) != 1:
        raise RuntimeError("Select one H100, A100 or G4 GPU in Colab")
    name, _, memory = rows[0].rpartition(",")
    if not _gpu_model(name) or not memory.strip().isdecimal():
        raise RuntimeError(f"Expected an H100, A100 or Colab G4 with reported device memory, got {rows[0]}")
    total = int(memory)
    # The 40 GB A100 can report 40537 MiB of usable memory. The software cap is independently 40960 MiB.
    if total * 2**20 < 40_000_000_000:
        raise RuntimeError(f"{name} has only {total} MiB, below the 40 GB hardware minimum")
    return {"gpu_name": name.strip(), "gpu_total_mib": total}


def check_native_torch(torch, device):
    if not torch.version.cuda or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Colab must expose a single GPU to its native CUDA PyTorch")
    props = torch.cuda.get_device_properties(0)
    if (props.major, props.minor) < (8, 0) or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Compute capability >= 8.0 and native hardware bf16 support are required")
    visible = gpu_inventory(f"{props.name}, {props.total_memory // 2**20}")
    if "MIG" in props.name.upper() or _gpu_model(visible["gpu_name"]) != _gpu_model(device["gpu_name"]):
        raise RuntimeError(f"CUDA device {props.name} does not match the selected full GPU")


def generation_options(vllm, calibration):
    if not calibration:
        return {}
    return {"min_tokens": COMPLETION, "ignore_eos": True} if vllm else {"min_new_tokens": COMPLETION}


def metered_worker(command, meter_command, report, draft, receipt):
    """The supervisor owns the final receipt and can stop a worker inside a native CUDA call."""
    receipt = dict(
        receipt,
        status="running",
        whole_gpu_peak_mib=None,
        within_40gb_budget=None,
        device_samples=0,
        device_sample_interval_ms=200,
    )

    def save():
        report.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    save()
    child = None
    try:
        with subprocess.Popen(meter_command, stdout=subprocess.PIPE, text=True) as meter:
            try:
                for line in meter.stdout:
                    value = line.strip()
                    if not value.isdecimal():
                        raise RuntimeError(f"Invalid whole-GPU memory sample: {value!r}")
                    peak = max(receipt["whole_gpu_peak_mib"] or 0, int(value))
                    receipt.update(whole_gpu_peak_mib=peak, within_40gb_budget=peak <= GPU_BUDGET_MIB)
                    receipt["device_samples"] += 1
                    if peak > GPU_BUDGET_MIB:
                        receipt["status"] = "budget_exceeded"
                        raise RuntimeError(
                            f"Whole GPU used {peak} MiB, over the {GPU_BUDGET_MIB} MiB budget"
                        )
                    if child is None:
                        child = subprocess.Popen(command, start_new_session=os.name == "posix")
                    elif child.poll() is not None:
                        break
                else:
                    raise RuntimeError("Whole-GPU memory meter stopped before the worker finished")
                if child.returncode or not draft.is_file() or not peak:
                    raise RuntimeError(
                        f"GPU worker or memory measurement failed (worker exit {child.returncode})"
                    )
                receipt.update(json.loads(draft.read_bytes()), status="completed")
            finally:
                if child is not None and child.poll() is None:
                    if os.name == "posix":
                        try:
                            os.killpg(child.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass  # The worker exited between poll and kill.
                    else:
                        child.kill()
                    child.wait()
                if meter.poll() is None:
                    meter.terminate()
    finally:
        if receipt["status"] == "running":
            receipt["status"] = "failed"
        receipt["whole_gpu_sampled_peak_mib"] = receipt["whole_gpu_peak_mib"]
        save()
    return receipt


def run_gpu(mode, work):
    if not sys.platform.startswith("linux") or not Path("/content").is_dir():
        raise RuntimeError("GPU modes require a user-started Colab H100, A100 or G4 runtime")
    device = gpu_inventory()
    preflight = mock_preflight(work)
    # A real healthy WASI assertion must pass before any GPU package is imported.
    with sandbox.Pool(work / "train", runtime=work / "wasi", workers=1) as pool:
        if pool.baseline("time")["status"] != "pass":
            raise RuntimeError("Frozen WASI baseline failed")
    work.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=mode + "-", dir=work))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    model_id, revision = MODELS[mode]
    receipt = {
        "mode": mode,
        "project_commit": commit,
        "run_dir": run.name,
        "model": model_id,
        "revision": revision,
        "train_revision": sandbox.TRAIN_REVISION,
        "device": device["gpu_name"],
        **device,
        "preflight": preflight,
    }
    command = [
        sys.executable,
        "-c",
        "import sys; from pathlib import Path; from stage2.colab_grpo import train_worker; "
        "train_worker(sys.argv[1], Path(sys.argv[2]))",
        mode,
        str(run),
    ]
    meter = [
        "nvidia-smi",
        "-i",
        "0",
        "--query-gpu=memory.used",
        "--format=csv,noheader,nounits",
        "--loop-ms=200",
    ]
    return metered_worker(command, meter, work / (mode + "_receipt.json"), run / "worker.json", receipt)


def load_base(loader, weights, torch, use_vllm, fraction):
    return loader.from_pretrained(
        model_name=weights, use_exact_model_name=True, max_seq_length=MAX_LENGTH,
        dtype=torch.bfloat16, load_in_4bit=True, fast_inference=use_vllm,
        max_lora_rank=32, gpu_memory_utilization=fraction,
    )


def train_worker(mode, run, *, end_step=None, resume_archive=None):
    import torch

    device = gpu_inventory()
    check_native_torch(torch, device)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, GPU_BUDGET_MIB * 2**20 / torch.cuda.get_device_properties(0).total_memory), 0
    )
    from unsloth import FastLanguageModel  # install patches before TRL / transformers
    from datasets import Dataset
    from huggingface_hub import snapshot_download
    from transformers import TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer

    work = run.parent
    formal = mode == "sr-100"
    if formal:
        from . import formal_store
        if end_step not in (50, 100) or (end_step == 100) != bool(resume_archive):
            raise ValueError("Formal training requires two full-horizon optimizer segments")
    horizon = 100 if formal else RUN_STEPS[mode]
    stop = end_step if formal else horizon
    resume = None
    if resume_archive:
        resume, db = formal_store.unpack_checkpoint(resume_archive, run / "resume", 50)
        db.replace(run / "run.sqlite")
    runtime = json.loads((work / "colab-runtime.json").read_bytes())
    if runtime["torch"] != str(torch.__version__):
        raise RuntimeError("GPU worker PyTorch differs from the native Colab installation")
    use_vllm = runtime["generation_backend"] == "vllm"
    engine_fraction = 0.58 * min(1.0, GPU_BUDGET_MIB / device["gpu_total_mib"])
    receipt = dict(runtime)
    model_id, revision = MODELS["calibrate-14b" if formal else mode]
    weights = runtime["weights"] if formal else snapshot_download(model_id, revision=revision, token=False)
    calibration = mode == "calibrate-14b"
    arm = edit_ab.SR24 if formal else (mode if mode in edit_ab.EDIT_STEPS else None)
    if arm:
        set_seed(edit_ab.RANDOM_SEED)
    pending = []
    groups_timed = 0.0
    longest_sequence = 0
    longest_completion = 0
    steps_with_reward_spread = 0
    candidate = None
    with (
        open_state(run / "run.sqlite") as con,
        sandbox.Pool(work / "train", runtime=work / "wasi") as pool,
    ):

        def verifier(prompts, completions, completion_ids, seed_id, prompt_tokens, **kwargs):
            nonlocal groups_timed
            before = time.monotonic()
            rows = score_group(
                pool,
                seed_id,
                completions,
                completion_ids,
                prompt_tokens,
                arm=arm,
                eos_ids=trainer.eos_token_ids if arm else (),
            )
            pending.extend(rows)
            groups_timed += time.monotonic() - before
            return [r["result"]["reward"] for r in rows]

        class CompletedStep(TrainerCallback):
            def on_step_begin(self, args, state, control, **kwargs):
                if arm:
                    torch.cuda.synchronize()
                    self.started = time.monotonic()

            def on_step_end(self, args, state, control, **kwargs):
                nonlocal candidate, longest_sequence, longest_completion, steps_with_reward_spread
                if len(pending) != GROUP:
                    raise RuntimeError(
                        f"Optimizer step {state.global_step} has {len(pending)} observed rollouts"
                    )
                lengths = [
                    r["result"]["prompt_tokens"] + r["result"]["completion_tokens"] for r in pending
                ]
                if calibration and any(n != MAX_LENGTH for n in lengths):
                    raise RuntimeError(f"16K calibration did not reach its target: {lengths}")
                longest_sequence = max(longest_sequence, *lengths)
                longest_completion = max(
                    longest_completion, *(r["result"]["completion_tokens"] for r in pending)
                )
                steps_with_reward_spread += len({r["result"]["reward"] for r in pending}) > 1
                if candidate is None and not calibration and not formal and mode != edit_ab.SR24:
                    candidate = next((r for r in pending if r["result"]["reward"] > 0), None)
                metadata = {"model": model_id, "revision": revision}
                if arm:
                    edit_ab.check_group(state.global_step, [row["seed"] for row in pending])
                    torch.cuda.synchronize()
                    metadata["step_seconds"] = time.monotonic() - self.started
                record_step(
                    con,
                    mode,
                    state.global_step,
                    pending,
                    metadata=metadata,
                )
                pending.clear()
                if formal and state.global_step == stop:
                    pool.close()
                    control.should_save = control.should_training_stop = True
                elif not formal and state.global_step % 10 == 0 and state.global_step < horizon:
                    snapshot(con, run / (mode + ".zip"))

        torch.cuda.reset_peak_memory_stats()
        model, tokenizer = load_base(FastLanguageModel, weights, torch, use_vllm, engine_fraction)
        model = FastLanguageModel.get_peft_model(
            model,
            r=32,
            lora_alpha=32,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            use_gradient_checkpointing="unsloth",
            random_state=3407,
        )
        rows = make_prompts(
            tokenizer,
            actor_rows(work / "train/actor.zip", arm=arm),
            calibration=calibration,
            system=edit_ab.SYSTEM if arm else SYSTEM,
        )
        cfg = GRPOConfig(
            output_dir=str(run / "trainer"),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=GROUP,
            num_generations=GROUP,
            max_steps=horizon,
            learning_rate=5e-6,
            bf16=True,
            use_vllm=use_vllm,
            vllm_mode="colocate",
            vllm_gpu_memory_utilization=engine_fraction,
            vllm_max_model_length=MAX_LENGTH,
            max_completion_length=COMPLETION,
            generation_kwargs=generation_options(use_vllm, calibration),
            mask_truncated_completions=False,
            report_to="none",
            save_strategy="steps" if formal else "no",
            **({"save_steps": 50, "save_only_model": False} if formal else {}),
            logging_steps=1,
            **(
                {"seed": edit_ab.RANDOM_SEED, "data_seed": edit_ab.RANDOM_SEED, "shuffle_dataset": False}
                if arm
                else {}
            ),
        )
        trainer = GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=[verifier],
            args=cfg,
            train_dataset=Dataset.from_list(rows),
            callbacks=[CompletedStep()],
        )
        if bool(trainer.use_vllm) != use_vllm:
            raise RuntimeError("Trainer selected a different generation backend")
        if use_vllm and trainer.vllm_generation.llm is not model.vllm_engine:
            raise RuntimeError("TRL did not reuse the Unsloth inference engine")
        torch.cuda.synchronize()
        started = time.monotonic()
        trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        torch.cuda.synchronize()
        train_seconds = time.monotonic() - started
        cursor = cursor_state(con)
        if (
            pending
            or cursor["steps"] != {mode: stop}
            or trainer.state.global_step != stop
            or cursor["rollouts"] != stop * GROUP
        ):
            raise RuntimeError(f"Incomplete optimizer steps: {cursor}")
        if arm and not formal:
            receipt.update(
                experiment=edit_ab.summarize(con, arm),
                random_seed=edit_ab.RANDOM_SEED,
                lora_seed=3407,
                natural_eos=True,
            )
        snapshot(con, run / (mode + ".zip"))
    if formal:
        formal_store.pack_checkpoint(run / "trainer" / f"checkpoint-{stop}", run / (mode + ".zip"),
                                     run / f"step-{stop}.zip", stop)
        receipt.update(base_revision=revision, optimizer_horizon=100, random_seed=edit_ab.RANDOM_SEED,
                       lora_seed=3407, natural_eos=True, resumed_from_sha256=(
                           formal_store.digest(resume_archive) if resume_archive else None))
    receipt.update(
        optimizer_steps=trainer.state.global_step,
        rollouts=cursor["rollouts"],
        max_sequence_tokens_observed=longest_sequence,
        max_prompt_tokens=max(r["prompt_tokens"] for r in rows),
        max_completion_tokens=COMPLETION,
        max_completion_tokens_observed=longest_completion,
        steps_with_reward_spread=steps_with_reward_spread,
        torch_max_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
        torch_max_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 1),
        train_sec=round(train_seconds, 3),
        sandbox_sec=round(groups_timed, 3),
    )
    receipt["case_status"] = "not_requested" if calibration else "no_verified_candidate"
    if mode == edit_ab.SR24 or formal:
        receipt["case_status"] = "pending_cpu_review"
    if candidate:
        case = export_case(
            work / "train",
            candidate["seed"],
            candidate["verified_diff"] if arm else candidate["completion"],
            runtime=work / "wasi",
            tools=work / "export-tools",
            out=run / "case",
        )
        if case["rci_exit"] != 0 or len(case["cases"]) != 3 or case["source_count"] != 1:
            raise RuntimeError("Invalid Factory/RunCase receipt")
        receipt.update(case_status="verified", rci_exit=0, source_count=1)
    (run / "worker.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["mock-preflight", "ab-preflight", "sr-preflight", *RUN_STEPS], required=True
    )
    args = parser.parse_args()
    work = os.getenv("FI_WORK_DIR")
    if args.mode == "mock-preflight":
        result = mock_preflight(Path(work) if work else None)
    elif args.mode == "ab-preflight":
        result = ab_preflight(Path(work or "/content/work_fi_stage3a"))
    elif args.mode == "sr-preflight":
        result = ab_preflight(Path(work or "/content/work_fi_stage3b"), single_sr=True)
    else:
        default = "/content/work_fi_stage3a" if args.mode in edit_ab.ARMS else "/content/work_fi"
        if args.mode == edit_ab.SR24:
            default = "/content/work_fi_stage3b"
        result = run_gpu(args.mode, Path(work or default))
    print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
