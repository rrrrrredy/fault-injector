"""Trusted Stage 3C supervision. All GPU imports are confined to user-started Colab children."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile

from . import colab_grpo as grpo, edit_ab, formal_report as report, formal_store as store, sandbox
from .state_store import open_state, record_step, snapshot

ROOT = grpo.ROOT
WORKER_UID = 65534


def private_dir(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink() or path.stat().st_uid != os.geteuid():
        raise PermissionError("Private directory must be owned by the archive supervisor")
    path.chmod(0o700)
    return path


def require_denied(path):
    try:
        with path.open("rb") as f:
            f.read(1)
    except PermissionError:
        return
    raise PermissionError(f"Worker could read the supervisor's private marker: {path}")


def restricted_command(home, argv):
    """Drop real/effective/saved IDs and extra groups, disallow regaining privilege, start with a clean env."""
    env = {
        k: os.environ[k]
        for k in (
            "PATH",
            "LD_LIBRARY_PATH",
            "CUDA_VISIBLE_DEVICES",
            "CUDA_HOME",
            "NVIDIA_VISIBLE_DEVICES",
            "NVIDIA_DRIVER_CAPABILITIES",
        )
        if k in os.environ
    }
    env.update(
        HOME=str(home),
        PYTHONPATH=str(ROOT),
        LANG="C.UTF-8",
        HF_HOME=str(home / "hf"),
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        WANDB_MODE="disabled",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        XDG_CACHE_HOME=str(home / "cache"),
    )
    return [
        "setpriv",
        "--no-new-privs",
        "--reuid",
        str(WORKER_UID),
        "--regid",
        str(WORKER_UID),
        "--clear-groups",
        "env",
        "-i",
        *(k + "=" + v for k, v in env.items()),
        *map(str, argv),
    ]


def worker_folder(path):
    path.mkdir(parents=True, exist_ok=True)
    os.chown(path, WORKER_UID, WORKER_UID)
    path.chmod(0o700)
    return path


def setup(work):
    """Run from a fresh detached checkout and an empty local Colab work directory."""
    from .colab_assets import prepare

    if sys.platform != "linux" or os.geteuid() != 0 or not shutil.which("setpriv"):
        raise RuntimeError("Stage 3C requires Colab Linux with a root supervisor and util-linux setpriv")
    sandbox.guard_mounts()
    ROOT.chmod(0o755)
    work.chmod(0o755)
    vault = private_dir(work / "private")
    (vault / "marker").write_text("supervisor only", encoding="ascii")
    drive_dir = private_dir(work / "drive-private")
    (drive_dir / "marker").write_text("supervisor only", encoding="ascii")
    home = worker_folder(work / "worker-home")
    python = prepare(work)
    subprocess.run([python, "-m", "stage2.formal", "prepare-eval", str(work)], check=True, cwd=ROOT)
    # The runtime clone contains the release's held-out tests and the corresponding Git objects.
    # The optimizer needs neither. Its read-only actor/grader input is work/train.
    (ROOT / "stage1").chmod(0o700)
    (ROOT / ".git").chmod(0o700)
    (ROOT / "stage2/test_formal.py").chmod(0o600)
    probe = ["-m", "stage2.formal", "worker-probe", str(work)]
    subprocess.run(restricted_command(home, [python, *probe]), cwd=home, check=True)
    return python


def prepare_eval(work):
    from .check import prepare_train

    grpo.mock_preflight(work)
    from huggingface_hub import snapshot_download

    ev = work / "private/eval_unseen"
    prepare_train(ev, split="eval_unseen")
    with sandbox.Pool(ev, split="eval_unseen", runtime=work / "wasi", workers=1) as pool:
        for seed in pool.seeds.values():
            for node in seed.nodes:
                r = pool.baseline(seed.key, nodes=[node])
                if r["status"] != "pass" or r["pytest_exit"] != 0:
                    raise ValueError(f"Unhealthy unseen control {seed.key}: {node}, {r}")
                print("Healthy eval_unseen", seed.key, node, flush=True)
    model, rev = grpo.MODELS["calibrate-14b"]
    model_dir = work / "model" / model.rsplit("/", 1)[-1]
    snapshot_download(model, revision=rev, token=False, local_dir=model_dir)
    # Only grant the optimizer read access to the public, pinned model files.
    for folder, dirs, files in os.walk(model_dir):
        if ".cache" in dirs:
            dirs.remove(".cache")
        Path(folder).chmod(0o755)
        for name in files:
            (Path(folder) / name).chmod(0o444)
    runtime = work / "colab-runtime.json"
    config = json.loads(runtime.read_bytes())
    config["weights"] = str(model_dir)
    runtime.write_text(json.dumps(config), encoding="utf-8")


def gpu_eval(work, run, role):
    import torch
    from unsloth import FastLanguageModel
    from transformers import GenerationConfig, set_seed

    device = grpo.gpu_inventory()
    grpo.check_native_torch(torch, device)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, grpo.GPU_BUDGET_MIB * 2**20 / torch.cuda.get_device_properties(0).total_memory), 0
    )
    conf = json.loads((work / "colab-runtime.json").read_bytes())
    if str(torch.__version__) != conf["torch"]:
        raise RuntimeError("CUDA stack differs from installed/inventoried runtime")
    ev = work / "private/eval_unseen"
    model, tokenizer = grpo.load_base(FastLanguageModel, conf["weights"], torch, False, 0.58)
    adapter_hash = None
    if role == "lora":
        from peft import PeftModel

        archive = work / "private/raw/step-100.zip"
        cp, _ = store.unpack_checkpoint(archive, run / "persisted", 100)
        adapter_hash = store.digest(archive)
        model = PeftModel.from_pretrained(model, str(cp), is_trainable=False)
    FastLanguageModel.for_inference(model)
    model.eval()
    prompts = grpo.make_prompts(
        tokenizer,
        grpo.actor_rows(ev / "actor.zip", arm=edit_ab.SR24, split="eval_unseen"),
        calibration=False,
        system=edit_ab.SYSTEM,
    )
    eos = model.generation_config.eos_token_id or tokenizer.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else list(eos)
    params = GenerationConfig(
        **report.SAMPLING,
        eos_token_id=eos_ids,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0],
    )
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    with (
        open_state(run / "state.sqlite") as con,
        sandbox.Pool(ev, split="eval_unseen", runtime=work / "wasi") as pool,
        torch.inference_mode(),
    ):
        for step in range(1, 17):
            row = prompts[(step - 1) % 2]
            seed = row["seed_id"]
            meta = report.pair_metadata(step, seed, row["prompt"])
            set_seed(meta["pair_seed"])
            encoded = tokenizer(row["prompt"], return_tensors="pt")
            ids = encoded.input_ids.to(model.device).repeat(4, 1)
            if ids.shape[1] != row["prompt_tokens"] or ids.shape[1] + grpo.COMPLETION > grpo.MAX_LENGTH:
                raise ValueError("Paired inference token budget mismatch")
            output = model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=params
            )
            samples = []
            for seq in output[:, ids.shape[1] :].tolist():
                end = next((n + 1 for n, t in enumerate(seq) if t in eos_ids), len(seq))
                samples.append(seq[:end])
            texts = tokenizer.batch_decode(samples, skip_special_tokens=True)
            group = grpo.score_group(
                pool, [seed] * 4, texts, samples, [ids.shape[1]] * 4, arm=edit_ab.SR24, eos_ids=eos_ids
            )
            record_step(con, role, step, group, metadata=meta)
            print(f"{role} {step}/16 {seed}", flush=True)
        snapshot(con, run / (role + ".zip"))
    result = dict(
        generation_backend="transformers",
        input_checkpoint_sha256=adapter_hash,
        natural_eos=True,
        elapsed_seconds=time.monotonic() - started,
        rollouts=64,
        base_revision=grpo.MODELS["calibrate-14b"][1],
        torch_max_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        torch_max_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
    )
    (run / "worker.json").write_text(json.dumps(result), encoding="utf-8")


def local_copy(path, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    try:
        os.link(path, target)
    except OSError:
        shutil.copyfile(path, target)
    os.chown(target, 0, 0)
    target.chmod(0o444)
    shutil.copyfile(store.side(path), store.side(target))


def phase(work, role):
    sandbox.guard_mounts()
    v = work / "private"
    raw = v / "raw"
    raw.mkdir(exist_ok=True)
    marker = v / (role + "-receipt.json")
    name = {"base": "base.zip", "first": "step-50.zip", "second": "step-100.zip", "lora": "lora.zip"}[
        role
    ]

    def seal():
        records = {
            r: json.loads((v / (r + "-receipt.json")).read_bytes())
            for r in ("base", "first", "second", "lora")
        }
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        store.seal_raw(raw, records, commit)

    if marker.exists() and json.loads(marker.read_bytes())["status"] == "completed":
        expected = json.loads(marker.read_bytes())["archive_sha256"]
        if store.digest(raw / name) != expected or store.sha(raw / name) != expected:
            raise ValueError(f"Completed {role} evidence changed")
        if role == "first":
            local_copy(raw / name, work / "handoff" / name)
        if role == "lora":
            seal()
        print(f"Reusing verified local {role} result", flush=True)
        return
    before = {"base": None, "first": "base", "second": "first", "lora": "second"}[role]
    if before and json.loads((v / (before + "-receipt.json")).read_bytes())["status"] != "completed":
        raise ValueError(f"Missing completed {before} phase")
    train = role in ("first", "second")
    folder = Path(tempfile.mkdtemp(prefix=role + "-", dir=work if train else v))
    if train:
        worker_folder(folder)
    cmd = [sys.executable, "-m", "stage2.formal", "worker-" + role, str(work), str(folder)]
    if train:
        cmd = restricted_command(work / "worker-home", cmd)
    params = {
        "gpu_name": None,
        **grpo.gpu_inventory(),
        "role": role,
        "frozen_revision": sandbox.TRAIN_REVISION,
    }
    meter = [
        "nvidia-smi",
        "-i",
        "0",
        "--query-gpu=memory.used",
        "--format=csv,noheader,nounits",
        "--loop-ms=200",
    ]
    status = folder / "supervisor.json"
    receipt = grpo.metered_worker(cmd, meter, status, folder / "worker.json", params)
    if train:
        n = 50 if role == "first" else 100
        name = f"step-{n}.zip"
        if receipt["optimizer_steps"] != n or receipt["rollouts"] != n * 4:
            raise ValueError("Incomplete GRPO phase")
        if role == "second" and receipt["resumed_from_sha256"] != store.digest(raw / "step-50.zip"):
            raise ValueError("Step 51 did not restore the published local Step 50")
    else:
        name = role + ".zip"
        if role == "lora" and receipt["input_checkpoint_sha256"] != store.digest(raw / "step-100.zip"):
            raise ValueError("Evaluation did not reload the fixed Step-100 checkpoint")
    local_copy(folder / name, raw / name)
    if role == "first":
        local_copy(raw / name, work / "handoff" / name)
    receipt["archive_sha256"] = store.digest(raw / name)
    staged = marker.with_suffix(".part")
    staged.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    staged.replace(marker)
    if role == "lora":
        seal()
    print(role, "completed", receipt["whole_gpu_peak_mib"], "MiB", store.digest(raw / name), flush=True)


def finish(work, destination):
    """Called by the credentialed kernel after its only Drive mount."""
    private = work / "drive-private"
    if private.stat().st_mode & 0o077 or private.stat().st_uid != 0:
        raise PermissionError("Drive mount must have a private, root-owned parent")
    dest = destination.resolve()
    if not dest.is_relative_to((private / "mount/MyDrive/fault_injector_2026/stage3c").resolve()):
        raise ValueError("Unexpected Stage 3C archive destination")
    raw = work / "private/raw"
    with tempfile.TemporaryDirectory(dir=work, prefix="final-") as name:
        local = Path(name)
        local.chmod(0o755)
        copies = local / "raw"
        store.transfer(store.RAW, raw, dest, copies)
        dbs = store.open_raw(copies, local / "dbs")
        print("Phase 1 verified on Drive. Raw SQLite and both resumable checkpoints:", dest, flush=True)
        inputs = local / "input"
        inputs.mkdir()
        shutil.copytree(work / "private/eval_unseen", inputs / "eval_unseen")
        (inputs / "databases.json").write_text(
            json.dumps({k: str(v) for k, v in dbs.items()}), encoding="utf-8"
        )
        review = worker_folder(local / "review")
        py = work / "venv/bin/python"

        def command(action):
            cmd = [py, "-m", "stage2.formal", action, work, local]
            subprocess.run(restricted_command(work / "worker-home", cmd), cwd=review, check=True)

        command("export")
        store.transfer(("cases.zip",), review, dest, copies)
        # The final report reads only bytes that were copied back from Drive. Protect raw phase ordering.
        store.check_remote(store.RAW, raw, dest)
        command("readback")
        with ZipFile(review / "summary.zip") as z:
            result = json.loads(z.read("summary.json"))
        store.transfer(("summary.zip",), review, dest, copies)
        report.print_tables(result)
        print("Drive archive", dest, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action")
    parser.add_argument("work", type=Path)
    parser.add_argument("folder", nargs="?", type=Path)
    a = parser.parse_args()
    work = a.work.resolve()
    folder = a.folder
    if a.action == "prepare-eval":
        prepare_eval(work)
    elif a.action == "worker-probe":
        require_denied(work / "private/marker")
        require_denied(work / "drive-private/marker")
        settings = json.loads((work / "colab-runtime.json").read_bytes())
        weights = Path(settings["weights"])
        for file in [weights / "config.json", *weights.glob("*.safetensors")]:
            with file.open("rb") as src:
                if not src.read(1):
                    raise ValueError(f"Empty model file {file.name}")
        from .check import difference
        from .rewards import export_case

        seed = sandbox.load_train(work / "train")["time"]
        diff = difference(seed, '("mins", 60),', '("mins", 61),')
        with tempfile.TemporaryDirectory() as temp:
            proof = export_case(
                work / "train",
                "time",
                diff,
                runtime=work / "wasi",
                tools=work / "export-tools",
                out=temp,
            )
        if proof["rci_exit"] != 0:
            raise ValueError("Restricted export preflight failed")
        import torch

        grpo.check_native_torch(torch, grpo.gpu_inventory())
    elif a.action in ("base", "first", "second", "lora"):
        phase(work, a.action)
    elif a.action.startswith("worker-"):
        role = a.action.removeprefix("worker-")
        os.chdir(folder)
        if role in ("first", "second"):
            require_denied(work / "private/marker")
            grpo.train_worker(
                "sr-100",
                folder,
                end_step=50 if role == "first" else 100,
                resume_archive=work / "handoff/step-50.zip" if role == "second" else None,
            )
        elif role in ("base", "lora"):
            gpu_eval(work, folder, role)
        else:
            raise ValueError(role)
    elif a.action in ("export", "readback"):
        require_denied(work / "drive-private/marker")
        require_denied(work / "drive-private/mount/MyDrive")
        sandbox.guard_mounts([work / "drive-private/mount"])
        dbs = {k: Path(v) for k, v in json.loads((folder / "input/databases.json").read_bytes()).items()}
        review = folder / "review"
        if a.action == "export":
            report.export_all(
                dbs,
                {"train": work / "train", "eval_unseen": folder / "input/eval_unseen"},
                work / "wasi",
                work / "export-tools",
                review,
            )
        else:
            result = report.readback(dbs, folder / "raw/cases.zip")
            with ZipFile(review / "summary.zip", "w") as z:
                z.writestr("summary.json", json.dumps(result, indent=2))
            store.sign(review / "summary.zip")
    else:
        raise ValueError(a.action)


if __name__ == "__main__":
    main()
