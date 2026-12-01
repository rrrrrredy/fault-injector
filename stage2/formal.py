"""Trusted Stage 3C supervision. All GPU imports are confined to user-started Colab children."""

import argparse
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile

from . import colab_grpo as grpo, edit_ab, formal_report as report, formal_store as store, sandbox
from .milestones import Archive, PHASES, inspect_phase, record_id, write_closed
from .state_store import open_state, record_step, snapshot

ROOT = grpo.ROOT
TRAIN_UID, EVAL_UID = 65534, 65533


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


def restricted_command(home, argv, *, uid):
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
        USER="fi-train" if uid == TRAIN_UID else "fi-evaluation",
        LOGNAME="fi-train" if uid == TRAIN_UID else "fi-evaluation",
        TMPDIR=str(home),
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
        str(uid),
        "--regid",
        str(uid),
        "--clear-groups",
        "env",
        "-i",
        *(k + "=" + v for k, v in env.items()),
        *map(str, argv),
    ]


def worker_folder(path, uid):
    path.mkdir(parents=True, exist_ok=True)
    os.chown(path, uid, uid)
    path.chmod(0o700)
    return path


def worker_guard(work, role):
    uid = TRAIN_UID if role == "train" else EVAL_UID
    if os.geteuid() != uid or os.getegid() != uid or os.getgroups():
        raise PermissionError(f"Incorrect {role} process identity")
    drive = work.parent / "drive-private"
    require_denied(drive / "marker")
    require_denied(drive / "mount/MyDrive")
    require_denied(work / "private/marker")
    sandbox.guard_mounts([drive / "mount"])
    if role == "train":
        require_denied(work / "evaluation/marker")


def protected_evaluation(work):
    folder = work / "evaluation"
    folder.mkdir(exist_ok=True)
    os.chown(folder, 0, EVAL_UID)
    folder.chmod(0o750)
    (folder / "marker").write_text("evaluation only", encoding="ascii")
    return folder


def setup(work, commit, fresh=False):
    """The release cell has already authenticated the single private mount."""
    from .colab_assets import prepare_assets

    if sys.platform != "linux" or os.geteuid() != 0 or not shutil.which("setpriv"):
        raise RuntimeError("Colab Linux requires a root archive supervisor and util-linux setpriv")
    drive = work.parent / "drive-private"
    if drive.is_symlink() or drive.stat().st_uid != 0 or drive.stat().st_mode & 0o077:
        raise PermissionError("Unsafe Drive parent")
    mount = drive / "mount"
    archive = Archive.select(
        mount / "MyDrive/fault_injector_2026/stage3c", commit, fresh=fresh, mount=mount
    )
    print(f"Connected Drive run {archive.path}, frozen {commit}", flush=True)
    ROOT.chmod(0o755)
    work.chmod(0o755)
    vault = private_dir(work / "private")
    (vault / "marker").write_text("supervisor only", encoding="ascii")
    (vault / "binding.json").write_text(
        json.dumps({"run": str(archive.path), "commit": commit}), encoding="utf-8"
    )
    (work / "release.txt").write_text(commit, encoding="ascii")
    protected_evaluation(work)
    (ROOT / "stage1").chmod(0o700)
    (ROOT / ".git").chmod(0o700)
    for fixture in (ROOT / "stage2").glob("test_*.py"):
        fixture.chmod(0o600)
    for role, uid in (("train", TRAIN_UID), ("evaluation", EVAL_UID)):
        home = worker_folder(work / (role + "-home"), uid)
        subprocess.run(
            restricted_command(
                home, [sys.executable, "-m", "stage2.formal", "guard-" + role, work], uid=uid
            ),
            cwd=home,
            check=True,
        )
    # A local FUSE directory alone is not evidence that checkpoint publication works.
    with tempfile.TemporaryDirectory(dir=vault) as tmp:
        canary = Path(tmp) / "probe"
        token = os.urandom(32)
        write_closed(archive.path / ".io-probe", data=token)
        write_closed(canary, source=archive.path / ".io-probe")
        if canary.read_bytes() != token:
            raise OSError("Drive write/read startup probe failed")
    gpu_needed = archive.entry("lora") is None
    if gpu_needed and archive.entry("base") is not None:
        expected = archive.entry("base")["meta"]["gpu_name"]
        actual = grpo.gpu_inventory()["gpu_name"]
        if actual != expected:
            raise ValueError(f"This paired run requires {expected}; allocated {actual}")
    python = prepare_assets(work, gpu=gpu_needed)
    subprocess.run([python, "-m", "stage2.formal", "prepare-data", work], check=True, cwd=ROOT)
    if gpu_needed:
        subprocess.run([python, "-m", "stage2.formal", "prepare-weights", work], check=True, cwd=ROOT)
    for role, uid in (("train", TRAIN_UID), ("evaluation", EVAL_UID)):
        home = work / (role + "-home")
        subprocess.run(
            restricted_command(home, [python, "-m", "stage2.formal", "probe-" + role, work], uid=uid),
            cwd=home,
            check=True,
        )
    print(
        "Ready. Drive authorized; train and evaluation identities both denied private Drive access.",
        flush=True,
    )
    return python


def prepare_weights(work):
    from huggingface_hub import snapshot_download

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
    ev = work / "evaluation/eval_unseen"
    model, tokenizer = grpo.load_base(FastLanguageModel, conf["weights"], torch, False, 0.58)
    adapter_hash = None
    if role == "lora":
        from peft import PeftModel

        archive = work / "evaluation/step-100.zip"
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
        torch=conf["torch"],
        cuda=conf["cuda"],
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
    # The producing process has exited. Only transport a regular file at the specified path.
    if path.resolve() != path or not path.is_file() or store.side(path).resolve() != store.side(path):
        raise ValueError("Unexpected archive or checksum path from worker")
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


def binding(work):
    b = json.loads((work / "private/binding.json").read_bytes())
    return Archive(Path(b["run"]), b["commit"], work.parent / "drive-private/mount")


def phase(work, role):
    arc = binding(work)
    raw = work / "private/raw"
    raw.mkdir(exist_ok=True)
    name = PHASES[role]
    previous = list(PHASES).index(role)
    parent = record_id(arc.entry(list(PHASES)[previous - 1])) if previous else None
    local_receipt = work / "private" / (role + "-local.json")

    def compute(target):
        if local_receipt.is_file() and target.is_file():
            old = json.loads(local_receipt.read_bytes())
            if old["parent"] == parent and old["digest"] == store.sha(target) == store.digest(target):
                return old["receipt"]
        train = role in ("first", "second")
        uid = TRAIN_UID if train else EVAL_UID
        person = "train" if train else "evaluation"
        folder = worker_folder(Path(tempfile.mkdtemp(prefix=role + "-", dir=work)), uid)
        inventory = grpo.gpu_inventory()
        if previous and inventory["gpu_name"] != arc.entry("base")["meta"]["gpu_name"]:
            raise ValueError("Resume on the original GPU model for this paired experiment")
        if role in ("second", "lora"):
            config = json.loads((work / "colab-runtime.json").read_bytes())
            prior = arc.entry("first" if train else "base")["meta"]
            keys = ("torch", "cuda", "generation_backend") if train else ("torch", "cuda")
            if any(config[k] != prior[k] for k in keys):
                raise ValueError(
                    "The resumed CUDA/Torch or generation stack differs from its paired predecessor"
                )
        cmd = restricted_command(
            work / (person + "-home"),
            [sys.executable, "-m", "stage2.formal", "worker-" + role, work, folder],
            uid=uid,
        )
        meter = [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
            "--loop-ms=200",
        ]
        receipt = grpo.metered_worker(
            cmd,
            meter,
            folder / "supervisor.json",
            folder / "worker.json",
            {**inventory, "role": role, "frozen_revision": sandbox.TRAIN_REVISION},
        )
        local_copy(folder / name, target)
        local_receipt.write_text(
            json.dumps({"parent": parent, "digest": store.digest(target), "receipt": receipt}),
            encoding="utf-8",
        )
        return receipt

    cached = arc.entry(role) is not None

    def inspect(label, target):
        with tempfile.TemporaryDirectory(dir=work / "evaluation") as temp:
            folder = worker_folder(Path(temp), EVAL_UID)
            local_copy(target, folder / target.name)
            cmd = [sys.executable, "-m", "stage2.formal", "inspect-" + label, work, folder]
            subprocess.run(
                restricted_command(work / "evaluation-home", cmd, uid=EVAL_UID), cwd=folder, check=True
            )

    entry = arc.phase(role, raw, compute, inspect)
    if role == "first":
        local_copy(raw / name, work / "handoff" / name)
    if role == "second":
        local_copy(raw / name, work / "evaluation" / name)
    if role == "lora":
        arc.seal(raw)
    print(f"{role}: {'restored' if cached else 'published'} {entry['sha256']} on Drive", flush=True)


def finish_batches(arc, local, action, *, batch_size=10):
    """The host handles only opaque source IDs, signed ZIPs and aggregate results."""
    action("plan")
    plan = local / "plan.json"
    if plan.resolve() != plan.absolute() or not plan.is_file():
        raise ValueError("Invalid worker source inventory path")
    names = json.loads(plan.read_bytes())
    if names != sorted(set(names)) or any(
        not re.fullmatch(r"(train|eval_unseen)/[0-9a-f]{64}/", s) for s in names
    ):
        raise ValueError("Invalid Case source inventory")
    parent = record_id(arc.entry("receipts"))
    parts = []
    started = time.monotonic()
    for start in range(0, len(names), batch_size):
        ids = names[start : start + batch_size]
        batch = "batch-" + record_id(ids)
        parts.append(batch)
        (local / (batch + ".json")).write_text(json.dumps(ids), encoding="utf-8")

        def build(_, batch=batch, ids=ids):
            action("export", batch)
            return {"sources": ids}

        def verify(meta, _, batch=batch, ids=ids):
            if meta != {"sources": ids}:
                raise ValueError("Case batch source set mismatch")
            action("verify", batch)

        arc.ensure(batch, parent, local / (batch + ".zip"), build, verify)
        n = start + len(ids)
        elapsed = time.monotonic() - started
        print(
            f"Case sources committed {n}/{len(names)} | elapsed {elapsed:.1f}s | ETA {elapsed * (len(names) - n) / n:.1f}s",
            flush=True,
        )
    (local / "batches.json").write_text(json.dumps(parts), encoding="utf-8")

    def assemble(_):
        action("assemble")
        return {"batches": parts, "sources": len(names)}

    cases = arc.ensure("cases", parent, local / "cases.zip", assemble)
    if cases["meta"] != {"batches": parts, "sources": len(names)}:
        raise ValueError("Final Case archive differs from SQLite inventory")

    def summarize(_):
        action("summarize")
        return {"sources": len(names)}

    arc.ensure(
        "summary",
        record_id(cases),
        local / "summary.zip",
        summarize,
        lambda m, p: action("verify-summary"),
    )
    with ZipFile(local / "summary.zip") as z:
        return json.loads(z.read("summary.json"))


def finish(work):
    arc = binding(work)
    raw = work / "private/raw"
    if arc.entry("lora") is None:
        raise ValueError("Complete all four GPU milestones before Case export")
    arc.seal(raw)
    with tempfile.TemporaryDirectory(dir=work / "evaluation", prefix="review-") as name:
        review = worker_folder(Path(name), EVAL_UID)
        inputs = review / "raw"
        inputs.mkdir()
        for file in store.RAW:
            local_copy(raw / file, inputs / file)

        def action(kind, batch=None):
            args = [work / "venv/bin/python", "-m", "stage2.formal", "review-" + kind, work, review]
            if batch:
                args.append(batch)
            subprocess.run(
                restricted_command(work / "evaluation-home", args, uid=EVAL_UID), cwd=review, check=True
            )

        result = finish_batches(arc, review, action)
        report.print_tables(result)
        print("Stage 3C complete on Drive", arc.path, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action")
    parser.add_argument("work", type=Path)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("batch", nargs="?")
    a = parser.parse_args()
    work = a.work.resolve()
    kind = a.action
    if kind in PHASES:
        return phase(work, kind)
    if kind == "finish":
        return finish(work)
    if kind == "prepare-weights":
        return prepare_weights(work)
    if kind == "prepare-data":
        from .check import prepare_train

        return prepare_train(work / "evaluation/eval_unseen", split="eval_unseen")
    if kind.startswith("guard-"):
        return worker_guard(work, kind.removeprefix("guard-"))
    person = "train" if kind in ("worker-first", "worker-second", "probe-train") else "evaluation"
    worker_guard(work, person)
    if kind.startswith("inspect-"):
        role = kind.removeprefix("inspect-")
        return inspect_phase(role, a.folder / PHASES[role])
    if kind == "probe-train":
        grpo.mock_preflight(work, frozen_commit=(work / "release.txt").read_text().strip())
        if (work / "colab-runtime.json").is_file():
            import torch

            grpo.check_native_torch(torch, grpo.gpu_inventory())
        return
    if kind == "probe-evaluation":
        with sandbox.Pool(
            work / "evaluation/eval_unseen", split="eval_unseen", runtime=work / "wasi", workers=1
        ) as pool:
            for seed in pool.seeds.values():
                for node in seed.nodes:
                    r = pool.baseline(seed.key, nodes=[node])
                    if (r["status"], r["pytest_exit"]) != ("pass", 0):
                        raise ValueError(f"Unhealthy {seed.key}: {node}")
        from .check import difference
        from .rewards import export_case

        seed = sandbox.load_train(work / "train")["time"]
        with tempfile.TemporaryDirectory() as out:
            proof = export_case(
                work / "train",
                "time",
                difference(seed, '("mins", 60),', '("mins", 61),'),
                runtime=work / "wasi",
                tools=work / "export-tools",
                out=out,
            )
        if proof["rci_exit"] != 0:
            raise ValueError("Restricted Case preflight failed")
        return
    if kind.startswith("worker-"):
        role = kind.removeprefix("worker-")
        os.chdir(a.folder)
        if role in ("first", "second"):
            return grpo.train_worker(
                "sr-100",
                a.folder,
                end_step=50 if role == "first" else 100,
                resume_archive=work / "handoff/step-50.zip" if role == "second" else None,
            )
        if role in ("base", "lora"):
            return gpu_eval(work, a.folder, role)
    if kind.startswith("review-"):
        return report.review_action(
            kind.removeprefix("review-"),
            a.folder,
            a.folder / "raw",
            {"train": work / "train", "eval_unseen": work / "evaluation/eval_unseen"},
            work / "wasi",
            work / "export-tools",
            a.batch,
        )
    raise ValueError(kind)


if __name__ == "__main__":
    main()
