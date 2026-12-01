"""Stage 3C local checkpoints and trusted, byte-verified file transport."""

from contextlib import closing
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sqlite3
import tempfile
from zipfile import ZIP_STORED, ZipFile

from .edit_ab import SEEDS
from .sandbox import TRAIN_REVISION
from .state_store import restore, sha

REQUIRED = {
    "adapter_config.json",
    "adapter_model.safetensors",
    "optimizer.pt",
    "scheduler.pt",
    "trainer_state.json",
    "rng_state.pth",
}
RAW = ("base.zip", "step-50.zip", "step-100.zip", "lora.zip", "receipts.zip")


def side(path):
    return path.with_suffix(path.suffix + ".sha256")


def sign(path):
    side(path).write_text(sha(path) + "  " + path.name + "\n", encoding="ascii")


def digest(path):
    parts = side(path).read_text(encoding="ascii").split()
    if len(parts) != 2 or parts[1] != path.name or not re.fullmatch("[0-9a-f]{64}", parts[0]):
        raise ValueError(f"Invalid checksum for {path.name}")
    return parts[0]


def validate_checkpoint(files, state, step):
    if step not in (50, 100) or not REQUIRED <= set(files) or any(files[n] <= 0 for n in REQUIRED):
        raise ValueError("Incomplete PEFT/optimizer/scheduler/RNG checkpoint")
    if (state["global_step"], state["max_steps"]) != (step, 100):
        raise ValueError("Trainer/SQLite step or full LR horizon mismatch")


def pack_checkpoint(trainer, snap, archive, step):
    files = {p.relative_to(trainer).as_posix(): p for p in trainer.rglob("*") if p.is_file()}
    validate_checkpoint(
        {n: p.stat().st_size for n, p in files.items()},
        json.loads(files["trainer_state.json"].read_bytes()),
        step,
    )
    if sha(snap) != digest(snap):
        raise ValueError("Local SQLite snapshot digest mismatch")
    archive.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "step": step,
        "next_seed": SEEDS[step % len(SEEDS)],
        "rollouts": step * 4,
        "train_revision": TRAIN_REVISION,
        "sqlite_zip_sha256": sha(snap),
        "files": {n: sha(p) for n, p in files.items()},
    }
    with tempfile.TemporaryDirectory(dir=archive.parent) as name:
        staged = Path(name) / archive.name
        with ZipFile(staged, "w", ZIP_STORED, allowZip64=True) as z:
            for n, p in files.items():
                z.write(p, "trainer/" + n)
            z.write(snap, "state.zip")
            z.writestr("manifest.json", json.dumps(manifest, sort_keys=True))
        staged.replace(archive)
    sign(archive)


def unpack_checkpoint(archive, folder, step, *, tensors=True):
    """Check every tensor even in audit-only mode. Materialize the trainer only for resuming/loading."""
    if sha(archive) != digest(archive):
        raise ValueError("Checkpoint SHA-256 mismatch")
    folder.mkdir(parents=True, exist_ok=False)
    cp = folder / "trainer"
    state = folder / "state.zip"
    with ZipFile(archive) as z:
        manifest = json.loads(z.read("manifest.json"))
        files = manifest["files"]
        expected = {"trainer/" + n for n in files} | {"state.zip", "manifest.json"}
        if set(z.namelist()) != expected or len(expected) != len(z.namelist()):
            raise ValueError("Checkpoint member set mismatch")
        if (
            manifest["step"],
            manifest["rollouts"],
            manifest["next_seed"],
            manifest["train_revision"],
        ) != (step, 4 * step, SEEDS[step % 4], TRAIN_REVISION):
            raise ValueError("Checkpoint data cursor mismatch")
        validate_checkpoint(
            {n: z.getinfo("trainer/" + n).file_size for n in files},
            json.loads(z.read("trainer/trainer_state.json")),
            step,
        )
        for n, want in files.items():
            if (
                not n
                or "\\" in n
                or ":" in n
                or PurePosixPath(n).is_absolute()
                or ".." in PurePosixPath(n).parts
            ):
                raise ValueError("Invalid checkpoint member path")
            with z.open("trainer/" + n) as src:
                if tensors:
                    target = cp / n
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    got = sha(target)
                else:
                    got = hashlib.file_digest(src, "sha256").hexdigest()
            if got != want:
                raise ValueError(f"Checkpoint member digest mismatch: {n}")
        with z.open("state.zip") as src, state.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        side(state).write_text(manifest["sqlite_zip_sha256"] + "  state.zip\n", encoding="ascii")
    db, cursor = restore(state, folder / "sqlite")
    if cursor["steps"] != {"sr-100": step} or cursor["rollouts"] != step * 4:
        raise ValueError("SQLite/Trainer cursor mismatch")
    return cp, db


def seal_raw(raw, receipts, commit):
    if set(receipts) != {"base", "first", "second", "lora"} or not re.fullmatch(r"[a-f0-9]{40}", commit):
        raise ValueError("Missing formal run receipts or frozen commit")
    for name, r in receipts.items():
        if not (
            r["status"] == "completed"
            and r["within_40gb_budget"] is True
            and 0 < r["whole_gpu_peak_mib"] <= 40960
            and r["device_samples"] > 0
            and r["device_sample_interval_ms"] == 200
        ):
            raise ValueError(f"Missing passing whole-GPU receipt: {name}")
    if receipts["base"]["generation_backend"] != receipts["lora"]["generation_backend"]:
        raise ValueError("Paired generation backend mismatch")
    if len({r["gpu_name"] for r in receipts.values()}) != 1:
        raise ValueError("Device differs between phases")
    manifest = {
        "commit": commit,
        "dataset": TRAIN_REVISION,
        "runs": receipts,
        "files": {n: digest(raw / n) for n in RAW[:-1]},
    }
    with ZipFile(raw / "receipts.zip", "w") as z:
        z.writestr("run.json", json.dumps(manifest, indent=2))
    sign(raw / "receipts.zip")


def check_remote(names, source, remote):
    for name in names:
        expected = digest(source / name)
        if digest(remote / name) != expected or sha(remote / name) != expected:
            raise ValueError(f"Readback SHA-256 mismatch: {name}")


def transfer(names, source, remote, fresh):
    """A sidecar is published last. Read the remote bytes into a separate local directory."""
    for folder in (remote, fresh):
        folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        expected = digest(source / name)
        for target in (remote, fresh):
            original = source if target == remote else remote
            if digest(original / name) != expected:
                raise ValueError(f"Unrecognized {name} checksum on transfer")
            partial = target / (name + ".part")
            shutil.copyfile(original / name, partial)
            if sha(partial) != expected:
                raise ValueError(f"Transfer SHA-256 mismatch: {name}")
            partial.replace(target / name)
            shutil.copyfile(side(original / name), side(target / name))
        if digest(fresh / name) != expected:
            raise ValueError(f"Readback sidecar mismatch: {name}")


def open_raw(raw, folder):
    """Restore four snapshots, verify the entire checkpoint inventory and the first 50 DB steps."""
    with ZipFile(raw / "receipts.zip") as z:
        manifest = json.loads(z.read("run.json"))
    if sha(raw / "receipts.zip") != digest(raw / "receipts.zip") or manifest["files"] != {
        n: digest(raw / n) for n in RAW[:-1]
    }:
        raise ValueError("Raw run manifest mismatch")
    folder.mkdir(parents=True, exist_ok=True)
    for step in (50, 100):
        _, path = unpack_checkpoint(raw / f"step-{step}.zip", folder / str(step), step, tensors=False)
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as con:
        earlier = (folder / "50/sqlite/state.sqlite").as_uri() + "?mode=ro&immutable=1"
        con.execute("ATTACH DATABASE ? AS earlier", (earlier,))
        for table in ("steps", "rollouts"):
            if con.execute(
                f"SELECT * FROM earlier.{table} EXCEPT SELECT * FROM main.{table} WHERE step<=50 LIMIT 1"
            ).fetchone():
                raise ValueError("Training resumed from a different first half")
    dbs = {"sr-100": path}
    for name in ("base", "lora"):
        db, c = restore(raw / (name + ".zip"), folder / name)
        if c["steps"] != {name: 16} or c["rollouts"] != 64:
            raise ValueError(f"Incomplete {name} evaluation")
        dbs[name] = db
    return dbs
