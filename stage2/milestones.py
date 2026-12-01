"""Immutable Stage 3C milestone records. Only the trusted host accesses this directory."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import uuid

from . import formal_store as store
from .sandbox import TRAIN_REVISION

PHASES = {"base": "base.zip", "first": "step-50.zip", "second": "step-100.zip", "lora": "lora.zip"}
HEX = re.compile(r"[0-9a-f]{64}")


class VerificationDirectory(tempfile.TemporaryDirectory):
    def cleanup(self):
        deadline = time.monotonic() + 2
        while True:
            try:
                return super().cleanup()
            except OSError as error:
                # On Windows, a just-unlinked file can briefly keep its parent nonempty.
                if getattr(error, "winerror", None) != 145 or time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def record_id(record):
    return hashlib.sha256(encoded(record)).hexdigest()


def archive_path(path):
    """Content-addressed Drive paths also work on Windows hosts using the default MAX_PATH."""
    absolute = os.path.abspath(path)
    if os.name == "nt" and not absolute.startswith("\\\\?\\"):
        absolute = "\\\\?\\UNC\\" + absolute[2:] if absolute.startswith("\\\\") else "\\\\?\\" + absolute
    return Path(absolute)


def is_worker_file(path):
    path = path.absolute()
    if not path.is_file():
        return False
    if os.name == "nt":
        # An 8.3 TEMP alias can expand even when every component is a regular path.
        return ".." not in path.parts and not any(
            part.lstat().st_reparse_tag for part in (path, *path.parents)
        )
    return path.resolve() == path


def write_closed(path, *, source=None, data=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".", suffix=".part", delete=False) as out:
        staged = Path(out.name)
        try:
            if source is not None:
                with source.open("rb") as src:
                    shutil.copyfileobj(src, out, 1024 * 1024)
            else:
                out.write(data)
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            out.close()
            staged.unlink(missing_ok=True)
            raise
    try:
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def inspect_phase(role, path):
    """The Colab supervisor delegates SQLite and checkpoint inspection to a restricted process."""
    with VerificationDirectory() as temp:
        restored = Path(temp) / "restored"
        if role in ("first", "second"):
            store.unpack_checkpoint(path, restored, 50 if role == "first" else 100, tensors=False)
        else:
            _, cursor = store.restore(path, restored)
            if cursor["integrity"] != "ok" or cursor["steps"] != {role: 16} or cursor["rollouts"] != 64:
                raise ValueError(f"Restored {role} SQLite integrity or sample count differs")


class Archive:
    def __init__(self, path, commit, mount=None):
        self.path = archive_path(path)
        self.commit = commit
        self.mount = mount
        self.identity = {"format": 2, "commit": commit, "run": self.path.name, "dataset": TRAIN_REVISION}
        self.online()
        if (
            not re.fullmatch(r"[0-9a-f]{40}", commit)
            or self.path.parent.name != commit
            or json.loads((self.path / "run.json").read_bytes()) != self.identity
        ):
            raise ValueError("Drive run identity or frozen commit mismatch")

    def online(self):
        if self.mount is not None and not (self.mount.is_mount() and (self.mount / "MyDrive").is_dir()):
            raise OSError("The original Drive mount is unavailable; remote progress was not committed")

    @classmethod
    def select(cls, root, commit, *, fresh=False, mount=None):
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError("A full frozen Git SHA is required")
        if mount is not None and not (mount.is_mount() and (mount / "MyDrive").is_dir()):
            raise OSError("Google Drive must be mounted before creating a run")
        namespace = archive_path(root) / commit
        namespace.mkdir(parents=True, exist_ok=True)
        existing = sorted(p for p in namespace.glob("run-*") if (p / "run.json").is_file())
        if existing and not fresh:
            return cls(existing[-1], commit, mount)
        tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        path = namespace / ("run-" + tag + "-" + uuid.uuid4().hex[:10])
        path.mkdir()
        write_closed(
            path / "run.json",
            data=encoded({"format": 2, "commit": commit, "run": path.name, "dataset": TRAIN_REVISION}),
        )
        return cls(path, commit, mount)

    def entry(self, key):
        self.online()
        if not re.fullmatch(r"(base|first|second|lora|receipts|cases|summary|batch-[0-9a-f]{64})", key):
            raise ValueError("Invalid milestone name")
        entries = list((self.path / "commits").glob(key + "-*.json"))
        if not entries:
            return None
        if len(entries) != 1:
            raise ValueError(f"Conflicting committed records for {key}; refusing to mix sessions")
        path = entries[0]
        record = json.loads(path.read_bytes())
        if (
            path.name != key + "-" + record_id(record) + ".json"
            or record["identity"] != self.identity
            or record["key"] != key
            or not HEX.fullmatch(record["sha256"])
        ):
            raise ValueError(f"Corrupt or unrelated Drive commit marker for {key}")
        return record

    def ensure(self, key, parent, target, create, verify=None):
        """Publish after a full separate readback. On a fresh VM, only a committed record can skip work."""
        target = Path(target).absolute()
        target.parent.mkdir(parents=True, exist_ok=True)
        entry = self.entry(key)
        cached = entry is not None
        if cached:
            if (entry["parent"], entry["filename"]) != (parent, target.name):
                raise ValueError(f"Unrelated predecessor or payload for {key}")
        else:
            meta = create(target)
            for file in (target, store.side(target)):
                if not is_worker_file(file):
                    raise ValueError("Worker output must be a regular file")
            h = store.digest(target)
            if store.sha(target) != h:
                raise ValueError(f"Local {key} payload checksum mismatch")
            entry = {
                "identity": self.identity,
                "key": key,
                "parent": parent,
                "filename": target.name,
                "sha256": h,
                "meta": meta,
            }
        digest = entry["sha256"]
        remote = self.path / "objects" / digest / target.name
        marker = self.path / "commits" / (key + "-" + record_id(entry) + ".json")
        self.online()
        if not cached:
            if not remote.is_file() or store.sha(remote) != digest:
                write_closed(remote, source=target)
            write_closed(store.side(remote), data=(digest + "  " + target.name + "\n").encode("ascii"))
        if store.digest(remote) != digest:
            raise ValueError(f"Drive sidecar differs for {key}")
        # Read back into a fresh local file even on the publishing VM.
        with VerificationDirectory(dir=target.parent) as tmp:
            local = Path(tmp) / target.name
            write_closed(local, source=remote)
            if store.sha(local) != digest:
                raise ValueError(f"Drive payload SHA-256 mismatch for {key}")
            local.replace(target)
        target.chmod(0o644)
        store.side(target).write_text(digest + "  " + target.name + "\n", encoding="ascii")
        if verify:
            verify(entry["meta"], target)
        self.online()
        if not cached:
            write_closed(marker, data=encoded(entry))
        if self.entry(key) != entry:
            raise ValueError(f"Commit readback differs for {key}")
        print(f"Drive verified {key} {digest}", flush=True)
        return entry

    def phase(self, role, raw, create, inspect=None):
        roles = list(PHASES)
        i = roles.index(role)
        previous = self.entry(roles[i - 1]) if i else None
        if i and previous is None:
            raise ValueError(f"Missing preceding milestone for {role}")

        def check(r, target):
            if not (
                r["role"] == role
                and r["status"] == "completed"
                and r["within_40gb_budget"] is True
                and 0 < r["whole_gpu_peak_mib"] <= 40960
                and r["device_sample_interval_ms"] == 200
                and r["device_samples"] > 0
                and r["frozen_revision"] == TRAIN_REVISION
            ):
                raise ValueError(f"Invalid {role} measurement")
            if previous and r["gpu_name"] != previous["meta"]["gpu_name"]:
                raise ValueError("The GPU model differs from the previous milestone")
            expected = {"base": 64, "first": 200, "second": 400, "lora": 64}[role]
            if r["rollouts"] != expected:
                raise ValueError(f"Incomplete {role} rollout count")
            if role in ("first", "second") and r["optimizer_steps"] != expected // 4:
                raise ValueError("Incorrect optimizer checkpoint")
            if role == "second" and (
                r["resumed_from_sha256"] != previous["sha256"]
                or r["generation_backend"] != previous["meta"]["generation_backend"]
            ):
                raise ValueError("Training resumed with a different checkpoint or backend")
            if role == "lora" and (
                r["input_checkpoint_sha256"] != previous["sha256"]
                or r["generation_backend"] != self.entry("base")["meta"]["generation_backend"]
            ):
                raise ValueError("LoRA evaluation checkpoint or paired backend differs")
            (inspect or inspect_phase)(role, target)

        return self.ensure(
            role, record_id(previous) if previous else None, raw / PHASES[role], create, check
        )

    def seal(self, raw):
        records = {k: self.entry(k) for k in PHASES}
        if not all(records.values()):
            raise ValueError("Four committed GPU milestones are required")

        def make(_):
            store.seal_raw(raw, {k: v["meta"] for k, v in records.items()}, self.commit)
            return {"roles": list(PHASES)}

        return self.ensure("receipts", record_id(records["lora"]), raw / "receipts.zip", make)
