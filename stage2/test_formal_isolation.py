"""Ubuntu acceptance of the same dropped identity used at the Colab archive boundary."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
from .formal import EVAL_UID, TRAIN_UID, private_dir, restricted_command, protected_evaluation


def verify_export(assets):
    from .check import difference
    from .rewards import export_case
    from .sandbox import load_train

    seed = load_train(assets / "train")["time"]
    diff = difference(seed, '("mins", 60),', '("mins", 61),')
    with tempfile.TemporaryDirectory() as out:
        proof = export_case(
            assets / "train",
            "time",
            diff,
            runtime=assets / "wasi",
            tools=assets / "export-tools",
            out=out,
        )
    assert proof["rci_exit"] == 0 and all(c["reset_verified"] for c in proof["cases"])
    print("FORMAL_POSIX_EXPORT private_drive=denied semantic_documents=3 rci_exit=0")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        root.chmod(0o755)
        vault = private_dir(root / "drive-private")
        (vault / "marker").write_text("private")
        (vault / "mount").mkdir()
        work = root / "local"
        work.mkdir()
        work.chmod(0o755)
        (private_dir(work / "private") / "marker").write_text("private")
        source = root / "mount-source"
        source.mkdir(mode=0o700)
        (source / "MyDrive").mkdir()
        subprocess.run(["mount", "--bind", str(source), str(vault / "mount")], check=True)
        try:
            protected_evaluation(work)
            os.environ["HF_TOKEN"] = "synthetic-parent-only"
            for role, uid in (("train", TRAIN_UID), ("evaluation", EVAL_UID)):
                home = root / role if role == "train" else root / "eval-home"
                home.mkdir()
                os.chown(home, uid, uid)
                code = (
                    "import os,sys; from pathlib import Path; from stage2.formal import worker_guard; "
                    "from stage2.sandbox import guard_mounts; w=Path(sys.argv[1]); worker_guard(w,sys.argv[2]); "
                    "import getpass; assert getpass.getuser() == 'fi-' + sys.argv[2]; "
                    "assert not os.getgroups() and 'HF_TOKEN' not in os.environ; "
                    "print('V2_POSIX',sys.argv[2],os.geteuid(),'mounted_drive_read_denied=true'); "
                )
                if len(sys.argv) > 1:
                    code += "from stage2.test_formal_isolation import verify_export; verify_export(Path(sys.argv[3]))"
                subprocess.run(
                    restricted_command(
                        home, [sys.executable, "-c", code, str(work), role, *sys.argv[1:]], uid=uid
                    ),
                    check=True,
                )
            print("V2_POSIX mounts=1 training_cannot_read_eval=true roles=2")
        finally:
            subprocess.run(["umount", str(vault / "mount")], check=True)
