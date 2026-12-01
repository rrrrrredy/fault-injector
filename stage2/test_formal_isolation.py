"""Ubuntu acceptance of the same dropped identity used at the Colab archive boundary."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
from .formal import private_dir, restricted_command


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
    print("FORMAL_POSIX_EXPORT uid=65534 private_drive=denied semantic_documents=3 rci_exit=0")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        root.chmod(0o755)
        vault = private_dir(root / "private")
        (vault / "mount").mkdir()
        (vault / "mount" / "secret").write_text("private")
        home = root / "worker"
        home.mkdir()
        os.chown(home, 65534, 65534)
        code = (
            "import os,sys; from pathlib import Path; from stage2.formal import require_denied; "
            "from stage2.sandbox import guard_mounts; p=Path(sys.argv[1]); require_denied(p/'secret'); "
            "guard_mounts([p]); assert os.geteuid()==65534 and not os.getgroups(); "
            "assert 'HF_TOKEN' not in os.environ; print('FORMAL_POSIX private mount denied; pool guard active')"
        )
        os.environ["HF_TOKEN"] = "synthetic-parent-only"
        if len(sys.argv) > 1:
            code += "; from stage2.test_formal_isolation import verify_export; verify_export(Path(sys.argv[2]))"
        subprocess.run(
            restricted_command(home, [sys.executable, "-c", code, str(vault / "mount"), *sys.argv[1:]]),
            check=True,
        )
