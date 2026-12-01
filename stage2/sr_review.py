"""CPU-only review of all positives in the closed Stage 3B SQLite snapshot."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import time
from zipfile import ZIP_DEFLATED, ZipFile

from . import edit_ab
from .rewards import export_case
from .state_store import restore, sha

# Strictly exceed 6/8 mixed groups, 3/8 positive groups, 19/32 applied and 7/32 positive.
MINIMUM = dict(
    nonzero_advantage_groups=19,
    positive_groups=10,
    applied_ok=58,
    verified_positive=22,
    positive_families=2,
)
CASE_FILES = (
    "receipt.json",
    "candidate.diff",
    "fixture.bundle",
    *(f"cases/case-{i}.json" for i in range(3)),
)


def counts(report):
    return dict(
        nonzero_advantage_groups=report["nonzero_advantage_groups"],
        positive_groups=report["positive_groups"],
        applied_ok=report["funnel"]["applied_ok"],
        verified_positive=report["funnel"]["verified_positive"],
        positive_families=len(report["positive_seeds"]),
    )


def meets_minimum(values):
    return all(values[name] >= minimum for name, minimum in MINIMUM.items())


def package(work, snap, receipt, destination):
    """Restore the immutable snapshot, export each distinct positive, then publish the complete bundle."""
    mode = edit_ab.SR24
    with tempfile.TemporaryDirectory(prefix="fi-sr-review-", dir=snap.parent) as tmp:
        tmp = Path(tmp)
        db, cursor = restore(snap, tmp / "restored")
        staged = tmp / destination.name
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as con:
            report = edit_ab.summarize(con, mode)
            if (
                report != receipt["experiment"]
                or cursor["rollouts"] != receipt["rollouts"]
                or cursor["steps"] != edit_ab.SR_RUN
            ):
                raise ValueError("GPU receipt differs from the restored SR snapshot")
            positive = con.execute(
                "SELECT DISTINCT seed,json_extract(result,'$.applied_diff') FROM rollouts "
                "WHERE run=? AND json_extract(result,'$.reward')=1 ORDER BY seed,2",
                (mode,),
            )
            started = time.monotonic()
            exported = {}
            with ZipFile(staged, "w", ZIP_DEFLATED) as bundle:
                for seed, diff in positive:
                    source = edit_ab.patch_id(seed, diff)
                    folder = tmp / source
                    proof = export_case(
                        work / "train",
                        seed,
                        diff,
                        runtime=work / "wasi",
                        tools=work / "export-tools",
                        out=folder,
                    )
                    if (
                        proof["source_id"] != source
                        or proof["seed_id"] != seed
                        or proof["rci_exit"] != 0
                        or proof["source_count"] != 1
                        or len(proof["cases"]) != 3
                    ):
                        raise ValueError(f"Incomplete independent Case export for {source}")
                    for name in CASE_FILES:
                        bundle.write(folder / name, f"cases/{source}/{name}")
                    exported[source] = seed
                if exported != report["positive_sources"]:
                    raise ValueError("Case exports do not cover every distinct SQLite positive")
                final = dict(
                    receipt,
                    case_status="verified" if exported else "no_verified_candidate",
                    independent_exports=len(exported),
                    cpu_export_seconds=round(time.monotonic() - started, 3),
                    promotion_minimum=MINIMUM,
                    promotion_100=meets_minimum(counts(report)),
                )
                bundle.writestr(mode + "_receipt.json", json.dumps(final, indent=2) + "\n")
        checksum = tmp / "checksum"
        checksum.write_text(sha(staged) + "  " + destination.name + "\n", encoding="ascii")
        staged.replace(destination)
        checksum.replace(destination.with_suffix(".zip.sha256"))
    print(
        f"Independent CPU export: {len(exported)} distinct positives in {final['cpu_export_seconds']} s",
        flush=True,
    )
    return [snap, destination]


def verify(bundle, report):
    """Join readback SQLite source IDs to independently exported Case evidence without executing candidates."""
    name = edit_ab.SR24 + "_receipt.json"
    receipt = json.loads(bundle.read(name))
    sources = report["positive_sources"]
    expected = {name} | {f"cases/{source}/{file}" for source in sources for file in CASE_FILES}
    if set(bundle.namelist()) != expected or len(bundle.namelist()) != len(expected):
        raise ValueError("Case evidence does not match the complete SQLite positive set")
    eligible = meets_minimum(counts(report))
    if (
        receipt["experiment"] != report
        or receipt["independent_exports"] != len(sources)
        or receipt["promotion_minimum"] != MINIMUM
        or receipt["promotion_100"] != eligible
        or receipt["case_status"] != ("verified" if sources else "no_verified_candidate")
    ):
        raise ValueError("SR readback receipt disagrees with SQLite")
    for source, seed in sources.items():
        prefix = f"cases/{source}/"
        proof = json.loads(bundle.read(prefix + "receipt.json"))
        patch = bundle.read(prefix + "candidate.diff").decode("utf-8")
        if (
            edit_ab.patch_id(seed, patch) != source
            or proof["source_id"] != source
            or proof["seed_id"] != seed
            or proof["rci_exit"] != 0
            or proof["source_count"] != 1
            or [c["variant_index"] for c in proof["cases"]] != [0, 1, 2]
        ):
            raise ValueError(f"Case source or semantic receipt mismatch for {source}")
        for c in proof["cases"]:
            doc = json.loads(bundle.read(prefix + f"cases/case-{c['variant_index']}.json"))
            if not (
                doc["extensions"]["fault_injector"]["source_id"] == source
                and c["objective_gate_passed"]
                and c["reset_verified"]
                and c["reset_fingerprint_1"] == c["reset_fingerprint_2"] == c["baseline_fingerprint"]
                and (c["faulty"]["pytest_exit"], c["fixed"]["pytest_exit"]) == (1, 0)
            ):
                raise ValueError(f"Case validation evidence mismatch for {source}")
    return dict(
        independent_exports=len(sources),
        cpu_export_seconds=receipt["cpu_export_seconds"],
        promotion_minimum=MINIMUM,
        promotion_100=eligible,
    )
