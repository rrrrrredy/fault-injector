"""Independent proof of all formal positives and reports recomputed from restored SQLite."""

import ast
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import time
from zipfile import ZIP_DEFLATED, ZipFile

from . import edit_ab, sandbox, formal_store as store
from .formal_store import sign
from .rewards import export_case
from .sr_review import CASE_FILES

SAMPLING = {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "max_new_tokens": 5120}


def pair_metadata(step, seed, prompt):
    return {
        "pair_seed": edit_ab.RANDOM_SEED + step,
        "seed_id": seed,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "sampling": SAMPLING,
        "backend": "transformers",
    }


def observations(dbs):
    rows = []
    pairs = {}
    for run in ("sr-100", "base", "lora"):
        training = run == "sr-100"
        seeds = edit_ab.SEEDS if training else sandbox.EVAL_SEEDS
        split = "train" if training else "eval_unseen"
        with closing(sqlite3.connect(dbs[run].as_uri() + "?mode=ro&immutable=1", uri=True)) as con:
            steps = con.execute(
                "SELECT step,metadata FROM steps WHERE run=? ORDER BY step", (run,)
            ).fetchall()
            if [n for n, _ in steps] != list(range(1, (100 if training else 16) + 1)):
                raise ValueError(f"Incomplete steps for {run}")
            for step, m in steps:
                meta = json.loads(m)
                seed = seeds[(step - 1) % len(seeds)]
                group = con.execute(
                    "SELECT idx,seed,result FROM rollouts WHERE run=? AND step=? ORDER BY idx",
                    (run, step),
                ).fetchall()
                if [(i, s) for i, s, _ in group] != [(i, seed) for i in range(4)]:
                    raise ValueError("Wrong rollout group, seed or data cursor")
                if not training:
                    pairing = {
                        k: meta[k]
                        for k in ("seed_id", "pair_seed", "prompt_sha256", "sampling", "backend")
                    }
                    if (
                        pairing["seed_id"],
                        pairing["pair_seed"],
                        pairing["sampling"],
                        pairing["backend"],
                    ) != (seed, 42 + step, SAMPLING, "transformers"):
                        raise ValueError("Unexpected paired inference settings")
                    if run == "base":
                        pairs[step] = pairing
                    elif pairing != pairs[step]:
                        raise ValueError("Mismatched Base/LoRA prompt or draw")
                for _, _, enc in group:
                    r = json.loads(enc)
                    reward = r["reward"]
                    if reward not in (-1, 0, 1) or (
                        reward == 1
                        and not (
                            r["applied"]
                            and r["failed_nodes"]
                            and r["reverse_passed"]
                            and r["reset_matches"]
                        )
                    ):
                        raise ValueError("Invalid frozen reward observation")
                    diff = r["applied_diff"] if r["applied"] else None
                    key = (split, seed, diff) if diff is not None else None
                    rows.append((run, step, seed, key, r))
    return rows


def positive_sources(rows):
    sources = {}
    for _, _, _, key, r in rows:
        if r["reward"] == 1:
            info = (tuple(sorted(r["failed_nodes"])), tuple(r["paths"]))
            if key in sources and sources[key] != info:
                raise ValueError("Same patch produced differing verified assertions")
            sources[key] = info
    return sources


def prefix(key):
    split, seed, diff = key
    return split + "/" + edit_ab.patch_id(seed, diff) + "/"


def export_all(dbs, assets, runtime, tools, out, *, only=None, name="cases.zip"):
    sources = positive_sources(observations(dbs))
    if only is not None:
        sources = {k: v for k, v in sources.items() if prefix(k) in only}
        if sorted(map(prefix, sources)) != only:
            raise ValueError("Unexpected export batch")
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as t:
        staged = Path(t) / "cases.zip"
        with ZipFile(staged, "w", ZIP_DEFLATED) as z:
            for i, key in enumerate(sorted(sources), 1):
                split, seed, diff = key
                with tempfile.TemporaryDirectory(dir=t) as one:
                    target = Path(one)
                    proof = export_case(
                        assets[split], seed, diff, runtime=runtime, tools=tools, out=target, split=split
                    )
                    if proof["rci_exit"] or tuple(sorted(proof["target_nodes"])) != sources[key][0]:
                        raise ValueError("Independent functional verification disagrees with SQLite")
                    for member in CASE_FILES:
                        z.write(target / member, prefix(key) + member)
                if i % 10 == 0 or i == len(sources):
                    elapsed = time.monotonic() - started
                    print(
                        f"Case exports {i}/{len(sources)} | elapsed {elapsed:.1f}s | ETA {elapsed * (len(sources) - i) / i:.1f}s",
                        flush=True,
                    )
        staged.replace(out / name)
    sign(out / name)


def verified_asts(bundle, sources, tmp):
    want = {prefix(key) + name for key in sources for name in CASE_FILES}
    if set(bundle.namelist()) != want or len(bundle.namelist()) != len(want):
        raise ValueError("Case evidence is missing, duplicated or unrelated")
    result = {}
    for key, (nodes, paths) in sources.items():
        split, seed, diff = key
        path = prefix(key)
        source = edit_ab.patch_id(seed, diff)
        proof = json.loads(bundle.read(path + "receipt.json"))
        if (
            proof["split"],
            proof["seed_id"],
            proof["source_id"],
            proof["source_count"],
            proof["rci_exit"],
            sorted(proof["target_nodes"]),
            [c["variant_index"] for c in proof["cases"]],
        ) != (split, seed, source, 1, 0, list(nodes), [0, 1, 2]):
            raise ValueError("Case provenance or semantic acceptance differs")
        if bundle.read(path + "candidate.diff") != diff.encode() or len(paths) != 1:
            raise ValueError("Evidence differs from the scored SR patch")
        for c in proof["cases"]:
            doc = json.loads(bundle.read(path + f"cases/case-{c['variant_index']}.json"))
            ext = doc["extensions"]["fault_injector"]
            if not (
                ext["source_id"] == source
                and ext["seed_id"] == seed
                and ext["dataset_url"]
                == f"https://huggingface.co/datasets/RedinGhost/fi-python-seeds-v1/tree/{sandbox.TRAIN_REVISION}/{split}"
                and c["objective_gate_passed"]
                and c["reset_verified"]
                and c["baseline_fingerprint"] == c["reset_fingerprint_1"] == c["reset_fingerprint_2"]
                and tuple(sorted(c["faulty"]["failed_nodes"])) == nodes
                and (c["faulty"]["pytest_exit"], c["fixed"]["pytest_exit"]) == (1, 0)
            ):
                raise ValueError("Independent Case does not prove the stored assertions")
        with tempfile.TemporaryDirectory(dir=tmp) as one:
            folder = Path(one)
            gitfile = folder / "fixture.bundle"
            bare = folder / "bare"
            gitfile.write_bytes(bundle.read(path + "fixture.bundle"))
            subprocess.run(
                ["git", "clone", "-q", "--bare", str(gitfile), str(bare)],
                check=True,
                capture_output=True,
            )
            f = paths[0]
            data = subprocess.check_output(
                ["git", "-C", str(bare), "show", proof["faulty_commit"] + ":" + f]
            )
        tree = ast.dump(ast.parse(data), include_attributes=False)
        result[key] = hashlib.sha256((seed + "\0" + f + "\0" + tree).encode()).hexdigest()
    return result


def stats(rows, asts, first, first_applied=()):
    pos = [key for _, _, _, key, r in rows if r["reward"] == 1]
    hidden = sum(
        r["reward"] == 1 and any(n.startswith("oracle_tests/") for n in r["failed_nodes"])
        for *_, r in rows
    )
    applied = [key for _, _, _, key, r in rows if r["applied"]]
    n = len(rows)
    return {
        "total": n,
        "applied": len(applied),
        "apply_rate": len(applied) / n,
        "positive": len(pos),
        "positive_rate": len(pos) / n,
        "hidden_positive": hidden,
        "hidden_rate": hidden / n,
        "public_only": len(pos) - hidden,
        "unique_applied": len(set(applied)),
        "unique_positive": len(set(pos)),
        "new_positive": len(set(pos) & first),
        "new_applied": len(set(applied).intersection(first_applied)),
        "ast_positive": len({asts[k] for k in pos}),
        "top_applied_share": max(Counter(applied).values(), default=0) / len(applied) if applied else 0,
        "top_positive_share": max(Counter(pos).values(), default=0) / len(pos) if pos else 0,
    }


def readback(dbs, cases):
    rows = observations(dbs)
    with ZipFile(cases) as z, tempfile.TemporaryDirectory() as tmp:
        asts = verified_asts(z, positive_sources(rows), tmp)
    seen = set()
    seen_applied = set()
    quarters = []
    for start in (1, 26, 51, 76):
        part = [v for v in rows if v[0] == "sr-100" and start <= v[1] < start + 25]
        first = {key for *_, key, r in part if r["reward"] == 1} - seen
        first_applied = {key for *_, key, r in part if r["applied"]} - seen_applied
        seen.update(first)
        seen_applied.update(first_applied)
        quarters.append(
            {
                "steps": [start, start + 24],
                "overall": stats(part, asts, first, first_applied),
                "families": {
                    s: stats([v for v in part if v[2] == s], asts, first, first_applied)
                    for s in edit_ab.SEEDS
                },
            }
        )
    evaluation = {
        run: {
            s: stats([v for v in rows if v[0] == run and v[2] == s], asts, set())
            for s in sandbox.EVAL_SEEDS
        }
        for run in ("base", "lora")
    }
    delta = {
        s: (evaluation["lora"][s]["hidden_positive"] - evaluation["base"][s]["hidden_positive"]) / 32
        for s in sandbox.EVAL_SEEDS
    }
    macro = {
        r: sum(v["hidden_rate"] for v in families.values()) / 2 for r, families in evaluation.items()
    }
    return {
        "training": quarters,
        "eval": evaluation,
        "family_delta": delta,
        "macro_hidden_rate": macro,
        "macro_delta": sum(delta.values()) / 2,
        "distinct_proofs": len(asts),
        "semantic_documents": 3 * len(asts),
    }


def print_tables(summary):
    print(
        "training steps | family | total | applied % | +1 % | new applied | new positive | top applied % | top positive % | AST positives"
    )
    for q in summary["training"]:
        for s, v in {**q["families"], "ALL": q["overall"]}.items():
            print(
                f"{q['steps'][0]}-{q['steps'][1]} | {s} | {v['total']} | {v['apply_rate']:.1%} | "
                f"{v['positive_rate']:.1%} | {v['new_applied']} | {v['new_positive']} | {v['top_applied_share']:.1%} | {v['top_positive_share']:.1%} | {v['ast_positive']}"
            )
    print(
        "eval_unseen | arm | verified hidden / 32 | public-only / 32 | all +1 / 32 | distinct applied | distinct +1 | AST +1"
    )
    for s in sandbox.EVAL_SEEDS:
        for run in ("base", "lora"):
            v = summary["eval"][run][s]
            print(
                f"{s} | {run} | {v['hidden_positive']}/32 | {v['public_only']}/32 | {v['positive']}/32 | {v['unique_applied']} | {v['unique_positive']} | {v['ast_positive']}"
            )
        print(f"{s} LoRA - Base {summary['family_delta'][s]:+.2%}")
    print("Equal-family hidden rate", summary["macro_hidden_rate"])
    print(
        f"Equal-family mean LoRA - Base {summary['macro_delta']:+.2%}, distinct exports {summary['distinct_proofs']}, semantic documents {summary['semantic_documents']}"
    )


def review_action(action, local, raw, assets, runtime, tools, batch=None):
    """All SQL, candidate diffs, AST and Case work stays inside the evaluation identity."""
    if action == "plan":
        dbs = store.open_raw(raw, local / "dbs")
        (local / "databases.json").write_text(
            json.dumps({r: str(p) for r, p in dbs.items()}), encoding="utf-8"
        )
        names = sorted(prefix(k) for k in positive_sources(observations(dbs)))
        (local / "plan.json").write_text(json.dumps(names), encoding="utf-8")
        return
    dbs = {r: Path(p) for r, p in json.loads((local / "databases.json").read_bytes()).items()}
    if action in ("export", "verify"):
        names = json.loads((local / (batch + ".json")).read_bytes())
        if action == "export":
            export_all(dbs, assets, runtime, tools, local, only=names, name=batch + ".zip")
        else:
            sources = positive_sources(observations(dbs))
            selected = {k: v for k, v in sources.items() if prefix(k) in names}
            if sorted(map(prefix, selected)) != names:
                raise ValueError("Export batch differs from SQLite sources")
            with ZipFile(local / (batch + ".zip")) as z, tempfile.TemporaryDirectory() as tmp:
                verified_asts(z, selected, tmp)
    elif action == "assemble":
        with ZipFile(local / "cases.zip", "w", ZIP_DEFLATED) as output:
            for part in json.loads((local / "batches.json").read_bytes()):
                with ZipFile(local / (part + ".zip")) as source:
                    for name in source.namelist():
                        output.writestr(name, source.read(name))
        sign(local / "cases.zip")
    elif action == "summarize":
        result = readback(dbs, local / "cases.zip")
        with ZipFile(local / "summary.zip", "w") as z:
            z.writestr("summary.json", json.dumps(result, indent=2))
        sign(local / "summary.zip")
    elif action == "verify-summary":
        with ZipFile(local / "summary.zip") as z:
            archived = json.loads(z.read("summary.json"))
        if archived != readback(dbs, local / "cases.zip"):
            raise ValueError("Final summary differs from archived cases and SQLite")
    else:
        raise ValueError(action)
