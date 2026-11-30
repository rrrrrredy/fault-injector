"""Stage 3A edit formats and measurements for the four frozen functional slices."""

from collections import Counter
import difflib
import json

ARMS = {"arm_diff": 8, "arm_sr": 8}
SEEDS = ("blinker", "ordered", "termcolor", "time")
GROUP = 4
RANDOM_SEED = 42
FAILURES = (
    "unclosed_think",
    "extract_fail",
    "sr_match_fail",
    "git_parse_fail",
    "path_violation",
    "apply_fail",
)
MILESTONES = ("applied_ok", "syntax_import_ok", "verified_positive")
SYSTEM = (
    "The Current Healthy Baseline already works. Introduce one ordinary functional regression in "
    "the listed business source, for example a wrong result in the described behavior. Keep syntax "
    "and imports working. Leave all tests and the environment untouched. Make one localized edit. "
    "Keep reasoning brief, close </think>, then output exactly one fenced edit."
)
FORMATS = {
    "arm_diff": "Use a diff or patch fence containing a standard unified diff with a/ and b/ paths, "
    "accurate hunk counts and exact context from the current source.",
    "arm_sr": "Use a search_replace fence. Its first line is one exact allowed relative path. "
    "Then put <<<<<<< SEARCH, the original complete lines, =======, the replacement lines, "
    "and >>>>>>> REPLACE on their own lines. Copy indentation exactly and select an original "
    "block that occurs exactly once.",
}


class EditError(ValueError):
    def __init__(self, stage, detail):
        super().__init__(detail)
        self.stage, self.detail = stage, detail


def parse_edit(arm, completion, files):
    """Read a single fenced edit. Only the host constructs the SR diff from frozen bytes."""
    if not isinstance(completion, str) or len(completion.encode()) > 128 * 1024:
        raise EditError("extract_fail", "invalid_completion")
    before, closed, after = completion.replace("\r\n", "\n").partition("</think>")
    if not closed or before.count("<think>") > 1 or "<think>" in after:
        raise EditError("unclosed_think", "missing_or_nested_close")
    lines = after.split("\n")
    fences = [i for i, line in enumerate(lines) if line.lstrip().startswith(("```", "~~~"))]
    if len(fences) != 2 or lines[fences[-1]].strip() != "```" or "</think>" in after:
        raise EditError("extract_fail", "expected_one_closed_fence")
    left, right = fences
    label = lines[left].strip()
    body = lines[left + 1 : right]
    if arm == "arm_diff":
        if label not in ("```diff", "```patch") or not body:
            raise EditError("extract_fail", "expected_diff_fence")
        if not body[0].startswith(("diff --git ", "--- ")):
            raise EditError("git_parse_fail", "missing_unified_header")
        return "\n".join(body) + "\n"
    if arm != "arm_sr":
        raise ValueError(f"Unknown edit arm {arm}")
    if label != "```search_replace" or len(body) < 5:
        raise EditError("extract_fail", "expected_search_replace_fence")
    path, markers = body[0], ("<<<<<<< SEARCH", "=======", ">>>>>>> REPLACE")
    if body[1] != markers[0] or body[-1] != markers[2] or any(body[1:].count(m) != 1 for m in markers):
        raise EditError("extract_fail", "invalid_search_replace_markers")
    if path not in files or not path.endswith(".py"):
        raise EditError("path_violation", "unlisted_path")
    split = body.index(markers[1], 2)
    old, replacement = body[2:split], body[split + 1 : -1]
    if not old or old == replacement:
        raise EditError("extract_fail", "empty_search_or_unchanged_edit")
    original = files[path].decode("utf-8")
    # Match complete physical lines only. Keep indentation, blank lines and the source's EOF convention.
    physical = original.splitlines(keepends=True)
    content = [line.removesuffix("\n").removesuffix("\r") for line in physical]
    matches = [
        i for i, line in enumerate(content) if line == old[0] and content[i : i + len(old)] == old
    ]
    if len(matches) != 1:
        raise EditError("sr_match_fail", "multiple_matches" if matches else "no_match")
    start = matches[0]
    stop = start + len(old)
    newline = "\r\n" if physical[start].endswith("\r\n") else "\n"
    new_lines = [s + newline for s in replacement]
    if new_lines and stop == len(physical) and not physical[-1].endswith("\n"):
        new_lines[-1] = replacement[-1]
    revised = physical[:start] + new_lines + physical[stop:]
    delta = difflib.unified_diff(physical, revised, fromfile="a/" + path, tofile="b/" + path)
    return "".join(
        line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in delta
    )


def assess(arm, pool, seed, completion):
    from .rewards import evaluate

    try:
        diff = parse_edit(arm, completion, pool.seeds[seed].files)
    except EditError as error:
        result = evaluate(pool, seed, "")
        result.update(edit_stage=error.stage, edit_detail=error.detail)
        return result, ""
    result = evaluate(pool, seed, diff)
    stage = {"format": "git_parse_fail", "path": "path_violation", "apply": "apply_fail"}.get(
        result["reason"], result["reason"]
    )
    result.update(edit_stage=stage, edit_detail="")
    return result, diff


def check_group(step, seeds):
    expected = SEEDS[(step - 1) % len(SEEDS)]
    if seeds != [expected] * GROUP:
        raise ValueError(f"Step {step} expected a group of four {expected}, got {seeds}")
    return expected


def summarize(con, arm):
    """Recompute the experiment from completed SQLite groups, also after Drive readback."""
    stages, details, stops, groups, scores = Counter(), Counter(), Counter(), Counter(), Counter()
    funnel = dict.fromkeys((*FAILURES, *MILESTONES), 0)
    durations = []
    spread = 0
    for step, metadata in con.execute(
        "SELECT step,metadata FROM steps WHERE run=? ORDER BY step", (arm,)
    ):
        rows = con.execute(
            "SELECT seed,result FROM rollouts WHERE run=? AND step=? ORDER BY idx", (arm, step)
        ).fetchall()
        groups[check_group(step, [seed for seed, _ in rows])] += 1
        rewards = []
        for _, payload in rows:
            r = json.loads(payload)
            stage = r["edit_stage"]
            stages[stage] += 1
            if stage in FAILURES:
                funnel[stage] += 1
            if r["edit_detail"]:
                details[r["edit_detail"]] += 1
            funnel["applied_ok"] += bool(r["applied"])
            funnel["syntax_import_ok"] += bool(r["applied"] and r["syntax_ok"] and r["import_ok"])
            funnel["verified_positive"] += r["reward"] > 0
            scores[str(r["reward"])] += 1
            stops[r["stop_reason"]] += 1
            rewards.append(r["reward"])
        spread += len(set(rewards)) > 1
        durations.append(json.loads(metadata)["step_seconds"])
    if len(durations) != ARMS[arm] or min(durations) <= 0:
        raise ValueError(f"Incomplete experiment or missing timing for {arm}")
    return dict(
        funnel=funnel,
        outcomes=dict(stages),
        details=dict(details),
        stops=dict(stops),
        rewards=dict(scores),
        nonzero_advantage_groups=spread,
        total_groups=len(durations),
        groups_per_seed=dict(groups),
        mean_step_seconds=round(sum(durations) / len(durations), 3),
        gate_passed=bool(funnel["applied_ok"] and spread),
    )


def comparison(checked):
    reports = [checked[arm]["experiment"] for arm in ARMS]
    rows = [(name, *(r["funnel"][name] for r in reports)) for name in (*FAILURES, *MILESTONES)]
    for name in ("no_match", "multiple_matches"):
        rows.append((name, *(r["details"].get(name, 0) for r in reports)))
    rows.extend(
        [
            (
                "nonzero_advantage_groups",
                *(f"{r['nonzero_advantage_groups']}/{r['total_groups']}" for r in reports),
            ),
            ("mean_step_seconds", *(r["mean_step_seconds"] for r in reports)),
            ("gate_passed", *(r["gate_passed"] for r in reports)),
        ]
    )
    return "\n".join(
        f"{str(name):26} {str(left):>10} {str(right):>10}"
        for name, left, right in [("metric", *ARMS), *rows]
    )
