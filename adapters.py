"""Read what your platform already exports.

  Promptfoo    the .json, .jsonl or .csv that `promptfoo eval -o` writes
  pytest       the .xml that `pytest --junitxml` writes
  Braintrust   an experiment downloaded as .json or .csv
  LangSmith    an experiment's .csv, or get_test_results(...).to_csv(...)
  anything     .csv, .tsv, .json, .jsonl with one row per result

The first two are read by structure, and the tests use files those tools really wrote. For
the rest the columns are found by name: `scores.X` and `feedback.X` are scores, nested or
as JSON in a cell. When the choice isn't obvious, it is an error that lists the columns, and
you say which with --map score=scores.Factuality.

An item is identified by its INPUT, not by its row or run id. Those ids change from one run
to the next, and a repeated test gets a new number in Promptfoo, so counting by number would
turn five repeats of one test into five tests.

    python adapters.py results.json                              what is in this file?
    python adapters.py results.json --to verdicts --out v.jsonl  one row per judge verdict
    python adapters.py chats.jsonl --to trajectories --out t.jsonl
"""

import hashlib
import json
import os
import sys
import xml.etree.ElementTree as ElementTree

from common import EXIT_OK, NO, YES, Parser, as_id, cells, guarded, json_safe, load_rows, read_text

ID_COLUMNS = ("item_id", "example_id", "reference_example_id")
INPUT_COLUMNS = ("input", "inputs", "vars", "question", "prompt")
OTHER_IDS = ("task_id", "test_id", "id", "name")
SCORE_COLUMNS = ("score", "verdict", "passed", "pass", "success", "correct")
SCORE_GROUPS = ("scores.", "feedback.")


def item_key(value) -> str:
    """A short id for an input: the same for the same content, whatever the order of its keys."""
    if isinstance(value, dict):
        value = {str(k): v if isinstance(v, (dict, list)) else str(v) for k, v in value.items()}
    return hashlib.sha1(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]


def flatten(row: dict) -> dict:
    """{"scores": {"X": 1}} becomes {"scores.X": 1}, also when the object is JSON in a CSV cell."""
    out = {}
    for key, value in row.items():
        if isinstance(value, str) and value[:1] == "{":
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass
        if isinstance(value, dict) and value:
            out.update({f"{key}.{k}": v for k, v in flatten(value).items()})
        else:
            out[key] = value
    return out


def as_score(value):
    """0 to 1 from a score or a yes/no word; None when blank."""
    if value is None or value == "" or value != value:
        return None
    if isinstance(value, bool):
        return float(value)
    text = str(value).strip().lower()
    if text in YES or text in NO:
        return float(text in YES)
    try:
        return float(text[:-1]) / 100 if text.endswith("%") else float(text)
    except ValueError:
        raise ValueError(f"{value!r} is not a score") from None


# --------------------------------------------------------------------------
# Promptfoo and pytest
# --------------------------------------------------------------------------

def _promptfoo_json(path: str):
    """The result records of a Promptfoo .json or .jsonl, or None if it is something else."""
    kind = os.path.splitext(path)[1].lower()
    if kind == ".json":
        try:
            data = json.loads(read_text(path))
        except json.JSONDecodeError:
            return None
        inner = data.get("results") if isinstance(data, dict) else None
        records = inner.get("results") if isinstance(inner, dict) else None
    elif kind in (".jsonl", ".ndjson"):
        records = load_rows(path)
    else:
        return None
    found = isinstance(records, list) and records and all(
        isinstance(r, dict) and "vars" in r and "provider" in r and "success" in r for r in records)
    return records if found else None


def _promptfoo_rows(records: list) -> list:
    """One row per result. A provider that failed gave the judge nothing to weigh, so its
    score is None and never 0."""
    rows = []
    for r in records:
        provider = r["provider"] if isinstance(r["provider"], dict) else {"id": r["provider"]}
        prompt, test = r.get("prompt") or {}, r.get("testCase") or {}
        failed = r.get("failureReason") == 2 or not r.get("gradingResult") and bool(r.get("error"))
        output = (r.get("response") or {}).get("output")
        rows.append({**{k: v for k, v in (test.get("metadata") or {}).items()},
                     "item_id": item_key(r.get("vars") or {}), "description": test.get("description"),
                     "system": provider.get("label") or provider.get("id"),
                     "prompt": prompt.get("label") or prompt.get("raw"),
                     "score": None if failed else as_score(r.get("score")),
                     "passed": None if failed else as_score(r.get("success")),
                     "why_no_score": str(r.get("error")) if failed else None,
                     "output": output if isinstance(output, str) or output is None else json.dumps(output),
                     "input": json.dumps(r.get("vars") or {}, ensure_ascii=False),
                     "_checks": (r.get("gradingResult") or {}).get("componentResults") or []})
    return _name_systems(rows)


def _promptfoo_csv(path: str):
    if os.path.splitext(path)[1].lower() != ".csv":
        return None
    try:
        table = cells(read_text(path), ",")
    except ValueError as exc:
        raise ValueError(f"{path} {exc}") from None
    if not table or "Status" not in table[0] or not any(h.startswith("[") for h in table[0]):
        return None
    header = table[0]
    starts = [i for i, h in enumerate(header[:-1]) if h.startswith("[") and header[i + 1] == "Status"]
    rows = []
    for line in table[1:]:
        values = dict(zip(header[:starts[0]], line))
        description = values.pop("Description", None)
        for i in starts:
            provider, _, prompt = header[i][1:].partition("] ")
            fields = dict(zip(header[i + 1:i + 3], line[i + 1:i + 3]))      # Status, Score
            failed = fields.get("Status") == "ERROR"
            rows.append({"item_id": item_key(values), "description": description, "system": provider,
                         "prompt": prompt, "score": None if failed else as_score(fields.get("Score")),
                         "passed": None if failed else float(fields.get("Status") == "PASS"),
                         "why_no_score": "the provider returned an error" if failed else None,
                         "output": line[i], "input": json.dumps(values, ensure_ascii=False), "_checks": []})
    return _name_systems(rows)


def _name_systems(rows: list) -> list:
    """`examinee` is the provider, with the prompt added when the file compares several."""
    several = len({r["prompt"] for r in rows}) > 1
    for r in rows:
        r["examinee"] = f"{r['system']} | {r['prompt']}" if several else r["system"]
    return rows


def _junit(path: str):
    """A test that was skipped or never got past its setup has no score. An expected failure
    (xfail) did run, and failed."""
    if os.path.splitext(path)[1].lower() != ".xml":
        return None
    try:
        root = ElementTree.fromstring(read_text(path).encode("utf-8"))
    except ElementTree.ParseError as exc:
        raise ValueError(f"{path}: not XML ({exc})") from None
    rows = []
    for case in root.iter("testcase"):
        skipped, error = case.find("skipped"), case.find("error")
        score, why = float(case.find("failure") is None), None
        if skipped is not None:
            score, why = (0.0, None) if skipped.get("type") == "pytest.xfail" else (None, skipped.get("message") or "skipped")
        elif error is not None:
            score, why = None, error.get("message") or "error"
        name = f"{case.get('classname')}::{case.get('name')}"
        rows.append({"item_id": name, "description": name, "suite": case.get("classname"), "score": score,
                     "passed": score, "why_no_score": why, "_checks": []})
    if not rows:
        raise ValueError(f"{path}: no test cases")
    return rows


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------

def parse_map(values) -> dict:
    out = {}
    for v in values or []:
        field, eq, column = v.partition("=")
        if not eq or not field.strip() or not column.strip():
            raise ValueError(f"--map expects FIELD=COLUMN, got {v!r}")
        if out.setdefault(field.strip(), column.strip()) != column.strip():
            raise ValueError(f"{field.strip()} is given twice: {out[field.strip()]} and {column.strip()}")
    return out


def _table(path: str, mapping: dict) -> list:
    raw = load_rows(path)
    rows = [flatten(r) for r in raw]
    columns = list(dict.fromkeys(c for r in rows for c in r))
    for field, column in mapping.items():
        if column not in columns and not any(column in r for r in raw):
            raise ValueError(f"--map {field}={column}: {path} has no such column. It has {columns}")
    score = mapping.get("score") or _score_column(columns, path)
    out = []
    for original, r in zip(raw, rows):
        row = {**r, "score": as_score(r.get(score)), "_checks": []}
        for field, column in mapping.items():
            if field not in ("score", "item_id"):
                row[field] = r.get(column, original.get(column))
        row["item_id"] = _identify(original, r, columns, mapping.get("item_id"))
        out.append(row)
    if any(r["item_id"] is None for r in out):
        raise ValueError(f"{path}: no column to tell the items apart. Say which with --map item_id=COLUMN. "
                         f"It has {columns}")
    return out


def _score_column(columns: list, path: str) -> str:
    """The one score column. `score` wins over `passed`, which is that score against a line; any
    other choice of two is the user's."""
    found = [c for c in SCORE_COLUMNS if c in columns] + [c for c in columns if c.startswith(SCORE_GROUPS)]
    if set(found) <= {"score", "passed", "pass", "success"} and "score" in found:
        found = ["score"]
    if len(found) != 1:
        raise ValueError(f"{path}: {'several scores' if found else 'no score column'}. Say which with "
                         f"--map score=COLUMN. It has {found or columns}")
    return found[0]


def _identify(original: dict, flat: dict, columns: list, chosen):
    if chosen:
        value = original.get(chosen, flat.get(chosen))
        return item_key(value) if isinstance(value, (dict, list)) else as_id(value)
    for c in ID_COLUMNS:
        if as_id(flat.get(c)):
            return as_id(flat[c])
    given = {c: v for c, v in flat.items() if c.split(".")[0] in INPUT_COLUMNS and v is not None}
    if given:
        return item_key(given)
    return next((as_id(flat[c]) for c in OTHER_IDS if as_id(flat.get(c))), None)


# --------------------------------------------------------------------------
# the three things the other tools ask for
# --------------------------------------------------------------------------

def _read(path: str, mapping: dict) -> tuple:
    records = _promptfoo_json(path)
    if records:
        return "Promptfoo", _promptfoo_rows(records)
    for kind, reader in (("Promptfoo", _promptfoo_csv), ("pytest", _junit)):
        rows = reader(path)
        if rows:
            return kind, rows
    return "table", _table(path, mapping)


def load_results(path: str, mapping=None, keep=(), only=None) -> list:
    """One row per result: item_id, score from 0 to 1 (None if there was nothing to score) and
    the other columns. `only` is {"examinee": "gpt-x"}: keep the rows of one system."""
    mapping = parse_map(mapping) if isinstance(mapping, (list, tuple)) else dict(mapping or {})
    kind, rows = _read(path, mapping)
    if kind != "table":
        for field, column in mapping.items():
            if not any(column in r for r in rows):
                raise ValueError(f"--map {field}={column}: this {kind} file offers {sorted(set().union(*rows) - {'_checks'})}")
            for r in rows:
                r[field] = as_score(r.get(column)) if field == "score" else r.get(column)
    for field, wanted in (only or {}).items():
        held = sorted({str(r.get(field)) for r in rows})
        rows = [r for r in rows if str(r.get(field)) == wanted]
        if not rows:
            raise ValueError(f"{path}: no row has {field} = {wanted!r}. It has {held}")
    systems = sorted({str(r["examinee"]) for r in rows if r.get("examinee") is not None})
    if len(systems) > 1:
        raise ValueError(f"{path} holds {len(systems)} systems: {systems}. Compare one at a time, for "
                         f"example with examinee={systems[0]!r}")
    for column in keep:
        if not any(r.get(column) is not None for r in rows):
            raise ValueError(f"{path} has no column {column!r}. It has {sorted(set().union(*rows) - {'_checks'})}")
    return [{k: v for k, v in r.items() if k != "_checks"} for r in rows]


def load_verdicts(path: str, mapping=None) -> list:
    """One row per judge verdict: item_id, judge, examinee, verdict, and run when an item was
    judged more than once. For Promptfoo every assertion is a judge, named by its metric or
    its type; keep the ones a model decided. A plain table is returned as it is."""
    mapping = parse_map(mapping) if isinstance(mapping, (list, tuple)) else dict(mapping or {})
    records = _promptfoo_json(path)
    if not records:
        rows = load_rows(path)
        if mapping:
            flat = [flatten(r) for r in rows]
            missing = [c for c in mapping.values() if not any(c in r for r in flat)]
            if missing:
                raise ValueError(f"--map: {path} has no column {missing}. It has {list(flat[0])}")
            rows = [{**r, **{field: r.get(column) for field, column in mapping.items()}} for r in flat]
        return rows
    out, seen = [], {}
    for r in _promptfoo_rows(records):
        for check in r["_checks"]:
            assertion = check.get("assertion") or {}
            judge = assertion.get("metric") or assertion.get("type") or "assertion"
            key = (r["item_id"], r["examinee"], judge)
            seen[key] = seen.get(key, 0) + 1
            out.append({"item_id": r["item_id"], "judge": judge, "examinee": r["examinee"],
                        "verdict": int(bool(check.get("pass"))), "score": check.get("score"), "run": seen[key],
                        "decided_by": assertion.get("type"), "input": r["input"], "output": r["output"]})
    if not out:
        raise ValueError(f"{path}: a Promptfoo file without assertions, so there is no judge to audit")
    if max(seen.values()) == 1:
        for r in out:
            del r["run"]
    return out


def steps_from_messages(messages: list) -> list:
    """The steps agent_eval.py reads, from a chat transcript in the format of OpenAI (chat
    completions or responses) or Anthropic.

    Anthropic marks a failed tool call with is_error. OpenAI has no such mark, so there a
    result counts as failed when it is a JSON object with an "error", or with "ok" or
    "success" false, or text that starts with "Error"."""
    steps, text = [], ""
    for m in messages:
        role, kind, content = m.get("role"), m.get("type"), m.get("content")
        if kind == "function_call":
            steps.append(_call(m.get("name"), m.get("arguments"), m.get("call_id")))
            text = ""
        elif kind == "function_call_output":
            steps.append({"type": "tool_result", "id": m.get("call_id"), "ok": _worked(m.get("output"))})
        elif role == "tool":
            steps.append({"type": "tool_result", "id": m.get("tool_call_id"), "ok": _worked(content)})
        parts = content if isinstance(content, list) else [{"type": "text", "text": content}] if content else []
        if role == "assistant":
            said = "".join(p.get("text") or "" for p in parts if p.get("type") in ("text", "output_text"))
            calls = [_call(p.get("name"), p.get("input"), p.get("id")) for p in parts if p.get("type") == "tool_use"]
            for c in m.get("tool_calls") or []:
                calls.append(_call(c["function"].get("name"), c["function"].get("arguments"), c.get("id")))
            steps += calls
            text = "" if calls else said
        elif role == "user":
            for p in parts:
                if p.get("type") == "tool_result":
                    steps.append({"type": "tool_result", "id": p.get("tool_use_id"), "ok": not p.get("is_error")})
    names = {s["id"]: s["tool"] for s in steps if s["type"] == "tool_call"}
    for s in steps:
        if s["type"] == "tool_result":
            s["tool"] = names.get(s["id"])
    return steps + ([{"type": "final", "content": text}] if text else [])


def _call(name, arguments, ident) -> dict:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            pass                                    # left as text: the schema check will say so
    return {"type": "tool_call", "tool": name, "args": {} if arguments is None else arguments, "id": ident}


def _worked(result) -> bool:
    if isinstance(result, list):
        result = "".join(p.get("text") or "" for p in result if isinstance(p, dict))
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except json.JSONDecodeError:
            return not result.lstrip().lower().startswith("error")
    return not (isinstance(result, dict) and (result.get("error") or result.get("ok") is False
                                              or result.get("success") is False))


@guarded
def main(argv=None) -> int:
    p = Parser(prog="adapters", description=__doc__.split("\n\n")[0])
    p.add_argument("file")
    p.add_argument("--to", choices=["results", "verdicts", "trajectories"], default="results")
    p.add_argument("--map", action="append", metavar="FIELD=COLUMN")
    p.add_argument("--out", metavar="PATH", help="write the rows as .jsonl")
    args = p.parse_args(argv)
    if args.to == "trajectories":
        rows = load_rows(args.file)
        if not all(isinstance(r.get("messages"), list) for r in rows):
            raise ValueError(f"{args.file}: every row needs agent, task_id, trial and a list of messages")
        rows = [{**{k: v for k, v in r.items() if k != "messages"}, "steps": steps_from_messages(r["messages"])}
                for r in rows]
        print(f"{len(rows)} transcripts, {sum(s['type'] == 'tool_call' for r in rows for s in r['steps'])} tool calls")
    elif args.to == "verdicts":
        rows = load_verdicts(args.file, args.map)
        judges = sorted({str(r["judge"]) for r in rows if r.get("judge") is not None})
        print(f"{len(rows)} verdicts by {f'{len(judges)} judge(s): ' + ', '.join(judges) if judges else 'one judge'}")
    else:
        kind, rows = _read(args.file, parse_map(args.map))
        rows = [{k: v for k, v in r.items() if k != "_checks"} for r in rows]
        blank = [r for r in rows if r["score"] is None]
        systems = sorted({str(r["examinee"]) for r in rows if r.get("examinee") is not None})
        print(f"{kind}: {len(rows)} results on {len({r['item_id'] for r in rows})} items"
              + (f", {len(systems)} systems: {', '.join(systems)}" if systems else ""))
        if blank:
            print(f"{len(blank)} without a score, e.g. {blank[0]['item_id']}: {blank[0].get('why_no_score') or 'blank'}")
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(json_safe(r), ensure_ascii=False) + "\n" for r in rows)
        print(f"Wrote {args.out}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
