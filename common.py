"""Loading, readings, gates and exit codes: the rules every command here follows.

A gate opens on proof. Each reading gets one of four states:

  verified      the whole interval is inside the limit
  blocked       the estimate itself is outside it
  not settled   the estimate is inside and the interval isn't: the sample is too small
  undefined     nothing to measure, such as a judge that called every pair a tie

By default anything but "verified" fails the gate. That is right for a release. For a check
that runs every night it would ring too often, so --monitor fails only on a proven fault:
an estimate outside the limit whose interval also rules out "no problem".

Exit codes: 0 the gates are open, 1 a gate is shut, 2 a check could not run. A gate that was
asked for and can't be evaluated is a 2, never a pass.
"""

import csv
import functools
import hashlib
import io
import json
import math
import os
import re
import sys

VERSION = "2.0.0"
EXIT_OK, EXIT_FAIL, EXIT_BAD_INPUT = 0, 1, 2
YES = {"1", "1.0", "true", "pass", "passed", "yes", "y", "correct", "success", "good"}
NO = {"0", "0.0", "false", "fail", "failed", "no", "n", "incorrect", "failure", "bad"}


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

_read = {}                      # every file this run has read, with its fingerprint


def read_text(path: str) -> str:
    """UTF-8, or the Windows encoding that Excel still writes. Line ends are left alone."""
    if not os.path.exists(path):
        raise ValueError(f"no such file: {path}")
    with open(path, "rb") as f:
        raw = f.read()
    _read[os.path.basename(path)] = hashlib.sha256(raw).hexdigest()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def load_rows(path: str) -> list:
    """A list of dicts from .jsonl, .json, .csv or .tsv. Blank CSV cells are left out of the row."""
    kind, text = os.path.splitext(path)[1].lower(), read_text(path)
    if kind in (".csv", ".tsv"):
        reader = csv.DictReader(io.StringIO(text, newline=""), delimiter="\t" if kind == ".tsv" else ",")
        rows = [{k: v for k, v in r.items() if k is not None and v not in (None, "")} for r in reader]
        rows = [r for r in rows if r]
    elif kind == ".json":
        rows = _parse(text, path, None)
        if isinstance(rows, dict):              # {"events": [...]}: the one list inside is the table
            lists = [v for v in rows.values() if isinstance(v, list) and v and isinstance(v[0], dict)]
            if len(lists) != 1:
                raise ValueError(f"{path}: expected a JSON list of rows")
            rows = lists[0]
    else:                                       # split on newlines alone: model output holds other line breaks
        rows = [_parse(line, path, n) for n, line in enumerate(text.split("\n"), 1) if line.strip()]
    if not rows:
        raise ValueError(f"{path} is empty")
    for n, r in enumerate(rows, 1):
        if not isinstance(r, dict):
            raise ValueError(f"{path} row {n}: expected an object, got {type(r).__name__}")
    return rows


def _parse(text: str, path: str, line):
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        where = f"{path} line {line}" if line else path
        raise ValueError(f"{where}: not JSON ({exc.msg})") from None


def as_binary(value, threshold: float = None):
    """1, 0 or None (blank) from a verdict as people write it: 1, true, "pass", "Yes". A score
    needs a threshold: 0.7 is neither a pass nor a fail until someone says where the line is."""
    if value is None or (isinstance(value, float) and math.isnan(value)) or str(value).strip() == "":
        return None
    text = str(value).strip().lower()
    if threshold is not None:
        try:
            return int(float(text) >= threshold)
        except ValueError:
            pass
    if text in YES:
        return 1
    if text in NO:
        return 0
    raise ValueError(f"{value!r} is not a yes/no verdict" +
                     ("" if threshold is not None else "; for a score, give a threshold"))


def natural(value) -> tuple:
    """Sort key that puts week_2 before week_10."""
    return tuple((0, int(t), "") if t.isdigit() else (1, 0, t)
                 for t in re.split(r"(\d+)", str(value)) if t)


# --------------------------------------------------------------------------
# readings and gates
# --------------------------------------------------------------------------

def state_of(value, low, high, limit, kind: str) -> str:
    """kind: "floor" (at least), "ceiling" (at most) or "within" (no further than the limit
    from zero, either way)."""
    if any(x is None or x != x for x in (value, low, high)):
        return "undefined"
    if kind == "floor":
        settled, fine = low >= limit, value >= limit
    elif kind == "ceiling":
        settled, fine = high <= limit, value <= limit
    elif kind == "within":
        settled, fine = -limit <= low and high <= limit, abs(value) <= limit
    else:
        raise ValueError(f"unknown kind of limit {kind!r}")
    return "verified" if settled else "not settled" if fine else "blocked"


def to_settle(value, low, high, limit, kind: str, n) -> int:
    """About how many units in all would settle an unsettled reading, if the estimate holds.
    An interval shrinks with the square root of the sample; for a rate, how wide it is also
    depends on how near the limit is to 0 or 1. None when no sample would settle it."""
    reaches = {"floor": [(low, value - low, value - limit)], "ceiling": [(high, high - value, limit - value)],
               "within": [(None, value - low, value + limit), (None, high - value, limit - value)]}[kind]
    if not n or any(room <= 0 for _, _, room in reaches):
        return None
    need = 0.0
    for end, reach, room in reaches:
        ratio = (reach / room) ** 2
        if end is not None and 0 < end < 1 and 0 < limit < 1:
            ratio *= limit * (1 - limit) / (end * (1 - end))
        need = max(need, ratio)
    return max(math.ceil(n * need), n + 1)


class Gates:
    """Collects readings. The ones with a limit decide the exit code."""

    def __init__(self, monitor: bool = False):
        self.monitor, self.readings = monitor, []

    def add(self, check: str, subject: str, value, low, high, limit=None, kind: str = "within",
            n: int = None, unit: str = "items", p: float = None, note: str = "", why: str = "",
            signed: bool = None) -> dict:
        """One reading. `n` is the number of independent units behind it and `unit` names them.
        `note` is a detail to print when it is blocked, `why` the reason when there was nothing
        to measure. A signed reading is a difference, printed with its plus or minus."""
        n = None if n is None else int(n)
        r = {"check": check, "subject": str(subject), "value": value, "low": low, "high": high,
             "limit": limit, "kind": kind, "n": n, "unit": unit, "p": p,
             "note": note if value == value else why or note,
             "signed": kind == "within" if signed is None else signed,
             "state": "reported" if limit is None else state_of(value, low, high, limit, kind)}
        if limit is not None:
            r["fails"] = r["state"] != "verified" and (not self.monitor or self._proven(r))
            if r["state"] == "not settled":
                r["to_settle"] = to_settle(value, low, high, limit, kind, n)
        self.readings.append(r)
        return r

    def count(self, check: str, subject: str, hits: int, n: int, limit=None, unit: str = "runs",
              note: str = "") -> dict:
        """A plain fact about these rows, such as how many runs called a forbidden tool. It has
        no interval because it makes no claim about rows not seen."""
        share = hits / n if n else float("nan")
        return self.add(check, subject, share, share, share, limit, "ceiling", n, unit, note=note)

    @staticmethod
    def _proven(r: dict) -> bool:
        if r["state"] == "undefined":
            return True                         # nothing to measure is never good news
        if r["state"] != "blocked":
            return False
        if r["kind"] == "within":
            return r["low"] > 0 or r["high"] < 0
        return r["high"] < r["limit"] if r["kind"] == "floor" else r["low"] > r["limit"]

    @property
    def gated(self) -> list:
        return [r for r in self.readings if r["limit"] is not None]

    @property
    def failures(self) -> list:
        return [describe(r) for r in self.gated if r["fails"]]

    def report(self) -> dict:
        return {"mode": "monitor" if self.monitor else "certify", "passed": not self.failures,
                "failures": self.failures}

    def exit_code(self) -> int:
        return EXIT_FAIL if self.failures else EXIT_OK

    def show(self, say) -> None:
        if not self.gated:
            return
        say(f"\n[{'FAIL' if self.failures else 'PASS'}] gates")
        for r in self.gated:
            say(f"  {'x' if r['fails'] else 'ok':<3}{describe(r)}")


def is_count(r: dict) -> bool:
    """A plain fact about the rows at hand, better said as "3 of 40" than as 0.075."""
    return bool(r.get("n")) and r["kind"] == "ceiling" and r["low"] == r["value"] == r["high"]


def describe(r: dict) -> str:
    """judge_alpha: position bias +0.161 [+0.138, +0.182], limit 0.1: blocked"""
    signed = "+" if r["signed"] else ""
    text = f"{r['subject']}: {r['check']} "
    if r["state"] == "undefined":
        return text + f"can't be measured{' (' + r['note'] + ')' if r['note'] else ''}"
    if is_count(r):
        text += f"{round(r['value'] * r['n'])} of {r['n']}"
    else:
        text += f"{r['value']:{signed}.3f} [{r['low']:{signed}.3f}, {r['high']:{signed}.3f}]"
    if r["limit"] is not None:
        text += f", {'floor' if r['kind'] == 'floor' else 'limit'} {r['limit']:g}: {r['state']}"
    if r["state"] == "not settled" and r.get("to_settle"):
        text += f"; about {rounded(r['to_settle']):,} {r['unit']} would settle it, you have {r['n']:,}"
    elif r["state"] == "blocked" and r["note"]:
        text += f" ({r['note']})"
    return text


def rounded(n: int) -> int:
    """Two significant figures: the estimate is no better than that."""
    place = 10 ** max(len(str(n)) - 2, 0)
    return math.ceil(n / place) * place


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------

def json_safe(x):
    """Plain JSON types, with null for NaN so that a strict parser can read the report."""
    if hasattr(x, "to_dict"):
        x = x.to_dict("index") if hasattr(x, "columns") else x.to_dict()
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [json_safe(v) for v in x]
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        x = x.item()
    return None if isinstance(x, float) and not math.isfinite(x) else x


def write_json(path: str, results: dict) -> None:
    """The report, with the version and a fingerprint of every file it was computed from, so
    that anyone can check they hold the same data. No clock: the same input gives the same
    report, byte for byte."""
    made = {"tool": "llm-eval-harness", "version": VERSION, "inputs": dict(sorted(_read.items()))}
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(json_safe({**results, "made_by": made}), f, indent=2, ensure_ascii=False)


def guarded(main):
    """Any error is exit 2. Python's own code for a crash is 1, which a build would read as
    "the gate failed", and a gate that never ran has said nothing."""
    @functools.wraps(main)
    def run(argv=None) -> int:
        _read.clear()
        try:
            return main(argv)
        except (ValueError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
        except Exception as exc:                        # noqa: BLE001
            print(f"error: unexpected {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    return run
