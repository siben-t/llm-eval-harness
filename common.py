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

import argparse
import csv
import functools
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile

VERSION = "2.1.0"
EXIT_OK, EXIT_FAIL, EXIT_BAD_INPUT = 0, 1, 2
YES = {"1", "1.0", "true", "pass", "passed", "yes", "y", "correct", "success", "good"}
NO = {"0", "0.0", "false", "fail", "failed", "no", "n", "incorrect", "failure", "bad"}


class _Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        given = namespace.__dict__.setdefault("_given", set())
        if option_string and self.dest in given:
            parser.error(f"{option_string} is given twice, and only one would be used")
        given.add(self.dest)
        setattr(namespace, self.dest, values)


class Parser(argparse.ArgumentParser):
    """An option given twice is an error. argparse goes by the last one without a word, and the
    first of two --used files would then never be checked."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for name in (None, "store"):
            self.register("action", name, _Once)


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

_read = {}                      # every file this run has read, with its fingerprint
_NOTE = "EVAL_VERDICT_FILE"     # where a command in a process of its own leaves its verdict


def read_text(path: str) -> str:
    """UTF-8, or what Windows still writes: UTF-16 from PowerShell, cp1252 from Excel. Line ends are
    left alone."""
    if not os.path.exists(path):
        raise ValueError(f"no such file: {path}")
    with open(path, "rb") as f:
        raw = f.read()
    _read[os.path.abspath(path)] = hashlib.sha256(raw).hexdigest()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def load_rows(path: str) -> list:
    """A list of dicts from .jsonl, .json, .csv or .tsv. Blank CSV cells are left out of the row."""
    kind, text = os.path.splitext(path)[1].lower(), read_text(path)
    if kind in (".csv", ".tsv"):
        rows = _table(text, path, "\t" if kind == ".tsv" else ",")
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


def cells(text: str, sep: str) -> list:
    """The rows of a table, by the usual quoting rules and strictly: a quote that never closes
    would swallow every row after it. One that closes some lines further on does the same more
    quietly, and shows, because the lines it swallowed look like rows of this table. Tab-separated
    files are often written without quoting, so there a quote may be just a quote."""
    lines = re.split(r"\r\n|\r|\n", text)
    plain = [x.split(sep) for x in lines if x.strip()]
    unquoted = sep == "\t" and len({len(r) for r in plain}) == 1           # how Google Sheets writes a .tsv
    reader, rows, spans, last = csv.reader(io.StringIO(text, newline=""), delimiter=sep, strict=True), [], [], 0
    try:
        for row in reader:
            if any(row):
                rows.append(row)
                if reader.line_num > last + 1:
                    spans.append((last + 1, reader.line_num))
            last = reader.line_num
    except csv.Error as exc:
        if unquoted:
            return plain
        raise ValueError(f"line {last + 1}: {exc}") from None
    a_row, sure = _row_test(rows, sep) if spans else (None, None)
    for start, end in spans:
        if (any if sure else all)(a_row(line) for line in lines[start:end]):
            if unquoted:
                return plain
            raise ValueError(f"line {start}: a quote opens there and closes on line {end}, with whole rows in between. If "
                             "that is one cell, save the table as .jsonl")
    return rows


def _row_test(rows: list, sep: str) -> tuple:
    """(does this line look like a row of the table?, is the answer worth much?). Prose has a space
    after a comma, doesn't begin with something like an id, and doesn't have a verdict where the
    verdicts are. That last one is what makes the answer worth something."""
    def shape(cell, digits=False):                  # q17 and q4 look alike, and Then looks like neither
        text = re.sub(r"[^\W\d_]+(?: [^\W\d_]+)*", "a", cell.strip())
        return re.sub(r"\d", "9", text) if digits else re.sub(r"\d+", "9", text)
    width, body = len(rows[0]), [r for r in rows[1:] if len(r) == len(rows[0])]
    columns = list(zip(*body))
    few = [c for c in range(1, width) if body and len(set(columns[c])) <= min(12, len(body) / 2)]
    ids = {shape(v) for v in columns[0]} if body else set()
    seen = {c: {shape(v, True) for v in columns[c]} for c in few}

    def a_row(line: str) -> bool:
        got = line.replace('"', "").split(sep)
        return (len(got) == width > 1 and shape(got[0]) in ids and not any(c[:1] == " " for c in got[1:])
                and all(shape(got[c], True) in seen[c] for c in few))
    return a_row, bool(few)


def _table(text: str, path: str, sep: str) -> list:
    try:
        names, *rows = cells(text, sep) or [[]]
    except ValueError as exc:
        raise ValueError(f"{path} {exc}") from None
    twice = sorted({c for c in names if c and names.count(c) > 1})
    if twice:
        raise ValueError(f"{path}: two columns are called {twice[0]!r}")
    for n, row in enumerate(rows, 1):
        if any(row[len(names):]):               # a comma that lost its quotes: the rest of the row is one column on
            raise ValueError(f"{path} row {n}: {len(row)} cells under {len(names)} column names")
    return [{k: v for k, v in zip(names, row) if v != ""} for row in rows]


def _parse(text: str, path: str, line):
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        where = f"{path} line {line}" if line else path
        raise ValueError(f"{where}: not JSON ({exc.msg})") from None


def as_id(value):
    """An id as text, or None if blank. 7, "7" and the 7.0 that pandas writes for it when another
    row has a blank there are one item."""
    if isinstance(value, (dict, list)):
        raise ValueError(f"an id must be text or a number, got {str(value)[:60]}")
    if value is None or value != value:
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return re.sub(r"^(-?\d+)\.0+$", r"\1", str(value).strip()) or None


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


_COUNTERS = {"batch", "run", "round", "wave", "version", "iteration", "iter", "release", "step", "sprint", "build", "epoch", "phase"}


def in_order(names) -> list:
    """Batch names from first to last, when they say so beyond doubt: the year comes first, as in
    2026-09 or 2026-Q4, or they are numbers that follow one another, as in week_9 and week_10. By
    the alphabet "Oct 2026" comes before "Sep 2026" and 1/5/2026 before 12/5/2025, and by number
    month 1 comes before month 12, also when it is the January after. A check on the latest batch
    would then look at an old one. ValueError when the order can't be told."""
    names = list(dict.fromkeys(names))
    numbers = {n: re.findall(r"\d+", n) for n in names}
    key = {n: tuple(map(int, found)) for n, found in numbers.items()}
    fields = list(zip(*numbers.values()))
    moving = [f for f in fields if len(set(f)) > 1]
    sure = len(names) < 2
    if moving and len({re.sub(r"\d+", "#", n) for n in names}) == 1 and len(set(key.values())) == len(names):
        at = sorted(map(int, moving[0]))
        words = [w.lower() for w in re.findall(r"[A-Z]?[^\W\d_A-Z]+|[^\W\d_]+", names[0])]
        dated = len(set(map(len, fields[0]))) == 1 and all(
            re.fullmatch(r"(19|20)\d\d((0[1-9]|1[0-2])([0-3]\d(\d{4}(\d\d)?)?)?)?", f) for f in fields[0])
        version = all(re.fullmatch(r"v\d+(\.\d+)*", n.strip().lower()) for n in names)
        stamps = len(moving) == 1 and all(len(f) in (10, 13) for f in moving[0])                    # seconds since 1970
        follow = len(moving) == 1 and at == list(range(at[0], at[0] + len(at)))
        # twelve months, four quarters, two halves: a whole cycle may have begun with any of them
        cycle = at[-1] if at[0] == 1 else 0
        whole = {"h", "half", "sem", "semester"} & set(words) if cycle == 2 else \
            cycle in (4, 12, 52, 53) and not (_COUNTERS >= set(words) and (words or cycle == 4))
        sure = dated or version or stamps or (follow and not whole)
    if not sure:
        raise ValueError(f"which of these batches is the latest? Their names don't say: {', '.join(names[:6])}"
                         f"{', ...' if len(names) > 6 else ''}. Name them in order with --batches FIRST,...,LAST, or call them "
                         "2026-09, 2026-10")
    return sorted(names, key=key.get)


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


def to_settle(value, low, high, limit, kind: str, n, at=None) -> int:
    """About how many units in all would settle an unsettled reading, if the estimate holds.
    None when no sample would.

    `at(k)` gives the interval that k units like these would have, and then it is looked up.
    Without it: an interval shrinks with the square root of the sample, and for a rate how wide
    it is also depends on how near the limit is to 0 or 1."""
    reaches = {"floor": [(low, value - low, value - limit)], "ceiling": [(high, high - value, limit - value)],
               "within": [(None, value - low, value + limit), (None, high - value, limit - value)]}[kind]
    if not n or any(room <= 0 for _, _, room in reaches):
        return None
    if at is not None:
        few, many = n, 2 * n
        while many <= 1_000_000 and state_of(*at(many), limit, kind) != "verified":
            few, many = many, 2 * many
        while many - few > max(1, few // 100):
            mid = (few + many) // 2
            few, many = (few, mid) if state_of(*at(mid), limit, kind) == "verified" else (mid, many)
        if many <= 1_000_000:
            return many
    need = 0.0
    for end, reach, room in reaches:
        ratio = (reach / room) ** 2
        if end is not None and 0 < end < 1 and 0 < limit < 1:
            ratio *= limit * (1 - limit) / (end * (1 - end))
        need = max(need, ratio)
    return max(math.ceil(n * need), n + 1)


class Gates:
    """Collects readings. The ones with a limit decide the exit code.

    `limits` is what the user asked for, by option: {"--fail-drift": 0.10}. A reading names the
    option it answers to. An option that no reading answered was asked for and never checked,
    and that is an error."""

    def __init__(self, limits: dict = None, monitor: bool = False):
        self.limits = {flag: limit for flag, limit in (limits or {}).items() if limit is not None}
        for flag, limit in self.limits.items():
            if not 0 <= limit <= 1:
                raise ValueError(f"{flag} {limit:g}: a limit lies between 0 and 1, so ten percent is 0.10")
        self.monitor, self.readings, self.answered = monitor, [], set()

    def add(self, check: str, subject: str, value, low, high, gate: str = None, kind: str = "within",
            n: int = None, unit: str = "items", p: float = None, note: str = "", why: str = "",
            signed: bool = None, margin: bool = False, at=None) -> dict:
        """One reading. `n` is the number of independent units behind it and `unit` names them.
        `note` is a detail to print when it is blocked, `why` the reason when there was nothing
        to measure. A signed reading is a difference, printed with its plus or minus. With
        `margin` the limit says how far below zero is still fine. `at`: see to_settle."""
        limit = self.limits.get(gate)
        self.answered.add(gate)
        if margin and limit is not None:
            limit = -limit or 0.0
        n = None if n is None else int(n)
        r = {"check": check, "subject": str(subject), "value": value, "low": low, "high": high,
             "limit": limit, "kind": kind, "n": n, "unit": unit, "p": p,
             "note": note if value == value else why or note,
             "signed": kind == "within" if signed is None else signed,
             "state": "reported" if limit is None else state_of(value, low, high, limit, kind)}
        if limit is not None:
            r["fails"] = r["state"] != "verified" and (not self.monitor or self._proven(r))
            if r["state"] == "not settled":
                r["to_settle"] = to_settle(value, low, high, limit, kind, n, at)
        self.readings.append(r)
        return r

    def count(self, check: str, subject: str, hits: int, n: int, gate: str = None, unit: str = "runs",
              note: str = "") -> dict:
        """A plain fact about these rows, such as how many runs called a forbidden tool. It has
        no interval because it makes no claim about rows not seen."""
        share = hits / n if n else float("nan")
        return self.add(check, subject, share, share, share, gate, "ceiling", n, unit, note=note)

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

    def close(self, results: dict, say, path: str = None) -> int:
        """Print the gates, write the report, and return the exit code."""
        unanswered = [flag for flag in self.limits if flag not in self.answered]
        if unanswered:
            raise ValueError(f"{', '.join(unanswered)}: the data has nothing to check that on")
        results["readings"] = self.readings
        if self.gated:
            results["gates"] = {"mode": "monitor" if self.monitor else "certify", "passed": not self.failures,
                                "failures": self.failures}
            say(f"\n[{'FAIL' if self.failures else 'PASS'}] gates")
            for r in self.gated:
                say(f"  {'x' if r['fails'] else 'ok':<3}{describe(r)}")
        if path:
            write_json(path, results)
            say(f"\nWrote {path}")
        return EXIT_FAIL if self.failures else EXIT_OK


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


def p_text(p: float) -> str:
    """No p-value is zero."""
    return "p < 0.0001" if p < 0.0001 else f"p = {p:.4f}"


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


def fingerprints(read: dict) -> dict:
    """{name: sha256}. A file goes by its own name, or by as much of its path as it takes to tell
    it from another one: old/results.json and new/results.json."""
    parts = {path: path.replace("\\", "/").split("/") for path in read}
    out = {}
    for path, mine in parts.items():
        k = next(k for k in range(1, len(mine) + 1) if sum(p[-k:] == mine[-k:] for p in parts.values()) == 1)
        out["/".join(mine[-k:])] = read[path]
    return dict(sorted(out.items()))


def write_json(path: str, results: dict) -> None:
    """The report, with the version and a fingerprint of every file it was computed from, so
    that anyone can check they hold the same data. No clock: the same input gives the same
    report, byte for byte."""
    made = {"tool": "llm-eval-harness", "version": VERSION, "inputs": fingerprints(_read)}
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(json_safe({**results, "made_by": made}), f, indent=2, ensure_ascii=False)


def run_apart(script: str, argv):
    """Run this command again in a process of its own and believe only the verdict it wrote down:
    its exit code, or None in that process, where the work is to be done. For a command that
    runs code from outside, such as a grader. Whatever that code does, os._exit(0) included, a
    run that didn't finish is a 2."""
    if run_apart.inside:
        return None
    argv = sys.argv[1:] if argv is None else argv
    sys.stdout.flush()
    with tempfile.TemporaryDirectory() as tmp:
        note = os.path.join(tmp, "verdict")
        subprocess.run([sys.executable, os.path.abspath(script), *map(str, argv)],
                       env=dict(os.environ, PYTHONIOENCODING="utf-8", **{_NOTE: note}))
        try:
            with open(note, encoding="utf-8") as f:
                return int(f.read())
        except (OSError, ValueError):
            raise ValueError("the run was ended before it finished, by the grader or by something it ran") from None


run_apart.inside = False


def guarded(main):
    """Any error is exit 2. Python's own code for a crash is 1, which a build would read as
    "the gate failed", and a gate that never ran has said nothing. The same goes for an exit(0)
    that came from anywhere but --help."""
    @functools.wraps(main)
    def run(argv=None) -> int:
        _read.clear()
        note = os.environ.pop(_NOTE, None)
        run_apart.inside = note is not None
        given, code = sys.argv[1:] if argv is None else list(map(str, argv)), EXIT_BAD_INPUT
        try:
            code = main(argv)
        except (ValueError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
        except SystemExit as exc:                       # argparse: --help is 0, a bad option 2
            if exc.code != EXIT_BAD_INPUT and not {"-h", "--help"} & set(given):
                print(f"error: something called exit({exc.code}) before the gates were read", file=sys.stderr)
            elif note is None:
                raise
            else:
                code = exc.code or EXIT_OK
        except Exception as exc:                        # noqa: BLE001
            print(f"error: unexpected {type(exc).__name__}: {exc}", file=sys.stderr)
        if note:
            sys.stdout.flush()
            with open(note, "w", encoding="utf-8") as f:
                f.write(str(code))
        return code
    return run
