"""Precision code repair: targeted SEARCH/REPLACE edits with undo and checks.

How a repair works:

1. Context first: when you paste a Python or JS/TS error, TURBO finds the
   files and line numbers in it and attaches the 40 lines around each one
   (numbered, `12 | code`) before asking the model, so it doesn't need a
   second round trip to see the code. A short project tree is included too.
2. The model answers with SEARCH/REPLACE blocks: a few exact lines from the
   file and what they become. Not whole files.
3. Each SEARCH must match exactly one place in the file. If it matches
   nowhere or in several places, the model is shown the real lines and
   asked to try again.
4. You see the diff and confirm. The original file is snapshotted first, so
   /undo puts it back exactly.
5. After writing, a quick check runs (python -m py_compile for Python;
   npx tsc --noEmit for TypeScript projects with a tsconfig.json). Errors go
   back to the model to fix.

Limits so a repair can't burn through free usage: at most 8 model calls per
request and 3 repair attempts after a failed check.
"""

from __future__ import annotations

import difflib
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

MAX_STEPS = 8
MAX_REPAIRS = 3
WINDOW = 40
MAX_PRELOAD_FILES = 4
MAX_TREE_ENTRIES = 120
IGNORED_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "env", "dist", "build",
                ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", ".idea", ".vscode", ".next",
                "coverage", ".turbo", "site-packages", ".eggs"}

CODER_PROMPT = """You can edit files on the user's computer. To change a file, reply with one or
more SEARCH/REPLACE blocks in exactly this format:

path/to/file.py
<<<<<<< SEARCH
exact lines copied from the file (3-5 lines including the ones to change)
=======
the new version of those lines
>>>>>>> REPLACE

Rules:
- Put the file path alone on the line before each block, as shown to you.
- SEARCH must match the file exactly, character for character, including
  indentation. Copy the lines; never include the "12 | " line-number prefix.
- Include enough surrounding lines (3-5) that SEARCH matches only one place.
- Make the smallest change that fixes the problem. Don't rewrite whole files.
- To create a new file, use an empty SEARCH section.
- First explain the bug in one or two sentences, then give the blocks."""

BLOCK = re.compile(
    r"(?:^|\n)(?P<path>[^\n<>=]*?)[ \t]*\n(?:```[\w+-]*\n)?<{5,9} ?SEARCH[^\n]*\n(?P<search>.*?)(?:\n)?={5,9}[^\n]*\n"
    r"(?P<replace>.*?)(?:\n)?>{5,9} ?REPLACE[^\n]*", re.DOTALL)

# Python:  File "app/main.py", line 42, in handler
PY_FRAME = re.compile(r'File "(?P<path>[^"]+)", line (?P<line>\d+)')
# JS/TS:   at fn (src/app.ts:12:5)   |   src/app.ts:12:5   |   src/app.ts(12,5): error TS2345
JS_FRAME = re.compile(r"(?P<path>(?:[A-Za-z]:)?[\w./\\@-]+\.(?:[cm]?[jt]sx?|py|vue|svelte))"
                      r"(?::(?P<line>\d+)(?::\d+)?|\((?P<line2>\d+),\d+\))")


# ---- reading -------------------------------------------------------------------------

def numbered(text: str, start: int = 1, end: int | None = None) -> str:
    """Lines start..end (1-based, inclusive) as `  12 | code`."""
    lines = text.splitlines()
    end = len(lines) if end is None else min(end, len(lines))
    start = max(1, start)
    width = len(str(end or 1))
    return "\n".join(f"{n:>{width}} | {lines[n - 1]}" for n in range(start, end + 1))


def read_window(path: Path, line: int, radius: int = WINDOW) -> tuple[int, int, str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    total = len(text.splitlines())
    start, end = max(1, line - radius), min(total, line + radius)
    return start, end, numbered(text, start, end)


def repo_map(root: Path, max_entries: int = MAX_TREE_ENTRIES) -> str:
    """Short project tree, skipping .git, node_modules, __pycache__, .venv, dist, build..."""
    root = Path(root)
    lines: list[str] = [f"{root.name}/"]
    count = 0

    def walk(folder: Path, depth: int) -> bool:
        nonlocal count
        try:
            entries = sorted(folder.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError:
            return True
        for entry in entries:
            if entry.name in IGNORED_DIRS or entry.name.endswith(".egg-info") or \
                    (entry.name.startswith(".") and entry.is_dir()):
                continue
            if count >= max_entries:
                lines.append("  " * depth + "... (more files not shown)")
                return False
            count += 1
            lines.append("  " * depth + entry.name + ("/" if entry.is_dir() else ""))
            if entry.is_dir() and depth < 6 and not walk(entry, depth + 1):
                return False
        return True

    walk(root, 1)
    return "\n".join(lines)


@dataclass
class TraceRef:
    path: Path
    line: int


def parse_traceback(text: str, root: Path | None = None) -> list[TraceRef]:
    """Files and lines mentioned in a pasted error, that exist under root.
    Library files (site-packages, node_modules) are skipped. Innermost
    (most relevant) frames come first."""
    root = Path(root or Path.cwd()).resolve()
    found: list[TraceRef] = []
    for match in list(PY_FRAME.finditer(text)) + list(JS_FRAME.finditer(text)):
        raw = match.group("path")
        line = match.groupdict().get("line") or match.groupdict().get("line2")
        if not line:
            continue
        if re.search(r"site-packages|node_modules|<frozen|^<|internal/", raw):
            continue
        path = Path(raw)
        if not path.is_absolute():
            path = root / path
        try:
            path = path.resolve()
            path.relative_to(root)
        except (OSError, ValueError):
            continue
        if path.is_file():
            ref = TraceRef(path, int(line))
            if all((r.path, r.line) != (ref.path, ref.line) for r in found):
                found.append(ref)
    # Python prints the innermost frame last, so the most useful one is last.
    python_refs = [r for r in found if r.path.suffix == ".py"]
    if python_refs and PY_FRAME.search(text):
        found = list(reversed(found))
    return found


def looks_like_error(text: str) -> bool:
    return bool(re.search(r"Traceback \(most recent call last\)|\b\w*(Error|Exception)\b[:\s]|"
                          r"\n\s+at .+:\d+:\d+|error TS\d+", text))


def preload_context(text: str, root: Path | None = None, guard: Callable[[Path], None] | None = None,
                    max_files: int = MAX_PRELOAD_FILES) -> tuple[str, list[TraceRef]]:
    """Numbered code windows for the files in a pasted error, plus the tree."""
    root = Path(root or Path.cwd()).resolve()
    # One window per file, covering every line the error mentions in it.
    by_file: dict[Path, list[int]] = {}
    for ref in parse_traceback(text, root):
        by_file.setdefault(ref.path, []).append(ref.line)
    parts: list[str] = []
    used: list[TraceRef] = []
    for path, lines in list(by_file.items())[:max_files]:
        if guard is not None:
            try:
                guard(path)
            except (PermissionError, ValueError):  # on the never-send list
                continue
        content = path.read_text(encoding="utf-8", errors="replace")
        total = len(content.splitlines())
        start, end = max(1, min(lines) - WINDOW), min(total, max(lines) + WINDOW)
        if end - start > 4 * WINDOW:  # lines far apart: just around the innermost one
            start, end = max(1, lines[0] - WINDOW), min(total, lines[0] + WINDOW)
        rel = path.relative_to(root).as_posix()
        marks = ", ".join(str(n) for n in sorted(set(lines)))
        parts.append(f"{rel} (lines {start}-{end}; the error mentions line {marks}):\n"
                     f"{numbered(content, start, end)}")
        used.extend(TraceRef(path, n) for n in lines)
    if not parts:
        return "", []
    tree = repo_map(root, max_entries=60)
    return "Project files:\n" + tree + "\n\n" + "\n\n".join(parts), used


# ---- SEARCH / REPLACE -------------------------------------------------------------------

@dataclass
class Edit:
    path: str
    search: str
    replace: str


def parse_edits(reply: str) -> list[Edit]:
    edits = []
    for match in BLOCK.finditer(reply):
        path = match.group("path").strip().strip("`*").strip()
        # "File: app.py" / "Path: app.py" / "In app.py" labels (but not the "in" of inventory.py)
        path = re.sub(r"^(?:(?:File|Path)\s*:\s*|(?:File|Path|In)\s+)", "", path, flags=re.IGNORECASE).strip()
        if not path:
            continue
        search = match.group("search")
        replace = match.group("replace")
        edits.append(Edit(path, _strip_fence(search), _strip_fence(replace)))
    return edits


def _strip_fence(text: str) -> str:
    lines = text.split("\n")
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines)


class EditError(ValueError):
    """An edit can't be applied. The message (for the model) shows the real lines."""


def find_unique(content: str, search: str) -> tuple[int, int]:
    """(start, end) of the only place search occurs in content.

    Tries an exact match first, then one that ignores trailing spaces and
    line-ending differences. Raises EditError on 0 or 2+ matches."""
    if not search.strip():
        raise EditError("SEARCH is empty. Use an empty SEARCH only to create a new file.")
    count = content.count(search)
    if count == 1:
        start = content.index(search)
        return start, start + len(search)
    if count > 1:
        raise EditError(_ambiguous(content, search, count))
    # Forgiving match: same lines, ignoring trailing whitespace.
    lines = content.split("\n")
    wanted = [line.rstrip() for line in search.strip("\n").split("\n")]
    hits = [i for i in range(len(lines) - len(wanted) + 1)
            if [line.rstrip() for line in lines[i:i + len(wanted)]] == wanted]
    if len(hits) == 1:
        start = sum(len(line) + 1 for line in lines[:hits[0]])
        end = start + sum(len(line) + 1 for line in lines[hits[0]:hits[0] + len(wanted)]) - 1
        return start, end
    if len(hits) > 1:
        raise EditError(_ambiguous(content, search, len(hits)))
    raise EditError(_no_match(content, search))


def _ambiguous(content: str, search: str, count: int) -> str:
    return (f"SEARCH matches {count} places in the file, so it's not clear which to change. "
            "Include more surrounding lines so it matches exactly one place.")


def _no_match(content: str, search: str) -> str:
    """Show the lines closest to what the model was looking for."""
    lines = content.split("\n")
    first = next((line.strip() for line in search.split("\n") if line.strip()), "")
    best, best_score = 0, 0.0
    for i, line in enumerate(lines):
        score = difflib.SequenceMatcher(None, line.strip(), first).ratio()
        if score > best_score:
            best, best_score = i, score
    start = max(1, best + 1 - 8)
    end = min(len(lines), best + 1 + 12)
    return ("SEARCH doesn't match the file exactly. Here are the real lines near where you meant "
            f"(copy them exactly, without the line-number prefix):\n{numbered(content, start, end)}")


class UndoManager:
    """Snapshots of files before TURBO changed them, newest last."""

    def __init__(self, limit: int = 50):
        self.stack: list[list[tuple[Path, str | None]]] = []
        self.limit = limit

    def snapshot(self, paths: list[Path]) -> None:
        group = []
        for path in paths:
            path = Path(path)
            previous = path.read_bytes().decode("utf-8", errors="surrogateescape") if path.is_file() else None
            group.append((path, previous))
        self.stack.append(group)
        del self.stack[:-self.limit]

    def undo(self) -> list[Path]:
        """Restore the last change. Returns the files put back."""
        if not self.stack:
            return []
        restored = []
        for path, previous in reversed(self.stack.pop()):
            if previous is None:
                if path.exists():
                    path.unlink()
            else:
                path.write_bytes(previous.encode("utf-8", errors="surrogateescape"))
            restored.append(path)
        return restored

    def __len__(self) -> int:
        return len(self.stack)


@dataclass
class PlannedChange:
    path: Path
    rel: str
    old: str | None   # None: new file
    new: str

    def diff(self) -> str:
        return "".join(difflib.unified_diff(
            (self.old or "").splitlines(keepends=True), self.new.splitlines(keepends=True),
            fromfile=f"a/{self.rel}" if self.old is not None else "/dev/null", tofile=f"b/{self.rel}"))


def plan_edits(edits: list[Edit], root: Path, guard: Callable[[Path], None] | None = None
               ) -> tuple[list[PlannedChange], list[str]]:
    """Work out the new file contents. Returns (changes, problems for the model)."""
    root = Path(root).resolve()
    contents: dict[Path, str | None] = {}
    originals: dict[Path, str | None] = {}
    problems: list[str] = []
    for edit in edits:
        path = (root / edit.path).resolve() if not Path(edit.path).is_absolute() else Path(edit.path).resolve()
        try:
            path.relative_to(root)
        except ValueError:
            problems.append(f"{edit.path}: outside the project folder, so TURBO won't edit it.")
            continue
        if guard is not None:
            try:
                guard(path)
            except (PermissionError, ValueError) as error:
                problems.append(f"{edit.path}: {error}")
                continue
        if path not in contents:
            text = path.read_text(encoding="utf-8", errors="surrogateescape") if path.is_file() else None
            contents[path] = originals[path] = text
        current = contents[path]
        if current is None:
            if edit.search.strip():
                similar = _similar_files(root, edit.path)
                hint = (f" Did you mean {' or '.join(similar)}? Use that exact path." if similar else
                        " Use an empty SEARCH only to create a new file.")
                problems.append(f"{edit.path}: file doesn't exist.{hint}")
                continue
            contents[path] = edit.replace + ("" if edit.replace.endswith("\n") else "\n")
            continue
        if not edit.search.strip():
            problems.append(f"{edit.path}: already exists, so SEARCH can't be empty.")
            continue
        try:
            start, end = find_unique(current, edit.search)
        except EditError as error:
            problems.append(f"{edit.path}: {error}")
            continue
        contents[path] = current[:start] + edit.replace + current[end:]
    changes = []
    for path, new in contents.items():
        if new is not None and new != originals[path]:
            changes.append(PlannedChange(path, path.relative_to(root).as_posix(), originals[path], new))
    return changes, problems


def write_changes(changes: list[PlannedChange], undo: UndoManager) -> None:
    undo.snapshot([c.path for c in changes])
    for change in changes:
        change.path.parent.mkdir(parents=True, exist_ok=True)
        change.path.write_bytes(change.new.encode("utf-8", errors="surrogateescape"))


# ---- checks ----------------------------------------------------------------------------

def verify(paths: list[Path], root: Path, timeout: float = 60) -> str:
    """Quick syntax check of changed files. Returns error output ('' if fine)."""
    root = Path(root)
    errors = []
    for path in paths:
        if path.suffix == ".py" and path.is_file():
            result = _run([sys.executable, "-m", "py_compile", str(path)], root, timeout)
            if result:
                errors.append(result)
    if any(p.suffix in (".ts", ".tsx") for p in paths) and (root / "tsconfig.json").is_file():
        npx = shutil.which("npx")
        if npx:
            result = _run([npx, "--no-install", "tsc", "--noEmit"], root, max(timeout, 120))
            if result:
                errors.append(result)
    return "\n".join(errors).strip()


def _run(command: list[str], cwd: Path, timeout: float) -> str:
    try:
        done = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                              env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    except subprocess.TimeoutExpired:
        return f"{' '.join(command[-3:])} took longer than {timeout:.0f}s."
    except OSError as error:
        return f"Couldn't run {command[0]}: {error}"
    if done.returncode == 0:
        return ""
    return (done.stderr or done.stdout or f"exit code {done.returncode}").strip()[-3000:]


# ---- the repair loop ----------------------------------------------------------------------

@dataclass
class RepairResult:
    applied: list[PlannedChange] = field(default_factory=list)
    steps: int = 0
    repairs: int = 0
    stopped: str = ""        # why the loop ended early ("" = finished cleanly)
    check_errors: str = ""   # last failed check, if any


class RepairSession:
    """Applies the model's SEARCH/REPLACE blocks, with corrections and checks.

    ask_model(feedback) sends feedback to the model (in the same
    conversation) and returns its reply. confirm(changes) shows the diff and
    returns True to write. Everything is capped (MAX_STEPS, MAX_REPAIRS).
    """

    def __init__(self, root: Path, undo: UndoManager, ask_model: Callable[[str], str],
                 confirm: Callable[[list[PlannedChange]], bool], notify: Callable[[str], None] = lambda s: None,
                 guard: Callable[[Path], None] | None = None, check: Callable[[list[Path], Path], str] = verify,
                 max_steps: int = MAX_STEPS, max_repairs: int = MAX_REPAIRS):
        self.root = Path(root).resolve()
        self.undo = undo
        self.ask_model = ask_model
        self.confirm = confirm
        self.notify = notify
        self.guard = guard
        self.check = check
        self.max_steps = max_steps
        self.max_repairs = max_repairs

    def run(self, reply: str, steps_used: int = 1) -> RepairResult:
        result = RepairResult(steps=steps_used)
        while True:
            edits = parse_edits(reply)
            if not edits:
                return result
            changes, problems = plan_edits(edits, self.root, self.guard)
            if problems:
                if not self._can_step(result):
                    return result
                self.notify(f"Edit didn't match ({len(problems)} problem(s)); asking TURBO to correct it...")
                reply = self.ask_model("Some edits couldn't be applied:\n\n" + "\n\n".join(problems) +
                                       "\n\nSend corrected SEARCH/REPLACE blocks for those edits only." +
                                       (" The other edits are fine; include them again too." if changes else ""))
                continue
            if not changes:
                return result
            if not self.confirm(changes):
                result.stopped = "declined"
                return result
            write_changes(changes, self.undo)
            result.applied.extend(changes)
            errors = self.check([c.path for c in changes], self.root)
            if not errors:
                result.check_errors = ""
                return result
            result.check_errors = errors
            if result.repairs >= self.max_repairs:
                result.stopped = f"check still failing after {self.max_repairs} repair attempts"
                return result
            if not self._can_step(result):
                return result
            result.repairs += 1
            self.notify(f"Check failed; asking TURBO to repair it (attempt {result.repairs}/{self.max_repairs})...")
            reply = self.ask_model("The change was applied, but the check failed:\n\n" + errors +
                                   "\n\nFix it with SEARCH/REPLACE blocks against the file as it is now.")

    def _can_step(self, result: RepairResult) -> bool:
        if result.steps >= self.max_steps:
            result.stopped = f"stopped after {self.max_steps} model calls (limit per request)"
            return False
        result.steps += 1
        return True


def _similar_files(root: Path, wanted: str, limit: int = 2) -> list[str]:
    """Existing project files whose names look like wanted (for a mistyped path)."""
    files = []
    for path in root.rglob("*"):
        if len(files) > 2000:
            break
        if path.is_file() and not any(part in IGNORED_DIRS for part in path.relative_to(root).parts):
            files.append(path.relative_to(root).as_posix())
    names = {Path(f).name: f for f in files}
    close = difflib.get_close_matches(Path(wanted).name, list(names), n=limit, cutoff=0.6)
    return [names[name] for name in close]
