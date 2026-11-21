"""Privacy guard for everything TURBO sends to a cloud model.

Three layers, all applied on this computer before a request leaves it:

1. Secrets (API keys, tokens, passwords) are replaced with placeholders such
   as REDACTED_SECRET_1.
2. Personal details (emails, IP addresses, internal host names, your home
   folder path) are replaced the same way, e.g. REDACTED_EMAIL_1.
3. Files matched by .turboignore (plus a built-in list such as .env and
   private keys) are never sent to a cloud model at all.

The real values stay in memory on this computer and are put back into the
answer as it arrives, so diffs and fixes still contain your real code. The
cloud provider only ever sees the placeholders.

Encryption can't do this job: a model has to read plain text to work on it.
HTTPS already protects the trip; this module limits what the provider sees.
"""

from __future__ import annotations

import fnmatch
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

PREFIX = "REDACTED_"

# Known API key / token shapes. Order matters: the more specific first.
SECRET_PATTERNS = [
    re.compile(r"sk-or-v1-[A-Za-z0-9]{16,}"),        # OpenRouter
    re.compile(r"sk-ant-[A-Za-z0-9_-]{16,}"),        # Anthropic
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),            # OpenAI style
    re.compile(r"gsk_[A-Za-z0-9]{16,}"),             # Groq
    re.compile(r"AIza[0-9A-Za-z_-]{35}"),            # Google
    re.compile(r"AKIA[0-9A-Z]{16}"),                 # AWS access key id
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),       # GitHub
    re.compile(r"xox[abprs]-[A-Za-z0-9-]{10,}"),     # Slack
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]+?-----END [A-Z ]*PRIVATE KEY-----"),
]

# NAME = "value" where NAME looks secret (api_key, DB_PASSWORD, authToken...).
# Only literal values are hidden: `token = get_token()` is code, not a secret.
_SECRET_NAME = r"[A-Za-z0-9_.-]*(?:KEY|SECRET|TOKEN|PASSWORD|PASSWD|PWD|CREDENTIALS?)[A-Za-z0-9_]*"
QUOTED_ASSIGNMENT = re.compile(
    r"(?i)(\b" + _SECRET_NAME + r"[\"']?\s*[:=]\s*)([\"'])([^\"'\n]{4,})\2")
# .env style (KEY=value, no spaces around "="); code like `password = form.password` is left alone.
ENV_ASSIGNMENT = re.compile(
    r"(?im)^(\s*(?:export\s+)?" + _SECRET_NAME + r"=)([^\s\"'#()\[\]{}]{4,})\s*$")

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
SAFE_IPS = {"127.0.0.1", "0.0.0.0", "255.255.255.255", "255.255.255.0", "1.1.1.1", "8.8.8.8"}
# Only inside URLs, so code like `threading.local` is left alone.
INTERNAL_HOST = re.compile(
    r"(?<=://)(?:[A-Za-z0-9-]+\.)+(?:internal|local|lan|corp|intranet|home\.arpa)\b", re.IGNORECASE)

# Never sent to a cloud model, whatever .turboignore says.
DEFAULT_IGNORE = [
    ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_ed25519*", "id_ecdsa*",
    "credentials.json", "token.json", "*.keystore", ".netrc", ".npmrc", ".pypirc",
    "secrets/", ".git/", ".turbo/",
]


class PrivacyError(ValueError):
    """A file is on the never-send list. The message is safe to show."""


@dataclass
class Redactor:
    """Swaps sensitive values for placeholders, and back.

    One Redactor lives for the whole session so the same value always gets
    the same placeholder (the model can refer to it consistently).
    """

    hide_personal: bool = True
    home: str = field(default_factory=lambda: str(Path.home()))
    _forward: dict[str, str] = field(default_factory=dict)   # real value -> placeholder
    _back: dict[str, str] = field(default_factory=dict)      # placeholder -> real value
    _counts: dict[str, int] = field(default_factory=dict)

    # ---- hiding ----------------------------------------------------------------------

    def placeholder(self, kind: str, value: str) -> str:
        if value in self._forward:
            return self._forward[value]
        self._counts[kind] = self._counts.get(kind, 0) + 1
        token = f"{PREFIX}{kind}_{self._counts[kind]}"
        self._forward[value] = token
        self._back[token] = value
        return token

    def scrub(self, text: str) -> str:
        """Hide secrets (and personal details) in text."""
        if not text:
            return text
        for pattern in SECRET_PATTERNS:
            text = pattern.sub(lambda m: self.placeholder("SECRET", m.group(0)), text)
        text = QUOTED_ASSIGNMENT.sub(
            lambda m: m.group(1) + m.group(2) + self._keep(m.group(3), "SECRET") + m.group(2), text)
        text = ENV_ASSIGNMENT.sub(lambda m: m.group(1) + self._keep(m.group(2), "SECRET"), text)
        if self.hide_personal:
            text = EMAIL.sub(lambda m: self._keep(m.group(0), "EMAIL"), text)
            text = IPV4.sub(lambda m: m.group(0) if m.group(0) in SAFE_IPS or m.group(0).startswith("127.")
                            else self.placeholder("IP", m.group(0)), text)
            text = INTERNAL_HOST.sub(lambda m: self.placeholder("HOST", m.group(0)), text)
            text = self._hide_home(text)
        return text

    def _keep(self, value: str, kind: str) -> str:
        # Values that are already placeholders stay as they are.
        return value if value.startswith(PREFIX) else self.placeholder(kind, value)

    def _hide_home(self, text: str) -> str:
        home = self.home.rstrip("\\/")
        if len(home) < 4:
            return text
        variants = {home, home.replace("\\", "/"), home.replace("\\", "\\\\")}
        for variant in sorted(variants, key=len, reverse=True):
            if variant and variant in text:
                # Each spelling gets its own placeholder so it comes back exactly.
                text = text.replace(variant, self.placeholder("HOME", variant))
        return text

    def scrub_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cleaned = []
        for message in messages:
            copy = dict(message)
            if isinstance(copy.get("content"), str):
                copy["content"] = self.scrub(copy["content"])
            if copy.get("tool_calls"):
                copy["tool_calls"] = [_map_call(call, self.scrub) for call in copy["tool_calls"]]
            cleaned.append(copy)
        return cleaned

    # ---- restoring -------------------------------------------------------------------

    def restore(self, text: str) -> str:
        if not text or PREFIX not in text or not self._back:
            return text
        return re.sub(PREFIX + r"[A-Z]+_\d+",
                      lambda m: self._back.get(m.group(0), m.group(0)), text)

    def restore_stream(self, pieces: Iterable[str]) -> Iterator[str]:
        """Restore placeholders in a streamed answer, even when one is split
        across pieces: a possibly-unfinished placeholder at the end is held
        back until the next piece arrives."""
        buffer = ""
        for piece in pieces:
            buffer += piece
            cut = _safe_cut(buffer)
            if cut:
                yield self.restore(buffer[:cut])
                buffer = buffer[cut:]
        if buffer:
            yield self.restore(buffer)

    def restore_tool_message(self, message: dict[str, Any]) -> dict[str, Any]:
        copy = dict(message)
        if isinstance(copy.get("content"), str):
            copy["content"] = self.restore(copy["content"])
        if copy.get("tool_calls"):
            copy["tool_calls"] = [_map_call(call, self.restore) for call in copy["tool_calls"]]
        return copy

    @property
    def hidden_count(self) -> int:
        return len(self._back)


def _map_call(call: dict[str, Any], func) -> dict[str, Any]:
    call = dict(call)
    function = dict(call.get("function") or {})
    args = function.get("arguments")
    if isinstance(args, dict):
        function["arguments"] = {k: func(v) if isinstance(v, str) else v for k, v in args.items()}
    elif isinstance(args, str):
        function["arguments"] = func(args)
    call["function"] = function
    return call


_PARTIAL = re.compile(r"R(?:E(?:D(?:A(?:C(?:T(?:E(?:D(?:_[A-Z]*(?:_\d*)?)?)?)?)?)?)?)?)?$")


def _safe_cut(buffer: str) -> int:
    """Index up to which buffer can be released without splitting a placeholder."""
    match = _PARTIAL.search(buffer[-40:])
    if not match:
        return len(buffer)
    return len(buffer) - (len(match.group(0)))


def scrub_secrets(text: str) -> str:
    """One-way scrub: secrets become [REDACTED]. For logs and error messages."""
    for pattern in SECRET_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    text = QUOTED_ASSIGNMENT.sub(lambda m: m.group(1) + m.group(2) + "[REDACTED]" + m.group(2), text)
    return ENV_ASSIGNMENT.sub(lambda m: m.group(1) + "[REDACTED]", text)


# ---- .turboignore -----------------------------------------------------------------------

def load_ignore_patterns(start: Path | str | None = None) -> list[str]:
    """Built-in patterns, plus .turboignore in the TURBO home folder and in
    the current folder or any folder above it (like .gitignore)."""
    from .config import turbo_home

    patterns = list(DEFAULT_IGNORE)
    files = [turbo_home() / ".turboignore"]
    folder = Path(start or Path.cwd()).resolve()
    for parent in [folder, *folder.parents]:
        files.append(parent / ".turboignore")
    seen = set()
    for path in files:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if line and not line.startswith("#"):
                patterns.append(line)
    return patterns


def is_ignored(path: Path | str, patterns: list[str] | None = None) -> str | None:
    """The pattern that blocks this path, or None if it may be sent."""
    patterns = load_ignore_patterns() if patterns is None else patterns
    target = Path(path).expanduser()
    try:
        target = target.resolve()
    except OSError:
        pass
    parts = [p for p in target.as_posix().split("/") if p]
    name = target.name
    blocked = None
    for raw in patterns:
        negate = raw.startswith("!")
        pattern = raw[1:] if negate else raw
        if _matches(pattern, name, parts, target):
            blocked = None if negate else raw
    return blocked


def _matches(pattern: str, name: str, parts: list[str], target: Path) -> bool:
    folder_only = pattern.endswith("/")
    pattern = pattern.strip("/")
    if not pattern:
        return False
    case = os.name == "nt"
    norm = (lambda s: s.lower()) if case else (lambda s: s)
    pattern_n = norm(pattern)
    if "/" in pattern:
        # Anchored-ish: match the end of the path.
        joined = norm("/".join(parts))
        return any(fnmatch.fnmatchcase(joined, form) for form in (
            pattern_n, "*/" + pattern_n, pattern_n + "/*", "*/" + pattern_n + "/*"))
    folders = parts[:-1]
    if folder_only:
        return any(fnmatch.fnmatchcase(norm(p), pattern_n) for p in folders) or \
            (target.is_dir() and fnmatch.fnmatchcase(norm(name), pattern_n))
    return fnmatch.fnmatchcase(norm(name), pattern_n) or \
        any(fnmatch.fnmatchcase(norm(p), pattern_n) for p in folders)


def guard_path(path: Path | str, cloud: bool = True) -> None:
    """Raise PrivacyError if this file must not be sent to a cloud model."""
    if not cloud:
        return
    pattern = is_ignored(path)
    if pattern:
        raise PrivacyError(
            f"{Path(path).name} is on TURBO's never-send list ({pattern!r}), so it won't be sent to a "
            "cloud model. Use /private to work on it with local Ollama, or edit .turboignore.")
