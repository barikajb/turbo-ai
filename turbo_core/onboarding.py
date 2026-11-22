"""First-run welcome: one simple question, asked once.

The first time someone runs `turbo` in a terminal, TURBO asks how they want
to use it:

    1. Start now - no login          (free, nothing to set up)
    2. Log in - faster, heavy work   (free account, one click in the browser)

The answer is saved in ~/.turbo/config.json ("setup_done"), so it's never
asked again. People who chose no login get a gentle /login suggestion when
they start something heavy (big files, multi-file fixes, building a
project), at most once per session.
"""

from __future__ import annotations

import os
import sys
from typing import Callable

from .config import ConfigManager

HEAVY_CONTEXT_CHARS = 6000  # about 2,000 tokens of code

WELCOME = """
Welcome to TURBO, your free coding assistant.

How would you like to use TURBO? You only choose this once.

  1. Start now - no login              free, nothing to set up
     Good for questions, explaining code and everyday fixes.

  2. Log in - faster, for heavy work   free account, one click in your browser
     Faster answers and higher limits for big files, long fixes and building projects.
     No credit card, ever.

Either way TURBO is free, and it hides your keys and passwords before anything is sent.
You can log in later at any time with /login.
"""

NO_LOGIN_DONE = ("You're all set: no login needed. (The free no-login service may log prompts; for "
                 "private code use /private.) For heavy work, /login any time.")
HEAVY_TIP = ("Tip: this is a heavy job. /login (free, one click) gives faster answers and higher limits, "
             "so big tasks like this go smoother.")


def needs_welcome(settings, config: ConfigManager | None = None) -> bool:
    """True the first time TURBO runs for this user, and only then."""
    config = config or ConfigManager()
    saved = config.read_file()
    if saved.get("setup_done"):
        return False
    if os.environ.get("TURBO_PROVIDER", "").strip():
        return False  # set up the older way (`turbo setup`)
    if any(getattr(settings, name, "") for name in ("openrouter_api_key", "groq_api_key", "gemini_api_key")):
        return False  # already connected
    return True


def run_welcome(assistant, ask: Callable[[str], str] = input, out: Callable[[str], None] = print,
                login: Callable[..., str] | None = None, config: ConfigManager | None = None) -> str:
    """Ask the one question. Returns "no_login" or "login"."""
    config = config or ConfigManager()
    out(WELCOME)
    while True:
        try:
            answer = ask("Choose 1 or 2 [1]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = "1"
            out("")
        if answer in ("", "1", "no", "n", "no login", "start"):
            choice = "no_login"
            break
        if answer in ("2", "login", "log in", "l"):
            choice = "login"
            break
        out("Please type 1 or 2.")

    if choice == "login":
        if login is None:
            from .auth import login_openrouter as login
        try:
            key = login(out=out)
        except KeyboardInterrupt:
            key = None
            out("Sign-in cancelled.")
        except Exception as error:  # noqa: BLE001 - login problems must not block using TURBO
            key = None
            out(f"Sign-in didn't finish: {error}")
        if key:
            from .auth import apply_to_assistant

            apply_to_assistant(assistant, openrouter_api_key=key)
            out("✓ Logged in. TURBO will use your free account for faster answers.")
        else:
            choice = "no_login"
            out("No problem: you can use TURBO without logging in, and try /login again any time.")
    if choice == "no_login":
        out(NO_LOGIN_DONE)
    config.save(setup_done=True)
    out("")
    return choice


def maybe_welcome(assistant, interactive: bool | None = None, **kwargs) -> str | None:
    """Show the welcome if this is the first run in an interactive terminal."""
    if interactive is None:
        interactive = sys.stdin.isatty() and sys.stdout.isatty()
    if not interactive or not getattr(assistant.llm, "is_router", False):
        return None
    if not needs_welcome(assistant.settings, kwargs.get("config")):
        return None
    return run_welcome(assistant, **kwargs)


def heavy_tip(assistant, context_chars: int = 0, heavy: bool = False) -> str | None:
    """The /login suggestion for a heavy job, if it applies (once per session)."""
    router = assistant.llm
    if not getattr(router, "is_router", False) or router.private:
        return None
    if any(t.kind == "keyed" for t in router.tiers()):
        return None  # already logged in / connected
    if getattr(assistant, "_heavy_tip_shown", False):
        return None
    if not heavy and context_chars < HEAVY_CONTEXT_CHARS:
        return None
    assistant._heavy_tip_shown = True
    return HEAVY_TIP
