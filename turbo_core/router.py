"""ModelRouter: one chat client over a chain of free model services.

The chain, best first (tiers without a key are skipped):

    1. Groq            your free key (/connect or `turbo setup`)   fast, ~1000 requests/day
    2. OpenRouter      1-click free key (/login)                   model "openrouter/free"
    3. Gemini          optional free key (/connect), off by default; takes very large prompts
    4. Kilo            no login needed                             ~200 requests/hour
    5. Pollinations    no login needed
    6. LLM7            no login needed                             small allowance
    7. Local Ollama    on this computer, private, uses RAM

So TURBO works right after `pip install`, with nothing to set up, and a
free login makes it faster and more private. In /private mode only local
Ollama is used and nothing leaves the computer.

When a service hits its free limit, has a server problem or times out, the
user is asked what to do next, with estimated times (the same question the
fallback chain asks; see fallback.py). Their choice is remembered until the
first service is free again.

Before anything is sent to a cloud service, secrets and personal details are
replaced with placeholders (privacy.Redactor) and put back into the answer
on this computer.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from .fallback import (
    DEFAULT_SECONDS,
    MAX_WAIT_OPTION,
    Decision,
    LimitReached,
    Option,
    RequestCancelled,
    estimate_tokens,
    format_seconds,
)
from .llm import (
    LLMAuthError,
    LLMConnectionError,
    LLMError,
    LLMInputTooLarge,
    LLMModelNotFound,
    LLMRateLimited,
    LLMServerError,
    LLMTimeout,
)
from .privacy import Redactor

try:
    import psutil
except ImportError:  # pragma: no cover - psutil is a dependency
    psutil = None

GB = 1024 ** 3
LOW_RAM_BYTES = 4 * GB
LARGE_PROMPT_TOKENS = 6000
ANONYMOUS_SECONDS = 6.0  # rough answer time for the no-login services

# Errors that mean "try another service".
FAILOVER_ERRORS = (LLMRateLimited, LLMServerError, LLMTimeout, LLMConnectionError, LLMAuthError,
                   LLMModelNotFound, LLMInputTooLarge)


@dataclass
class TierSpec:
    name: str
    label: str
    base_url: str
    models: dict[str, list[str]]        # role ("chat" / "code") -> models, best first
    kind: str = "anonymous"             # "keyed", "anonymous" or "local"
    key_field: str = ""                 # Settings field holding the key (keyed tiers)
    anonymous_key: str = ""             # sent as the bearer token by no-login services
    note: str = ""


TIERS: list[TierSpec] = [
    TierSpec("groq", "Groq", "https://api.groq.com/openai/v1",
             # Used only if Groq's model list can't be fetched (it's normally ranked live).
             {"code": ["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
              "chat": ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]},
             kind="keyed", key_field="groq_api_key", note="your free key"),
    TierSpec("openrouter", "OpenRouter", "https://openrouter.ai/api/v1",
             {"code": ["openrouter/free"], "chat": ["openrouter/free"]},
             kind="keyed", key_field="openrouter_api_key", note="free models only"),
    TierSpec("gemini", "Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai",
             {"code": ["gemini-2.5-flash"], "chat": ["gemini-2.5-flash"]},
             kind="keyed", key_field="gemini_api_key", note="optional"),
    TierSpec("kilo", "Kilo", "https://api.kilo.ai/api/gateway",
             {"code": ["kilo-auto/free"], "chat": ["kilo-auto/free"]},
             anonymous_key="anonymous", note="free, no login"),
    TierSpec("pollinations", "Pollinations", "https://text.pollinations.ai/openai",
             {"code": ["openai"], "chat": ["openai"]}, note="free, no login"),
    TierSpec("llm7", "LLM7", "https://api.llm7.io/v1",
             {"code": ["default"], "chat": ["default"]}, note="free, no login, small allowance"),
]
TIER_BY_NAME = {tier.name: tier for tier in TIERS}
LOCAL = TierSpec("local", "Ollama on this computer", "", {}, kind="local")

LOCAL_HELP = (
    "TURBO couldn't reach Ollama on this computer.\n\n"
    "  • Start it: open the Ollama app, or run  ollama serve\n"
    "  • Not installed? Get it free from https://ollama.com, then run\n"
    "      ollama pull qwen2.5-coder:1.5b\n"
    "  • Or use a free cloud model instead: /login (1 click) or /private off"
)


class LocalUnavailable(LLMConnectionError):
    """Local Ollama can't be used. The message explains how to fix it."""

    panel = True


@dataclass
class Candidate:
    tier: TierSpec
    model: str

    @property
    def key(self) -> tuple[str, str]:
        return (self.tier.name, self.model)

    @property
    def backend(self) -> str:
        return "local" if self.tier.kind == "local" else "cloud"

    def describe(self) -> str:
        if self.tier.kind == "local":
            return f"{self.model} on this computer"
        return f"{self.tier.label} ({self.model})"


def pick_local_model(role: str, installed: list[str], configured: str = "",
                     available_bytes: int | None = None) -> str | None:
    """Local model for this request: the configured one, else by free RAM:
    under 4 GB free -> qwen2.5-coder:1.5b, otherwise qwen2.5-coder:3b."""
    if configured:
        return configured
    if not installed:
        return None
    if available_bytes is None and psutil is not None:
        available_bytes = psutil.virtual_memory().available
    low = available_bytes is not None and available_bytes < LOW_RAM_BYTES
    order = ["qwen2.5-coder:1.5b", "qwen2.5-coder:3b"] if low else ["qwen2.5-coder:3b", "qwen2.5-coder:1.5b"]
    if role == "chat":
        order += ["llama3.2:3b", "llama3.2:1b"] if not low else ["llama3.2:1b", "llama3.2:3b"]
    for name in order:
        if name in installed:
            return name
    return installed[0]


class ModelRouter:
    """Same interface as OllamaClient / OpenAICompatClient (chat, chat_stream,
    chat_tools, ...), plus choose() for the fallback question."""

    is_router = True
    provider = "auto"

    def __init__(self, settings, client_factory: Callable[[TierSpec, str], Any] | None = None,
                 local_factory: Callable[[], Any] | None = None, clock: Callable[[], float] = time.monotonic,
                 ram: Callable[[], int | None] | None = None, redactor: Redactor | None = None):
        self.settings = settings
        self.settings_getter: Callable[[], Any] | None = None
        self.client_factory = client_factory or self._default_client
        self.local_factory = local_factory
        self.clock = clock
        self.ram = ram or _available_ram
        self.redactor = redactor or Redactor()
        self.private = bool(getattr(settings, "private_mode", False))
        self.cooldowns: dict[tuple[str, str], float] = {}
        self.route: tuple[Candidate, float] | None = None   # user's pick, until the first is free
        self.one_shot: Candidate | None = None
        self.speeds: dict[tuple[str, str], float] = {}
        self.decisions: dict[str, Decision] = {}
        self.last_route_note: str | None = None
        self.last_tier: Candidate | None = None
        self.last_done_reason: str | None = None
        self.context_tokens = getattr(settings, "max_context_tokens", 16384)
        self._clients: dict[str, Any] = {}
        self._model_lists: dict[str, tuple[list[str], float]] = {}
        self._local: tuple[Any, list[str], float] | None = None

    # ---- setup -----------------------------------------------------------------------

    def bind(self, settings_getter: Callable[[], Any]) -> None:
        self.settings_getter = settings_getter

    def _settings(self):
        return self.settings_getter() if self.settings_getter else self.settings

    def set_private(self, on: bool) -> None:
        self.private = on
        self.route = None
        self.one_shot = None

    def tiers(self) -> list[TierSpec]:
        """Cloud tiers usable right now (keyed ones only with a key), in order."""
        settings = self._settings()
        preferred = getattr(settings, "provider", "auto")
        usable = []
        for tier in TIERS:
            if tier.kind == "keyed" and not self._key(tier):
                continue
            usable.append(tier)
        # A provider chosen in `turbo setup` goes first.
        usable.sort(key=lambda t: 0 if t.name == preferred else 1)
        return usable

    def _key(self, tier: TierSpec) -> str:
        settings = self._settings()
        key = getattr(settings, tier.key_field, "") if tier.key_field else ""
        if not key and tier.kind == "keyed" and getattr(settings, "provider", "") == tier.name:
            key = getattr(settings, "api_key", "")
        return key or ""

    def _models(self, tier: TierSpec, role: str) -> list[str]:
        models = list(tier.models.get(role, []))
        if tier.name == "groq":
            # Groq retires models often: rank what it offers today instead.
            from .cloud import rank_models

            live = self._live_models(tier)
            if live:
                models = rank_models(tier.name, live, role)[:3]
        settings = self._settings()
        if getattr(settings, "provider", "") == tier.name:
            # The models picked in `turbo setup` come first.
            mine = settings.code_model if role == "code" else settings.chat_model
            if mine:
                models = [mine] + [m for m in models if m != mine]
        return models

    def _live_models(self, tier: TierSpec) -> list[str]:
        """The service's current model list, checked at most every 30 minutes."""
        now = self.clock()
        cached = self._model_lists.get(tier.name)
        if cached and now - cached[1] < 1800:
            return cached[0]
        try:
            models = list(self.client(tier).list_models())
        except (LLMError, AttributeError, TypeError):
            models = []
        self._model_lists[tier.name] = (models, now)
        return models

    def _default_client(self, tier: TierSpec, key: str):
        from .cloud import OpenAICompatClient

        settings = self._settings()
        return OpenAICompatClient(
            provider=tier.name, api_key=key or tier.anonymous_key, base_url=tier.base_url,
            timeout=min(getattr(settings, "timeout_seconds", 120), 120),
            max_context_tokens=max(getattr(settings, "max_context_tokens", 16384), 32768),
            anonymous=tier.kind == "anonymous", label=tier.label,
            extra_headers={"X-Title": "TURBO"} if tier.name == "openrouter" else None,
            proxy=getattr(settings, "proxy", ""),
        )

    def client(self, tier: TierSpec):
        if tier.kind == "local":
            local = self._local_status()
            if local is None:
                raise LocalUnavailable(LOCAL_HELP)
            return local[0]
        key = self._key(tier)
        cache_key = f"{tier.name}:{key[-6:]}"
        if cache_key not in self._clients:
            self._clients[cache_key] = self.client_factory(tier, key)
        return self._clients[cache_key]

    # ---- candidates --------------------------------------------------------------------

    def _role(self, model: str) -> str:
        settings = self._settings()
        return "code" if model and model == getattr(settings, "code_model", None) else "chat"

    def candidates(self, role: str, needed_tokens: int = 0) -> list[Candidate]:
        """Every place this request could go, best first (ignoring cooldowns)."""
        if self.private:
            model = self._local_model(role)
            return [Candidate(LOCAL, model)] if model else []
        cloud = [Candidate(tier, model) for tier in self.tiers() for model in self._models(tier, role)]
        if needed_tokens > LARGE_PROMPT_TOKENS:
            # Big prompt: Gemini (if connected) handles long context best.
            cloud.sort(key=lambda c: 0 if c.tier.name == "gemini" else 1)
        local_model = self._local_model(role)
        return cloud + ([Candidate(LOCAL, local_model)] if local_model else [])

    def _cooling(self, candidate: Candidate) -> float:
        return max(0.0, self.cooldowns.get(candidate.key, 0) - self.clock())

    def _token_limit(self, candidate: Candidate) -> int | None:
        if candidate.backend == "local":
            return None
        try:
            limits = getattr(self.client(candidate.tier), "limits", {}) or {}
        except LLMError:
            return None
        return (limits.get(candidate.model) or {}).get("limit_tokens")

    def _fits(self, candidate: Candidate, needed: int) -> bool:
        limit = self._token_limit(candidate)
        return not (limit and needed > limit)

    # ---- the client interface ---------------------------------------------------------------

    def chat(self, messages, model, temperature=0.2, max_tokens=None, expected_output_chars=0) -> str:
        candidate = self._prepare(messages, model, expected_output_chars, max_tokens)
        client, outgoing = self._outgoing(candidate, messages)
        reply = self._timed(candidate, model, messages, lambda: client.chat(
            outgoing, model=candidate.model, temperature=temperature, max_tokens=max_tokens,
            expected_output_chars=expected_output_chars))
        self.last_done_reason = getattr(client, "last_done_reason", None)
        return self._incoming(candidate, reply)

    def chat_tools(self, messages, model, tools, temperature=0.1, max_tokens=1024) -> dict[str, Any]:
        candidate = self._prepare(messages, model, 0, max_tokens)
        client, outgoing = self._outgoing(candidate, messages)
        reply = self._timed(candidate, model, messages, lambda: client.chat_tools(
            outgoing, candidate.model, tools, temperature=temperature, max_tokens=max_tokens))
        if candidate.backend == "cloud":
            reply = self.redactor.restore_tool_message(reply)
        return reply

    def chat_stream(self, messages, model, temperature=0.2, max_tokens=None,
                    expected_output_chars=0) -> Iterator[str]:
        candidate = self._prepare(messages, model, expected_output_chars, max_tokens)
        client, outgoing = self._outgoing(candidate, messages)
        start = self.clock()
        self.last_done_reason = None
        try:
            pieces = iter(client.chat_stream(outgoing, model=candidate.model, temperature=temperature,
                                             max_tokens=max_tokens,
                                             expected_output_chars=expected_output_chars))
            # Errors arrive before the first word, so nothing has been shown
            # yet and the request can be redone somewhere else.
            first = next(pieces)
        except StopIteration:
            self._success(candidate, client, start)
            return
        except FAILOVER_ERRORS as error:
            if isinstance(error, LimitReached):
                raise
            raise self._failure(model, candidate, error, messages, expected_output_chars, max_tokens) from error

        def rest() -> Iterator[str]:
            yield first
            yield from pieces

        stream = self.redactor.restore_stream(rest()) if candidate.backend == "cloud" else rest()
        yield from stream
        self.last_done_reason = getattr(client, "last_done_reason", None)
        self._success(candidate, client, start)

    # ---- privacy ----------------------------------------------------------------------------

    def _outgoing(self, candidate: Candidate, messages):
        client = self.client(candidate.tier)
        if candidate.backend == "cloud":
            messages = self.redactor.scrub_messages(messages)
        return client, messages

    def _incoming(self, candidate: Candidate, text: str) -> str:
        return self.redactor.restore(text) if candidate.backend == "cloud" else text

    # ---- routing ------------------------------------------------------------------------------

    def _prepare(self, messages, model, expected_output_chars, max_tokens) -> Candidate:
        """Pick where this request goes; raise LimitReached if the user must choose."""
        self.last_route_note = None
        role = self._role(model)
        needed = estimate_tokens(messages, expected_output_chars, max_tokens)
        if self.one_shot is not None:
            candidate, self.one_shot = self.one_shot, None
            self.last_route_note = f"answered by {candidate.describe()}"
            return candidate

        options = self.candidates(role, needed)
        if not options:
            if self.private:
                raise LocalUnavailable(LOCAL_HELP + "\n\nPrivate mode is on, so cloud models aren't used.")
            raise LocalUnavailable(LOCAL_HELP)

        if self.route is not None:
            chosen, until = self.route
            now = self.clock()
            if now < until and not self._cooling(chosen):
                self.last_route_note = (f"answered by {chosen.describe()} while {options[0].describe()} "
                                        f"resets (about {format_seconds(until - now)} left)")
                return chosen
            self.route = None
            if now >= until:
                self.last_route_note = f"back to {options[0].describe()}"

        first = options[0]
        if self._cooling(first):
            raise self._decision(model, first, None, needed)
        if not self._fits(first, needed):
            raise LimitReached(self._too_large(model, first, needed))
        return first

    def _timed(self, candidate: Candidate, requested: str, messages, call: Callable[[], Any]):
        start = self.clock()
        try:
            result = call()
        except FAILOVER_ERRORS as error:
            if isinstance(error, LimitReached):
                raise
            raise self._failure(requested, candidate, error, messages, 0, None) from error
        self._success(candidate, self.client(candidate.tier), start)
        return result

    def _success(self, candidate: Candidate, client, start: float) -> None:
        seconds = self.clock() - start
        previous = self.speeds.get(candidate.key)
        self.speeds[candidate.key] = seconds if previous is None else previous * 0.6 + seconds * 0.4
        self.last_tier = candidate

    def _failure(self, requested, candidate: Candidate, error: Exception, messages, expected_output_chars,
                 max_tokens) -> Exception:
        """Turn an error into the question for the user (or a clear message)."""
        if candidate.backend == "local":
            if isinstance(error, LLMConnectionError) and not isinstance(error, LocalUnavailable):
                self._local = None
                return LocalUnavailable(LOCAL_HELP)
            return error
        needed = estimate_tokens(messages or [], expected_output_chars, max_tokens)
        if isinstance(error, LLMInputTooLarge):
            limit = getattr(error, "limit", None)
            if limit:
                limits = getattr(self.client(candidate.tier), "limits", None)
                if isinstance(limits, dict):
                    limits.setdefault(candidate.model, {})["limit_tokens"] = limit
            return LimitReached(self._too_large(requested, candidate, getattr(error, "requested", None) or needed,
                                                limit))
        wait = getattr(error, "retry_after", None)
        if isinstance(error, (LLMAuthError, LLMModelNotFound)):
            wait = 3600.0  # won't fix itself soon
        elif wait is None:
            wait = 60.0
        self.cooldowns[candidate.key] = self.clock() + wait
        return self._decision(requested, candidate, error, needed)

    def _reason(self, error: Exception | None) -> str:
        if isinstance(error, LLMRateLimited) or error is None:
            return "reached its free limit"
        if isinstance(error, LLMAuthError):
            return "rejected the key (run /login or /connect again)"
        if isinstance(error, LLMModelNotFound):
            return "doesn't offer that model any more"
        if isinstance(error, LLMTimeout):
            return "took too long to answer"
        if isinstance(error, LLMServerError):
            return "is having server problems"
        return "can't be reached right now"

    def _estimate(self, candidate: Candidate) -> float:
        default = DEFAULT_SECONDS["local"] if candidate.backend == "local" else (
            ANONYMOUS_SECONDS if candidate.tier.kind == "anonymous" else DEFAULT_SECONDS["cloud"])
        return self.speeds.get(candidate.key, default)

    def _alternatives(self, role: str, exclude: set[tuple[str, str]], needed: int,
                      check_fit: bool = False) -> list[Option]:
        options: list[Option] = []
        seen_tiers = set()
        for candidate in self.candidates(role, needed):
            if candidate.key in exclude or self._cooling(candidate) or candidate.tier.name in seen_tiers:
                continue
            if check_fit and not self._fits(candidate, needed):
                continue
            seen_tiers.add(candidate.tier.name)
            if candidate.backend == "local":
                label = (f"Continue now with {candidate.model} on this computer "
                         "(free, private, no limit, slower, uses 1-3 GB of RAM)")
            else:
                extra = " - free, no login; may log prompts" if candidate.tier.kind == "anonymous" else ""
                label = f"Continue now with {candidate.tier.label} ({candidate.model}){extra}"
            options.append(Option("switch", label, self._estimate(candidate), model=candidate.model,
                                  backend=candidate.backend, tier=candidate.tier.name))
        # Keep the list short: two cloud choices and local.
        cloud = [o for o in options if o.backend == "cloud"][:2]
        local = [o for o in options if o.backend == "local"][:1]
        return cloud + local

    def _decision(self, requested: str, failed: Candidate, error: Exception | None, needed: int) -> LimitReached:
        role = self._role(requested)
        options = self._alternatives(role, {failed.key}, needed)
        wait = self._cooling(failed)
        if 0 < wait <= MAX_WAIT_OPTION:
            option = Option("wait", f"Wait for {failed.tier.label}", wait + self._estimate(failed),
                            wait_seconds=wait, model=failed.model, backend="cloud", tier=failed.tier.name)
            options.append(option)
        options.append(Option("cancel", "Cancel"))
        resets = f" (resets in about {format_seconds(wait)})" if wait and not isinstance(
            error, (LLMAuthError, LLMModelNotFound)) else ""
        advice = ""
        if not any(o.kind == "switch" for o in options):
            advice = ("Tip: /login connects a free OpenRouter account in one click, and /connect adds a "
                      "free Groq key; both have their own free limits.")
        decision = Decision(message=f"{failed.describe()} {self._reason(error)}{resets}.", options=options,
                            requested_model=requested, failed_model=failed.model, advice=advice,
                            failed_tier=failed.tier.name)
        self._remember(decision)
        return LimitReached(decision)

    def _too_large(self, requested: str, failed: Candidate, needed: int, limit: int | None = None) -> Decision:
        limit = limit or self._token_limit(failed) or needed
        options = self._alternatives(self._role(requested), {failed.key}, needed, check_fit=True)
        options.append(Option("cancel", "Cancel (then select less code and try again)"))
        decision = Decision(
            kind="too_large",
            message=(f"This request is about {needed:,} tokens, more than {failed.describe()}'s free limit "
                     f"of {limit:,} tokens per minute."),
            advice="Selecting less code (just the part you need help with) keeps requests within the free "
                   "limit and gets faster answers.",
            options=options, requested_model=requested, failed_model=failed.model,
            failed_tier=failed.tier.name)
        self._remember(decision)
        return decision

    def _remember(self, decision: Decision) -> None:
        self.decisions[decision.id] = decision
        while len(self.decisions) > 20:
            self.decisions.pop(next(iter(self.decisions)))

    def choose(self, decision: Decision | str, option: Option | int | str) -> Option:
        """Apply the user's choice (a Decision or its id; an Option, index or kind)."""
        if isinstance(decision, str):
            if decision not in self.decisions:
                raise LLMError("That choice has expired. Send the request again.")
            decision = self.decisions[decision]
        if isinstance(option, int):
            option = decision.options[option]
        elif isinstance(option, str):
            option = next((o for o in decision.options if o.kind == option), None) or decision.options[0]
        if option.kind == "cancel":
            raise RequestCancelled("Cancelled.")
        if option.kind == "switch":
            tier_name = option.tier or ("local" if option.backend == "local" else "")
            tier = LOCAL if tier_name == "local" else TIER_BY_NAME.get(tier_name)
            if tier is None:
                raise LLMError("That choice has expired. Send the request again.")
            candidate = Candidate(tier, option.model or "")
            if decision.kind == "too_large":
                self.one_shot = candidate
            else:
                failed_key = (decision.failed_tier, decision.failed_model)
                until = self.cooldowns.get(failed_key, 0)
                self.route = (candidate, until if until > self.clock() else self.clock() + 60)
        return option

    # ---- status and the rest of the client interface -------------------------------------------

    def describe_chain(self) -> list[tuple[str, str]]:
        """(tier label, state) rows for /status."""
        if self.private:
            model = self._local_model("code")
            return [("Ollama on this computer", f"private mode · {model}" if model else
                     "private mode · Ollama not running")]
        rows = []
        for tier in self.tiers():
            cooling = max((self._cooling(Candidate(tier, m)) for m in self._models(tier, "code")), default=0)
            state = f"at limit, resets in {format_seconds(cooling)}" if cooling else "ready"
            rows.append((f"{tier.label}", f"{state} · {tier.note}"))
        model = self._local_model("code")
        rows.append(("Ollama on this computer", f"ready · {model}" if model else "not running (optional)"))
        return rows

    @property
    def active_label(self) -> str:
        if self.private:
            return "Ollama (private mode)"
        if self.route is not None:
            return self.route[0].describe()
        options = self.candidates("chat")
        return options[0].tier.label if options else "no model available"

    def limits_report(self) -> list[dict[str, Any]]:
        report = []
        for tier in self.tiers():
            client = self._clients.get(f"{tier.name}:{self._key(tier)[-6:]}")
            limits = getattr(client, "limits", {}) if client is not None else {}
            for model in self._models(tier, "code") + [m for m in self._models(tier, "chat")
                                                          if m not in self._models(tier, "code")]:
                info = limits.get(model, {})
                cooling = self._cooling(Candidate(tier, model))
                if not info and not cooling:
                    continue
                report.append({**{k: v for k, v in info.items() if k != "at"},
                               "model": f"{tier.label}: {model}", "cooling_seconds": cooling})
        return report

    def model_details(self) -> list[dict[str, Any]]:
        names = []
        for candidate in self.candidates("code") + self.candidates("chat"):
            name = candidate.model if candidate.backend == "local" else f"{candidate.tier.name}/{candidate.model}"
            if name not in names:
                names.append(name)
        return [{"name": n, "size": 0, "parameters": "", "quantization": ""} for n in names]

    def list_models(self) -> list[str]:
        return [m["name"] for m in self.model_details()]

    def loaded_models(self) -> list[dict[str, Any]]:
        local = self._local_status() if self.private else None
        return local[0].loaded_models() if local else []

    def warm(self, model: str) -> None:
        if self.private:
            local = self._local_status()
            if local is not None:
                target = self._local_model(self._role(model))
                if target:
                    try:
                        local[0].warm(target)
                    except LLMError:
                        pass

    def supports_tools(self, name: str) -> bool | None:
        return True

    def pull(self, name, on_progress=None) -> None:
        local = self._local_status()
        if local is None:
            raise LocalUnavailable(LOCAL_HELP)
        local[0].pull(name, on_progress)
        self._local = None

    def unload(self, name: str) -> None:
        local = self._local_status()
        if local is None:
            raise LLMError("Nothing to unload: Ollama isn't running.")
        local[0].unload(name)

    @property
    def label(self) -> str:
        return "Free model chain"

    # ---- local Ollama --------------------------------------------------------------------------

    def _local_status(self) -> tuple[Any, list[str], float] | None:
        now = self.clock()
        if self._local and now - self._local[2] < 60:
            return self._local
        if self.local_factory is None:
            return None
        try:
            client = self.local_factory()
            models = client.list_models()
        except Exception:  # noqa: BLE001 - any failure just means "not available"
            self._local = None
            return None
        self._local = (client, models, now) if models else None
        return self._local

    def _local_model(self, role: str) -> str | None:
        local = self._local_status()
        if local is None:
            return None
        configured = getattr(self._settings(), "ollama_model", "")
        if configured and configured not in local[1]:
            configured = ""
        return pick_local_model(role, local[1], configured, self.ram())


def _available_ram() -> int | None:
    if psutil is None:
        return None
    try:
        return psutil.virtual_memory().available
    except Exception:  # noqa: BLE001
        return None
