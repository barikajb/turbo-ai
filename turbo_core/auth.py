"""Connecting free accounts: `turbo login` / `/login` and `/connect`.

/login is OpenRouter's 1-click sign-in (OAuth with PKCE):

1. TURBO makes a random secret (the "verifier") and its SHA-256 hash (the
   "challenge").
2. It listens on a random port on this computer (localhost only) and opens
   https://openrouter.ai/auth?callback_url=...&code_challenge=... in your browser.
3. You sign in (free, no card) and click Authorize. OpenRouter sends the
   browser back to TURBO's local page with a one-time code.
4. TURBO swaps the code plus the secret for an API key, and saves it in
   ~/.turbo/config.json. The code is useless without the secret, which never
   leaves this computer.

/connect adds a free Groq or Google Gemini key: it opens the key page in
your browser, you paste the key (hidden), TURBO checks it with one small
request and saves it.
"""

from __future__ import annotations

import base64
import hashlib
import html
import secrets
import socket
import threading
import time
import webbrowser
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Callable
from urllib.parse import parse_qs, urlencode, urlparse

import requests

from .config import ConfigManager, mask_key
from .llm import LLMAuthError, LLMError

OPENROUTER_AUTH_URL = "https://openrouter.ai/auth"
OPENROUTER_KEYS_URL = "https://openrouter.ai/api/v1/auth/keys"
LOGIN_TIMEOUT = 300  # seconds to finish signing in

CONNECT = {
    "groq": {"label": "Groq", "url": "https://console.groq.com/keys", "field": "groq_api_key",
             "note": "Free, no card. Fast, about 1,000 requests a day per model."},
    "gemini": {"label": "Google Gemini", "url": "https://aistudio.google.com/apikey", "field": "gemini_api_key",
               "note": "Free, no card. Optional: used for very large prompts. Google may use free-tier "
                       "prompts to improve its products."},
}

SUCCESS_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>TURBO connected</title>
<style>body{font-family:system-ui,sans-serif;background:#0f0f17;color:#e8e8f0;display:flex;
align-items:center;justify-content:center;height:100vh;margin:0}div{text-align:center}
h1{color:#af87ff;font-size:1.6rem}p{color:#9a9ab0}</style></head><body><div>
<h1>Connected to turbo-ai!</h1><p>You can close this tab and go back to your terminal.</p>
</div></body></html>"""

ERROR_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>TURBO</title></head>
<body style="font-family:system-ui,sans-serif"><h1>Sign-in didn't finish</h1><p>{message}</p>
<p>Go back to the terminal and run <code>/login</code> again.</p></body></html>"""


class LoginError(LLMError):
    """Sign-in failed. The message is safe to show."""


def make_pkce() -> tuple[str, str]:
    """(code_verifier, S256 code_challenge), both URL-safe base64 without padding."""
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode("ascii")
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def auth_url(callback_url: str, challenge: str) -> str:
    return OPENROUTER_AUTH_URL + "?" + urlencode({
        "callback_url": callback_url, "code_challenge": challenge, "code_challenge_method": "S256"})


class _Callback:
    """Shared result between the local servers and the waiting thread."""

    def __init__(self):
        self.code: str | None = None
        self.error: str | None = None
        self.done = threading.Event()


def _handler(result: _Callback):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server API
            parsed = urlparse(self.path)
            host = (self.headers.get("Host") or "").split(":")[0].strip("[]").lower()
            if host not in ("localhost", "127.0.0.1", "::1") or parsed.path != "/callback":
                self._send(404, "<h1>Not found</h1>")
                return
            query = parse_qs(parsed.query)
            code = (query.get("code") or [""])[0]
            if code:
                if not result.done.is_set():
                    result.code = code
                    result.done.set()
                self._send(200, SUCCESS_PAGE)
            else:
                message = (query.get("error_description") or query.get("error") or ["No code was returned."])[0]
                result.error = message
                result.done.set()
                self._send(400, ERROR_PAGE.format(message=html.escape(message)))

        def _send(self, status: int, body: str) -> None:
            data = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):  # keep the terminal quiet
            pass

    return Handler


class _IPv6Server(HTTPServer):
    address_family = socket.AF_INET6


def _start_servers(result: _Callback) -> tuple[list[HTTPServer], int]:
    """Listen on a free port on 127.0.0.1, and on ::1 too when possible
    (browsers may resolve "localhost" to either). Never on other interfaces."""
    handler = _handler(result)
    first = HTTPServer(("127.0.0.1", 0), handler)
    port = first.server_address[1]
    servers = [first]
    if socket.has_ipv6:
        try:
            servers.append(_IPv6Server(("::1", port), handler))
        except OSError:
            pass
    for server in servers:
        server.timeout = 0.5
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True).start()
    return servers, port


def exchange_code(code: str, verifier: str, http=requests) -> str:
    """Swap the one-time code (plus our secret verifier) for an API key."""
    try:
        response = http.post(OPENROUTER_KEYS_URL, json={
            "code": code, "code_verifier": verifier, "code_challenge_method": "S256"}, timeout=30)
    except requests.exceptions.RequestException as error:
        raise LoginError("Couldn't reach OpenRouter to finish signing in. Check your internet.") from error
    if response.status_code >= 400:
        raise LoginError(f"OpenRouter didn't accept the sign-in (HTTP {response.status_code}). "
                         "Run /login again.")
    try:
        key = (response.json() or {}).get("key", "")
    except ValueError:
        key = ""
    if not key or not isinstance(key, str):
        raise LoginError("OpenRouter didn't send back a key. Run /login again.")
    return key


def login_openrouter(out: Callable[[str], None] = print, open_browser: Callable[[str], Any] = webbrowser.open,
                     config: ConfigManager | None = None, http=requests,
                     timeout: float = LOGIN_TIMEOUT) -> str:
    """Run the whole sign-in. Returns the new key (already saved)."""
    verifier, challenge = make_pkce()
    result = _Callback()
    servers, port = _start_servers(result)
    try:
        callback = f"http://localhost:{port}/callback"
        url = auth_url(callback, challenge)
        out("Opening OpenRouter in your browser. Sign in (free, no card needed) and click Authorize.")
        out(f"If the browser doesn't open, visit:\n  {url}")
        try:
            open_browser(url)
        except Exception:  # noqa: BLE001 - headless/SSH: the printed link still works
            pass
        out(f"Waiting for you to finish (up to {int(timeout // 60)} minutes, Ctrl+C to cancel)...")
        deadline = time.monotonic() + timeout
        while not result.done.wait(0.2):
            if time.monotonic() > deadline:
                raise LoginError("Sign-in timed out. Run /login again when you're ready.")
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
    if result.error or not result.code:
        raise LoginError(f"Sign-in didn't finish: {result.error or 'no code returned'}.")
    key = exchange_code(result.code, verifier, http=http)
    (config or ConfigManager()).save(openrouter_api_key=key)
    return key


# ---- /connect --------------------------------------------------------------------------

def validate_key(provider: str, key: str) -> int:
    """Number of free models the key can use. Raises LLMAuthError if rejected."""
    from .cloud import OpenAICompatClient

    return len(OpenAICompatClient(provider, key, timeout=30).list_models())


def connect_key(provider: str, ask_secret: Callable[[str], str], out: Callable[[str], None] = print,
                open_browser: Callable[[str], Any] = webbrowser.open, config: ConfigManager | None = None,
                validate: Callable[[str, str], int] = validate_key) -> str | None:
    """Guided key setup for Groq or Gemini. Returns the saved key, or None."""
    info = CONNECT[provider]
    out(f"{info['label']}: {info['note']}")
    out(f"Opening {info['url']} - create a key there, copy it, and paste it here.")
    out("Do NOT add a credit card or payment method: without one there is nothing to charge.")
    try:
        open_browser(info["url"])
    except Exception:  # noqa: BLE001
        pass
    for _attempt in range(3):
        key = (ask_secret(f"Paste your {info['label']} key (hidden, Enter to cancel): ") or "").strip()
        if not key:
            out("Nothing saved.")
            return None
        try:
            count = validate(provider, key)
        except LLMAuthError:
            out(f"{info['label']} didn't accept that key. Copy it again from {info['url']}.")
            continue
        except LLMError as error:
            out(f"Couldn't check the key: {error}")
            return None
        path = (config or ConfigManager()).save(**{info["field"]: key})
        out(f"✓ Key works ({count} free models). Saved {mask_key(key)} to {path}.")
        return key
    out("Giving up after 3 tries. Nothing saved.")
    return None


def apply_to_assistant(assistant, **keys: str) -> None:
    """Use newly saved keys right away in the running session."""
    assistant.settings = replace(assistant.settings, **keys)
