import base64
import hashlib
import json
import os
import threading
import unittest
from unittest import mock
from urllib.parse import parse_qs, urlparse

import requests

from turbo_core import auth
from turbo_core.config import ConfigManager, Settings, mask_key
from turbo_core.llm import LLMAuthError

from tests.helpers import temp_dir

HOME_VARS = {k: os.environ[k] for k in ("USERPROFILE", "HOME", "HOMEDRIVE", "HOMEPATH") if k in os.environ}


class FakeKeyServer:
    def __init__(self, status=200, body=None):
        self.status = status
        self.body = body if body is not None else {"key": "sk-or-v1-" + "a" * 40}
        self.posted = None

    def post(self, url, json=None, timeout=None):
        self.posted = (url, json)
        response = mock.Mock(status_code=self.status)
        response.json.return_value = self.body
        return response


class PkceTests(unittest.TestCase):
    def test_challenge_is_s256_of_verifier(self):
        verifier, challenge = auth.make_pkce()
        self.assertGreaterEqual(len(verifier), 43)
        expected = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        self.assertEqual(challenge, expected)
        self.assertNotIn("=", verifier + challenge)
        self.assertNotEqual(auth.make_pkce()[0], verifier)

    def test_auth_url(self):
        url = auth.auth_url("http://localhost:5000/callback", "abc")
        query = parse_qs(urlparse(url).query)
        self.assertTrue(url.startswith("https://openrouter.ai/auth?"))
        self.assertEqual(query["callback_url"], ["http://localhost:5000/callback"])
        self.assertEqual(query["code_challenge_method"], ["S256"])


class LoginFlowTests(unittest.TestCase):
    def run_login(self, query="code=one-time-code", http=None):
        config = ConfigManager(temp_dir(self) / "config.json")
        http = http or FakeKeyServer()
        seen = {}

        def browser(url):
            params = parse_qs(urlparse(url).query)
            seen["callback"] = params["callback_url"][0]
            seen["challenge"] = params["code_challenge"][0]

            def visit():
                callback = seen["callback"].replace("localhost", "127.0.0.1")
                seen["page"] = requests.get(f"{callback}?{query}", timeout=5).text

            threading.Thread(target=visit).start()

        key = auth.login_openrouter(out=lambda text: None, open_browser=browser, config=config, http=http,
                                    timeout=10)
        return key, config, http, seen

    def test_full_flow_saves_key(self):
        key, config, http, seen = self.run_login()
        self.assertTrue(key.startswith("sk-or-v1-"))
        self.assertEqual(config.read_file()["openrouter_api_key"], key)
        url, body = http.posted
        self.assertEqual(url, "https://openrouter.ai/api/v1/auth/keys")
        self.assertEqual(body["code"], "one-time-code")
        self.assertEqual(body["code_challenge_method"], "S256")
        digest = hashlib.sha256(body["code_verifier"].encode()).digest()
        self.assertEqual(base64.urlsafe_b64encode(digest).rstrip(b"=").decode(), seen["challenge"])
        self.assertTrue(seen["callback"].startswith("http://localhost:"))

    def test_denied_sign_in(self):
        with self.assertRaises(auth.LoginError):
            self.run_login(query="error=access_denied")

    def test_rejected_code(self):
        with self.assertRaises(auth.LoginError):
            self.run_login(http=FakeKeyServer(status=403))

    def test_missing_key(self):
        with self.assertRaises(auth.LoginError):
            self.run_login(http=FakeKeyServer(body={}))

    def test_timeout(self):
        config = ConfigManager(temp_dir(self) / "config.json")
        with self.assertRaises(auth.LoginError):
            auth.login_openrouter(out=lambda t: None, open_browser=lambda u: None, config=config, timeout=0.3)
        self.assertEqual(config.read_file(), {})


class ConnectTests(unittest.TestCase):
    def test_saves_a_working_key(self):
        config = ConfigManager(temp_dir(self) / "config.json")
        key = auth.connect_key("groq", lambda prompt: "gsk_" + "k" * 30, out=lambda t: None,
                               open_browser=lambda u: None, config=config, validate=lambda p, k: 12)
        self.assertEqual(config.read_file()["groq_api_key"], key)

    def test_rejected_key_is_not_saved(self):
        config = ConfigManager(temp_dir(self) / "config.json")

        def validate(provider, key):
            raise LLMAuthError("bad key")

        answers = iter(["bad1", "bad2", "bad3"])
        self.assertIsNone(auth.connect_key("gemini", lambda p: next(answers), out=lambda t: None,
                                           open_browser=lambda u: None, config=config, validate=validate))
        self.assertEqual(config.read_file(), {})

    def test_empty_input_cancels(self):
        config = ConfigManager(temp_dir(self) / "config.json")
        self.assertIsNone(auth.connect_key("groq", lambda p: "", out=lambda t: None,
                                           open_browser=lambda u: None, config=config))


class ConfigManagerTests(unittest.TestCase):
    def test_save_load_and_remove(self):
        config = ConfigManager(temp_dir(self) / "sub" / "config.json")
        with mock.patch.dict(os.environ, HOME_VARS, clear=True):
            config.save(groq_api_key="gsk_abc", private_mode=True)
            self.assertEqual(config.load(), {"groq_api_key": "gsk_abc", "private_mode": True})
            config.save(private_mode=None)
            self.assertEqual(config.load(), {"groq_api_key": "gsk_abc"})
        self.assertEqual(json.loads(config.path.read_text(encoding="utf-8")), {"groq_api_key": "gsk_abc"})

    def test_environment_wins(self):
        config = ConfigManager(temp_dir(self) / "config.json")
        config.save(groq_api_key="from-file", proxy="http://file:1")
        env = {**HOME_VARS, "GROQ_API_KEY": "from-env", "HTTPS_PROXY": "http://env:2"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(config.load()["groq_api_key"], "from-env")
            self.assertEqual(config.load()["proxy"], "http://env:2")

    def test_rejects_unknown_and_multiline(self):
        config = ConfigManager(temp_dir(self) / "config.json")
        with self.assertRaises(ValueError):
            config.save(nonsense="x")
        with self.assertRaises(ValueError):
            config.save(proxy="a\nb")

    def test_broken_file_is_ignored(self):
        config = ConfigManager(temp_dir(self) / "config.json")
        config.path.write_text("{not json", encoding="utf-8")
        self.assertEqual(config.read_file(), {})

    @unittest.skipIf(os.name == "nt", "file modes are a Unix feature")
    def test_file_is_private(self):
        config = ConfigManager(temp_dir(self) / "config.json")
        config.save(groq_api_key="x")
        self.assertEqual(config.path.stat().st_mode & 0o777, 0o600)

    def test_settings_read_config_and_default_to_free_chain(self):
        home = temp_dir(self)
        ConfigManager(home / "config.json").save(openrouter_api_key="sk-or-v1-x", private_mode=True,
                                                 ollama_model="qwen2.5-coder:1.5b")
        with mock.patch.dict(os.environ, {**HOME_VARS, "TURBO_HOME": str(home)}, clear=True):
            settings = Settings.from_env()
        self.assertEqual(settings.provider, "auto")
        self.assertEqual(settings.openrouter_api_key, "sk-or-v1-x")
        self.assertTrue(settings.private_mode)
        self.assertEqual(settings.ollama_model, "qwen2.5-coder:1.5b")
        self.assertNotIn("sk-or-v1-x", repr(settings))

    def test_existing_groq_setup_is_imported(self):
        home = temp_dir(self)
        (home / ".env").write_text("TURBO_PROVIDER=groq\nTURBO_API_KEY=gsk_old\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {**HOME_VARS, "TURBO_HOME": str(home)}, clear=True):
            settings = Settings.from_env()
        self.assertEqual(settings.groq_api_key, "gsk_old")

    def test_mask_key(self):
        self.assertEqual(mask_key(""), "not set")
        masked = mask_key("gsk_" + "x" * 40 + "WXYZ")
        self.assertTrue(masked.endswith("WXYZ"))
        self.assertNotIn("x" * 5, masked)


if __name__ == "__main__":
    unittest.main()
