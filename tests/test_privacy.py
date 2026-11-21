import os
import unittest
from pathlib import Path
from unittest import mock

from turbo_core.privacy import PrivacyError, Redactor, guard_path, is_ignored, scrub_secrets

from tests.helpers import temp_dir

HOME_VARS = {k: os.environ[k] for k in ("USERPROFILE", "HOME", "HOMEDRIVE", "HOMEPATH") if k in os.environ}


class ScrubSecretsTests(unittest.TestCase):
    def test_known_key_shapes_are_redacted(self):
        samples = [
            "sk-abcdefghijklmnop1234",
            "sk-or-v1-0123456789abcdef0123456789abcdef",
            "gsk_ABCDEFGHIJKLMNOPQRSTUV",
            "AIza" + "B" * 35,
            "AKIA" + "ABCDEFGHIJKLMNOP",
        ]
        for secret in samples:
            with self.subTest(secret=secret[:8]):
                cleaned = scrub_secrets(f"key here: {secret} done")
                self.assertNotIn(secret, cleaned)
                self.assertIn("[REDACTED]", cleaned)

    def test_secret_assignments_are_redacted(self):
        text = 'DB_PASSWORD = "hunter2!"\napiToken: "abc12345"\nexport SECRET_KEY=s3cr3tvalue\n'
        cleaned = scrub_secrets(text)
        for value in ("hunter2!", "abc12345", "s3cr3tvalue"):
            self.assertNotIn(value, cleaned)
        self.assertIn("DB_PASSWORD", cleaned)  # the name stays, so the code still reads right

    def test_code_that_is_not_a_secret_is_left_alone(self):
        text = "token = get_token()\npassword_field = form.password\nx = threading.local()\n"
        self.assertEqual(scrub_secrets(text), text)


class RedactorTests(unittest.TestCase):
    def setUp(self):
        self.redactor = Redactor(home=r"C:\Users\someone")

    def test_round_trip_restores_everything(self):
        text = ('API_KEY = "sk-abcdefghijklmnop1234"\nmail bob@example.com via http://db.corp.internal:5432 '
                'at 10.0.0.5\nC:\\Users\\someone\\proj\\a.py and C:/Users/someone/x\n')
        hidden = self.redactor.scrub(text)
        for value in ("sk-abcdefghijklmnop1234", "bob@example.com", "db.corp.internal", "10.0.0.5", "someone"):
            self.assertNotIn(value, hidden)
        self.assertEqual(self.redactor.restore(hidden), text)

    def test_same_value_same_placeholder(self):
        first = self.redactor.scrub("a@b.com")
        second = self.redactor.scrub("again a@b.com")
        self.assertEqual(first, "REDACTED_EMAIL_1")
        self.assertEqual(second, "again REDACTED_EMAIL_1")

    def test_loopback_and_public_dns_ips_are_kept(self):
        self.assertEqual(self.redactor.scrub("127.0.0.1 and 8.8.8.8"), "127.0.0.1 and 8.8.8.8")

    def test_stream_restore_handles_split_placeholders(self):
        hidden = self.redactor.scrub('key = "sk-abcdefghijklmnop1234" and me@x.org')
        for size in (1, 2, 3, 5, 7):
            with self.subTest(size=size):
                pieces = [hidden[i:i + size] for i in range(0, len(hidden), size)]
                self.assertEqual("".join(self.redactor.restore_stream(pieces)),
                                 'key = "sk-abcdefghijklmnop1234" and me@x.org')

    def test_messages_are_copied_not_changed(self):
        messages = [{"role": "user", "content": "my key sk-abcdefghijklmnop1234"}]
        cleaned = self.redactor.scrub_messages(messages)
        self.assertIn("REDACTED_SECRET_1", cleaned[0]["content"])
        self.assertIn("sk-abcdefghijklmnop1234", messages[0]["content"])

    def test_tool_call_arguments_are_restored(self):
        hidden = self.redactor.scrub("x@y.com")
        message = {"role": "assistant", "content": "",
                   "tool_calls": [{"function": {"name": "write_file", "arguments": {"content": hidden}}}]}
        restored = self.redactor.restore_tool_message(message)
        self.assertEqual(restored["tool_calls"][0]["function"]["arguments"]["content"], "x@y.com")


class TurboIgnoreTests(unittest.TestCase):
    def test_builtin_never_send_list(self):
        for name in (".env", "config/.env.local", "id_rsa", "server.pem", "secrets/db.txt", "credentials.json"):
            with self.subTest(name=name):
                self.assertTrue(is_ignored(name, patterns=None))
        self.assertIsNone(is_ignored("src/main.py"))

    def test_turboignore_file_adds_patterns(self):
        project = temp_dir(self)
        (project / ".turboignore").write_text("# private stuff\nprivate/\n*.sqlite\n!keep.sqlite\n",
                                              encoding="utf-8")
        (project / "private").mkdir()
        home = temp_dir(self)
        with mock.patch.dict(os.environ, {**HOME_VARS, "TURBO_HOME": str(home)}, clear=True), \
                mock.patch("pathlib.Path.cwd", return_value=project):
            self.assertTrue(is_ignored(project / "private" / "notes.md"))
            self.assertTrue(is_ignored(project / "data.sqlite"))
            self.assertIsNone(is_ignored(project / "keep.sqlite"))
            self.assertIsNone(is_ignored(project / "app.py"))

    def test_guard_only_applies_to_cloud(self):
        with self.assertRaises(PrivacyError):
            guard_path(".env", cloud=True)
        guard_path(".env", cloud=False)


class AssistantGuardTests(unittest.TestCase):
    def test_explain_refuses_env_file_for_cloud(self):
        from turbo_core.assistant import InputError

        from tests.helpers import make_assistant

        assistant, llm = make_assistant(self, "ok", provider="auto")
        with self.assertRaises(InputError):
            assistant.explain("SECRET=1", filename=str(Path("proj") / ".env"))
        self.assertEqual(llm.calls, [])
        local, _ = make_assistant(self, "fine")  # provider ollama: stays on this computer
        self.assertEqual(local.explain("SECRET=1", filename=".env"), "fine")


if __name__ == "__main__":
    unittest.main()
