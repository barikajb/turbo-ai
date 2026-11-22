import unittest
from pathlib import Path

from tests.helpers import temp_dir
from turbo_core import onboarding
from turbo_core.assistant import Assistant
from turbo_core.config import ConfigManager, Settings
from turbo_core.conversation import MemoryConversationStore
from turbo_core.router import ModelRouter


def make(test, **settings):
    settings = Settings(db_path=Path("unused.db"), provider="auto", **settings)
    router = ModelRouter(settings, local_factory=lambda: (_ for _ in ()).throw(OSError()))
    assistant = Assistant(router, MemoryConversationStore(), settings)
    router.bind(lambda: assistant.settings)
    return assistant, ConfigManager(temp_dir(test) / "config.json")


class WelcomeTests(unittest.TestCase):
    def run_welcome(self, answers, login=None, **settings):
        assistant, config = make(self, **settings)
        answers = iter(answers)
        printed = []
        choice = onboarding.maybe_welcome(assistant, interactive=True, ask=lambda prompt: next(answers),
                                          out=printed.append, login=login, config=config)
        return choice, assistant, config, "\n".join(printed)

    def test_no_login_is_the_default_and_asked_once(self):
        choice, assistant, config, text = self.run_welcome([""])
        self.assertEqual(choice, "no_login")
        self.assertIn("1. Start now - no login", text)
        self.assertIn("2. Log in - faster, for heavy work", text)
        self.assertTrue(config.read_file()["setup_done"])
        again = onboarding.maybe_welcome(assistant, interactive=True, ask=lambda p: "2", out=lambda t: None,
                                         config=config)
        self.assertIsNone(again)  # never asked twice

    def test_login_choice_runs_sign_in_and_uses_the_key(self):
        choice, assistant, config, text = self.run_welcome(["2"], login=lambda out: "sk-or-v1-" + "k" * 30)
        self.assertEqual(choice, "login")
        self.assertTrue(assistant.settings.openrouter_api_key.startswith("sk-or-v1-"))
        self.assertEqual(assistant.llm.tiers()[0].name, "openrouter")
        self.assertIn("Logged in", text)

    def test_failed_sign_in_falls_back_to_no_login(self):
        def broken(out):
            raise RuntimeError("browser closed")

        choice, _, config, text = self.run_welcome(["2"], login=broken)
        self.assertEqual(choice, "no_login")
        self.assertIn("/login again any time", text)
        self.assertTrue(config.read_file()["setup_done"])

    def test_bad_answer_asks_again(self):
        choice, _, _, text = self.run_welcome(["maybe", "1"])
        self.assertEqual(choice, "no_login")
        self.assertIn("Please type 1 or 2", text)

    def test_skipped_when_already_connected_or_not_interactive(self):
        assistant, config = make(self, groq_api_key="gsk_x")
        self.assertIsNone(onboarding.maybe_welcome(assistant, interactive=True, config=config))
        assistant, config = make(self)
        self.assertIsNone(onboarding.maybe_welcome(assistant, interactive=False, config=config))
        self.assertNotIn("setup_done", config.read_file())


class HeavyTipTests(unittest.TestCase):
    def test_big_job_gets_one_tip_per_session(self):
        assistant, _ = make(self)
        self.assertIsNone(onboarding.heavy_tip(assistant, context_chars=500))
        self.assertIn("/login", onboarding.heavy_tip(assistant, context_chars=10_000))
        self.assertIsNone(onboarding.heavy_tip(assistant, heavy=True))  # only once

    def test_no_tip_when_logged_in_or_private(self):
        assistant, _ = make(self, openrouter_api_key="sk-or-v1-x")
        self.assertIsNone(onboarding.heavy_tip(assistant, heavy=True))
        assistant, _ = make(self, private_mode=True)
        self.assertIsNone(onboarding.heavy_tip(assistant, heavy=True))


if __name__ == "__main__":
    unittest.main()
