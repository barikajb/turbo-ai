import unittest
from pathlib import Path

from turbo_core.config import Settings
from turbo_core.fallback import LimitReached, RequestCancelled, run_with_choices
from turbo_core.llm import LLMConnectionError, LLMRateLimited, LLMServerError, LLMTimeout
from turbo_core.router import GB, LocalUnavailable, ModelRouter, pick_local_model


class FakeTierClient:
    """Stands in for one cloud service. Replies come from a queue."""

    def __init__(self, name, replies=None):
        self.name = name
        self.replies = list(replies or [])
        self.calls = []
        self.last_done_reason = "stop"
        self.limits = {}

    def _next(self):
        reply = self.replies.pop(0) if self.replies else f"answer from {self.name}"
        if isinstance(reply, Exception):
            raise reply
        return reply

    def chat(self, messages, model, **options):
        self.calls.append({"messages": messages, "model": model})
        return self._next()

    def chat_stream(self, messages, model, **options):
        self.calls.append({"messages": messages, "model": model, "stream": True})
        reply = self._next()
        for i in range(0, len(reply), 4):
            yield reply[i:i + 4]

    def chat_tools(self, messages, model, tools, **options):
        self.calls.append({"messages": messages, "model": model, "tools": True})
        return {"role": "assistant", "content": self._next(), "tool_calls": []}


class FakeLocal(FakeTierClient):
    def __init__(self, models=("qwen2.5-coder:3b", "qwen2.5-coder:1.5b")):
        super().__init__("local")
        self.models = list(models)

    def list_models(self):
        return self.models


def rate_limited(wait=30.0):
    error = LLMRateLimited("free limit reached")
    error.retry_after = wait
    return error


class RouterTestCase(unittest.TestCase):
    def make(self, local=True, ram=8 * GB, **settings):
        self.now = 1000.0
        self.clients = {}

        def factory(tier, key):
            self.clients.setdefault(tier.name, FakeTierClient(tier.name))
            return self.clients[tier.name]

        self.local = FakeLocal() if local else None
        settings = Settings(**{"db_path": Path("unused.db"), "provider": "auto", "chat_model": "chat-model",
                               "code_model": "code-model", **settings})
        router = ModelRouter(settings, client_factory=factory,
                             local_factory=(lambda: self.local) if local else (lambda: (_ for _ in ()).throw(OSError())),
                             clock=lambda: self.now, ram=lambda: ram)
        return router

    def client(self, name):
        self.clients.setdefault(name, FakeTierClient(name))
        return self.clients[name]


class ChainOrderTests(RouterTestCase):
    def test_no_keys_uses_the_no_login_services(self):
        router = self.make()
        self.assertEqual([t.name for t in router.tiers()], ["kilo", "pollinations", "llm7"])
        self.assertEqual(router.chat([{"role": "user", "content": "hi"}], "chat-model"), "answer from kilo")

    def test_keyed_services_come_first(self):
        router = self.make(openrouter_api_key="sk-or-v1-abc", groq_api_key="gsk_abc")
        self.assertEqual([t.name for t in router.tiers()][:2], ["groq", "openrouter"])

    def test_gemini_only_with_a_key_and_first_for_big_prompts(self):
        router = self.make()
        self.assertNotIn("gemini", [t.name for t in router.tiers()])
        router = self.make(gemini_api_key="AIza-x", groq_api_key="gsk_abc")
        self.assertEqual(router.candidates("code", needed_tokens=100)[0].tier.name, "groq")
        self.assertEqual(router.candidates("code", needed_tokens=9000)[0].tier.name, "gemini")

    def test_provider_from_setup_goes_first_with_its_models(self):
        router = self.make(provider="groq", api_key="gsk_abc", code_model="qwen/qwen3.8-27b")
        first = router.candidates("code")[0]
        self.assertEqual((first.tier.name, first.model), ("groq", "qwen/qwen3.8-27b"))


class LiveModelListTests(RouterTestCase):
    def test_groq_models_come_from_its_live_list(self):
        router = self.make(groq_api_key="gsk_abc")
        self.client("groq").list_models = lambda: ["openai/gpt-oss-20b", "qwen/qwen3.8-27b", "whisper-large-v3"]
        groq = router.tiers()[0]
        self.assertEqual(router._models(groq, "code")[0], "qwen/qwen3.8-27b")
        self.assertEqual(router._models(groq, "chat")[0], "openai/gpt-oss-20b")
        self.assertNotIn("whisper-large-v3", router._models(groq, "chat"))

    def test_static_list_if_listing_fails(self):
        router = self.make(groq_api_key="gsk_abc")
        groq = router.tiers()[0]
        self.assertEqual(router._models(groq, "code"), groq.models["code"])


class FailoverTests(RouterTestCase):
    def test_429_asks_with_estimates_instead_of_switching(self):
        router = self.make()
        self.client("kilo").replies = [rate_limited(45)]
        with self.assertRaises(LimitReached) as caught:
            router.chat([{"role": "user", "content": "hi"}], "chat-model")
        decision = caught.exception.decision
        self.assertIn("Kilo", decision.message)
        kinds = [(o.kind, o.tier or o.backend) for o in decision.options]
        self.assertEqual(kinds[0], ("switch", "pollinations"))
        self.assertIn(("switch", "local"), kinds)
        self.assertIn(("wait", "kilo"), kinds)
        self.assertEqual(kinds[-1], ("cancel", "cloud"))
        self.assertTrue(all(o.estimate_seconds > 0 for o in decision.options if o.kind != "cancel"))

    def test_choice_is_remembered_until_the_limit_resets(self):
        router = self.make()
        self.client("kilo").replies = [rate_limited(60)]
        call = lambda: router.chat([{"role": "user", "content": "hi"}], "chat-model")  # noqa: E731
        asked = []
        answer = run_with_choices(call, router, lambda d: asked.append(d) or d.options[0], lambda s, m: None)
        self.assertEqual(answer, "answer from pollinations")
        self.assertEqual(len(asked), 1)
        self.assertEqual(call(), "answer from pollinations")  # no second question
        self.now += 61
        self.assertEqual(call(), "answer from kilo")          # back to the first choice
        self.assertIn("back to", router.last_route_note)

    def test_cloud_429_falls_back_to_local_ollama(self):
        router = self.make()
        for name in ("kilo", "pollinations", "llm7"):
            self.client(name).replies = [rate_limited()]
        call = lambda: router.chat([{"role": "user", "content": "hi"}], "code-model")  # noqa: E731
        picks = []

        def pick(decision):
            picks.append(decision)
            return next(o for o in decision.options if o.kind == "switch")

        self.assertEqual(run_with_choices(call, router, pick, lambda s, m: None), "answer from local")
        self.assertEqual(picks[-1].options[0].backend, "local")
        self.assertEqual(self.local.calls[-1]["model"], "qwen2.5-coder:3b")

    def test_server_errors_and_timeouts_also_ask(self):
        for error in (LLMServerError("HTTP 503"), LLMTimeout("slow"), LLMConnectionError("down")):
            with self.subTest(error=type(error).__name__):
                router = self.make()
                self.client("kilo").replies = [error]
                with self.assertRaises(LimitReached):
                    router.chat([{"role": "user", "content": "hi"}], "chat-model")

    def test_stream_failure_before_first_word_asks(self):
        router = self.make()
        self.client("kilo").replies = [rate_limited()]
        with self.assertRaises(LimitReached):
            list(router.chat_stream([{"role": "user", "content": "hi"}], "chat-model"))

    def test_cancel(self):
        router = self.make()
        self.client("kilo").replies = [rate_limited()]
        call = lambda: router.chat([{"role": "user", "content": "hi"}], "chat-model")  # noqa: E731
        with self.assertRaises(RequestCancelled):
            run_with_choices(call, router, lambda d: None, lambda s, m: None)

    def test_nothing_left_suggests_login(self):
        router = self.make(local=False)
        for name in ("kilo", "pollinations", "llm7"):
            self.client(name).replies = [rate_limited(5000)]
        call = lambda: router.chat([{"role": "user", "content": "hi"}], "chat-model")  # noqa: E731
        decisions = []
        with self.assertRaises(RequestCancelled):
            run_with_choices(call, router,
                             lambda d: decisions.append(d) or next((o for o in d.options if o.kind == "switch"), None),
                             lambda s, m: None)
        self.assertIn("/login", decisions[-1].advice)

    def test_choose_by_id_for_vs_code(self):
        router = self.make()
        self.client("kilo").replies = [rate_limited()]
        with self.assertRaises(LimitReached) as caught:
            router.chat([{"role": "user", "content": "hi"}], "chat-model")
        option = router.choose(caught.exception.decision.id, 0)
        self.assertEqual(option.tier, "pollinations")


class PrivacyTests(RouterTestCase):
    def test_secrets_are_hidden_from_cloud_and_restored(self):
        router = self.make()
        self.client("kilo").replies = ['use key "REDACTED_SECRET_1" here']
        reply = router.chat([{"role": "user", "content": 'KEY = "sk-abcdefghijklmnop1234"'}], "chat-model")
        sent = self.client("kilo").calls[0]["messages"][0]["content"]
        self.assertNotIn("sk-abcdefghijklmnop1234", sent)
        self.assertEqual(reply, 'use key "sk-abcdefghijklmnop1234" here')

    def test_streamed_answers_are_restored(self):
        router = self.make()
        self.client("kilo").replies = ["mail REDACTED_EMAIL_1 now"]
        pieces = router.chat_stream([{"role": "user", "content": "ping me@corp.io"}], "chat-model")
        self.assertEqual("".join(pieces), "mail me@corp.io now")

    def test_private_mode_never_touches_the_cloud(self):
        router = self.make(private_mode=True)
        self.assertEqual(router.chat([{"role": "user", "content": "KEY=abcd1234"}], "code-model"),
                         "answer from local")
        self.assertEqual(self.clients, {})
        self.assertEqual(self.local.calls[0]["messages"][0]["content"], "KEY=abcd1234")  # local: unchanged

    def test_private_mode_without_ollama_explains_how_to_start_it(self):
        router = self.make(local=False, private_mode=True)
        with self.assertRaises(LocalUnavailable) as caught:
            router.chat([{"role": "user", "content": "hi"}], "chat-model")
        self.assertIn("ollama serve", str(caught.exception))


class LocalModelTests(unittest.TestCase):
    def test_low_ram_picks_the_small_model(self):
        installed = ["qwen2.5-coder:3b", "qwen2.5-coder:1.5b"]
        self.assertEqual(pick_local_model("code", installed, available_bytes=3 * GB), "qwen2.5-coder:1.5b")
        self.assertEqual(pick_local_model("code", installed, available_bytes=6 * GB), "qwen2.5-coder:3b")

    def test_configured_model_wins(self):
        self.assertEqual(pick_local_model("code", ["a"], configured="mine:7b", available_bytes=GB), "mine:7b")

    def test_uses_what_is_installed(self):
        self.assertEqual(pick_local_model("code", ["qwen2.5-coder:3b"], available_bytes=GB), "qwen2.5-coder:3b")
        self.assertEqual(pick_local_model("chat", ["llama3.2:3b"], available_bytes=8 * GB), "llama3.2:3b")
        self.assertIsNone(pick_local_model("code", [], available_bytes=GB))

    def test_router_uses_ram_reading(self):
        case = RouterTestCase()
        router = case.make(ram=2 * GB, private_mode=True)
        router.chat([{"role": "user", "content": "hi"}], "code-model")
        self.assertEqual(case.local.calls[0]["model"], "qwen2.5-coder:1.5b")


if __name__ == "__main__":
    unittest.main()
