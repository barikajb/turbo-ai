import unittest

from turbo_core import coder
from turbo_core.coder import (
    EditError,
    RepairSession,
    UndoManager,
    find_unique,
    numbered,
    parse_edits,
    parse_traceback,
    plan_edits,
    preload_context,
    repo_map,
)

from tests.helpers import temp_dir

CART = ('def total(items):\n    result = 0\n    for item in items:\n        result += item["price"]\n'
        '    return result\n\n\ndef average(items):\n    return total(items) / len(items)\n\n\n'
        'if __name__ == "__main__":\n    print(average([]))\n')

FIX = '''Empty lists divide by zero.

shop/cart.py
<<<<<<< SEARCH
def average(items):
    return total(items) / len(items)
=======
def average(items):
    if not items:
        return 0
    return total(items) / len(items)
>>>>>>> REPLACE
'''


class Project:
    def __init__(self, test):
        self.root = temp_dir(test)
        (self.root / "shop").mkdir()
        self.cart = self.root / "shop" / "cart.py"
        self.cart.write_text(CART, encoding="utf-8")


class ParseTests(unittest.TestCase):
    def test_parses_blocks_with_fences_and_backticked_paths(self):
        reply = "Fix:\n\n`shop/cart.py`\n```python\n<<<<<<< SEARCH\na = 1\n=======\na = 2\n>>>>>>> REPLACE\n```\n"
        edits = parse_edits(reply)
        self.assertEqual(len(edits), 1)
        self.assertEqual((edits[0].path, edits[0].search, edits[0].replace), ("shop/cart.py", "a = 1", "a = 2"))

    def test_several_blocks(self):
        reply = FIX + "\nother.py\n<<<<<<< SEARCH\n=======\nprint('new')\n>>>>>>> REPLACE\n"
        self.assertEqual([e.path for e in parse_edits(reply)], ["shop/cart.py", "other.py"])

    def test_no_blocks(self):
        self.assertEqual(parse_edits("Just an explanation."), [])


class MatchTests(unittest.TestCase):
    def test_unique_match(self):
        start, end = find_unique("a\nb\nc\n", "b\n")
        self.assertEqual((start, end), (2, 4))

    def test_multiple_matches_are_refused(self):
        with self.assertRaises(EditError) as caught:
            find_unique("x = 1\ny\nx = 1\n", "x = 1")
        self.assertIn("2 places", str(caught.exception))

    def test_no_match_shows_the_real_lines(self):
        with self.assertRaises(EditError) as caught:
            find_unique(CART, "def averag(items):\n    return totl(items)")
        message = str(caught.exception)
        self.assertIn("doesn't match", message)
        self.assertIn("8 | def average(items):", message)

    def test_trailing_whitespace_is_forgiven(self):
        start, end = find_unique("a = 1   \nb = 2\n", "a = 1\nb = 2")
        self.assertEqual("a = 1   \nb = 2\n"[start:end], "a = 1   \nb = 2")


class UndoAndApplyTests(unittest.TestCase):
    def test_apply_then_undo_restores_exact_bytes(self):
        project = Project(self)
        project.cart.write_bytes(CART.replace("\n", "\r\n").encode())  # Windows line endings
        original = project.cart.read_bytes()
        undo = UndoManager()
        edits = [coder.Edit("shop/cart.py", "    result = 0", "    result = 0  # start")]
        changes, problems = plan_edits(edits, project.root)
        self.assertEqual(problems, [])
        coder.write_changes(changes, undo)
        self.assertIn(b"# start", project.cart.read_bytes())
        self.assertEqual(undo.undo(), [project.cart])
        self.assertEqual(project.cart.read_bytes(), original)
        self.assertEqual(undo.undo(), [])

    def test_undo_removes_a_created_file(self):
        project = Project(self)
        undo = UndoManager()
        changes, _ = plan_edits([coder.Edit("new.py", "", "print(1)")], project.root)
        coder.write_changes(changes, undo)
        self.assertTrue((project.root / "new.py").exists())
        undo.undo()
        self.assertFalse((project.root / "new.py").exists())

    def test_paths_outside_the_project_are_refused(self):
        project = Project(self)
        changes, problems = plan_edits([coder.Edit("../evil.py", "", "x")], project.root)
        self.assertEqual(changes, [])
        self.assertIn("outside the project", problems[0])

    def test_never_send_files_are_refused(self):
        from turbo_core.privacy import guard_path

        project = Project(self)
        (project.root / ".env").write_text("A=1\n", encoding="utf-8")
        _, problems = plan_edits([coder.Edit(".env", "A=1", "A=2")], project.root, guard=guard_path)
        self.assertIn("never-send", problems[0])


class RepairLoopTests(unittest.TestCase):
    def session(self, project, replies, check=lambda paths, root: "", confirm=True, **limits):
        self.asked = []
        replies = list(replies)

        def ask_model(feedback):
            self.asked.append(feedback)
            return replies.pop(0) if replies else "no blocks"

        return RepairSession(project.root, UndoManager(), ask_model, lambda changes: confirm, check=check,
                             **limits)

    def test_clean_fix_in_one_step(self):
        project = Project(self)
        result = self.session(project, []).run(FIX)
        self.assertEqual([c.rel for c in result.applied], ["shop/cart.py"])
        self.assertIn("if not items:", project.cart.read_text(encoding="utf-8"))
        self.assertEqual(self.asked, [])

    def test_mismatch_is_sent_back_and_corrected(self):
        project = Project(self)
        wrong = FIX.replace("def average(items):\n    return total", "def average(items):\n    return totl", 1)
        result = self.session(project, [FIX]).run(wrong)
        self.assertEqual(len(result.applied), 1)
        self.assertIn("doesn't match", self.asked[0])
        self.assertIn("| def average(items):", self.asked[0])

    def test_failed_check_triggers_capped_repairs(self):
        project = Project(self)
        broken = FIX.replace("        return 0", "        return (0")
        still_broken = "shop/cart.py\n<<<<<<< SEARCH\n        return (0\n=======\n        return (0 \n>>>>>>> REPLACE\n"
        result = self.session(project, [still_broken] * 5,
                              check=lambda paths, root: "SyntaxError: '(' was never closed").run(broken)
        self.assertEqual(result.repairs, coder.MAX_REPAIRS)
        self.assertIn("repair attempts", result.stopped)

    def test_step_limit(self):
        project = Project(self)
        wrong = FIX.replace("return total", "return nope")
        result = self.session(project, [wrong] * 20, max_steps=3).run(wrong)
        self.assertEqual(result.steps, 3)
        self.assertIn("3 model calls", result.stopped)
        self.assertEqual(result.applied, [])

    def test_declined_changes_nothing(self):
        project = Project(self)
        result = self.session(project, [], confirm=False).run(FIX)
        self.assertEqual(result.stopped, "declined")
        self.assertEqual(project.cart.read_text(encoding="utf-8"), CART)

    def test_real_python_check(self):
        project = Project(self)
        (project.root / "bad.py").write_text("def f(:\n", encoding="utf-8")
        self.assertIn("SyntaxError", coder.verify([project.root / "bad.py"], project.root))
        self.assertEqual(coder.verify([project.cart], project.root), "")


class TracebackTests(unittest.TestCase):
    def test_python_traceback_lines(self):
        project = Project(self)
        tb = (f'Traceback (most recent call last):\n  File "{project.cart}", line 13, in <module>\n'
              f'    print(average([]))\n  File "{project.cart}", line 9, in average\n'
              '  File "C:\\Python313\\Lib\\site-packages\\x.py", line 5, in y\nZeroDivisionError: division by zero')
        refs = parse_traceback(tb, project.root)
        self.assertEqual([(r.path.name, r.line) for r in refs], [("cart.py", 9), ("cart.py", 13)])

    def test_relative_paths_and_js_stack(self):
        project = Project(self)
        (project.root / "src").mkdir()
        (project.root / "src" / "app.ts").write_text("let x = 1;\n" * 30, encoding="utf-8")
        tb = ("TypeError: Cannot read properties of undefined\n    at run (src/app.ts:12:5)\n"
              "    at node_modules/lib/index.js:3:1\nsrc/app.ts(20,3): error TS2345: bad")
        refs = parse_traceback(tb, project.root)
        self.assertEqual([(r.path.name, r.line) for r in refs], [("app.ts", 12), ("app.ts", 20)])

    def test_preload_gives_numbered_window_and_tree(self):
        project = Project(self)
        tb = f'Traceback (most recent call last):\n  File "{project.cart}", line 9, in average\nZeroDivisionError'
        context, refs = preload_context(tb, project.root)
        self.assertEqual(len(refs), 1)
        self.assertIn("shop/cart.py (lines 1-13", context)
        self.assertIn(" 9 |     return total(items) / len(items)", context)
        self.assertIn("Project files:", context)

    def test_numbered(self):
        self.assertEqual(numbered("a\nb\nc", 2, 3), "2 | b\n3 | c")

    def test_repo_map_skips_noise(self):
        project = Project(self)
        for noise in (".git", "node_modules", "__pycache__", ".venv", "dist", "build"):
            (project.root / noise).mkdir()
            (project.root / noise / "x.txt").write_text("x", encoding="utf-8")
        tree = repo_map(project.root)
        self.assertIn("cart.py", tree)
        for noise in ("node_modules", "__pycache__", ".venv", "dist", "build", ".git"):
            self.assertNotIn(noise, tree)

    def test_looks_like_error(self):
        self.assertTrue(coder.looks_like_error("Traceback (most recent call last):\n..."))
        self.assertTrue(coder.looks_like_error("TypeError: x is not a function\n    at f (a.js:1:2)"))
        self.assertFalse(coder.looks_like_error("how do I sort a list?"))


if __name__ == "__main__":
    unittest.main()
