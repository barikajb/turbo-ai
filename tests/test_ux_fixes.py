"""Regressions found in the simulated user session (v0.7.0)."""
import unittest
from pathlib import Path

from tests.helpers import temp_dir
from turbo_core import coder
from turbo_core.llm import OllamaClient
from turbo_core.ui import for_display


class FileNameTests(unittest.TestCase):
    def test_names_starting_with_in_file_path_are_kept(self):
        for name in ("inventory.py", "index.js", "filelist.py", "pathlib_helpers.py", "input.txt"):
            with self.subTest(name=name):
                reply = f"{name}\n<<<<<<< SEARCH\na\n=======\nb\n>>>>>>> REPLACE\n"
                self.assertEqual(coder.parse_edits(reply)[0].path, name)

    def test_labels_are_still_removed(self):
        for line in ("File: app.py", "Path: app.py", "In app.py", "file:app.py"):
            with self.subTest(line=line):
                reply = f"{line}\n<<<<<<< SEARCH\na\n=======\nb\n>>>>>>> REPLACE\n"
                self.assertEqual(coder.parse_edits(reply)[0].path, "app.py")

    def test_wrong_name_suggests_the_real_file(self):
        root = temp_dir(self)
        (root / "inventory.py").write_text("x = 1\n", encoding="utf-8")
        _, problems = coder.plan_edits([coder.Edit("ventory.py", "x = 1", "x = 2")], root)
        self.assertIn("Did you mean inventory.py", problems[0])
        self.assertFalse((root / "ventory.py").exists())


class DisplayTests(unittest.TestCase):
    BLOCK = "app.py\n<<<<<<< SEARCH\n    a = 1\n=======\n    a = 2\n>>>>>>> REPLACE"

    def test_edit_blocks_become_code_blocks(self):
        shown = for_display("Fix:\n\n" + self.BLOCK + "\nDone.")
        self.assertIn("```text\n<<<<<<< SEARCH\n    a = 1", shown)
        self.assertIn(">>>>>>> REPLACE\n```", shown)
        self.assertTrue(shown.endswith("Done."))

    def test_half_streamed_block_and_already_fenced(self):
        self.assertIn("```text\n<<<<<<< SEARCH\n    a = 1", for_display("app.py\n<<<<<<< SEARCH\n    a = 1"))
        fenced = "```python\n" + self.BLOCK + "\n```"
        self.assertEqual(for_display(fenced), fenced)
        self.assertEqual(for_display("no edits here"), "no edits here")

    def test_parsing_still_works_on_the_original_text(self):
        self.assertEqual(len(coder.parse_edits(self.BLOCK)), 1)


class LocalAddressTests(unittest.TestCase):
    def test_localhost_becomes_127_0_0_1(self):
        self.assertEqual(OllamaClient("http://localhost:11434").base_url, "http://127.0.0.1:11434")
        self.assertEqual(OllamaClient().base_url, "http://127.0.0.1:11434")
        self.assertEqual(OllamaClient("http://gpu-box:11434").base_url, "http://gpu-box:11434")


class BuildSummaryTests(unittest.TestCase):
    def test_example_and_used_files_are_not_reported_missing(self):
        from tests.helpers import make_assistant
        from turbo_core.builder import Builder

        assistant, _ = make_assistant(self)
        builder = Builder(assistant, temp_dir(self), ui=None)
        builder.commands_run.append('echo hi > sample.txt && python wc.py sample.txt && del sample.txt')
        summary = "Run python wc.py somefile.txt. Tested with sample.txt. See notes.md."
        self.assertEqual(builder.missing_files(summary), ["notes.md"])


if __name__ == "__main__":
    unittest.main()
