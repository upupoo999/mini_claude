"""SWE-bench 接入测试：patch 收集（git diff）。数据加载需网络，跳过。"""
import subprocess
import tempfile
import unittest
from pathlib import Path

from mini_claude.eval.swe.runner import collect_patch


class TestApplyPatch(unittest.TestCase):
    def test_apply_patch(self):
        from mini_claude.eval.swe.evaluate_local import _apply_patch
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
            (repo / "a.py").write_text("def add(a, b):\n    return a + b\n")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)
            diff = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,2 +1,2 @@\n-def add(a, b):\n-    return a + b\n+def add(a, b):\n+    return a - b\n"
            self.assertIsNone(_apply_patch(repo, diff))
            self.assertIn("a - b", (repo / "a.py").read_text())


class TestStripConflicts(unittest.TestCase):
    def test_strip_test_changes(self):
        from mini_claude.eval.swe.runner import strip_test_changes
        patch = (
            "diff --git a/src/x.py b/src/x.py\n--- a/src/x.py\n+++ b/src/x.py\n@@ -1 +1 @@\n-old\n+new\n"
            "diff --git a/tests/test_x.py b/tests/test_x.py\n--- a/tests/test_x.py\n+++ b/tests/test_x.py\n@@ -1 +1 @@\n-oldt\n+newt\n"
        )
        test_patch = "diff --git a/tests/test_x.py b/tests/test_x.py\n..."
        out = strip_test_changes(patch, test_patch)
        self.assertIn("src/x.py", out)
        self.assertNotIn("tests/test_x.py", out)


class TestSwePatch(unittest.TestCase):
    def test_collect_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
            (repo / "a.py").write_text("x = 1\n")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)
            (repo / "a.py").write_text("x = 2\n")
            patch = collect_patch(repo)
            self.assertIn("x = 2", patch)
            self.assertIn("x = 1", patch)


if __name__ == "__main__":
    unittest.main()
