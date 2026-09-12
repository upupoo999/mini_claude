"""StoragePaths 测试：路径推导 / 注入隔离 / 权限 / 与旧目录名兼容。"""
import hashlib
import os
import stat
import tempfile
import unittest
from pathlib import Path

from mini_claude.config.paths import (
    DEFAULT,
    LEGACY_ROOT_DIR_NAME,
    ROOT_DIR_NAME,
    StoragePaths,
    ensure_dir,
    project_key,
    write_private,
)
from mini_claude.config.migrate import MIGRATE_ENTRIES, migrate_legacy_root


class TestDefaultRoot(unittest.TestCase):
    def test_default_root_is_home_underscore_dir(self):
        self.assertEqual(DEFAULT.root, Path.home() / ROOT_DIR_NAME)
        self.assertEqual(ROOT_DIR_NAME, ".mini_claude")

    def test_legacy_root_is_hyphen_sibling(self):
        self.assertEqual(DEFAULT.legacy_root, Path.home() / LEGACY_ROOT_DIR_NAME)


class TestInjection(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="mini-claude-paths-"))
        self.cwd = self.tmp / "workspace"
        self.cwd.mkdir()
        self.paths = StoragePaths(root=self.tmp / "home")

    def test_all_global_paths_under_root(self):
        root = self.paths.root
        for p in (
            self.paths.config_file(),
            self.paths.settings_file(),
            self.paths.claude_md_file(),
            self.paths.skills_dir(),
            self.paths.runs_dir(),
            self.paths.stats_dir(),
            self.paths.projects_dir(),
        ):
            self.assertTrue(str(p).startswith(str(root)), p)

    def test_expected_layout(self):
        root = self.paths.root
        self.assertEqual(self.paths.config_file(), root / "config.toml")
        self.assertEqual(self.paths.legacy_config_file(), root / "config.json")
        self.assertEqual(self.paths.settings_file(), root / "settings.json")
        self.assertEqual(self.paths.claude_md_file(), root / "CLAUDE.md")
        self.assertEqual(self.paths.skills_dir(), root / "skills")
        self.assertEqual(self.paths.runs_dir(), root / "runs")
        self.assertEqual(self.paths.stats_dir(), root / "stats")

    def test_project_paths_follow_cwd(self):
        cwd = self.cwd
        data = self.paths.project_data_dir(cwd)
        self.assertEqual(data, self.paths.projects_dir() / project_key(cwd))
        self.assertEqual(self.paths.sessions_dir(cwd), data / "sessions")
        self.assertEqual(self.paths.checkpoints_dir(cwd), data / "checkpoints")
        self.assertEqual(self.paths.archives_dir(cwd, "s-1"), data / "archives" / "s-1")
        self.assertEqual(self.paths.mcp_file(cwd), cwd / ".mini_claude" / "mcp.json")
        self.assertEqual(self.paths.memory_file(cwd), cwd / ".mini_claude" / "memory.md")
        self.assertEqual(self.paths.plans_dir(cwd), cwd / ".mini_claude" / "plans")
        self.assertEqual(
            self.paths.project_settings_file(cwd),
            cwd / ".mini_claude" / "settings.json",
        )

    def test_skills_dirs_project_first(self):
        self.assertEqual(
            self.paths.skills_dirs(self.cwd),
            [self.cwd / ".mini_claude" / "skills", self.paths.skills_dir()],
        )

    def test_archives_dir_sanitizes_session_id(self):
        """会话 id 会被拼进路径 → 必须清洗，防目录穿越（W4-T1）。"""
        base_parent = self.paths.archives_dir(self.cwd, "s-1").parent
        for evil in ("../../etc/passwd", "a/b", "..", "...."):
            p = self.paths.archives_dir(self.cwd, evil)
            self.assertEqual(p.parent, base_parent, evil)
            self.assertNotIn("/", p.name)
            self.assertNotIn("\\", p.name)
            self.assertTrue(str(p.resolve()).startswith(str(base_parent.resolve())), evil)

    def test_archives_dir_falls_back_for_empty_id(self):
        self.assertEqual(
            self.paths.archives_dir(self.cwd, "...").name, "session"
        )

    def test_no_side_effects(self):
        """纯推导：调用路径方法不应创建任何目录。"""
        self.paths.sessions_dir(self.cwd)
        self.paths.runs_dir()
        self.assertFalse(self.paths.root.exists())
        self.assertFalse((self.cwd / ".mini_claude").exists())

    def test_accepts_str_and_path(self):
        self.assertEqual(
            self.paths.sessions_dir(str(self.cwd)),
            self.paths.sessions_dir(self.cwd),
        )


class TestProjectKey(unittest.TestCase):
    def test_matches_legacy_store_algorithm(self):
        """与旧 session/store.py 的哈希一致，确保升级后能读回既有会话。"""
        cwd = "/some/project"
        expected = hashlib.sha256(str(cwd).encode()).hexdigest()[:16]
        self.assertEqual(project_key(cwd), expected)
        self.assertEqual(len(project_key(cwd)), 16)

    def test_stable_and_distinct(self):
        self.assertEqual(project_key("/a"), project_key("/a"))
        self.assertNotEqual(project_key("/a"), project_key("/b"))


class TestPermissions(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="mini-claude-perm-"))

    def test_ensure_dir_is_0700(self):
        d = ensure_dir(self.tmp / "nested" / "dir")
        self.assertTrue(d.is_dir())
        self.assertEqual(stat.S_IMODE(d.stat().st_mode), 0o700)

    def test_ensure_dir_idempotent_and_fixes_mode(self):
        d = ensure_dir(self.tmp / "d")
        os.chmod(d, 0o755)
        self.assertEqual(stat.S_IMODE(ensure_dir(d).stat().st_mode), 0o700)

    def test_write_private_is_0600_and_atomic(self):
        target = self.tmp / "sub" / "config.json"
        write_private(target, "secret")
        self.assertEqual(target.read_text(), "secret")
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(target.parent.stat().st_mode), 0o700)
        self.assertEqual(list(target.parent.glob("*.tmp")), [])

    def test_write_private_overwrites(self):
        target = self.tmp / "f.json"
        write_private(target, "old")
        write_private(target, "new")
        self.assertEqual(target.read_text(), "new")


class TestLegacyMigration(unittest.TestCase):
    """旧全局目录 ~/.mini-claude 的数据补到 ~/.mini_claude（只补缺，不删原目录）。"""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="mini-claude-migrate-"))
        self.paths = StoragePaths(root=self.tmp / ".mini_claude")
        self.legacy = self.tmp / LEGACY_ROOT_DIR_NAME
        self.legacy.mkdir()

    def _seed_legacy(self):
        (self.legacy / "projects" / "abc" / "sessions").mkdir(parents=True)
        (self.legacy / "projects" / "abc" / "sessions" / "s1.json").write_text("{}")
        (self.legacy / "runs").mkdir()
        (self.legacy / "runs" / "r.jsonl").write_text("x")
        (self.legacy / "stats").mkdir()
        (self.legacy / "stats" / "l.jsonl").write_text("x")
        (self.legacy / "settings.json").write_text('{"permissions": {}}')
        # 旧布局遗留项：无代码引用，不应被搬运
        (self.legacy / "sessions").mkdir()
        (self.legacy / "sessions" / "old.json").write_text("old")
        (self.legacy / "history").write_text("old")
        (self.legacy / "plans").mkdir()
        (self.legacy / "memory").mkdir()

    def test_missing_legacy_returns_empty(self):
        import shutil as _shutil
        _shutil.rmtree(self.legacy)
        self.assertEqual(migrate_legacy_root(self.paths), [])
        self.assertFalse(self.paths.root.exists())

    def test_copies_known_entries(self):
        self._seed_legacy()
        copied = migrate_legacy_root(self.paths)
        self.assertEqual(set(copied), {"projects", "runs", "stats", "settings.json"})
        self.assertTrue(self.paths.sessions_dir(self.tmp / "abc").parent.parent.exists())
        self.assertEqual((self.paths.root / "runs" / "r.jsonl").read_text(), "x")
        self.assertEqual((self.paths.root / "stats" / "l.jsonl").read_text(), "x")
        self.assertEqual((self.paths.root / "settings.json").read_text(), '{"permissions": {}}')

    def test_legacy_only_entries_not_copied(self):
        self._seed_legacy()
        migrate_legacy_root(self.paths)
        for name in ("sessions", "history", "plans", "memory"):
            self.assertFalse((self.paths.root / name).exists(), name)

    def test_never_overwrites_new_data(self):
        self._seed_legacy()
        ensure_dir(self.paths.root / "runs")
        (self.paths.root / "runs" / "r.jsonl").write_text("NEW")
        copied = migrate_legacy_root(self.paths)
        self.assertNotIn("runs", copied)
        self.assertEqual((self.paths.root / "runs" / "r.jsonl").read_text(), "NEW")

    def test_idempotent_and_legacy_preserved(self):
        self._seed_legacy()
        self.assertTrue(migrate_legacy_root(self.paths))
        self.assertEqual(migrate_legacy_root(self.paths), [])
        self.assertTrue((self.legacy / "runs" / "r.jsonl").is_file())  # 原目录不动

    def test_entry_list_is_the_documented_one(self):
        self.assertEqual(
            set(MIGRATE_ENTRIES),
            {"projects", "runs", "stats", "skills", "settings.json", "CLAUDE.md"},
        )


if __name__ == "__main__":
    unittest.main()
