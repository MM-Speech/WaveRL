"""Dependency failures must be detected before publishing a ready installation."""

import importlib.metadata
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_dependencies as checks


class DependencyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def check(self, requirement, packages):
        manifest = self.root / "requirements.txt"
        manifest.write_text(requirement + "\n")

        def distribution(name):
            if name not in packages:
                raise importlib.metadata.PackageNotFoundError(name)
            version, dependencies = packages[name]
            return SimpleNamespace(version=version, requires=dependencies)

        with patch.object(checks.importlib.metadata, "distribution", side_effect=distribution):
            return checks.check_requirements([manifest])

    def test_reports_missing_transitive_audio_dependency(self):
        with self.assertRaisesRegex(RuntimeError, "Missing dependency: audio-lib"):
            self.check("decoder==1.0", {"decoder": ("1.0", ["audio-lib>=2"])})

    def test_detects_conflicting_requirements_for_already_visited_package(self):
        packages = {"model": ("1.0", ["shared<2", "decoder"]),
                    "shared": ("1.5", []), "decoder": ("1.0", ["shared>=2"])}
        with self.assertRaisesRegex(RuntimeError, "does not satisfy shared>=2"):
            self.check("model", packages)

    def test_checks_requested_extras_but_not_unused_optional_dependencies(self):
        packages = {"model": ("1.0", ['audio; extra == "speech"',
                                      'unused-ui; extra == "web"']),
                    "audio": ("2.0", [])}
        self.assertEqual(self.check("model[speech]", packages),
                         {"model": "1.0", "audio": "2.0"})

    def test_resolves_relative_includes_and_ignores_inactive_platforms(self):
        (self.root / "common.txt").write_text("shared==1.0\n")
        versions = self.check('-r common.txt\nmissing; python_version < "3.0"',
                              {"shared": ("1.0", [])})
        self.assertEqual(versions, {"shared": "1.0"})


if __name__ == "__main__":
    unittest.main()
