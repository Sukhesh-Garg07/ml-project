"""Tests for scripts/show_explainability.py (Chapter 7 viva demo).

Same style as tests/test_v3.py (unittest, subprocess).
"""

import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestShowExplainability(unittest.TestCase):
    def test_script_runs_and_shows_importance_and_tree_path(self):
        result = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "show_explainability.py"),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr[-2000:])
        self.assertIn("Top 10 meta-features by importance", result.stdout)
        self.assertIn("paper DecisionTree path", result.stdout)
        self.assertIn("leaf: predicts class", result.stdout)


if __name__ == "__main__":
    unittest.main()
