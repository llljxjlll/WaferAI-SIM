"""Build cleanup discovery is read-only and protects the active toolchain."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[4] / 'scripts/frontend_build_audit.py'


class FrontendBuildAuditTest(unittest.TestCase):
    def test_lists_review_candidates_without_removing_anything(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            workspace = Path(folder)
            protected = workspace / 'build-debug-final'
            candidate = workspace / 'build-old'
            managed = workspace / 'build-managed'
            for path in (protected, candidate, managed):
                path.mkdir()
                (path / 'object.o').write_bytes(b'x' * 17)
            (managed / '.waferai-frontend-root.json').write_text(json.dumps({
                'format': 1, 'uid': os.getuid(),
            }))
            result = subprocess.run(
                [sys.executable, str(SCRIPT), '--workspace', str(workspace)],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertFalse(report['destructive_actions_supported'])
            entries = {
                Path(item['path']).name: item for item in report['entries']
            }
            self.assertEqual(entries['build-debug-final']['classification'],
                             'protected')
            self.assertFalse(entries['build-debug-final']['review_candidate'])
            self.assertEqual(entries['build-managed']['classification'],
                             'managed_root_prune_only')
            self.assertEqual(entries['build-old']['classification'],
                             'review_candidate')
            self.assertTrue(entries['build-old']['review_candidate'])
            self.assertTrue((protected / 'object.o').exists())
            self.assertTrue((candidate / 'object.o').exists())
            self.assertTrue((managed / 'object.o').exists())


if __name__ == '__main__':
    unittest.main()
