"""The opt-in temp janitor must not remove live or unmarked evidence."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import time
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[4] / 'scripts/frontend_tmp.py'


class ManagedFrontendTmpTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.parent = Path(self.temporary.name)
        self.root = self.parent / 'waferai-frontend-managed'
        self.base = [sys.executable, str(SCRIPT), '--root', str(self.root),
                     '--max-gib', '0.01', '--failure-hours', '0']

    def run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([*self.base, *args], text=True,
                              capture_output=True, check=False)

    def test_successful_scratch_cleans_and_preserves_unmarked_sibling(self) -> None:
        untouched = self.parent / 'unmanaged-evidence'
        untouched.mkdir()
        (untouched / 'proof').write_text('keep')
        result = self.run_cli('run', '--name', 'trial', '--', sys.executable,
                              '-c', "from pathlib import Path; import os; Path(os.environ['WAFERAI_TEMP_DIR'], 'scratch').write_text('worked')")
        self.assertEqual(result.returncode, 0, result.stderr)
        job = Path(json.loads(result.stdout.splitlines()[0])['job'])
        self.assertFalse(job.exists())
        self.assertEqual((untouched / 'proof').read_text(), 'keep')

    def test_nested_build_tree_is_removed_when_scratch_job_finishes(self) -> None:
        result = self.run_cli(
            'run', '--name', 'compile', '--', sys.executable, '-c',
            "from pathlib import Path; import os; "
            "build=Path(os.environ['WAFERAI_TEMP_DIR'])/'build'; "
            "build.mkdir(); (build/'npusim').write_bytes(b'binary')",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        job = Path(json.loads(result.stdout.splitlines()[0])['job'])
        self.assertFalse(job.exists())
        self.assertFalse((job / 'build').exists())

    def test_failed_scratch_ttl_and_evidence_release(self) -> None:
        self.base[-1] = '1'
        failed = self.run_cli('run', '--name', 'failure', '--', sys.executable,
                              '-c', 'raise SystemExit(3)')
        self.assertEqual(failed.returncode, 3)
        failed_job = Path(json.loads(failed.stdout.splitlines()[0])['job'])
        self.assertTrue(failed_job.exists())
        original_marker = (failed_job / '.waferai-frontend-job.json').read_bytes()
        self.base[-1] = '0'
        preview = self.run_cli('prune')
        self.assertNotIn(str(failed_job), json.loads(preview.stdout)['removed'])
        self.assertEqual((failed_job / '.waferai-frontend-job.json').read_bytes(), original_marker)
        self.assertEqual(self.run_cli('prune', '--apply').returncode, 0)
        self.assertTrue(failed_job.exists())
        self.assertEqual(self.run_cli('release', str(failed_job)).returncode, 0)
        self.assertFalse(failed_job.exists())
        evidence = self.run_cli('run', '--kind', 'evidence', '--name', 'native',
                                '--', sys.executable, '-c',
                                "from pathlib import Path; import os; Path(os.environ['WAFERAI_TEMP_DIR'], 'proof').write_text('kept')")
        self.assertEqual(evidence.returncode, 0, evidence.stderr)
        job = Path(json.loads(evidence.stdout.splitlines()[0])['job'])
        self.assertEqual((job / 'proof').read_text(), 'kept')
        self.assertEqual(json.loads(self.run_cli('prune', '--apply').stdout)['removed'], [])
        self.assertTrue(job.is_dir())
        released = self.run_cli('release', str(job))
        self.assertEqual(released.returncode, 0, released.stderr)
        self.assertFalse(job.exists())

    def test_success_archives_compact_receipts_then_releases_evidence(self) -> None:
        receipt_store = self.parent / 'receipts'
        script = (
            "from pathlib import Path; import os; p=Path(os.environ['TMPDIR']); "
            "(p/'nested').mkdir(); "
            "(p/'matrix_receipt.json').write_text('{\"status\":\"verified\"}'); "
            "(p/'nested/case_evidence.json').write_text('{\"shape\":\"2x6\"}'); "
            "(p/'large.stdout').write_bytes(b'x' * 1048576)"
        )
        result = self.run_cli(
            'run', '--kind', 'evidence', '--name', 'native-receipts',
            '--success-receipt', 'matrix_receipt.json',
            '--success-receipt', 'nested/case_evidence.json',
            '--receipt-store', str(receipt_store),
            '--receipt-bundle', 'dense-2x6-v1',
            '--', sys.executable, '-c', script,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        job = Path(json.loads(lines[0])['job'])
        bundle = Path(json.loads(lines[-1])['receipt_bundle'])
        self.assertFalse(job.exists())
        self.assertEqual(bundle, receipt_store / 'dense-2x6-v1')
        self.assertFalse((bundle / 'large.stdout').exists())
        manifest = json.loads((bundle / 'receipt_manifest.json').read_text())
        self.assertEqual(manifest['schema_version'],
                         'waferai-frontend-compact-receipt-v1')
        self.assertEqual([item['path'] for item in manifest['files']],
                         ['matrix_receipt.json', 'nested/case_evidence.json'])
        for item in manifest['files']:
            content = (bundle / item['path']).read_bytes()
            self.assertEqual(item['bytes'], len(content))
            self.assertEqual(item['sha256'], hashlib.sha256(content).hexdigest())

    def test_archive_failure_keeps_job_and_rejects_symlink_escape(self) -> None:
        self.base[-1] = '1'
        outside = self.parent / 'outside.json'
        outside.write_text('{"outside":true}')
        result = self.run_cli(
            'run', '--kind', 'evidence', '--name', 'bad-receipt',
            '--success-receipt', 'receipt.json',
            '--receipt-store', str(self.parent / 'receipts'),
            '--receipt-bundle', 'bad-v1',
            '--', sys.executable, '-c',
            "from pathlib import Path; import os; "
            f"Path(os.environ['TMPDIR'], 'receipt.json').symlink_to({str(outside)!r})",
        )
        self.assertEqual(result.returncode, 2)
        job = Path(json.loads(result.stdout.splitlines()[0])['job'])
        self.assertTrue(job.is_dir())
        self.assertEqual(
            json.loads((job / '.waferai-frontend-job.json').read_text())['state'],
            'failed',
        )
        self.assertFalse((self.parent / 'receipts' / 'bad-v1').exists())
        self.assertEqual(self.run_cli('release', str(job)).returncode, 0)

    def test_archive_release_existing_held_job_is_all_or_nothing(self) -> None:
        evidence = self.run_cli(
            'run', '--kind', 'evidence', '--name', 'held-native', '--',
            sys.executable, '-c',
            "from pathlib import Path; import os; p=Path(os.environ['TMPDIR']); "
            "(p/'matrix_binding.json').write_text('{\"binding\":1}'); "
            "(p/'huge.npup').write_bytes(b'x' * 1048576)",
        )
        self.assertEqual(evidence.returncode, 0, evidence.stderr)
        job = Path(json.loads(evidence.stdout.splitlines()[0])['job'])
        missing = self.run_cli(
            'archive-release', str(job),
            '--success-receipt', 'missing.json',
            '--receipt-store', str(self.parent / 'receipts'),
            '--receipt-bundle', 'held-v1',
        )
        self.assertEqual(missing.returncode, 2)
        self.assertTrue(job.is_dir())
        outside_directory = self.parent / 'outside-receipts'
        outside_directory.mkdir()
        (outside_directory / 'case.json').write_text('{"outside":true}')
        (job / 'escape').symlink_to(outside_directory, target_is_directory=True)
        escaped = self.run_cli(
            'archive-release', str(job),
            '--success-receipt', 'escape/case.json',
            '--receipt-store', str(self.parent / 'receipts'),
            '--receipt-bundle', 'held-v1',
        )
        self.assertEqual(escaped.returncode, 2)
        self.assertTrue(job.is_dir())
        inside = self.run_cli(
            'archive-release', str(job),
            '--success-receipt', 'matrix_binding.json',
            '--receipt-store', str(job / 'archive'),
            '--receipt-bundle', 'held-v1',
        )
        self.assertEqual(inside.returncode, 2)
        self.assertTrue(job.is_dir())
        archived = self.run_cli(
            'archive-release', str(job),
            '--success-receipt', 'matrix_binding.json',
            '--receipt-store', str(self.parent / 'receipts'),
            '--receipt-bundle', 'held-v1',
        )
        self.assertEqual(archived.returncode, 0, archived.stderr)
        report = json.loads(archived.stdout)
        self.assertEqual(report['receipt_bundle'],
                         str(self.parent / 'receipts' / 'held-v1'))
        self.assertFalse(job.exists())
        self.assertFalse((self.parent / 'receipts' / 'held-v1' /
                          'huge.npup').exists())

    def test_new_zero_ttl_job_cannot_delete_older_failure_evidence(self) -> None:
        self.base[-1] = '1'
        failure = self.run_cli('run', '--name', 'retain', '--',
                               sys.executable, '-c', 'raise SystemExit(3)')
        self.assertEqual(failure.returncode, 3)
        retained = Path(json.loads(failure.stdout.splitlines()[0])['job'])
        self.base[-1] = '0'
        later = self.run_cli('run', '--name', 'quick', '--',
                             sys.executable, '-c', 'pass')
        self.assertEqual(later.returncode, 0, later.stderr)
        self.assertTrue(retained.exists())
        self.assertEqual(self.run_cli('release', str(retained)).returncode, 0)
        self.assertFalse(retained.exists())

    def test_running_and_unmarked_jobs_are_not_pruned(self) -> None:
        initialized = self.run_cli('prune')
        self.assertEqual(initialized.returncode, 0, initialized.stderr)
        unmarked = self.root / 'job-external'
        unmarked.mkdir()
        job = self.root / 'job-real'
        job.mkdir()
        marker = job / '.waferai-frontend-job.json'
        marker.write_text(json.dumps({'format': 1, 'uid': os.getuid(),
                                      'name': job.name, 'kind': 'scratch',
                                      'state': 'running', 'pid': os.getpid(),
                                      'pid_start': Path(f'/proc/{os.getpid()}/stat').read_text().rsplit(')', 1)[1].split()[19]}))
        result = self.run_cli('prune', '--apply')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(job.exists())
        self.assertTrue(unmarked.exists())
        self.assertNotEqual(self.run_cli('release', str(job)).returncode, 0)
        self.assertNotEqual(self.run_cli('resume', str(job), '--',
                                         sys.executable, '-c', 'pass').returncode, 0)

    def test_failed_job_resumes_in_place_then_cleans(self) -> None:
        self.base[-1] = '1'
        failed = self.run_cli(
            'run', '--name', 'resume-case', '--', sys.executable, '-c',
            "from pathlib import Path; import os; "
            "Path(os.environ['TMPDIR'], 'checkpoint').write_text('ready'); "
            "raise SystemExit(3)",
        )
        self.assertEqual(failed.returncode, 3, failed.stderr)
        job = Path(json.loads(failed.stdout.splitlines()[0])['job'])
        self.assertEqual((job / 'checkpoint').read_text(), 'ready')
        resumed = self.run_cli(
            'resume', str(job), '--', sys.executable, '-c',
            "from pathlib import Path; import os; "
            "assert Path(os.environ['TMPDIR'], 'checkpoint').read_text() == 'ready'; "
            "print('RESUMED_IN_PLACE')",
        )
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertIn('RESUMED_IN_PLACE', resumed.stdout)
        self.assertEqual(json.loads(resumed.stdout.splitlines()[0])['job'], str(job))
        self.assertFalse(job.exists())

    def test_sigterm_stops_child_and_retains_only_bounded_failure(self) -> None:
        self.base[-1] = '1'
        process = subprocess.Popen(
            [*self.base, 'run', '--name', 'terminated', '--', sys.executable,
             '-c', "from pathlib import Path; import os,time; "
                   "Path(os.environ['TMPDIR'], 'child.pid').write_text(str(os.getpid())); "
                   "time.sleep(60)"],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        try:
            assert process.stdout is not None
            job = Path(json.loads(process.stdout.readline())['job'])
            pid_file = job / 'child.pid'
            deadline = time.monotonic() + 5
            while not pid_file.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(pid_file.exists())
            child_pid = int(pid_file.read_text())
            process.send_signal(signal.SIGTERM)
            process.communicate(timeout=15)
            self.assertEqual(process.returncode, 143)
            self.assertEqual(json.loads((job / '.waferai-frontend-job.json').read_text())['state'], 'failed')
            deadline = time.monotonic() + 5
            while Path(f'/proc/{child_pid}/stat').exists() and time.monotonic() < deadline:
                state = Path(f'/proc/{child_pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
                if state == 'Z':
                    break
                time.sleep(0.01)
            if Path(f'/proc/{child_pid}/stat').exists():
                self.assertEqual(Path(f'/proc/{child_pid}/stat').read_text().rsplit(')', 1)[1].split()[0], 'Z')
            self.base[-1] = '0'
            self.assertEqual(self.run_cli('prune', '--apply').returncode, 0)
            self.assertTrue(job.exists())
            self.assertEqual(self.run_cli('release', str(job)).returncode, 0)
            self.assertFalse(job.exists())
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=5)

    def test_background_writer_is_stopped_when_direct_command_exits(self) -> None:
        self.base[-1] = '1'
        script = (
            "from pathlib import Path; import os,subprocess,sys; "
            "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'], "
            "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
            "Path(os.environ['TMPDIR'], 'child.pid').write_text(str(p.pid))"
        )
        result = self.run_cli('run', '--name', 'background', '--',
                              sys.executable, '-c', script)
        self.assertEqual(result.returncode, 2, result.stderr)
        job = Path(json.loads(result.stdout.splitlines()[0])['job'])
        child_pid = int((job / 'child.pid').read_text())
        self.assertEqual(json.loads((job / '.waferai-frontend-job.json').read_text())['state'], 'failed')
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            proc = Path(f'/proc/{child_pid}/stat')
            if not proc.exists() or proc.read_text().rsplit(')', 1)[1].split()[0] == 'Z':
                break
            time.sleep(0.01)
        else:
            self.fail('background writer survived its managed job')
        self.base[-1] = '0'
        self.assertEqual(self.run_cli('prune', '--apply').returncode, 0)
        self.assertTrue(job.exists())
        self.assertEqual(self.run_cli('release', str(job)).returncode, 0)
        self.assertFalse(job.exists())

    def test_native_job_links_dramsys_within_managed_root(self) -> None:
        config = self.parent / 'frozen-dramsys'
        (config / 'configs').mkdir(parents=True)
        (config / 'configs' / 'hbm.json').write_text('{}')
        result = self.run_cli(
            'run', '--name', 'native', '--dramsys-root', str(config), '--',
            sys.executable, '-c',
            "from pathlib import Path; import os; p=Path(os.environ['TMPDIR']); "
            "assert (p/'DRAMSys/configs/hbm.json').read_text() == '{}'; "
            "print('DRAM_LINK_OK')",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('DRAM_LINK_OK', result.stdout)
        self.assertFalse(Path(json.loads(result.stdout.splitlines()[0])['job']).exists())
        self.assertEqual((config / 'configs' / 'hbm.json').read_text(), '{}')

    def test_job_exceeding_budget_is_not_published_as_success(self) -> None:
        self.base[5] = '0.000001'
        result = self.run_cli('run', '--name', 'oversize', '--kind', 'evidence',
                              '--', sys.executable, '-c',
                              "from pathlib import Path; import os; Path(os.environ['TMPDIR'], 'big').write_bytes(b'x' * 4096)")
        self.assertEqual(result.returncode, 2, result.stderr)
        path = Path(json.loads(result.stdout.splitlines()[0])['job'])
        self.assertFalse(path.exists())

    def test_running_job_enforces_budget_before_child_finishes(self) -> None:
        self.base[5] = '0.00001'
        started = time.monotonic()
        result = self.run_cli(
            'run', '--name', 'growing-build', '--', sys.executable, '-c',
            "from pathlib import Path; import os,time; "
            "Path(os.environ['TMPDIR'], 'object.o').write_bytes(b'x' * 1048576); "
            "time.sleep(20)",
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertLess(time.monotonic() - started, 12)
        job = Path(json.loads(result.stdout.splitlines()[0])['job'])
        self.assertFalse(job.exists())

    def test_running_job_prunes_expired_failed_sibling(self) -> None:
        process = subprocess.Popen(
            [*self.base, 'run', '--name', 'long-running', '--',
             sys.executable, '-c', 'import time; time.sleep(7)'],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        try:
            assert process.stdout is not None
            live_job = Path(json.loads(process.stdout.readline())['job'])
            expired = self.root / 'job-expired'
            expired.mkdir()
            (expired / '.waferai-frontend-job.json').write_text(json.dumps({
                'format': 1, 'uid': os.getuid(), 'name': expired.name,
                'kind': 'scratch', 'state': 'failed', 'finished': 0,
            }))
            (expired / 'old-object.o').write_bytes(b'x' * 4096)
            process.communicate(timeout=12)
            self.assertEqual(process.returncode, 0)
            self.assertFalse(expired.exists())
            self.assertFalse(live_job.exists())
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=5)

    def test_refuses_nonempty_unmarked_root_and_path_traversal(self) -> None:
        self.root.mkdir()
        (self.root / 'foreign').write_text('keep')
        self.assertNotEqual(self.run_cli('prune', '--apply').returncode, 0)
        self.assertEqual((self.root / 'foreign').read_text(), 'keep')


if __name__ == '__main__':
    unittest.main()
