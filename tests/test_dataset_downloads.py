"""Exercise archive promotion and corruption handling without network access."""
import hashlib
from pathlib import Path
import subprocess
import tempfile
import unittest
import zipfile


class DownloadTests(unittest.TestCase):
    def test_checked_download_reuse_and_failures(self):
        source = Path(__file__).resolve().parents[1]/'slurm/download_next_datasets.sh'
        function = source.read_text().split('\nfetch UCMerced ', 1)[0]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); (root/'slurm').mkdir()
            archive = root/'source.zip'
            with zipfile.ZipFile(archive, 'w') as z: z.writestr('image.txt', 'fixture')
            sha = hashlib.sha256(archive.read_bytes()).hexdigest()
            script = root/'slurm/test.sh'
            # Mock only transport; exercise the actual hash/archive checks and file promotion.
            transport = '\ncurl() { cp source.zip "${@: -1}"; }\n'
            def run(expected='', failure=False):
                script.write_text(function + ( '\ncurl() { return 22; }\n' if failure else transport)
                                  + 'fetch Fixture fixture.zip unused "'+expected+'"\n')
                return subprocess.run(['bash', str(script)], capture_output=True)
            target = root/'data/Fixture/fixture.zip'
            self.assertNotEqual(run(failure=True).returncode, 0)
            self.assertFalse(target.exists())
            self.assertNotEqual(run('0'*64).returncode, 0)
            self.assertFalse(target.exists())
            self.assertEqual(run(sha).returncode, 0)
            self.assertEqual(run(failure=True).returncode, 0)  # Complete valid archive is reused.
            target.write_text('corrupt')
            self.assertNotEqual(run().returncode, 0)
            self.assertEqual(target.read_text(), 'corrupt')  # Never silently replace user files.


if __name__ == '__main__': unittest.main()
