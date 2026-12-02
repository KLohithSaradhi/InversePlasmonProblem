"""Live monitoring must never interrupt numerical work on transient reads."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from explore.fastmap_distance.decoder_pilot import read_heartbeat
from explore.fastmap_distance.resume_decoder_pilot import archive_unfinished


class DecoderPilotTests(unittest.TestCase):
    def test_progress_file_missing_or_replaced_is_optional(self):
        path = Mock()
        for error in [FileNotFoundError('atomic replacement'), OSError(61, 'No data available'),
                      json.JSONDecodeError('partial', '', 0)]:
            path.read_text.side_effect = error
            self.assertEqual(read_heartbeat(path), {})

    def test_completed_progress_is_read(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'heartbeat.json'
            path.write_text('{"evaluations":42}')
            self.assertEqual(read_heartbeat(path), {'evaluations': 42})

    def test_recovery_retains_completed_and_archives_only_partial_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'logs').mkdir()
            jobs = []
            for name, status in [('done', 'complete'), ('partial', 'interrupted')]:
                output = root / name
                output.mkdir()
                (output / 'saved').write_text(name)
                (root / 'logs' / f'{name}.log').write_text(name)
                jobs.append({'name': name, 'status': status, 'output': str(output)})
            archive_unfinished(root, jobs)
            self.assertEqual((root / 'done/saved').read_text(), 'done')
            self.assertEqual((root / 'logs/done.log').read_text(), 'done')
            self.assertFalse((root / 'partial').exists())
            self.assertEqual((root / 'attempts/partial_001/output/saved').read_text(), 'partial')
            self.assertEqual(jobs[0]['status'], 'complete')
            self.assertEqual(jobs[1]['status'], 'pending')


if __name__ == '__main__':
    unittest.main()
