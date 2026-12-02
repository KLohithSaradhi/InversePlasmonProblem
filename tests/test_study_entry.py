"""Study CLI caching and notebook execution defaults."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from study.run import run
from artifacts import write_json
ROOT=Path(__file__).resolve().parents[1]

class StudyEntryTests(unittest.TestCase):
    def test_dataset_study_resumes_without_recomputing(self):
        with tempfile.TemporaryDirectory() as temporary:
            source=Path(temporary)/'input.json'
            cfg=json.loads((ROOT/'study/configs/smoke_dataset.json').read_text())
            cfg['study']['n_configurations']=2
            write_json(source,cfg)
            output=run(source,Path(temporary)/'dataset')
            manifest=(output/'manifest.json').read_bytes()
            with patch('study.dataset.PlasmonProblem.forward',side_effect=AssertionError('recomputed')):
                run(source,output,resume=True)
            self.assertEqual((output/'manifest.json').read_bytes(),manifest)
    def test_notebooks_compile_and_default_to_no_execution(self):
        for path in [*(ROOT/'notebooks').glob('*.ipynb'),*(ROOT/'study/notebooks').glob('*.ipynb')]:
            book=json.loads(path.read_text())
            self.assertFalse(any(cell.get('outputs') for cell in book['cells']))
            for cell in book['cells']:
                if cell['cell_type']=='code':compile(''.join(cell['source']),str(path),'exec')
        config=json.loads((ROOT/'study/configs/electron_count_visualisation.json').read_text())
        self.assertNotIn(1000,config['study']['enabled_counts'])

class StudyLayoutTests(unittest.TestCase):
    def test_study_sources_are_hashed_and_snapshotted_with_relative_paths(self):
        from artifacts import provenance, source_snapshot
        hashes=provenance()['source_sha256']
        self.assertIn('study/run.py',hashes)
        self.assertIn('study/dataset.py',hashes)
        self.assertNotIn('studies.py',hashes)
        with tempfile.TemporaryDirectory() as temporary:
            source_snapshot(temporary)
            self.assertEqual((Path(temporary)/'source/study/run.py').read_bytes(),(ROOT/'study/run.py').read_bytes())
    def test_submission_includes_studies_and_excludes_legacy_notebooks(self):
        from submission import files
        paths={str(p.relative_to(ROOT)) for p in files(ROOT)}
        self.assertIn('study/run.py',paths)
        self.assertIn('study/configs/smoke_dimensions.json',paths)
        self.assertIn('study/notebooks/embedding_dimensions.ipynb',paths)
        self.assertFalse(any('legacy_notebooks' in path for path in paths))
