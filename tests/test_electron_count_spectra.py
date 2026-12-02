import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from study.electron_count_study import PairedResponse,nested_layouts,run_case
from forward import forward_pass,susceptibility_from_eigensystem

ROOT=Path(__file__).resolve().parents[1]

class ElectronCountSpectraTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads((ROOT/'tests/fixtures/electron_count_visualisation.json').read_text())
        self.previous=torch.get_num_threads();torch.set_num_threads(1)
    def tearDown(self):torch.set_num_threads(self.previous)

    def test_nested_layouts_hold_1000_distinct_grid_sites(self):
        layouts=nested_layouts([10,20,30,50,100,1000])
        for n,positions in layouts.items():
            self.assertEqual(positions.shape,(2,n));self.assertEqual(np.unique(positions.T,axis=0).shape[0],n)
            np.testing.assert_array_equal(positions,layouts[1000][:,:n])
            self.assertTrue(np.all((positions>=0)&(positions<=1)))
        with self.assertRaisesRegex(ValueError,'cannot hold'):nested_layouts([1000],spacing=.05)

    def test_paired_response_matches_original_with_fractional_occupations(self):
        positions=nested_layouts([10])[10];physical={**self.config['physical'],'temperature':20000.}
        prepared=PairedResponse(positions,physical,block_size=3,cache_bytes=0)
        for frequency in (.1,3.37,20.11):
            expected=susceptibility_from_eigensystem(prepared.energies,prepared.vectors,frequency,
                **{k:physical[k] for k in ('gamma','fermi_level','boltzmann_constant','temperature')})
            np.testing.assert_allclose(prepared.susceptibility(frequency).numpy(),expected.numpy(),rtol=2e-10,atol=2e-12)

    def test_cached_and_blocked_spectra_match_original_forward(self):
        positions=nested_layouts([100])[100];physical=self.config['physical'];frequencies=[.1,3.37,20.11]
        with torch.no_grad():original=forward_pass(positions,frequencies,**physical)
        expected=[r.first_eels for r in original.frequency_results]
        for cached in (0,33554432):
            response=PairedResponse(positions,physical,block_size=128,cache_bytes=cached)
            values=[response.first_eels(f)[0] for f in frequencies]
            np.testing.assert_allclose(values,expected,rtol=2e-9,atol=2e-11)

    def test_completed_cache_loads_without_forward_work_and_retains_timings(self):
        config={**self.config,'frequency_count':5,'frequency_range':[.1,2.],'save_every':2}
        positions=nested_layouts([3])[3]
        with tempfile.TemporaryDirectory() as directory:
            first=run_case(config,3,positions,Path(directory))
            with patch('study.electron_count_study.PairedResponse',side_effect=AssertionError('recomputed')):
                second=run_case(config,3,positions,Path(directory))
            self.assertEqual(first['forward_compute_seconds'],second['forward_compute_seconds'])
            self.assertEqual(first['status'],'complete');self.assertEqual(first['frequencies_completed'],5)
            events=[json.loads(line) for line in (Path(directory)/'N_3/frequencies.jsonl').read_text().splitlines()]
            self.assertEqual(len(events),5);self.assertTrue(all(e['frequency_seconds']>0 for e in events))

if __name__=='__main__':unittest.main()
