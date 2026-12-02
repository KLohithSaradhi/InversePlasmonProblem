"""Migrated plans retain effective settings, including implicit legacy defaults."""
import json
from pathlib import Path
import unittest
ROOT=Path(__file__).resolve().parents[1]

class ConfigMigrationTests(unittest.TestCase):
    def test_plan_round_defaults_and_targets_are_preserved(self):
        for source in (ROOT/'tests/fixtures').glob('*.json'):
            old=json.loads(source.read_text())
            if 'counts' not in old or 'base_config' not in old or source.stem=='fastmap_dimensions':continue
            migrated=json.loads((ROOT/'configs'/source.name).read_text())
            base=migrated['base']
            self.assertEqual(base['solver']['search']['round_evaluation_budget'],old.get('round_evaluation_budget',16),source.name)
            self.assertEqual(base['problem']['spectrum_backend'],'paired',source.name)
            original_base=json.loads((ROOT/old['base_config']).read_text())
            for variant in migrated['variants']:
                n=variant['overrides']['problem']['n_points']
                if n==len(original_base.get('target_positions',[[]])[0]):
                    self.assertEqual(variant['overrides']['target_positions'],original_base['target_positions'],source.name)
    def test_direct_inputs_keep_original_algorithm_and_physics(self):
        for source in (ROOT/'tests/fixtures').glob('*.json'):
            old=json.loads(source.read_text())
            if 'problem' not in old or 'solver' not in old:continue
            migrated=json.loads((ROOT/'configs'/source.name).read_text())
            self.assertEqual(migrated['problem'],old['problem'],source.name)
            for name,value in old['solver'].items():
                if name!='run':self.assertEqual(migrated['solver'][name],value,source.name)
            self.assertEqual(migrated['run']['evaluation_budget'],old['solver']['run']['evaluation_budget'])
