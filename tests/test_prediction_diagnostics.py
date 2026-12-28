"""Synthetic diagnostics checks; no simulator, optimizer, or existing test data."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from red_world_model.diagnostics import compare_fields, diagnose_model, run_diagnostics
from red_world_model.model import RedModelConfig
from test_validation_protocol import episode, ScoringModel, SelectionModel
from red_world_model.data import RedReplay
from red_world_model.validation_metrics import batch_all_episodes


class PredictionDiagnosticTests(unittest.TestCase):
    def test_changed_unchanged_new_known_and_reset_are_separate(self):
        e = episode(0, 4)
        e['values'][:, -1] = 1
        e['values'][:, 2] = [0, 1, 1, 0]  # scanned: up, stable, down
        e['known'][:, 0] = [False, False, True, True]  # type becomes known
        e['values'][:, 0] = [0, 0, 3, 3]
        replay = RedReplay(); replay.episodes = [e]
        batch = batch_all_episodes(replay)
        # Perfect prediction, except arbitrary reset (which must not count).
        pred = batch['values'].clone(); pred[:, 0] = 123456
        result = compare_fields(pred, batch)
        scanned = result['scanned']
        self.assertEqual(scanned['changed']['count'], 2)
        self.assertEqual(scanned['unchanged']['count'], 1)
        self.assertEqual(scanned['all_known']['count'], 3)
        self.assertEqual(scanned['changed']['model_mae'], 0.)
        self.assertEqual(scanned['changed']['persistence_mae'], 1.)
        self.assertEqual(scanned['changed']['positive_count'], 1)
        self.assertEqual(result['type']['newly_known']['count'], 1)
        self.assertEqual(result['type']['changed']['count'], 0)
        self.assertEqual(result['type']['newly_known']['persistence_mae'], 3.)

    def test_empty_groups_are_none_not_false_success(self):
        e = episode(0, 2); e['known'][:] = False
        replay = RedReplay(); replay.episodes = [e]
        batch = batch_all_episodes(replay)
        metrics = compare_fields(torch.zeros_like(batch['values']), batch)
        self.assertEqual(metrics['impacted']['all_known']['count'], 0)
        self.assertIsNone(metrics['impacted']['all_known']['model_mae'])
        self.assertIsNone(metrics['impacted']['all_known']['model_accuracy'])

    def test_diagnosis_excludes_padding_and_never_samples(self):
        replay = RedReplay(); replay.episodes = [episode(0, 2), episode(0, 4)]
        with patch.object(replay, 'sample', side_effect=AssertionError('sampling forbidden')):
            result = diagnose_model(ScoringModel(), replay, seed=3)
        self.assertEqual(result['field_diagnostics']['scanned']['all_known']['count'], 4)
        self.assertEqual(result['full_split_prior_loss']['forecast_transitions'], 4)

    def test_entrypoint_opens_only_train_validation_and_never_optimizes(self):
        import red_world_model.diagnostics as diagnostics
        replay = RedReplay(); replay.episodes = [episode(0, 2)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = RedModelConfig(8, 3)
            model = SelectionModel(config)
            torch.save({'model_config': config.__dict__, 'model': model.state_dict(),
                        'update': 200}, root/'existing.pt')
            for split in ('train', 'validation'):
                (root/(split+'.npz')).write_bytes(b'fixture loader mocked')
            # No test.npz exists: even a read/hash attempt must fail.
            opened = []
            def load(path):
                self.assertIn(Path(path).stem, ('train', 'validation'))
                opened.append(Path(path).stem)
                return replay
            with patch.object(diagnostics, 'RedWorldModel', SelectionModel), \
                 patch.object(diagnostics.RedReplay, 'load', side_effect=load), \
                 patch.object(diagnostics, 'diagnose_model', return_value={'stub': True}):
                output, report = run_diagnostics(root/'existing.pt', root, root/'new')
            self.assertEqual(opened, ['train', 'validation'])
            self.assertEqual(report['optimizer_updates'], 0)
            self.assertFalse(report['test_opened'])
            self.assertTrue((output/'report.json').exists())


if __name__ == '__main__': unittest.main()
