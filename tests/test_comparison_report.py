import copy
import json
from pathlib import Path
import tempfile
import unittest
import torch
from red_world_model.comparison_report import aggregate_fields,comparison_tables,assess,render
from red_world_model.data import RedReplay
from red_world_model.diagnostics import diagnose_model
from test_validation_protocol import episode,ScoringModel


class ComparisonReportTests(unittest.TestCase):
    def fixture(self):
        e=episode(0,3);e['values'][:,-1]=1
        e['values'][1:,2:4]=1
        e['reward_valid'][0]=False
        replay=RedReplay();replay.episodes=[e]
        analysis=diagnose_model(ScoringModel(),replay,seed=1)
        report={'status':'COMPLETED','reference':{s:analysis for s in ('train','validation')},'arms':{}}
        for arm in ('baseline','prior_loss'):
            report['arms'][arm]={'selected':{s:analysis for s in ('train','validation')},
                                 'final':{s:analysis for s in ('train','validation')}}
        return report

    def test_tables_include_persistence_and_zero_reward_and_real_counts(self):
        report=self.fixture();tables=comparison_tables(report)
        self.assertIn('persistence',tables['validation'])
        self.assertIn('zero_reward',tables['validation'])
        row=tables['validation']['prior_loss_selected']
        self.assertEqual(row['scanned_changed_count'],1)
        self.assertEqual(row['scanned_changes_correct'],0)
        self.assertEqual(assess(tables)['scanned_change_gain_vs_control'],0)
        self.assertEqual(aggregate_fields(report['reference']['validation'],'unchanged','persistence_mae'),0.)

    def test_export_is_exclusive_and_incomplete_report_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'report.json').write_text(json.dumps(self.fixture()))
            render(root,make_plots=False)
            self.assertTrue((root/'validation_comparison.csv').exists())
            with self.assertRaises(FileExistsError):render(root,make_plots=False)
        report=self.fixture();report['status']='STOPPED_OR_FAILED'
        with self.assertRaises(ValueError):comparison_tables(report)


if __name__=='__main__':unittest.main()
