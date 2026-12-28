"""Comparison runner control-flow regressions; updates are mocked, no training."""
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from red_world_model.data import RedReplay
from red_world_model.model import RedModelConfig,RedWorldModel
from red_world_model.prior_loss_comparison import (make_schedule,scheduled_batch,tensor_digest,
    run_comparison,arm_deadline,ArmTimeLimit)
from test_validation_protocol import episode


class FakeStepper:
    def __init__(self,model,**kwargs):
        self.model=model;self.steps=0;self.opt=SimpleNamespace(state={})
    def step(self,batch):self.steps+=1;return {'loss':0.,'grad_norm':0.}
    def state_dict(self):return {'model':self.model.state_dict(),'opt':{},'steps':self.steps}


class ComparisonRunnerTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    def fixture(self,root):
        for split,n in (('train',20),('validation',5)):
            replay=RedReplay()
            for i in range(n):
                e=episode(i%2,3);e['values'][:,-1]=1
                e['reward_valid'][0]=False;e['action'][1:,0]=1
                replay.episodes.append(e)
            replay.save(root/(split+'.npz'))
        cfg=RedModelConfig(8,3,embed_dim=8,deter_dim=8,groups=2,classes=3,hidden=12)
        model=RedWorldModel(cfg)
        path=root/'initial.pt'
        torch.save({'model_config':model.config_dict(),'model':model.state_dict(),'update':200},path)
        return path

    def test_identical_batches_and_start_without_any_test_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);checkpoint=self.fixture(root)
            before=checkpoint.read_bytes();opened=[]
            original_load=RedReplay.load
            def checked_load(path):
                self.assertIn(Path(path).name,('train.npz','validation.npz'))
                opened.append(Path(path).name)
                return original_load(path)
            with patch('red_world_model.prior_loss_comparison.RedReplay.load',side_effect=checked_load), \
                 patch('torch.optim.AdamW',side_effect=AssertionError('real optimizer forbidden in test')):
                run,report=run_comparison(checkpoint,root,root/'new',updates=2,
                    validation_interval=1,max_seconds=10,stepper_factory=FakeStepper)
            self.assertEqual(opened,['train.npz','validation.npz'])
            self.assertFalse((root/'test.npz').exists())
            self.assertEqual(report['status'],'COMPLETED')
            self.assertTrue(report['initial_tensors_identical'])
            self.assertTrue(report['batch_sequences_identical'])
            self.assertEqual(report['total_optimizer_updates'],4) # four MOCK calls
            self.assertEqual(checkpoint.read_bytes(),before)
            for name in ('baseline','prior_loss'):
                arm=report['arms'][name]
                self.assertEqual([v['update'] for v in arm['validations']],[0,1,2])
                self.assertEqual(arm['selected_update'],0) # same weights -> earliest tie
                self.assertTrue(arm['fresh_optimizer_empty'])
                self.assertTrue((run/name/'final_checkpoint.pt').exists())
                self.assertEqual(arm['selected']['validation']['metrics']['one_step_forecast_observations'],10)
            a,b=report['arms']['baseline'],report['arms']['prior_loss']
            self.assertEqual(a['selected_validation_loss'],b['selected_validation_loss'])

    def test_schedule_reproducible_and_materialized_batches_equal(self):
        first=make_schedule(17,20,200);second=make_schedule(17,20,200)
        self.assertEqual(first,second)
        replay=RedReplay();replay.episodes=[episode(i,3) for i in range(20)]
        for row in first[:3]:
            self.assertEqual(tensor_digest(scheduled_batch(replay,row)),tensor_digest(scheduled_batch(replay,row)))
        with self.assertRaises(ValueError):make_schedule(1,20,201)

    def test_time_limit_aborts_without_running_second_arm(self):
        class TimeoutStepper(FakeStepper):
            def step(self,batch):raise ArmTimeLimit('synthetic timeout')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);checkpoint=self.fixture(root)
            run,report=run_comparison(checkpoint,root,root/'new',updates=2,
                validation_interval=1,max_seconds=10,stepper_factory=TimeoutStepper)
            self.assertEqual(report['status'],'STOPPED_OR_FAILED')
            self.assertEqual(report['arms']['baseline']['status'],'TIME_LIMIT')
            self.assertNotIn('prior_loss',report['arms'])
            self.assertFalse((run/'prior_loss').exists())
            self.assertEqual(report['total_optimizer_updates'],0)

    def test_hard_timer_and_budget_validation(self):
        with self.assertRaises(ArmTimeLimit):
            with arm_deadline(.01):time.sleep(.1)
        with self.assertRaises(ValueError):
            with arm_deadline(301):pass


if __name__=='__main__':unittest.main()
