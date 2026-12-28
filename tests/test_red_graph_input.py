import unittest

import numpy as np
import torch

from red_world_model.data import RedFrame
from red_world_model.graph_input import slot_edges, red_graph
from models.ppo_agent import GNNPPOAgent


class RedGraphInputTests(unittest.TestCase):
    def test_unknown_values_remain_hidden(self):
        values = np.zeros(106, dtype=np.float32)
        known = np.zeros(106, dtype=np.bool_)
        values[0] = 999.0
        frame = RedFrame(values, known, np.ones(3, dtype=np.bool_))
        # The encoder's contract requires upstream encode_red to mask values.
        self.assertEqual(red_graph(frame).shape, (15, 15))
        self.assertEqual(float(red_graph(frame)[0, 0]), 0.0)
        self.assertEqual(slot_edges(15).shape, (2, 15))
    @unittest.skipUnless(__import__('importlib').util.find_spec('torch_geometric'),
                         'torch_geometric unavailable in active interpreter')
    def test_gnn_policy_accepts_red_graph(self):
        frame = RedFrame(np.zeros(106, dtype=np.float32),
                         np.zeros(106, dtype=np.bool_), np.ones(3, dtype=np.bool_))
        agent = GNNPPOAgent(n_fields=15, dim=16, edge_index=slot_edges(15),
                            gnn_layers=1, gnn_heads=2, gnn_conv='gat',
                            fusion_depth=1, n_head=2, n_actions=3,
                            hidden=16, depth=1)
        action, _, _ = agent.act(red_graph(frame).unsqueeze(0),
                                 torch.tensor([[True, False, False]]))
        self.assertEqual(action, 0)


if __name__ == '__main__':
    unittest.main()
