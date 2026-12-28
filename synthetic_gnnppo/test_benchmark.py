import math
import tempfile
import unittest
from pathlib import Path

import torch

from models.ppo_agent import gae
from synthetic_gnnppo.benchmark import (
    Config, SignalRing, collect, load_checkpoint, make_agent, ring_edges, run,
    save_checkpoint, state_digest, update,
)


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous_threads = torch.get_num_threads()
        previous_determinism = torch.are_deterministic_algorithms_enabled()
        cls.addClassCleanup(torch.set_num_threads, previous_threads)
        cls.addClassCleanup(torch.use_deterministic_algorithms, previous_determinism)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_graph_construction(self):
        edges = ring_edges()
        self.assertEqual(edges.shape, (2, 15))
        self.assertEqual(set(map(tuple, edges.T.tolist())), {(i, (i + 1) % 15) for i in range(15)})
        stored = make_agent(Config()).encoder.edge_index
        self.assertEqual(stored.shape, (2, 30))
        self.assertTrue(torch.equal(stored[:, 15:], edges.flip(0)))

    def test_observations_labels_rewards_and_terminal(self):
        environment = SignalRing(8, torch.Generator().manual_seed(9))
        observation = environment.reset()
        for step in range(8):
            self.assertEqual(observation.shape, (15, 2))
            torch.testing.assert_close(observation.sum(0), torch.ones(2))
            anchor, marker = observation.argmax(0).tolist()
            adjacent = (marker - anchor) % 15 in (1, 14)
            label = int(adjacent)
            action = label if step % 2 == 0 else 1 - label
            observation, reward, terminal = environment.step(action)
            self.assertEqual(reward, float(step % 2 == 0))
            self.assertEqual(terminal, step == 7)
        self.assertIsNone(observation)
        with self.assertRaises(ValueError):
            environment.step(0)

    def test_encoder_and_pooling_batch_isolation(self):
        agent = make_agent(Config())
        observation = torch.rand(3, 15, 2)
        self.assertEqual(agent.encoder(observation).shape, (3, 15, 16))
        self.assertEqual(agent.features(observation).shape, (3, 16))
        expected = torch.cat([agent.features(row.unsqueeze(0)) for row in observation])
        torch.testing.assert_close(agent.features(observation), expected)

    def test_actor_critic_shapes_and_mask(self):
        agent = make_agent(Config())
        observation = torch.zeros(2, 15, 2)
        mask = torch.tensor([[True, False], [False, True]])
        features = agent.features(observation)
        self.assertEqual(agent.actor(features).shape, (2, 2))
        self.assertEqual(agent.value(features).shape, (2, 1))
        torch.testing.assert_close(agent.dist(features, mask).probs, mask.float())
        for result in agent.evaluate(observation, mask, torch.tensor([0, 1])):
            self.assertEqual(result.shape, (2,))
            self.assertTrue(torch.isfinite(result).all())

    def test_gae_stops_at_episode_boundary(self):
        advantage, returns = gae(torch.tensor([1., 0., 10.]), torch.zeros(3),
                                 torch.tensor([False, True, True]), .9, .8)
        torch.testing.assert_close(advantage, torch.tensor([1., 0., 10.]))
        torch.testing.assert_close(returns, advantage)

    def test_ppo_updates_encoder_actor_and_critic(self):
        config = Config()
        agent = make_agent(config)
        optimizer = torch.optim.Adam(agent.parameters(), lr=config.learning_rate)
        generator = torch.Generator().manual_seed(19)
        batch = collect(agent, SignalRing(config.horizon, generator), config.episodes_per_round)
        before = {name: value.detach().clone() for name, value in agent.named_parameters()}
        result = update(agent, optimizer, batch, config, generator)
        self.assertEqual(batch["terminals"].nonzero().flatten().tolist(), [7, 15])
        self.assertEqual(result["optimizer_steps"], 4)
        self.assertTrue(all(math.isfinite(value) for value in result.values()))
        for prefix in ("encoder.", "actor.", "value."):
            self.assertTrue(any(name.startswith(prefix) and not torch.equal(value, before[name])
                                for name, value in agent.named_parameters()), prefix)

    def test_checkpoint_restores_predictions_and_optimizer(self):
        config = Config()
        agent = make_agent(config)
        optimizer = torch.optim.Adam(agent.parameters(), lr=config.learning_rate)
        generator = torch.Generator().manual_seed(19)
        batch = collect(agent, SignalRing(config.horizon, generator), 1)
        update(agent, optimizer, batch, config, generator)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "benchmark.pt"
            save_checkpoint(path, agent, optimizer, config)
            restored, restored_optimizer, restored_config = load_checkpoint(path)
            with self.assertRaises(FileExistsError):
                save_checkpoint(path, agent, optimizer, config)
        self.assertEqual(restored_config, config)
        self.assertEqual(state_digest(agent), state_digest(restored))
        evaluation_inputs = batch["observations"], batch["masks"], batch["actions"]
        torch.testing.assert_close(agent.evaluate(*evaluation_inputs),
                                   restored.evaluate(*evaluation_inputs), rtol=0, atol=0)
        torch.testing.assert_close(optimizer.state_dict(), restored_optimizer.state_dict())

    def test_bounded_run_reproducibility_and_resources(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "benchmark.pt"
            first = run(Config(), checkpoint)
            self.assertEqual(first["checkpoint_bytes"], checkpoint.stat().st_size)
        second = run(Config())
        for key in ("initial_state_sha256", "final_state_sha256", "history"):
            self.assertEqual(first[key], second[key])
        self.assertNotEqual(first["initial_state_sha256"], first["final_state_sha256"])
        self.assertNotEqual(first["final_state_sha256"], run(Config(seed=173))["final_state_sha256"])
        self.assertEqual(first["environment_steps"], 32)
        self.assertEqual(first["optimizer_steps"], 8)
        for key in ("wall_seconds", "cpu_seconds", "collection_seconds",
                    "update_seconds", "process_peak_rss_bytes"):
            self.assertGreater(first["resources"][key], 0)


if __name__ == "__main__":
    unittest.main()
