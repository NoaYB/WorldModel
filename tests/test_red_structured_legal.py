import unittest

import torch

from red_world_model.model import ActionTransitionHead, StructuredLegalHead


class StructuredLegalHeadTests(unittest.TestCase):
    def test_carries_discovered_hosts_and_noop(self):
        head = StructuredLegalHead(8, 20, 12)
        feature = torch.zeros(1, 8)
        previous = torch.zeros(1, 20, dtype=torch.bool)
        previous[0, :6] = True
        previous[0, 6:10] = True
        previous[0, -1] = True
        with torch.no_grad():
            head.net[-1].weight.zero_()
            head.net[-1].bias.zero_()
        predicted = head.predict(feature, previous)
        self.assertTrue(torch.equal(predicted, previous))
        self.assertTrue(predicted[0, -1])
        self.assertEqual(head.labels(previous).tolist(), [[2, 1, 0]])

    def test_rejects_non_native_host_action_pattern(self):
        head = StructuredLegalHead(8, 20, 12)
        mask = torch.zeros(1, 20, dtype=torch.bool)
        mask[0, 2] = True
        with self.assertRaisesRegex(ValueError, 'six-action'):
            head.labels(mask)

    def test_action_type_controls_imagined_mask_changes(self):
        head = StructuredLegalHead(8, 20, 12)
        feature = torch.zeros(1, 8)
        previous = torch.zeros(1, 20, dtype=torch.bool)
        previous[0, :6] = True
        previous[0, -1] = True
        with torch.no_grad():
            head.net[-1].weight.zero_()
            head.net[-1].bias.zero_()
            head.net[-1].bias[4] = 20  # host slot 1, discovered
        after_other = head.predict(feature, previous, torch.tensor([1]))
        after_ping = head.predict(feature, previous, torch.tensor([0]))
        after_lateral = head.predict(feature, previous, torch.tensor([3]))
        self.assertFalse(after_other[0, 6:10].any())
        self.assertTrue(after_ping[0, 6:10].all())
        self.assertTrue(after_lateral[0, 4:6].all())

    def test_failed_lateral_action_preserves_current_host(self):
        head = StructuredLegalHead(8, 20, 12)
        feature = torch.zeros(1, 8)
        previous = torch.zeros(1, 20, dtype=torch.bool)
        previous[0, :6] = True
        previous[0, 6:10] = True
        previous[0, -1] = True
        unchanged = head.predict(feature, previous, torch.tensor([9]),
                                 discovery_count=torch.tensor([0]),
                                 movement_probability=torch.tensor([0.1]))
        self.assertTrue(torch.equal(unchanged, previous))

    def test_transition_predictions_reconstruct_discovery_and_move(self):
        head = StructuredLegalHead(8, 20, 12)
        feature = torch.zeros(1, 8)
        previous = torch.zeros(1, 20, dtype=torch.bool)
        previous[0, :6] = True
        previous[0, -1] = True
        discovered = head.predict(feature, previous, torch.tensor([0]),
                                  discovery_count=torch.tensor([1]),
                                  movement_probability=torch.tensor([0.]))
        self.assertTrue(discovered[0, 6:10].all())
        moved = head.predict(feature, discovered, torch.tensor([9]),
                             discovery_count=torch.tensor([0]),
                             movement_probability=torch.tensor([.99]))
        self.assertFalse(moved[0, 4:6].any())
        self.assertTrue(moved[0, 10:12].all())
        transition = ActionTransitionHead(8, 20, 12)
        action = torch.nn.functional.one_hot(torch.tensor([0]), 20).float()
        count_logits, move_logits = transition(feature, action)
        self.assertEqual(count_logits.shape, (1, 16))
        self.assertEqual(move_logits.shape, (1,))

    def test_first_sweep_predicts_positive_count_and_repeat_predicts_zero(self):
        logits = torch.zeros(1, 16)
        logits[0, 0] = 10  # Raw classifier favors no discovery.
        logits[0, 5] = 5
        swept = torch.tensor([[False, False, False]])
        count, swept = ActionTransitionHead.discovery_from_swept(
            logits, torch.tensor([0]), swept, action_dim=20)
        self.assertEqual(count.tolist(), [5])
        self.assertTrue(swept[0, 0])
        count, swept = ActionTransitionHead.discovery_from_swept(
            logits, torch.tensor([0]), swept, action_dim=20)
        self.assertEqual(count.tolist(), [0])
        count, swept = ActionTransitionHead.discovery_from_swept(
            logits, torch.tensor([19]), swept, action_dim=20)
        self.assertEqual(count.tolist(), [0])
        self.assertFalse(swept[0, 1:].any())

    def test_sweep_probability_threshold_suppresses_uncertain_discovery(self):
        logits = torch.zeros(1, 16)
        logits[0, 0] = 10
        logits[0, 5] = 5
        count, swept = ActionTransitionHead.discovery_from_swept(
            logits, torch.tensor([0]), torch.zeros(1, 3, dtype=torch.bool),
            action_dim=20, min_positive_probability=.5)
        self.assertEqual(count.tolist(), [0])
        self.assertTrue(swept[0, 0])

    def test_visible_progress_controls_lateral_success(self):
        logits = torch.zeros(1, 16)
        mask = torch.zeros(1, 20, dtype=torch.bool)
        mask[0, :6] = True
        mask[0, 6:10] = True
        mask[0, -1] = True
        values = torch.zeros(1, 22)
        values[0, 1:4] = 1  # slot 0 swept, scanned, discovered
        progress = ActionTransitionHead.progress_from_values(values, 20)
        _, move, progress = ActionTransitionHead.advance_progress(
            logits, torch.tensor([9]), mask, progress,
            min_positive_probability=.5)
        self.assertEqual(move.tolist(), [0.0])
        _, _, progress = ActionTransitionHead.advance_progress(
            logits, torch.tensor([6]), mask, progress,
            min_positive_probability=.5)
        _, _, progress = ActionTransitionHead.advance_progress(
            logits, torch.tensor([7]), mask, progress,
            min_positive_probability=.5)
        _, _, progress = ActionTransitionHead.advance_progress(
            logits, torch.tensor([8]), mask, progress,
            min_positive_probability=.5)
        _, move, _ = ActionTransitionHead.advance_progress(
            logits, torch.tensor([9]), mask, progress,
            min_positive_probability=.5)
        self.assertEqual(move.tolist(), [1.0])


if __name__ == '__main__':
    unittest.main()
