import unittest

from evaluation_methodology.scenario_outcomes import (
    EpisodeEvidence, NOT_OBSERVED, OBSERVED, UNKNOWN,
    evaluate_episode, historical_episode,
)


class ScenarioOutcomesTests(unittest.TestCase):
    def test_legacy_negative_does_not_imply_no_impact_or_downtime(self):
        report = evaluate_episode(historical_episode({"task_success": False}))
        self.assertEqual(report["ServerDowntime"]["non_decoy_server_impact_proxy"], NOT_OBSERVED)
        self.assertEqual(report["ServerDowntime"]["verified_server_downtime"], UNKNOWN)
        self.assertEqual(report["Exfiltration"]["designated_host_impact_proxy"], UNKNOWN)
        self.assertEqual(report["DFSImpact"]["any_host_impact"], UNKNOWN)

    def test_designated_host_and_transfer_are_separate(self):
        report = evaluate_episode(EpisodeEvidence(
            successful_impact_hosts=frozenset({"host-a"}),
            leader_id="host-a",
        ))
        self.assertEqual(report["Exfiltration"]["designated_host_impact_proxy"], OBSERVED)
        self.assertEqual(report["Exfiltration"]["verified_data_transfer"], UNKNOWN)
        self.assertEqual(report["DFSImpact"]["any_host_impact"], OBSERVED)

    def test_replay_slot_does_not_establish_host_identity(self):
        report = evaluate_episode(historical_episode(
            {"task_success": False}, observed_slot_impact=True,
        ))
        self.assertEqual(report["DFSImpact"]["observation_slot_impact"], OBSERVED)
        self.assertEqual(report["DFSImpact"]["any_host_impact"], UNKNOWN)

    def test_missing_event_needs_complete_trace(self):
        partial = evaluate_episode(EpisodeEvidence(leader_id="host-a"))
        complete = evaluate_episode(EpisodeEvidence(leader_id="host-a", impact_trace_complete=True))
        self.assertEqual(partial["Exfiltration"]["designated_host_impact_proxy"], UNKNOWN)
        self.assertEqual(complete["Exfiltration"]["designated_host_impact_proxy"], NOT_OBSERVED)

    def test_decoy_or_nonserver_event_does_not_count_as_server_impact(self):
        report = evaluate_episode(EpisodeEvidence(
            successful_impact_hosts=frozenset({"host-a"}),
            legitimate_server_ids=frozenset({"server-b"}),
            impact_trace_complete=True,
        ))
        self.assertEqual(report["ServerDowntime"]["non_decoy_server_impact_proxy"], NOT_OBSERVED)
        self.assertEqual(report["DFSImpact"]["any_host_impact"], OBSERVED)

    def test_conflicting_evidence_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_episode(EpisodeEvidence(
                successful_impact_hosts=frozenset({"server-a"}),
                legitimate_server_ids=frozenset({"server-a"}),
                historical_non_decoy_server_impact=False,
            ))

    def test_verified_endpoints_can_be_supplied_independently(self):
        report = evaluate_episode(EpisodeEvidence(
            verified_server_downtime=True, verified_data_transfer=False,
        ))
        self.assertEqual(report["ServerDowntime"]["verified_server_downtime"], OBSERVED)
        self.assertEqual(report["Exfiltration"]["verified_data_transfer"], NOT_OBSERVED)
