"""Describe saved episode outcomes without importing the simulator or a policy."""

from dataclasses import dataclass

OBSERVED = "observed"
NOT_OBSERVED = "not observed"
UNKNOWN = "not observable"


@dataclass(frozen=True)
class EpisodeEvidence:
    """Host IDs and events are authoritative only when supplied by the recorder."""

    successful_impact_hosts: frozenset[str] = frozenset()
    impact_trace_complete: bool = False
    legitimate_server_ids: frozenset[str] | None = None
    leader_id: str | None = None
    # True means an eligible server was verified to lose service during the episode.
    verified_server_downtime: bool | None = None
    verified_data_transfer: bool | None = None
    historical_non_decoy_server_impact: bool | None = None
    observed_slot_impact: bool | None = None


def _status(value: bool | None) -> str:
    if value is None:
        return UNKNOWN
    return OBSERVED if value else NOT_OBSERVED


def evaluate_episode(evidence: EpisodeEvidence) -> dict[str, dict[str, str]]:
    """Report endpoint evidence, keeping the legacy episode proxy separate."""
    impacts = evidence.successful_impact_hosts
    any_impact = True if impacts else False if evidence.impact_trace_complete else None

    leader_impact = None
    if evidence.leader_id is not None:
        if evidence.leader_id in impacts:
            leader_impact = True
        elif evidence.impact_trace_complete:
            leader_impact = False

    server_impact = evidence.historical_non_decoy_server_impact
    if evidence.legitimate_server_ids is not None:
        if impacts & evidence.legitimate_server_ids:
            if server_impact is False:
                raise ValueError("conflicting evidence for non-decoy server impact")
            server_impact = True
        elif evidence.impact_trace_complete:
            if server_impact is True:
                raise ValueError("conflicting evidence for non-decoy server impact")
            server_impact = False

    return {
        "ServerDowntime": {
            "verified_server_downtime": _status(evidence.verified_server_downtime),
            "non_decoy_server_impact_proxy": _status(server_impact),
        },
        "Exfiltration": {
            "designated_host_impact_proxy": _status(leader_impact),
            "verified_data_transfer": _status(evidence.verified_data_transfer),
        },
        "DFSImpact": {
            "any_host_impact": _status(any_impact),
            "observation_slot_impact": _status(evidence.observed_slot_impact),
        },
    }


def historical_episode(record: dict, *, observed_slot_impact: bool | None = None) -> EpisodeEvidence:
    """Combine the documented evaluator flag and an optional replay observation."""
    value = record.get("task_success")
    if value is not None and type(value) is not bool:
        raise ValueError("task_success must be a JSON boolean")
    return EpisodeEvidence(
        historical_non_decoy_server_impact=value,
        observed_slot_impact=observed_slot_impact,
    )
