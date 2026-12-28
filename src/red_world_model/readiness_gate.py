"""Engineering gate for Red Dreamer forecast quality before confirmatory runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def assess(validation: dict) -> dict:
    """Conservative engineering checks; these are not hypothesis-test thresholds."""
    reasons = []
    if validation.get('episodes', 0) < 20:
        reasons.append('fewer than 20 held-out validation episodes')
    one = validation.get('legal_mask_diagnostics') or {}
    if one.get('transitions', 0) < 1000:
        reasons.append('fewer than 1000 one-step mask transitions')
    if (one.get('legal_precision') or 0) < .995:
        reasons.append('one-step legal precision below 0.995')
    curve = validation.get('multistep_diagnostics') or []
    last = next((row for row in curve if row.get('horizon') == 15), None)
    if last is None or last.get('transitions', 0) < 500:
        reasons.append('fewer than 500 held-out horizon-15 forecasts')
    if last is None or (last.get('legal_precision') or 0) < .995:
        reasons.append('horizon-15 legal precision below 0.995')
    if last is None or (last.get('legal_recall') or 0) < .9:
        reasons.append('horizon-15 legal recall below 0.9')
    reward = validation.get('reward_diagnostics') or {}
    if reward.get('positive_steps', 0) < 5:
        reasons.append('fewer than five positive reward examples')
    if reward.get('event_roc_auc') is None:
        reasons.append('reward discrimination cannot be estimated')
    return {'ready_for_confirmatory_run': not reasons, 'reasons': reasons,
            'gate_type': 'engineering_forecast_quality'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('validation_json', type=Path)
    args = parser.parse_args()
    result = assess(json.loads(args.validation_json.read_text()))
    print(json.dumps(result, indent=2))
    if not result['ready_for_confirmatory_run']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
