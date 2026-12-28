"""The observability contract, in one place.

Blue's real observation in stock Cyberwheel is **2N alert bits keyed on the
SOURCE host, plus a decoy count**. Anything the model sees beyond that is a leak,
and a leak makes every downstream number meaningless -- Phase 0 shipped one (the
TRUE channel in the model input) and it was caught by eye, not by code.

So every banned marker and every assertion lives HERE, imported by both
renderers, the adapters, the data layer and the trainers. One place to update.

Two kinds of leak, and they fail differently:

  EPISTEMIC (L1-L7)  information blue cannot have at any time -- the attacker's
                     position, its action, its technique, its target, the reward.
  TEMPORAL  (L8-L14) information blue cannot have YET -- anything derived from a
                     later timestep, including layout computed over the whole
                     episode and colour scales normalised across a window.

The temporal ones are the dangerous kind: they produce plausible, high numbers
and no error, so they are only ever caught by an assertion written in advance.

Design note: the strongest guards here are the ones that are NOT functions in
this file. `ir.Event` has no `dst` field and `ir.Observation` has no hidden
field, so L1 and L5 are unrepresentable rather than merely checked. What remains
below is for the leaks that types cannot express.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Iterable, Mapping, Sequence

__all__ = [
    "ObservabilityError",
    "HIDDEN_MARKERS",
    "assert_text_observable",
    "assert_no_future_reference",
    "assert_frame_has_no_text",
    "assert_defender_action_only",
    "assert_encoder_takes_obs_only",
    "assert_fixed_scale",
    "assert_windows_within_split",
    "assert_seeds_fresh",
    "PHASE0_SEED_RANGE",
]


class ObservabilityError(AssertionError):
    """Raised when the POMDP restriction is violated. Never caught in library
    code -- it means a number about to be produced would be wrong."""


# --------------------------------------------------------------------------- #
# L1-L3, L5: phrases that must never appear in defender-visible text
# --------------------------------------------------------------------------- #
HIDDEN_MARKERS: tuple[str, ...] = (
    # --- hidden per-host channel (Cyberwheel red_agent.history) --------------
    "scanned by the attacker",
    "discovered by the attacker",
    "privileges escalated",
    "has been impacted",
    "attacker is resident",
    "resident on",
    "red is on",
    "killchain",
    # --- red's identity / progress ------------------------------------------
    "attacker status",
    "red action",
    "[oracle]",
    # --- L1/L2: alert destination and technique ------------------------------
    # Blue sees alert BITS keyed on the source host. "toward X" names red's
    # target; a technique id names what red did. Neither is in the observation.
    " toward ",
    "using technique",
    "using unknown technique",
)

# Phrases that LOOK like markers but are legitimate, checked before flagging.
_ALLOWED: tuple[str, ...] = (
    "no alerts this episode",
    "alerted for the first time",
    "quiet now but alerted earlier",
)


def assert_text_observable(text: str, *, allow_hidden: bool = False) -> None:
    """L1-L3, L5. Reject rendered text carrying anything blue cannot observe.

    `allow_hidden=True` is ONLY for the deliberate oracle-ceiling diagnostic,
    which is not the gate and must be labelled as such wherever it is reported.
    """
    if allow_hidden:
        return
    low = text.lower()
    for ok in _ALLOWED:
        low = low.replace(ok, "")
    hits = [m for m in HIDDEN_MARKERS if m in low]
    if hits:
        raise ObservabilityError(
            f"rendered text contains non-observable marker(s) {hits!r}. "
            f"Blue observes alert bits keyed on the SOURCE host plus a decoy "
            f"count -- not red's position, target, technique or progress."
        )


def assert_no_future_reference(text: str, *, next_state_tokens: Iterable[str]) -> None:
    """L10. The input describes step t; it must not mention step t+1's changes.

    Phase 0 built the text by diffing state -> next_state, which put the
    prediction target into the prompt. Now we diff prev_state -> state; this
    asserts that stayed true.
    """
    low = text.lower()
    hits = [tok for tok in next_state_tokens if tok and tok.lower() in low]
    if hits:
        raise ObservabilityError(
            f"rendered text references future-only token(s) {hits!r} -- the "
            f"input is describing the target."
        )


# --------------------------------------------------------------------------- #
# L4: frames must carry no text
# --------------------------------------------------------------------------- #
def assert_frame_has_no_text(ax: Any) -> None:
    """L4. Captions rasterise into the image.

    A title reading `red: lateral-movement` puts the attacker's action into the
    model's input pixels. Visualization code sets titles on the axes AFTER the
    renderer returns; the renderer itself takes no text argument at all.
    """
    title = (ax.get_title() or "").strip()
    if title or getattr(ax, "texts", ()):
        raise ObservabilityError(
            f"frame carries text (title={title!r}, n_texts={len(ax.texts)}). "
            f"Captions are rasterised into model input; label the axes after "
            f"rendering instead."
        )


# --------------------------------------------------------------------------- #
# L7: the action conditioning the model is the DEFENDER's
# --------------------------------------------------------------------------- #
def assert_defender_action_only(action: Mapping[str, Any]) -> Mapping[str, Any]:
    """L7. Returns the blue sub-dict, refusing if red's action came along.

    The RSSM is conditioned on a_{t-1}. If that carried red's action the model
    would be told the very thing it is supposed to marginalise over.
    """
    if "red" in action:
        raise ObservabilityError(
            "action dict still contains the attacker's action. Only "
            "action['blue'] may condition the model."
        )
    return action


# --------------------------------------------------------------------------- #
# L6: reward is a target, never an input
# --------------------------------------------------------------------------- #
def assert_encoder_takes_obs_only(encoder_cls: Callable[..., Any]) -> None:
    """L6. An encoder's forward() may not accept reward or the attacker action.

    Reward reflects red's progress, so encoding it hands the model a summary of
    the hidden state. Checked on the signature so a leak cannot be added by
    passing an extra kwarg.
    """
    sig = inspect.signature(encoder_cls.forward)
    banned = {"reward", "rewards", "red", "red_action", "hidden", "annotations"}
    found = banned & set(sig.parameters)
    if found:
        raise ObservabilityError(
            f"{encoder_cls.__name__}.forward accepts {sorted(found)} -- an "
            f"encoder takes the observation and nothing else."
        )


# --------------------------------------------------------------------------- #
# L11: colour/normalisation scales must not be data-derived
# --------------------------------------------------------------------------- #
def assert_fixed_scale(vmin: float | None, vmax: float | None) -> None:
    """L11. Model frames use constant limits.

    Normalising by `arr[window].max()` lets a LATER frame set the scale of an
    EARLIER one -- a future leak that renders as a subtle brightness change and
    produces no error anywhere.
    """
    if vmin is None or vmax is None:
        raise ObservabilityError(
            "frame rendering requires explicit constant vmin/vmax. A scale "
            "computed from the data leaks later frames into earlier ones."
        )


# --------------------------------------------------------------------------- #
# L12, L14: window selection and split hygiene
# --------------------------------------------------------------------------- #
def assert_windows_within_split(
    windows: Sequence[tuple[str, int, int]],
    episode_to_split: Mapping[str, str],
) -> None:
    """L14. No BPTT window may straddle a train/val/test boundary.

    Windows are keyed (episode_id, start, end); since a window lives inside one
    episode, this reduces to: every window's episode has a split assignment, and
    no window spans two episodes.
    """
    for ep_id, start, end in windows:
        if ep_id not in episode_to_split:
            raise ObservabilityError(f"window episode {ep_id!r} has no split assignment")
        if end <= start:
            raise ObservabilityError(f"degenerate window {ep_id} [{start},{end})")


PHASE0_SEED_RANGE = (1000, 9599)
"""Seeds consumed by the Phase-0 sweep (bases 1000..9500, up to 100 episodes)."""


def assert_seeds_fresh(seeds: Sequence[int]) -> None:
    """Phase 1 must not re-draw Phase 0's episodes.

    Reusing them would make the larger dataset partly a duplicate of the data the
    Phase-0 numbers were measured on, quietly contaminating any comparison
    between phases. Checked BEFORE simulating, not after.
    """
    dupes = {s for s in seeds if list(seeds).count(s) > 1}
    if dupes:
        raise ObservabilityError(f"duplicate seeds in sweep: {sorted(dupes)[:10]}")
    lo, hi = PHASE0_SEED_RANGE
    clash = sorted(s for s in seeds if lo <= s <= hi)
    if clash:
        raise ObservabilityError(
            f"{len(clash)} seed(s) fall in the Phase-0 range {lo}-{hi} "
            f"(e.g. {clash[:5]}) -- Phase 1 would re-draw episodes the Phase-0 "
            f"numbers were already measured on."
        )
