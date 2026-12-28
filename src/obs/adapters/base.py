"""The adapter contract: raw simulator episode -> `ir.Episode`.

An adapter is the ONLY place a simulator's types are allowed to appear. Once an
episode is in IR form, nothing downstream can tell which simulator produced it --
that is what makes CAGE 4 an adapter rather than a rewrite of the renderers, the
data layer and the model.

An adapter has three jobs, and the second is the one that carries the design:

1. Build the `Topology` from the simulator's REAL structure -- its routing
   config, not an inferred clique. (Inferring a clique gives a degenerate
   Laplacian and erases the specific edges an attacker moves along.)
2. Declare an `ObsSchema` mapping the simulator's own field names onto the
   portable `Role` vocabulary. Renderers consume roles, so this mapping IS the
   portability layer.
3. Separate defender-observable values from ground truth, putting the latter in
   `Annotations` where no renderer can reach it.
"""

from __future__ import annotations

from typing import Any, Iterable, Protocol, runtime_checkable

from obs.ir import Episode

__all__ = ["Adapter", "AdapterError"]


class AdapterError(RuntimeError):
    """Raised when a simulator's data cannot be expressed in the IR."""


@runtime_checkable
class Adapter(Protocol):
    """Structural protocol -- implementations need not subclass anything."""

    sim_name: str

    def adapt(self, raw: Iterable[Any], **kwargs: Any) -> Episode:
        """Convert one raw episode into IR form.

        Must not return an `Episode` whose `Observation`s carry anything the
        defender cannot see at that timestep. Ground truth goes in
        `Episode.annotations`, which renderers never receive.
        """
        ...
