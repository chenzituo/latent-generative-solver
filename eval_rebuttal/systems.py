"""Authoritative system registry for rebuttal evaluation populations."""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class SystemSpec:
    name: str
    toggle: int
    n_frames: int
    n_physical_channels: int

    @property
    def max_lead(self):
        """Largest physical prediction step after a four-frame history."""
        return self.n_frames - 4


SYSTEMS: Tuple[SystemSpec, ...] = (
    SystemSpec("FNO-v3", 0, 50, 1),
    SystemSpec("FNO-v4", 1, 50, 1),
    SystemSpec("FNO-v5", 2, 20, 1),
    # Benchmark names follow the submitted paper/rebuttal protocol. The
    # provider folders are named NS-Cond-half (toggle 3) and
    # NS-Uncond-half (toggle 4), which is a separate provenance ambiguity.
    SystemSpec("PA-NS", 3, 56, 3),
    SystemSpec("PA-NSC", 4, 14, 3),
    SystemSpec("PA-SWE", 5, 88, 3),
    SystemSpec("PB-CNSL", 61, 21, 3),
    SystemSpec("PB-CNSH", 60, 21, 3),
    SystemSpec("PB-SWE", 7, 101, 1),
    SystemSpec("W-AM", 10, 81, 3),
    SystemSpec("W-GS", 9, 100, 2),
    SystemSpec("W-SWE", 11, 1008, 3),
    SystemSpec("W-RB", 12, 200, 3),
    SystemSpec("W-SF", 13, 200, 3),
    SystemSpec("W-TR", 14, 101, 3),
    SystemSpec("W-VE", 15, 20, 3),
)


def eligible_systems(lead):
    """Return systems with a ground-truth frame at the requested lead."""
    if lead < 1:
        raise ValueError("lead must be at least 1")
    return tuple(system for system in SYSTEMS if system.max_lead >= lead)


def dense_leads(system, through):
    """Return every valid physical lead up to ``through``."""
    if through < 1:
        raise ValueError("through must be at least 1")
    return tuple(range(1, min(system.max_lead, through) + 1))


def reported_leads(system, through, requested=None):
    """Validate sparse reporting endpoints for a complete rollout."""
    available = min(system.max_lead, through)
    if requested is None:
        return dense_leads(system, through)
    leads = tuple(sorted(set(int(lead) for lead in requested)))
    if not leads or leads[0] < 1:
        raise ValueError("report leads must be positive")
    if leads[-1] > available:
        raise ValueError(
            "report lead {} exceeds {} available steps for {}".format(
                leads[-1], available, system.name
            )
        )
    return leads
