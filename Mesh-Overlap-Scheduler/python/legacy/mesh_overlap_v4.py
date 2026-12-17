"""V4 coarse-to-fine theory pruning for wafer-mesh GEMM strategies.

The equations in this module implement the updated cross-die orchestration
note.  They deliberately produce *lower bounds*, not calibrated measurements:
the coarse stage assumes peak GEMM efficiency and ideal continuous 2D axis
allocation.  The next stage can use these bounds to prune strategy families
before evaluating concrete V3 tile/slice/collective candidates.

The V4 runner lives in ``generate_v4_v1.py``.  Keeping these equations in a
small standalone module makes the assumptions easy to inspect and revise.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Mapping


DIMENSIONS = ("m", "n", "k")

# In the updated mapping table, a 2D dataflow cuts the following matrix axes.
# The remaining dimension is stationary.
TP2D_CUTS: Mapping[str, tuple[str, str]] = {
    "os": ("m", "n"),  # output-stationary: M and N axes are distributed
    "is": ("k", "n"),  # input-stationary: K and N axes are distributed
    "ws": ("m", "k"),  # weight-stationary: M and K axes are distributed
}


@dataclass(frozen=True)
class CoarseTheory:
    """Intermediate quantities from the paper's high-granularity stage."""

    p1: float
    p2: float
    p_cross: float
    message_threshold_bytes: float
    compute_floor_s: float
    one_d_scores_s: Mapping[str, float]
    two_d_scores_s: Mapping[str, float]
    one_d_bytes: Mapping[str, float]
    two_d_bytes: Mapping[str, float]
    retained_one_d_dims: tuple[str, ...]
    retained_two_d_flows: tuple[str, ...]
    theoretical_best_s: float
    threshold_preference: str


def _dim_values(m: int, n: int, k: int) -> dict[str, int]:
    return {"m": int(m), "n": int(n), "k": int(k)}


def compute_coarse_theory(
    *,
    m: int,
    n: int,
    k: int,
    mesh_size: int,
    peak_flops_per_die: float,
    d2d_bandwidth_bytes_per_s: float,
    element_bytes: int,
    startup_s: float,
    fixed_round_overhead_s: float,
    memory_bytes_total: float,
    local_memory_bandwidth_per_die: float,
    keep_within: float = 1.20,
) -> CoarseTheory:
    """Calculate the coarse 1D/2D and dimension/dataflow lower bounds.

    ``fixed_round_overhead_s`` models the paper's ``o0`` term.  The runner
    supplies the assumed hop + arbitration + credit-return delay.  The
    delay-to-bytes threshold is consequently explicit and reproducible.

    For 1D, cutting dimension ``d`` communicates the other two factors:
    ``V1(d) = e * product(other dimensions)``.  This follows the updated
    document's M/N/K mapping (M -> W, N -> I, K -> output RS/AR).

    For 2D dataflow ``f``, its cut dimensions come from ``TP2D_CUTS``.  An
    ideal continuous allocation gives ``V2 = 2*e*stationary*sqrt(x*y/P)``.
    The actual mesh's axis counts, link contention and collective details are
    deferred to the fine V3 schedule evaluation.
    """
    dims = _dim_values(m, n, k)
    if min(dims.values()) <= 0 or mesh_size <= 0:
        raise ValueError("GEMM dimensions and mesh size must be positive")
    if min(peak_flops_per_die, d2d_bandwidth_bytes_per_s,
           local_memory_bandwidth_per_die, element_bytes) <= 0:
        raise ValueError("throughput and bandwidth assumptions must be positive")
    if keep_within < 1:
        raise ValueError("keep_within must be at least 1")

    sorted_sizes = sorted(dims.values())
    a, b, c = sorted_sizes
    # kappa = D2D bandwidth / peak compute, as defined by the design note.
    kappa = d2d_bandwidth_bytes_per_s / peak_flops_per_die
    p1 = 4.0 * kappa * c / element_bytes
    p2 = (2.0 * kappa / element_bytes) ** 2 * b * c
    p_cross = 4.0 * c / b

    # The paper's V* = 8(α0+o0)BW is a latency-dominated message-size
    # threshold.  Here α0 is collective startup and o0 is the supplied fixed
    # per-round network overhead.
    message_threshold = 8.0 * (startup_s + fixed_round_overhead_s) * d2d_bandwidth_bytes_per_s

    # Use the larger of the ideal compute and local-memory service bounds.
    # eta=1 here: the fine stage later accounts for tile efficiency.
    compute_floor = max(
        (2.0 * m * n * k) / (mesh_size * peak_flops_per_die),
        memory_bytes_total / (mesh_size * local_memory_bandwidth_per_die),
    )

    one_d_bytes: dict[str, float] = {}
    one_d_scores: dict[str, float] = {}
    for cut_dim in DIMENSIONS:
        other_product = 1
        for dim in DIMENSIONS:
            if dim != cut_dim:
                other_product *= dims[dim]
        volume = element_bytes * other_product
        one_d_bytes[cut_dim] = float(volume)
        one_d_scores[cut_dim] = max(
            compute_floor, volume / d2d_bandwidth_bytes_per_s
        )

    two_d_bytes: dict[str, float] = {}
    two_d_scores: dict[str, float] = {}
    for flow, (cut_x, cut_y) in TP2D_CUTS.items():
        stationary = next(dim for dim in DIMENSIONS if dim not in (cut_x, cut_y))
        # Idealized communication volume for proportional 2D partitioning.
        volume = (2.0 * element_bytes * dims[stationary]
                  * sqrt(dims[cut_x] * dims[cut_y] / mesh_size))
        two_d_bytes[flow] = volume
        two_d_scores[flow] = max(
            compute_floor, volume / d2d_bandwidth_bytes_per_s
        )

    all_scores = list(one_d_scores.values()) + list(two_d_scores.values())
    best = min(all_scores)
    cutoff = best * keep_within
    retained_1d = tuple(dim for dim in DIMENSIONS
                        if one_d_scores[dim] <= cutoff + 1e-18)
    retained_2d = tuple(flow for flow in TP2D_CUTS
                        if two_d_scores[flow] <= cutoff + 1e-18)

    # The paper's P1/P× and small-message tests are exposed as an interpretable
    # regime hint.  The 20% lower-bound rule decides retention, so a threshold
    # hint cannot force a candidate whose theoretical cost is far worse.
    min_1d = min(one_d_scores.values())
    provisional_1d = (
        mesh_size <= p1
        or mesh_size <= p_cross
        or min(one_d_bytes.values()) <= message_threshold
    )
    threshold_preference = "tp1d" if provisional_1d else "tp2d"
    # P2 is reported for diagnosing when 2D communication is expected to be
    # exposed; it does not remove a candidate by itself.
    _ = p2, min_1d

    return CoarseTheory(
        p1=p1,
        p2=p2,
        p_cross=p_cross,
        message_threshold_bytes=message_threshold,
        compute_floor_s=compute_floor,
        one_d_scores_s=one_d_scores,
        two_d_scores_s=two_d_scores,
        one_d_bytes=one_d_bytes,
        two_d_bytes=two_d_bytes,
        retained_one_d_dims=retained_1d,
        retained_two_d_flows=retained_2d,
        theoretical_best_s=best,
        threshold_preference=threshold_preference,
    )


def family_key(plan: object) -> tuple[str, str, int, str, str]:
    """Collapse tile/S/axis duplicates into one comparable strategy family."""
    sigma = str(getattr(plan, "sigma"))
    dataflow = getattr(plan, "dataflow", None)
    split_dim = str(getattr(plan, "split_dim", ""))
    mechanisms = tuple(getattr(plan, "mechanisms"))
    family_axis = (str(dataflow).lower() if sigma == "tp2d"
                   else split_dim.lower())
    mu_x = mechanisms[0] if mechanisms else ""
    mu_y = mechanisms[1] if len(mechanisms) > 1 else ""
    return sigma, family_axis, int(getattr(plan, "phi")), mu_x, mu_y


def family_key_from_row(row: dict[str, str]) -> tuple[str, str, int, str, str]:
    """Read a strategy-family key from the historical V3 Chinese CSV row."""
    sigma = (row.get("并行策略σ") or "").strip().lower()
    axis = ((row.get("数据流") or "").strip().lower() if sigma == "tp2d"
            else (row.get("TP1D切分维度") or "").strip().lower())
    if axis in ("", "-"):
        axis = ""
    phi_text = (row.get("映射Φ") or "0").strip()
    phi = int(float(phi_text)) if phi_text else 0
    mu_x = (row.get("机制μx") or "").strip().lower()
    mu_y = (row.get("机制μy") or "").strip().lower()
    if mu_y == "-":
        mu_y = ""
    return sigma, axis, phi, mu_x, mu_y


def family_label(key: tuple[str, str, int, str, str]) -> str:
    """Return a compact Chinese description suitable for CSV output."""
    sigma, axis, phi, mu_x, mu_y = key
    mechanism = mu_x if not mu_y else f"{mu_x}/{mu_y}"
    if sigma == "tp1d":
        return f"TP1D切{axis.upper()}·Φ{phi}·{mechanism}"
    if sigma == "tp2d":
        return f"TP2D-{axis.upper()}·Φ{phi}·{mechanism}"
    return f"{sigma}·Φ{phi}·{mechanism}"


def tp1d_updated_to_legacy_volume_ratio(m: int, n: int, k: int,
                                       split_dim: str) -> float:
    """Return updated-document TP1D bytes divided by the old V3 bytes.

    V3's original helper used M->MK and N->KN.  The updated note specifies
    M->AG(W)=KN, N->AG(I)=MK, and K->output RS/AR=MN.  K therefore retains its
    payload; M and N exchange the old tensor extents.  This ratio lets V4 reuse
    V3's topology-specific path/fixed-latency estimate while correcting the
    bandwidth-dependent part to match the updated mapping.
    """
    old_volume = {
        "m": m * k,
        "n": k * n,
        "k": m * n,
    }[split_dim]
    updated_volume = {
        "m": k * n,
        "n": m * k,
        "k": m * n,
    }[split_dim]
    return updated_volume / max(1, old_volume)

