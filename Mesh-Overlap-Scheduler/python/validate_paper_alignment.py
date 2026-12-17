"""Reproducible search-vs-exhaustive evidence, independent of historical CSVs."""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

try:
    from . import paper_scheduler as p
except ImportError:
    import paper_scheduler as p


def validate() -> dict:
    cases = []
    for shape, grid, bandwidth in (
        ((48, 3072, 192), (2, 3), 1e10),
        ((192, 384, 768), (2, 3), 1e12),
        ((72, 216, 432), (3, 3), 1e11),
        ((288, 576, 1152), (6, 6), 1e11),
        ((48, 96, 192), (2, 2), 1e9),
        ((48, 96, 192), (2, 2), 1e12),
    ):
        cases.append((p.Workload(*shape), p.Mesh(*grid, link_bw=bandwidth),
                      p.SearchOptions(max_slices=4, max_buffers=3)))
    for role in ("dispatch", "combine"):
        cases.append((p.Workload(48, 96, 192, experts=12, ep_role=role),
                      p.Mesh(2, 3), p.SearchOptions(max_slices=4, max_buffers=3)))
    base_w, base_mesh, base_options = cases[4]
    cases.append((base_w, base_mesh, replace(base_options, objective=p.Objective.THROUGHPUT)))
    cases.append((base_w, base_mesh, replace(base_options, objective=p.Objective.MEMORY,
                                            time_budget_s=100e-6)))
    records = []
    for w, mesh, options in cases:
        result = p.optimize(w, mesh, options=options)
        reference = p.exhaustive_search(w, mesh, options=options)
        agrees = math.isclose(result.best.objective, reference.best.objective,
                              rel_tol=1e-11, abs_tol=1e-18)
        if not agrees:
            raise AssertionError((w, mesh, result.best, reference.best))
        records.append({"workload": p.to_dict(w), "mesh": p.to_dict(mesh),
                        "options": p.to_dict(options), "agrees_with_exhaustive": agrees,
                        "selected": p.to_dict(result.best), "search_stats": p.to_dict(result.stats),
                        "exhaustive_stats": p.to_dict(reference.stats), "pruning_trace": p.to_dict(result.trace)})
    return {"provenance": "fresh analytical-model search, not hardware or simulator measurement",
            "case_count": len(records), "agreement_count": sum(r["agrees_with_exhaustive"] for r in records),
            "partitions_pruned": sum(r["search_stats"]["partitions_pruned"] for r in records),
            "structures_pruned": sum(r["search_stats"]["structures_pruned"] for r in records),
            "cases": records}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] /
                        "outputs" / "paper_alignment" / "validation.json")
    args = parser.parse_args()
    report = validate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, ensure_ascii=False))
    print(args.output)


if __name__ == "__main__":
    main()
