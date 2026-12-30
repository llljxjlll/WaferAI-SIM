#!/usr/bin/env python3
"""P1 frozen hardware profiles, resource preflight, and managed Program binding."""

import argparse
from collections import Counter
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROFILES = {"tx8": "p1_tx8_reference.json", "wafer": "p1_wafer_research.json"}
DEFAULT = "llm/test/default/hardware.json"
NUMA = "llm/test/sram/hardware_numa.json"
BOUNDED = "llm/test/program/p5_bounded_hardware.json"
CROSS_DIE = "llm/test/dte/hardware/v1_cross_die.json"
PORTS = "llm/src/die/port_config.cpp"
SRAM = "llm/src/memory/sram_region.cpp"
CLOCK = "llm/include/macros/macros.h:CYCLE"
GROUP = "llm/test/d2d_link/run_test_d2d_v5.py:V5-d grouped fixtures"
GEOMETRY_DIR = "exps/exp4/wafer_scale_pareto_pruning/"
GEOMETRY = GEOMETRY_DIR + "TX8-like-Die内最终扫描参数算法与验证.md §8.1"
PHY = GEOMETRY_DIR + "TX8-like-Die内完整最终建模.md §§3–11,16"
TX8_ANCHORS = GEOMETRY_DIR + "TX8核内7nm-mm2最终建模与物理布局.md §11.2"
APPROVAL = "P1-RESOURCE-001 rev2 ADMISSION.md"
P5_ORACLE = "llm/test/program/p5_endpoint_oracle.json"
UINT64_MAX = 2**64 - 1
PACKET_BYTES = 16
WIRE_BITS = 256
CYCLE_PS = 2000
SIDES = "NSWE"
OPPOSITE = dict(zip(SIDES, "SNEW"))
STEP = {"N": (0, 1), "S": (0, -1), "W": (-1, 0), "E": (1, 0)}
SOURCES = {
    DEFAULT: "a1155ca1906319a3e55cfa129882a935f844bfa8087b6af67056f50d886d808f",
    NUMA: "9584a497c622371adc058797a6998e706f98f7539f1373a0011aece19d9f69c0",
    BOUNDED: "1e86608335351f5ea80eb201929607d14eb3766770bc48c6cb602163db52b7c4",
    CROSS_DIE: "386c0612f4544595eb3fee64bcf90b5e2be40352d1077bfab7a6eb2e8eb1d14b",
}


class Rejected(ValueError):
    def __init__(self, resource_key, field_path, expected, actual, source, stage="preflight"):
        super().__init__(field_path)
        self.diagnostic = dict(stage=stage, resource_key=resource_key, field_path=field_path,
                               expected=expected, actual=actual, source=source)


def require(condition, *diagnostic):
    if not condition:
        raise Rejected(*diagnostic)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def parse(data):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "json", key, "single key", "duplicate key", "JSON input")
            result[key] = value
        return result

    return json.loads(data, object_pairs_hook=unique_object)


def frozen_config(profile):
    """Build the closed P1 schema from the exact approved source values."""
    originals = {}
    for path, expected in SOURCES.items():
        data = (ROOT / path).read_bytes()
        require(sha(data) == expected, "source", path, expected, sha(data), APPROVAL)
        originals[path] = parse(data)

    if profile == "tx8":
        reference = deepcopy(originals[DEFAULT])
        reference["x"] = originals[NUMA]["x"]
        reference["die"] = {"x": 1, "y": 1}
        reference["memory"]["sram"] = originals[NUMA]["memory"]["sram"]
        dte_fields = ("command_slots_per_channel", "pending_queue_depth")
        for field in dte_fields:
            reference["dte"][field] = originals[NUMA]["dte"][field]
        origin = {"/x": NUMA, "/die": APPROVAL, "/memory/sram": NUMA,
                  **{f"/dte/{field}": NUMA for field in dte_fields}}
        return reference, DEFAULT, origin

    reference = deepcopy(originals[BOUNDED])
    for port in reference["die_ports"]["overrides"]:
        port["link_group"] = 0
    origin = {"/x": NUMA, "/die": NUMA, "/noc": NUMA, "/dte": NUMA,
              "/operand": NUMA, "/memory": NUMA, "/memory_system": NUMA,
              "/gpu": NUMA, "/cores": NUMA, "/die_ports/edges": BOUNDED,
              "/die_ports/c2c": CROSS_DIE, "/die_ports/overrides": CROSS_DIE}
    return reference, BOUNDED, origin


def source_for(field, default, origins):
    if field.endswith("/link_group"):
        return GROUP
    for prefix, source in origins.items():
        if field == prefix or field.startswith(prefix + "/"):
            return source
    return default


def compare_config(expected, actual, default, origins, field=""):
    """Record provenance for every accepted loader value, including list members."""
    source = source_for(field, default, origins)
    require(type(actual) is type(expected), "hardware", field or "/",
            type(expected).__name__, type(actual).__name__, source)
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), "hardware", field or "/",
                sorted(expected), sorted(actual), source)
        children = expected.items()
    elif isinstance(expected, list):
        require(len(actual) == len(expected), "hardware", field,
                len(expected), len(actual), source)
        children = enumerate(expected)
    else:
        require(actual == expected, "hardware", field, expected, actual, source)
        return {field: {"value": actual, "source": source,
                        "source_field": field if source not in (APPROVAL, GROUP) else None}}

    leaves = {}
    for key, value in children:
        leaves.update(compare_config(value, actual[key], default, origins, f"{field}/{key}"))
    return leaves


def sram_regions(hardware):
    sram = hardware["memory"]["sram"]
    return {region["name"]: {**region,
            "interval_bytes": [region["base_bytes"], region["base_bytes"] + region["size_bytes"]],
            "allocation_alignment_bytes": sram["allocation_alignment_bytes"]}
            for region in sram["regions"]}


def address(hardware, actor_cores, request, *, before, after, alignment):
    region = request["region"]
    rank = request["actor_rank"]
    key = {name: request[name] for name in
           ("actor_rank", "region", "offset_bytes", "len_bytes", "access", "dep_id")}
    require(rank in actor_cores, key, "actor_rank", sorted(actor_cores), rank, APPROVAL)
    regions = sram_regions(hardware)
    require(region in regions, key, "region", sorted(regions), region, SRAM)
    item = regions[region]
    require(request["access"] in item["access"], key, "access",
            item["access"], request["access"], SRAM)
    offset, length = request["offset_bytes"], request["len_bytes"]
    require(all(type(number) is int and number >= 0 for number in (offset, length, before, after))
            and length > 0, key, "offset_bytes/len_bytes/guards",
            "unsigned byte counts and a nonempty payload", [offset, length, before, after], APPROVAL)
    base, limit = item["interval_bytes"]
    start = base + offset
    end = start + length
    envelope = [start - before, end + after]
    require(base <= envelope[0] < envelope[1] <= limit <= UINT64_MAX,
            key, "envelope_bytes", [base, limit], envelope, SRAM)
    require(type(alignment) is int and alignment > 0 and start % alignment == 0,
            key, "alignment_bytes", {"divisible_by": alignment}, {"start_bytes": start}, APPROVAL)
    return {**key, "core": actor_cores[rank], "address_unit": "byte",
            "allocation_alignment_bytes": item["allocation_alignment_bytes"],
            "request_alignment_bytes": alignment, "region_bytes": [base, limit],
            "envelope_bytes": envelope, "payload_bytes": [start, end],
            "guard_before_bytes": [envelope[0], start], "guard_after_bytes": [end, envelope[1]],
            "guard_bytes_planned": [before, after], "guard_bytes_observed": None}


def tile_for(side, index, width, height):
    return {"N": (height-1)*width + index, "S": index,
            "W": index*width, "E": index*width + width-1}[side]


def topology(hardware):
    width, height = hardware["x"], hardware.get("y", hardware["x"])
    die_x, die_y = hardware["die"]["x"], hardware["die"]["y"]
    per_die = width * height
    sizes = dict(zip(SIDES, (width, width, height, height)))
    die_ports = hardware.get("die_ports")
    edges = die_ports["edges"] if die_ports else {"W": {"role": "host"}}
    overrides = {}
    for index, spec in enumerate((die_ports or {}).get("overrides", [])):
        side, slot = spec["side"], spec["idx"]
        key = side, slot
        require(side in sizes and 0 <= slot < sizes[side] and key not in overrides,
                "ports", f"/die_ports/overrides/{index}", "valid unique edge slot", spec, PORTS)
        overrides[key] = spec

    template = {}
    for side in SIDES:
        for slot in range(sizes[side]):
            spec = overrides.get((side, slot), edges.get(side))
            if spec is None:
                continue
            require(spec.get("dir", side) == side, "ports", f"{side}/{slot}/dir",
                    side, spec.get("dir"), PORTS)
            template[side, slot] = {"side": side, "slot": slot, "role": spec["role"],
                                    "port_id": len(template) if die_ports else None,
                                    "local_tile": tile_for(side, slot, width, height),
                                    "link_group": spec.get("link_group"), "clock_domain": "simulator"}

    die_count = die_x * die_y
    memories = hardware.get("memory_system", {})
    ports, links, host_routes = {}, [], {}
    lane = 0
    for die in range(die_count):
        occupied = {}
        attached = []
        for key, port in template.items():
            global_tile = die * per_die + port["local_tile"]
            endpoint = {**port, "die": die, "global_tile": global_tile}
            require(global_tile not in occupied, "ports", f"dies/{die}/tile/{global_tile}",
                    "exclusive edge tile", [occupied.get(global_tile), endpoint], PORTS)
            if port["role"] == "host":
                endpoint["host_lane"] = lane
                lane += 1
                attached.append(endpoint)
            occupied[global_tile] = endpoint
            ports[(die, *key)] = endpoint

        require(attached, "host", f"dies/{die}/host", "at least one host lane", [], PORTS)
        for tile in range(per_die):
            def distance(port):
                at = port["local_tile"]
                return abs(tile % width - at % width) + abs(tile // width - at // width)
            host_routes[die * per_die + tile] = min(attached, key=distance)["host_lane"]

        for stack in memories.get("hbm_stacks", []):
            if stack["compute_die_id"] != die:
                continue
            side, start = stack["side"], stack["start_idx"]
            stop = start + stack["phy_span_tiles"]
            require(side in sizes and 0 <= start < stop <= sizes[side], "hbm",
                    f"hbm_stacks/{stack['stack_id']}/tile_interval",
                    sizes.get(side), [start, stop], PORTS)
            for slot in range(start, stop):
                global_tile = die * per_die + tile_for(side, slot, width, height)
                endpoint = {"role": "mem", "stack_id": stack["stack_id"], "slot": slot,
                            "slot_interval": [start, stop], "side": side, "die": die,
                            "global_tile": global_tile, "clock_domain": "simulator"}
                require(global_tile not in occupied, "hbm", f"dies/{die}/tile/{global_tile}",
                        "exclusive edge tile", [occupied.get(global_tile), endpoint], PORTS)
                occupied[global_tile] = endpoint
                ports[die, side, slot] = endpoint

    for (die, side, slot), port in ports.items():
        if port["role"] != "c2c":
            continue
        dx, dy = STEP[side]
        x, y = die % die_x + dx, die // die_x + dy
        if not (0 <= x < die_x and 0 <= y < die_y):
            continue
        remote = y * die_x + x
        peer = ports.get((remote, OPPOSITE[side], slot))
        require(peer is not None and peer["role"] == "c2c" and
                peer["link_group"] == port["link_group"], "d2d_pair",
                f"dies/{die}/{side}/{slot}", {"die": remote, "side": OPPOSITE[side],
                "slot": slot, "role": "c2c", "link_group": port["link_group"]}, peer, PORTS)
        phy = "phy:" + "-".join(str(value) for value in sorted((die, remote)))
        links.append({"id": f"{die}:{port['port_id']}->{remote}:{peer['port_id']}",
                      "source_endpoint": port, "destination_endpoint": peer,
                      "reverse_id": f"{remote}:{peer['port_id']}->{die}:{port['port_id']}",
                      "group": f"group:{die}->{remote}:{port['link_group']}",
                      "directional_phy": f"{phy}:{die}->{remote}",
                      "bidirectional_phy": phy, "cut": f"cut:{die}->{remote}",
                      "clock_domain": "simulator",
                      "research_phy_clock_domain": "d2d"})
    return {"mesh_per_die": [width, height], "die_mesh": [die_x, die_y],
            "ports": list(ports.values()), "host_lane_for_core": host_routes,
            "directed_edges": links, "core_count": per_die * die_count}


def memory_resources(hardware):
    memory = hardware.get("memory_system")
    if memory is None:
        return {"topology": "legacy_private", "source": "llm/src/utils/config_utils.cpp"}
    stacks = []
    for stack in memory["hbm_stacks"]:
        profile = memory["profiles"][stack["profile"]]
        raw = profile["stack_bus_width_bits"] * profile["data_rate_gbps_per_pin"] / 8
        cap = stack["bandwidth_cap_GBps"]
        require(0 < cap <= raw, "hbm", f"hbm_stacks/{stack['stack_id']}/bandwidth_cap_GBps",
                {"positive_at_most": raw}, cap, PORTS)
        stacks.append({**stack, "raw_GBps": raw, "effective_cap_GBps": cap, "profile_values": profile,
                       "source": BOUNDED, "modeled_timing": "behavioral in simulator domain"})
    policy = memory["address_policy"]
    ranges = [{**item, "interval_bytes": [item["base"], item["base"] + item["size_bytes"]]}
              for item in policy["home_ranges"]]
    return {"topology": memory["topology"], "address_unit": "byte",
            "address_policy": {**policy, "home_ranges": ranges}, "stacks": stacks}


def geometry(profile, layout):
    """Research shoreline model in integer nm. Unknown Host/keep-out fail closed."""
    if profile == "tx8":
        return {"physical_qualification": "unknown", "floorplan": None,
                "host_phy": None, "d2d_phy": None, "research_anchors_only": {
                "sram_bytes_per_core": 3 * 1024**2, "dte_channels": 2,
                "sram_effective_GBps": 256, "target_clock_GHz": 1,
                "source": TX8_ANCHORS}}
    limits = dict(zip(SIDES, (9148680, 9148680, 7387070, 7387070)))
    phy_endpoints = {(edge["source_endpoint"]["die"], edge["source_endpoint"]["side"],
                      edge["bidirectional_phy"]) for edge in layout["directed_edges"]}
    demand = Counter((die, side) for die, side, _ in phy_endpoints)
    hbm = Counter((port["die"], port["side"], port["stack_id"])
                  for port in layout["ports"] if port["role"] == "mem")
    sides = []
    for die in range(layout["die_mesh"][0] * layout["die_mesh"][1]):
        for side in SIDES:
            count = sum(1 for d, s, _ in hbm if (d, s) == (die, side))
            modules = demand[die, side]
            occupied = count * 8500000 + max(0, count - 1) * 150000 + modules * 550000
            limit = limits[side]
            require(occupied < limit, "shoreline", f"dies/{die}/{side}/shoreline_nm",
                    {"strictly_below": limit}, occupied, GEOMETRY)
            sides.append({"die": die, "side": side, "gross_length_nm": limit,
                          "hbm_stacks": count, "d2d_modules": modules,
                          "known_demand_nm": occupied, "gross_remainder_nm": limit - occupied,
                          "qualified_usable_length_nm": None})
    return {"model_version": "compact-shoreline-v1", "physical_qualification": "unknown",
            "host_phy": None, "keep_out_qualification": None, "package_losses": None,
            "source": GEOMETRY, "phy_source": PHY, "sides": sides,
            "parameters": {"hbm_stack_nm": 8500000, "hbm_gap_nm": 150000,
                           "d2d_module_nm": 550000, "other_io_reserve_model_percent": 20,
                           "bump_pitch_nm": 55000},
            "long_edge_sensitivity": {"hbm_plus_d2d_nm": 8500000 + 550000,
                                      "gross_remainder_nm": limits["N"] - 8500000 - 550000},
            "peaks_research_only": {
                "d2d_lanes_per_module": 64, "gt_per_lane": 64, "bits_per_transfer_assumed": 1,
                "d2d_raw_GBps_per_direction": 64 * 64 / 8, "noc_port_GBps": 192,
                "d2d_one_port_visible_GBps": min(64 * 64 / 8, 192),
                "hbm3_width_bits": 1024, "hbm3_rate_gbps_per_pin": 6.4,
                "hbm3_raw_GBps": 1024 * 6.4 / 8, "hbm3_sustained_target_GBps": 1024 * 6.4 / 8 * .9,
                "hbm3_three_port_visible_GBps": min(1024 * 6.4 / 8 * .9, 3 * 192)}}


def time_model(layout):
    domains = {"simulator": {"period_ps": CYCLE_PS, "source": CLOCK,
                             "systemc_tick_resolution_ps_observed": None,
                             "epoch_ps": 0, "sync_id": "systemc-single-domain"}}
    if layout["directed_edges"]:
        domains["d2d"] = {"period_ps": 1000, "source": APPROVAL,
                          "epoch_ps": 1000, "sync_id": "integer-ps-fixture",
                          "runtime_mapping": "unavailable; fixture only"}

    single = {"simulator": {**domains["simulator"], "tick_period_ps": 1}}
    paired = {"a": {"period_ps": 2000, "tick_period_ps": 2000, "epoch_ps": 0,
                    "sync_id": "integer-ps-fixture"},
              "b": {"period_ps": 1000, "tick_period_ps": 1000, "epoch_ps": 1000,
                    "sync_id": "integer-ps-fixture"}}
    return {"clock_domains": domains, "fixture_domains": {"single": single, "paired": paired},
            "source": APPROVAL, "d2d_timing_owner": "D2DLinkUnit in simulator clock domain",
            "link_latency_scope": "abstract simulator link stage",
            "serdes": {"status": "unknown", "physical_owner": "PHY adapter", "added_to_runtime": False},
            "cdc": {"status": "unknown", "physical_owner": "PHY adapter", "added_to_runtime": False}}


def require_domain(domains, name):
    period = domains.get(name, {}).get("period_ps")
    require(type(period) is int and period > 0, "clock", f"clock_domains/{name}/period_ps",
            "positive integer ps", period, APPROVAL)
    return domains[name]


def time_delta(domains, left, right):
    a = require_domain(domains, left["domain"])
    b = require_domain(domains, right["domain"])
    if left["domain"] != right["domain"]:
        require(bool(a.get("sync_id")) and a.get("sync_id") == b.get("sync_id"),
                "clock", "clock_domains/sync_id", "common sync_id for absolute comparison",
                [a.get("sync_id"), b.get("sync_id")], APPROVAL)
    a_ps = a["epoch_ps"] + left["raw_tick"] * a["tick_period_ps"]
    b_ps = b["epoch_ps"] + right["raw_tick"] * b["tick_period_ps"]
    target_cycle = -(-(b_ps - a["epoch_ps"]) // a["period_ps"])
    aligned = a["epoch_ps"] + target_cycle * a["period_ps"]
    return {"left": {**left, **a, "time_ps": a_ps}, "right": {**right, **b, "time_ps": b_ps},
            "delta_ps": b_ps - a_ps, "aligned_to_left_domain_ps": aligned,
            "rounding": "ceil to left domain cycle boundary", "residual_ps": aligned - b_ps}


def stamp(domain, tick):
    return {"domain": domain, "raw_tick": tick}


def time_summary(model, layout):
    domains = model["clock_domains"]
    require_domain(domains, "simulator")
    for edge in layout["directed_edges"]:
        require_domain(domains, edge["clock_domain"])
        require_domain(domains, edge["research_phy_clock_domain"])
    single, paired = (model["fixture_domains"][name] for name in ("single", "paired"))
    return {**model, "fixture_evidence": {
        "single_domain": time_delta(single, stamp("simulator", 2000), stamp("simulator", 6000)),
        "two_domains_equal": time_delta(paired, stamp("a", 3), stamp("b", 5)),
        "two_domains_rounded": time_delta(paired, stamp("a", 0), stamp("b", 2))}}


def rate(value):
    return Fraction(value["num"], value["den"])


def rate_value(value):
    return {"num": value.numerator, "den": value.denominator}


def link_service(hardware):
    cfg = hardware.get("die_ports", {}).get("c2c")
    if cfg is None:
        return None
    port_rate, link_rate = rate(cfg["port_rate"]), rate(cfg["link_rate"])
    for name, value in (("port_rate", port_rate), ("link_rate", link_rate)):
        require(0 < value <= 1, "d2d", f"die_ports/c2c/{name}", "0 < rate <= 1 packet/cycle",
                rate_value(value), PORTS)
    nominal = min(port_rate, link_rate)
    rtt = 2 * max(1, cfg["link_latency"]) + 2
    window = -(-(rtt * link_rate.numerator) // link_rate.denominator)
    require(cfg["link_inflight_depth"] >= window, "d2d", "die_ports/c2c/link_inflight_depth",
            {"minimum_packet_slots": window}, cfg["link_inflight_depth"], PORTS)
    return {"cycle_period_ps": CYCLE_PS, "wire_bits_per_packet": WIRE_BITS,
            "payload_bytes_per_data_packet": PACKET_BYTES,
            "credit_unit": "one freed packet slot (DATA or CTRL independently)",
            "credit_interface": "toggle events in bounded SAF; ready backs the link pipeline",
            "conservative_credit_rtt_cycles": rtt, "inflight_bdp_lower_bound_slots": window,
            "per_link_peak_packets_per_cycle": rate_value(nominal),
            "per_link_wire_peak_Gbps_equivalent": float(nominal * WIRE_BITS * 1000 / CYCLE_PS),
            "per_link_payload_peak_GBps_equivalent": float(nominal * PACKET_BYTES * 1000 / CYCLE_PS),
            "per_dir_group_data_grants_per_cycle": 1, "source": PORTS,
            "link_capacity_packet_slots": {
                item: cfg[item] for item in ("saf_buffer_depth", "link_inflight_depth",
                                             "rx_buffer_depth", "ctrl_buffer_depth")}}


def budget_model(hardware, layout):
    resources = {}

    def add(name, owner, unit, limit, source):
        row = {"physical_id": owner, "unit": unit, "limit": limit, "source": source}
        require(name not in resources or resources[name] == row, name, "resources/alias",
                resources.get(name), row, APPROVAL)
        resources[name] = row

    if not layout["directed_edges"]:
        for host in (p for p in layout["ports"] if p["role"] == "host"):
            lane = host["host_lane"]
            name = f"cut:host-lane-{lane}"
            add(name, name, "configured_payload_units_per_cycle",
                hardware["noc"]["noc_payload_per_cycle"], APPROVAL)
    else:
        group_slots = hardware["die_ports"]["c2c"]["saf_buffer_depth"]
        nominal = link_service(hardware)["per_link_peak_packets_per_cycle"]
        for edge in layout["directed_edges"]:
            group = edge["group"]
            add(group, group, "SAF_packet_slots", group_slots, PORTS)
            add(group + ":grant", group + ":grant", "DATA_packet_grants_per_cycle", 1, PORTS)

            # These are separate constraint dimensions. The PHY rows are
            # research accounting conventions for the declared shared module.
            phy = edge["directional_phy"]
            add(phy, phy, "DATA_packet_equivalents_per_cycle", nominal, APPROVAL)
            phy = edge["bidirectional_phy"]
            add(phy, phy, "DATA_packet_equivalents_per_cycle", 2, APPROVAL)
            cut = edge["cut"]
            add(cut, cut, "DATA_packets_per_cycle", 1, APPROVAL)
    return resources


def budget(resources, members):
    """Deduplicate declarations by physical ID. Sum each actual traversal."""
    canonical = {}
    for row in resources.values():
        key = row["physical_id"]
        require(key not in canonical or canonical[key] == row, key, "resources/alias",
                canonical.get(key), row, APPROVAL)
        canonical[key] = row
    used = Counter()
    charged = {name: [] for name in canonical}
    for member in members:
        for name in member["path"]:
            require(name in resources, member["id"], "members/path", "known resource", name, APPROVAL)
            row = resources[name]
            key = row["physical_id"]
            amount = member["amount"]
            value = rate(amount) if isinstance(amount, dict) else Fraction(amount)
            require(row["unit"] == member["unit"] and value > 0, member["id"],
                    "members/unit_or_amount", row["unit"], [member["unit"], amount], APPROVAL)
            used[key] += value
            charged[key].append({"member": member["id"], "resource": name, "amount": amount})
    for key, row in canonical.items():
        limit = row["limit"]
        limit = rate(limit) if isinstance(limit, dict) else limit
        require(used[key] <= limit, key, f"resources/{key}/limit", row,
                {"used": rate_value(used[key]), "traversals": charged[key]}, row["source"])
    return {"capacity": canonical, "used": {name: rate_value(used[name]) for name in canonical}}


def usage_scenarios(profile):
    if profile == "tx8":
        unit = "configured_payload_units_per_cycle"
        return [dict(id="host-a", unit=unit, amount=1, path=["cut:host-lane-0"] * 2),
                dict(id="host-b", unit=unit, amount=2, path=["cut:host-lane-0"])]
    forward, backward = "group:0->1:0", "group:1->0:0"
    half = {"num": 1, "den": 2}
    return [dict(id="0:6->1:4", unit="SAF_packet_slots", amount=32, path=[forward]),
            dict(id="0:7->1:5", unit="SAF_packet_slots", amount=32, path=[forward]),
            dict(id="1:4->0:6", unit="SAF_packet_slots", amount=32, path=[backward]),
            dict(id="double-cut-traversal", unit="DATA_packets_per_cycle", amount=half,
                 path=["cut:0->1", "cut:0->1"]),
            dict(id="direction-a", unit="DATA_packet_equivalents_per_cycle", amount=1,
                 path=["phy:0-1:0->1", "phy:0-1"]),
            dict(id="direction-b", unit="DATA_packet_equivalents_per_cycle", amount=1,
                 path=["phy:0-1:1->0", "phy:0-1"])]


def sample_addresses(hardware, profile):
    local = address(hardware, {0: 0, 1: 1},
                    dict(actor_rank=0, region="double_a", offset_bytes=64, len_bytes=128,
                         access="dte", dep_id="p1-aligned-address-witness"),
                    before=64, after=64, alignment=64)
    checks = [local]
    if profile == "wafer":
        name = "cross_die_sram_sync_128"
        source = parse((ROOT / P5_ORACLE).read_bytes())[name]
        offset = source["destination_offset_bytes"]
        length = source["recv_length_bytes"]
        after = source["destination_region_size_bytes"] - (offset + length)
        checks.append(address(hardware, {0: source["source_core"], 1: source["destination_core"]},
                              dict(actor_rank=1, region="comm", offset_bytes=offset,
                                   len_bytes=length, access="noc_rx", dep_id=name),
                              before=offset, after=after, alignment=1))
    return checks


def dte_profile_compatibility(hardware, simulation):
    """Check hardware and simulation together for the admitted --program dataflow path."""
    hardware_dte = hardware["dte"]
    dte = simulation["dte"]
    parallel = simulation["noc"]["send_recv_parallel"]
    source = "llm/src/utils/config_utils.cpp:423-453"

    if dte["async"]:
        for field, expected, actual in (
                ("simulation.dte.use_beha_dte", True, dte["use_beha_dte"]),
                ("simulation.dte.streaming", False, dte["streaming"]),
                ("simulation.noc.send_recv_parallel", False, parallel)):
            require(actual is expected, "dte", field, expected, actual, source)
    result = {"source": source, "execution_mode": "dataflow Program",
              "fine_grained_resources": dte["fine_grained_resources"],
              "async": dte["async"], "streaming": dte["streaming"],
              "behavioral_dte": dte["use_beha_dte"],
              "send_recv_parallel": parallel}
    if dte["fine_grained_resources"]:
        require(dte["async"], "dte", "simulation.dte.async", True, dte["async"], source)
        slots = hardware_dte["command_slots_per_channel"]
        pending = hardware_dte["pending_queue_depth"]
        require(slots == 2, "dte", "hardware.dte.command_slots_per_channel", 2, slots, source)
        require(pending > 0, "dte", "hardware.dte.pending_queue_depth",
                "positive", pending, source)
        channels = hardware["cores"][0]["dte_channel_count"]
        result.update({"channels_per_core": channels, "active_slots_per_core": channels * slots,
                       "pending_descriptors_per_core": pending,
                       "accepted_descriptors_per_core": channels * slots + pending})
    return result


def normalize(profile, config_hash, hardware, provenance):
    simulation_data = (ROOT / SIMULATION).read_bytes()
    dte_compatibility = dte_profile_compatibility(hardware, parse(simulation_data))
    layout = topology(hardware)
    clocks = time_model(layout)
    model = budget_model(hardware, layout)
    members = usage_scenarios(profile)
    memory = hardware["memory"]
    return {"schema_version": 1, "profile": profile, "config_sha256": config_hash,
            "loader": {"entry": "npusim --program --hardware-config",
                       "source": "llm/src/utils/config_utils.cpp:ParseHardwareConfig",
                       "state": "profile-schema-checked; runtime binding requires managed run",
                       "fields": provenance, "simulation_path": SIMULATION,
                       "simulation_sha256": sha(simulation_data),
                       "dte_profile_compatibility": dte_compatibility,
                       "caveat": "declared fields consumed by loader/config paths; no full runtime readback"},
            "physical_qualification": "unknown", "layout": layout,
            "program_mapping": {"actor_rank_to_core": {0: 0, 1: 1}, "die": 0,
                                "local_dag": "FP16 LOCAL_REDUCE with FP32 accrual; SRAM P2P then WAIT",
                                "frontend_gap": "grouped bounded SAF unavailable in frontend load_fabric"},
            "sram": {"per_core_capacity_bytes": memory["sram"]["capacity_bytes"],
                     "regions": sram_regions(hardware), "address_unit": "byte",
                     "access_fixture_cases": sample_addresses(hardware, profile)},
            "external_memory": memory_resources(hardware),
            "time": time_summary(clocks, layout), "links": link_service(hardware),
            "noc_configured": {"units_per_cycle": hardware["noc"]["noc_payload_per_cycle"],
                               "operand_core_credit_configured": hardware["operand"]["core_credit"],
                               "cycle_period_ps": CYCLE_PS,
                               "payload_bytes_per_unit_for_p2p_estimate": PACKET_BYTES,
                               "configured_payload_GBps_equivalent":
                                   hardware["noc"]["noc_payload_per_cycle"] * PACKET_BYTES * 1000 / CYCLE_PS,
                               "source": "llm/src/utils/msg_utils.cpp",
                               "qualification": "configured conversion; no measured cut throughput"},
            "geometry": geometry(profile, layout),
            "budget": {**budget(model, members), "fixture_demand": members,
                       "scope": "preflight accounting and capacity, not measured throughput",
                       "d2d_independent_directions": sorted({e["group"] for e in layout["directed_edges"]}),
                       "d2d_shared_both_directions": sorted({e["bidirectional_phy"]
                                                           for e in layout["directed_edges"]})}}


def expect_rejection(name, operation, resource, field):
    try:
        operation()
    except Rejected as exc:
        diagnostic = exc.diagnostic
        if diagnostic["resource_key"] == resource and diagnostic["field_path"] == field:
            return {"mutation": name, "diagnostic": diagnostic}
        raise ValueError(f"unexpected rejection for {name}: {diagnostic}") from exc
    raise ValueError(f"mutation accepted: {name}")


def exercise(case, profile, hardware, result):
    layout = result["layout"]
    resources = budget_model(hardware, layout)
    members = usage_scenarios(profile)
    if case == "address":
        req = dict(actor_rank=0, region="double_a", offset_bytes=1984, len_bytes=64,
                   access="dte", dep_id="bounds-fixture")
        overflow = expect_rejection("guard-after-overrun", lambda: address(
            hardware, {0: 0}, req, before=64, after=64, alignment=64), req, "envelope_bytes")
        odd = {**req, "offset_bytes": 65, "dep_id": "alignment-fixture"}
        return [overflow, expect_rejection("unaligned-payload", lambda: address(
            hardware, {0: 0}, odd, before=64, after=64, alignment=64), odd, "alignment_bytes")]
    if case == "edge":
        invalid = deepcopy(hardware)
        if profile == "tx8":
            invalid["die_ports"] = {"edges": {"W": {"role": "host"}, "S": {"role": "host"}}}
            return [expect_rejection("legacy-host-corner-overlap", lambda: topology(invalid),
                                     "ports", "dies/0/tile/0")]
        invalid["die_ports"]["overrides"][-1]["idx"] = 1
        paired = expect_rejection("missing-mirror", lambda: topology(invalid),
                                  "d2d_pair", "dies/0/E/3")
        invalid_overlap = deepcopy(hardware)
        invalid_overlap["memory_system"]["hbm_stacks"][0]["start_idx"] = 0
        overlap = expect_rejection("hbm-c2c-corner-overlap", lambda: topology(invalid_overlap),
                                   "hbm", "dies/0/tile/12")
        invalid_group = deepcopy(hardware)
        invalid_group["die_ports"]["overrides"][-1]["link_group"] = 1
        mirror_group = expect_rejection("mismatched-group", lambda: topology(invalid_group),
                                        "d2d_pair", "dies/0/E/3")
        return [paired, overlap, mirror_group]
    if case == "clock":
        model = time_model(layout)
        missing = "d2d" if profile == "wafer" else "simulator"
        del model["clock_domains"][missing]["period_ps"]
        missing_result = expect_rejection("missing-domain-period", lambda: time_summary(model, layout),
                                          "clock", f"clock_domains/{missing}/period_ps")
        paired = model["fixture_domains"]["paired"]
        del paired["b"]["sync_id"]
        unsynced = expect_rejection("missing-sync", lambda: time_delta(
            paired, stamp("a", 3), stamp("b", 5)), "clock", "clock_domains/sync_id")
        unsynced["same_domain_still_valid"] = time_delta(paired, stamp("b", 2), stamp("b", 5))
        return [missing_result, unsynced]
    if case == "overbudget":
        member = members[1]
        member["amount"] += 1
        name = member["path"][0]
        rejected = [expect_rejection("members-over-limit", lambda: budget(resources, members),
                                     name, f"resources/{name}/limit")]
        if profile == "wafer":
            cut = "cut:0->1"
            wander = {"id": "repeated-cut", "unit": "DATA_packets_per_cycle",
                      "amount": 1, "path": [cut, cut]}
            rejected.append(expect_rejection("repeat-crossing-charged-twice",
                                              lambda: budget(resources, [wander]), cut,
                                              f"resources/{cut}/limit"))
        return rejected

    baseline = budget(resources, members)
    for name, row in list(resources.items()):
        resources[name + ":alias"] = row
    alternate = [{**m, "path": [name + ":alias" for name in m["path"]]} for m in members]
    aliased = budget(resources, alternate)
    require(baseline == aliased, "alias", "resources/capacity_and_usage",
            baseline, aliased, APPROVAL)
    return {"alias_count": len(resources) // 2, "baseline": baseline,
            "aliased": aliased, "equal": True}


SIMULATION = "llm/test/sram/simulation.json"
MAPPING = "llm/test/default/mapping.spec"
PROBE_SOURCE = "llm/src/isa/p5_memory_probe.cpp:VerifyAfterSimulation"
CROSS_SCENARIO = "cross_die_sram_sync_128"


def check_digest(path, expected):
    data = path.read_bytes()
    require(sha(data) == expected, "binding", str(path), expected, sha(data), APPROVAL)
    return data


def common_probe_resources(hardware, probe):
    """Check the common probe's actual byte layout and actor binding pre-launch."""
    ranks = {0: 0, 1: 1}
    verifications = probe["verifications"]
    expected_keys = {(0, "double_a"), (1, "double_a")}
    actual_keys = [(item["core"], item["region"]) for item in verifications]
    require(len(actual_keys) == 2 and set(actual_keys) == expected_keys, "binding",
            "probe/verifications", sorted(expected_keys), actual_keys, APPROVAL)
    checks = []
    for item in verifications:
        offset, length = item["payload_offset_bytes"], item["payload_length_bytes"]
        region, size = item["region"], item["region_size_bytes"]
        actual_size = sram_regions(hardware)[region]["size_bytes"]
        require(size == actual_size and item["verify_all_bytes_outside_payload"] is True,
                "binding", "probe/full_region", actual_size, item, APPROVAL)
        after = size - offset - length
        require(offset > 0 and after > 0, "binding", "probe/guard_bytes",
                "two positive guard lengths", [offset, after], APPROVAL)
        request = dict(actor_rank=item["core"], region=region, offset_bytes=offset,
                       len_bytes=length, access="compute", dep_id=probe["scenario"])
        checks.append(address(hardware, ranks, request, before=offset, after=after, alignment=2))
    for item in probe["initializations"]:
        region = item["region"]
        require(region in ("comm", "double_b"), "binding", "probe/initializations/region",
                ["comm", "double_b"], region, APPROVAL)
        offset, length = item["offset_bytes"], item["length_bytes"]
        actual_size = sram_regions(hardware)[region]["size_bytes"]
        require(item["region_size_bytes"] == actual_size, "binding",
                "probe/initializations/region_size_bytes", actual_size, item["region_size_bytes"], APPROVAL)
        request = dict(actor_rank=item["core"], region=region, offset_bytes=offset,
                       len_bytes=length, access="noc_rx" if region == "comm" else "dte",
                       dep_id=probe["scenario"])
        checks.append(address(hardware, ranks, request, before=offset,
                              after=actual_size - offset - length, alignment=2))
    return checks


def observed_guards(probe, output, hardware, cross):
    """Infer guard bytes only from a complete positive C++ verification row."""
    if cross:
        entries = [probe["destination"]]
        pattern = r"^\[P5 MEMORY PROBE\] (.*)$"
    else:
        entries = probe["verifications"]
        pattern = r"^\[P6 MEMORY PROBE\] (.*)$"
    rows = [dict(token.split("=", 1) for token in line.split())
            for line in re.findall(pattern, output, re.MULTILINE)]
    keys = [(entry["core"], entry["region"]) for entry in entries]
    require(bool(entries) and len(rows) == len(entries) and len(set(keys)) == len(entries),
            "binding", "probe/results", keys, rows, PROBE_SOURCE, "postflight")
    guards = []
    for entry in entries:
        core, region = entry["core"], entry["region"]
        expected_checksum = (probe["expected_payload_checksum"] if cross else entry["expected_checksum"])
        offset, length = entry["payload_offset_bytes"], entry["payload_length_bytes"]
        if cross:
            row = rows[0]
            checksum = row.get("destination_checksum")
            require(row.get("expected_checksum") == str(expected_checksum)
                    and row.get("source_initialized") == "1" and row.get("payload_bytes") == str(length),
                    "binding", "p5_probe/source_and_payload", [expected_checksum, length], row,
                    PROBE_SOURCE, "postflight")
        else:
            hits = [row for row in rows if (row.get("core"), row.get("region")) == (str(core), region)]
            require(len(hits) == 1, "binding", "p6_probe/verification", [core, region],
                    hits, PROBE_SOURCE, "postflight")
            row = hits[0]
            checksum = row.get("checksum")
        require(row.get("payload_match") == row.get("sentinels_intact") == "1"
                and row.get("scenario") == probe["scenario"] and checksum == str(expected_checksum),
                "binding", f"guard/{core}/{region}", "complete matching payload and sentinels", row,
                PROBE_SOURCE, "postflight")
        region_size = entry["region_size_bytes"]
        require(entry["verify_all_bytes_outside_payload"] is True and
                region_size == sram_regions(hardware)[region]["size_bytes"] and
                0 < offset < offset + length < region_size, "binding",
                f"guard/{core}/{region}/region_size", "full declared region and two nonempty guards",
                entry, PROBE_SOURCE, "postflight")
        guards.append({"core": core, "region": region, "payload_length_bytes": length,
                       "guard_bytes_observed": [offset, region_size - offset - length],
                       "source": PROBE_SOURCE, "method": "inferred from complete successful all-region check",
                       "raw_marker_fields": row})
    return guards


def run_command(argv, file, timeout):
    with file.open("xb") as output:
        try:
            return subprocess.run(argv, stdout=output, stderr=subprocess.STDOUT, timeout=timeout,
                                  check=False).returncode
        except subprocess.TimeoutExpired:
            return 124


def managed_binding(args, data, hardware, result):
    work = Path.cwd().resolve()
    managed_run = os.environ.get("WAFERCTL_RUN_DIR")
    require(managed_run and work == Path(managed_run).resolve() / "work"
            and os.environ.get("WAFERCTL_SOURCE_ROOT") == str(ROOT)
            and os.environ.get("WAFERCTL_STRICT_UTC") == "1",
            "binding", "managed_run", "strict managed role run work directory",
            str(work), APPROVAL)
    inputs = work / "resource-inputs"
    inputs.mkdir()
    hardware_path = inputs / PROFILES[args.profile]
    hardware_path.write_bytes(data)
    sim_path, mapping_path = ROOT / SIMULATION, ROOT / MAPPING
    executable = Path(os.environ["WAFERCTL_NPUSIM"])
    cross = args.bind_cross_die
    receipt = {"schema_version": 1, "config_sha256": result["config_sha256"],
               "profile": args.profile, "cwd": str(work), "inputs": {},
               "fixture_argv": None, "fixture_exit": None,
               "argv": None, "npusim_exit": None, "missing": []}
    npup = inputs / "program.npup"
    probe_path = inputs / "probe.json"
    try:
        if cross:
            import run_p5_endpoint_program as p5

            p5_case = parse((ROOT / P5_ORACLE).read_bytes())[CROSS_SCENARIO]
            fixture = Path(os.environ["WAFERCTL_PROGRAM_FIXTURE"])
            fixture_argv = [str(fixture), str(npup), p5_case["option"]]
            receipt["fixture_argv"] = fixture_argv
            receipt["inputs"]["fixture"] = {"path": str(fixture), "sha256": sha(fixture.read_bytes())}
            fixture_exit = run_command(fixture_argv, work / "resource-fixture.log", 30)
            receipt["fixture_exit"] = fixture_exit
            require(fixture_exit == 0 and npup.is_file(), "binding", "fixture",
                    "successful frozen P5 NPUP", fixture_exit, P5_ORACLE)
            manifest = p5.parse_manifest((work / "resource-fixture.log").read_text())
            p5.verify_manifest(CROSS_SCENARIO, p5_case, manifest)
            probe_path, _ = p5.write_memory_probe(inputs, CROSS_SCENARIO, p5_case)
        else:
            npup.write_bytes(check_digest(args.bind_npup, args.bind_npup_sha256))
            probe_path.write_bytes(check_digest(args.bind_probe, args.bind_probe_sha256))
        probe = parse(probe_path.read_bytes())
        receipt["resource_checks"] = (result["sram"]["access_fixture_cases"][1:] if cross
                                      else common_probe_resources(hardware, probe))
        for key, path in (("hardware", hardware_path), ("simulation", sim_path),
                          ("mapping", mapping_path), ("npup", npup), ("probe", probe_path),
                          ("npusim", executable)):
            receipt["inputs"][key] = {"path": str(path), "sha256": sha(path.read_bytes())}
        command = [str(executable), "--program", str(npup), "--hardware-config", str(hardware_path),
                   "--simulation-config", str(sim_path), "--mapping-config", str(mapping_path),
                   "--trace-window", "1000000",
                   "--p5-memory-probe" if cross else "--p6-memory-probe", str(probe_path)]
        receipt["argv"] = command
        receipt["npusim_exit"] = run_command(command, work / "resource-npusim.log", 240)
        output = (work / "resource-npusim.log").read_text(errors="replace")
        expected_links = len(result["layout"]["directed_edges"])
        matches = re.findall(r"\[D2D\] link_sites=(\d+) link_units=(\d+)", output)
        receipt["directed_sites_and_units_observed"] = [list(map(int, pair)) for pair in matches]
        require(receipt["npusim_exit"] == 0, "binding", "npusim_exit", 0,
                receipt["npusim_exit"], "resource-npusim.log", "postflight")
        require(receipt["directed_sites_and_units_observed"] == [[expected_links, expected_links]],
                "binding", "loader/d2d_sites_and_units", [expected_links, expected_links],
                matches, "llm/src/monitor/monitor.cpp", "postflight")
        require("[PROTO_WAIT]" not in output and "End DONE reception" in output,
                "binding", "completion", "DONE and no protocol watchdog",
                "see raw simulator log", "resource-npusim.log", "postflight")
        trace = work / "events.json"
        require(trace.is_file() and bool(parse(trace.read_bytes())["traceEvents"]), "binding",
                "traceEvents", "nonempty runtime trace", str(trace), "resource-npusim.log", "postflight")
        receipt["guards"] = observed_guards(probe, output, hardware, cross)
        receipt["trace"] = {"path": str(trace), "sha256": sha(trace.read_bytes()),
                            "timestamp_unit": "microsecond", "raw_systemc_tick": None,
                            "source": "llm/src/trace/Event_engine.cpp"}
        receipt["makespan_cycles"] = [int(n) for n in re.findall(
            r"^\[SIM_RESULT\] makespan_cycles=(\d+)$", output, re.MULTILINE)]
        receipt["status"] = "bound"
    except (Rejected, ValueError, RuntimeError, OSError, KeyError) as exc:
        receipt["status"] = "failed"
        receipt["guard_bytes_observed"] = None
        receipt["failure"] = exc.diagnostic if isinstance(exc, Rejected) else str(exc)
        raise
    finally:
        receipt["missing"] = [name for name in ("resource-npusim.log", "events.json")
                              if not (work / name).is_file()]
        receipt["outputs"] = {path.name: sha(path.read_bytes()) for path in
                              (work / "resource-fixture.log", work / "resource-npusim.log", work / "events.json")
                              if path.is_file()}
        (work / "resource-binding.json").write_text(encode(receipt), encoding="utf-8")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=PROFILES)
    parser.add_argument("--case", required=True,
                        choices=("normalize", "address", "edge", "clock", "alias", "overbudget"))
    parser.add_argument("--bind-cross-die", action="store_true",
                        help="run the admitted P5 sync fixture inside managed run")
    parser.add_argument("--bind-npup", type=Path, help="bind the frozen EXEC common NPUP inside managed run")
    parser.add_argument("--bind-npup-sha256")
    parser.add_argument("--bind-probe", type=Path)
    parser.add_argument("--bind-probe-sha256")
    args = parser.parse_args()
    common = [args.bind_npup, args.bind_npup_sha256, args.bind_probe, args.bind_probe_sha256]
    if ((any(common) and not all(common)) or (args.bind_cross_die and any(common)) or
            ((args.bind_cross_die or any(common)) and args.case != "normalize") or
            (args.bind_cross_die and args.profile != "wafer")):
        parser.error("normalize accepts all four common binding arguments or wafer-only --bind-cross-die")

    data = (HERE / PROFILES[args.profile]).read_bytes()
    identity = {"schema_version": 1, "config_sha256": sha(data),
                "profile": args.profile, "case": args.case}
    try:
        hardware = parse(data)
        expected, source, origins = frozen_config(args.profile)
        provenance = compare_config(expected, hardware, source, origins)
        result = normalize(args.profile, identity["config_sha256"], hardware, provenance)
        if args.case == "normalize":
            if args.bind_cross_die or args.bind_npup:
                print(encode(result), end="", flush=True)
                print(encode(managed_binding(args, data, hardware, result)), end="")
            else:
                print(encode(result), end="")
            return 0
        witness = exercise(args.case, args.profile, hardware, result)
        rejected = args.case != "alias"
        print(encode({**identity, "status": "rejected" if rejected else "unchanged",
                      "simulation_submissions": 0, "evidence": witness}), end="")
        return 2 if rejected else 0
    except Rejected as exc:
        print(encode({**identity, "status": "rejected", "diagnostic": exc.diagnostic}), end="")
        return 2
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(encode({**identity, "status": "error", "reason": str(exc)}), end="", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
