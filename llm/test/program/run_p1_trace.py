#!/usr/bin/env python3
"""Collect one approved common Program run or recompute its trace offline."""

import argparse
import base64
from collections import defaultdict
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace

import run_p1_exec_program as exe
from run_p1_flow_program import parse_edge

FIXED = {
    "program.npup": "166feddcca331627cfb8a1597e6649b13e112722cdfbeb448b28fd8ed76e3a65",
    "probe-p6.json": "42c322345c8e87d7e4bfbc298e9622e883c068e326966460357ff7a00edb70e5",
    "input.json": "f17da1508b4da52f0c3a72d82f8c07197fa742879a14ed405e8dbeabfad3a055",
    "expected-output.json": "c06555b3035c0d55904d505f9e3b6976cc15b54cd152acac3b2b4ee5b0c4a9e4",
    "simulation.json": exe.DEPENDENCIES[exe.SIMULATION],
    "mapping.spec": exe.DEPENDENCIES[exe.MAPPING],
}
TRACE_CARD = "49593149b97dce422d7339ed47af7be8f5f87fd4b76935b29b7be580fb8dcdde"
RAW = ("npusim.log", "events.json", "Cchip_1.vcd")
RAW_BUDGET = 64 * 1024 * 1024
COMM = (12352, 12384)
SOURCE = (2144, 2112)
OUTPUT = (64, 96)
FSM = (0x4E100001, 0x4E100002)
SEND = (0x4E200002, 0x4E200004)
RECV = (0x4E200001, 0x4E200003)


class TraceError(ValueError):
    def __init__(self, code, detail):
        super().__init__(f"{code}: {detail}")
        self.code = code


def check(condition, code, detail):
    if not condition:
        raise TraceError(code, detail)


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, document):
    with path.open("xb") as output:
        output.write(exe.encode(document))


def file_identity(path):
    return {**exe.identity(path), "bytes": path.stat().st_size}


def parse_common(log):
    return [dict(parse_edge(line), line=number)
            for number, line in enumerate(log.splitlines(), 1)
            if line.startswith("[P1_COMMON] ")]


def before(*rows):
    check(all(left["seq"] < right["seq"] for left, right in zip(rows, rows[1:])),
          "ordering", [(r["event"], r["seq"]) for r in rows])


def union_ticks(intervals):
    """Length of the union of half-open intervals on one integer tick axis."""
    total = 0
    end = 0
    for start, stop in sorted(intervals):
        check(0 <= start <= stop, "interval", [start, stop])
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def generations(edges):
    live = {}
    last = {}
    for row in edges:
        event = row["event"]
        if event not in ("tx_submit", "rx_submit", "endpoint_token_release"):
            continue
        key = (row["core"], row["token"])
        instance = (row["fsm"], row["generation"])
        if event == "endpoint_token_release":
            check(live.pop(key, None) == instance, "token_generation", row)
        else:
            check(key not in live and instance[1] > last.get(key, 0),
                  "token_generation", row)
            live[key] = instance
            last[key] = instance[1]
    check(not live, "unclosed_token", live)


def recompute(edges, probe, descriptor):
    check(bool(edges), "raw_missing", "no common observation edges")
    check(all(r.get("domain") == "systemc" and type(r.get("tick")) is int
              and type(r.get("delta")) is int and r["tick"] >= 0 and r["delta"] >= 0
              for r in edges), "missing_synchronization", "unbound clock domain")
    coords = [(r["tick"], r["delta"]) for r in edges]
    check(coords == sorted(coords) and
          [r.get("seq") for r in edges] == list(range(1, len(edges) + 1)),
          "missing_synchronization", "raw tick, delta or sequence discontinuity")
    generations(edges)
    by_event = defaultdict(list)
    for row in edges:
        by_event[row["event"]].append(row)

    def one(event, code="missing_edge", **fields):
        rows = [r for r in by_event[event] if all(r.get(k) == v for k, v in fields.items())]
        check(len(rows) == 1, code, [event, fields, [r["seq"] for r in rows]])
        return rows[0]

    marker = one("program_before_submit", "missing_synchronization")
    check(marker is edges[0] and marker["tick"] == 0 and
          all(marker.get(k) == descriptor[k] for k in ("run", "case", "role", "profile", "attempt"))
          and marker.get("program_sha256") == FIXED["program.npup"]
          and marker.get("core0_die") == marker.get("core1_die") == 0
          and marker.get("cores_per_die") == 16
          and marker.get("dies") == (1 if descriptor["profile"] == "tx8" else 2),
          "marker_identity", marker)
    heartbeat = marker.get("cycle_ticks", 0)
    ticks_per_ns = marker.get("ticks_per_ns", 0)
    check(heartbeat > 0 and ticks_per_ns > 0 and heartbeat % ticks_per_ns == 0,
          "missing_synchronization", marker)
    bad = [r for event in ("delivery_failure", "sram_failure") for r in by_event[event]]
    check(not bad, "observed_failure", bad)

    intervals = []
    active_requests = set()
    leases = set()

    def access(core, address, initiator, command, payload, *, consume=False):
        slot = dict(core=core, address=address, initiator=initiator, command=command, bytes=32)
        visible = one("sram_return", "missing_real_visibility" if consume else "missing_edge", **slot)
        request = visible["request"]
        key = (core, request)
        check(key not in active_requests, "active_identity", key)
        active_requests.add(key)
        enter = one("sram_request", **slot, request=request)
        service = one("sram_service", **slot, request=request)
        released = one("sram_active_release", "unclosed_active_reference", **slot, request=request)
        before(enter, service, released, visible)
        check(released["remaining_refs"] == 0, "unclosed_active_reference", released)
        check(released["tick"] == visible["tick"] and released["delta"] == visible["delta"],
              "active_return_split", [released, visible])
        check(visible["payload"] == payload, "byte_mismatch", slot)
        check(enter["lease"] == visible["lease"], "lease_identity", slot)
        if visible["lease"]:
            leases.add((core, visible["lease"]))
        intervals.append((service["tick"], visible["tick"]))
        return dict(service=service, release=released, returned=visible)

    sources = {item["core"]: base64.b64decode(item["bytes_base64"]).hex()
               for item in probe["initializations"] if item["region"] == "double_b"}
    chunks = {item["core"]: base64.b64decode(item["expected_after_bytes_base64"]).hex()
              for item in probe["initializations"] if item["region"] == "comm"}
    outputs = {item["core"]: base64.b64decode(item["expected_bytes_base64"]).hex()
               for item in probe["verifications"]}
    chains = []
    for src in (0, 1):
        dst = 1 - src
        fsm = FSM[src]
        route = dict(fsm=fsm, src=src, dst=dst, subflow=0)
        tx = one("tx_submit", **route, core=src, token=SEND[src], bytes=32)
        rx = one("rx_submit", core=dst, fsm=fsm, token=RECV[dst], address=COMM[src], bytes=32)
        wire = dict(route, tag=tx["tag"])
        tx_key = dict(core=src, fsm=fsm, token=tx["token"], generation=tx["generation"])
        rx_key = dict(core=dst, fsm=fsm, token=rx["token"], generation=rx["generation"])
        source_read = access(src, SOURCE[src], 1, 0, sources[src])
        transport_request = one("request_send", **{**tx_key, **wire})
        received = one("rx_data_ready", **{**rx_key, **wire}, address=COMM[src], bytes=32)
        write_enter = one("noc_write_request", **{**rx_key, **wire}, address=COMM[src], bytes=32)
        write = access(dst, COMM[src], 3, 1, sources[src])
        write_done = one("noc_write_return", **{**rx_key, **wire}, address=COMM[src], bytes=32)
        before(source_read["returned"], tx, transport_request, received, write_enter,
               write["service"], write["returned"], write_done)
        before(rx, received)
        wait_enter = one("endpoint_wait_enter", **rx_key)
        wait_exit = one("endpoint_wait_exit", **rx_key)
        rx_release = one("endpoint_token_release", **rx_key)
        tx_wait = one("endpoint_wait_exit", **tx_key)
        tx_release = one("endpoint_token_release", **tx_key)
        before(rx, wait_enter, wait_exit, rx_release)
        before(tx, one("endpoint_wait_enter", **tx_key), tx_wait, tx_release)
        before(write_done, wait_exit)
        # The real reduction reads both rank-major chunks in address order.
        reads = [access(dst, addr, 0, 0, chunks[dst][64 * i:64 * (i + 1)],
                        consume=(i == src)) for i, addr in enumerate(COMM)]
        output = access(dst, OUTPUT[dst], 0, 1, outputs[dst])
        for row in [r["returned"] for r in reads] + [output["returned"]]:
            check(row.get("process", "").endswith(".task_logic"), "wrong_consumer", row)
        leave = one("local_reduce_unlock", core=dst, op="LOCAL_REDUCE", group=0,
                    collective=0, epoch=0, phase=0, source=COMM[0], dest=OUTPUT[dst],
                    inputs=2, bytes=32)
        check((leave["stride"] or leave["bytes"]) == 32, "reduce_input_stride", leave)
        before(rx_release, reads[0]["service"], reads[0]["returned"],
               reads[1]["service"], reads[1]["returned"], output["returned"], leave)
        before(one("endpoint_token_release", core=dst, fsm=FSM[dst], token=SEND[dst]),
               reads[0]["service"])
        done = one("worker_done_admission", core=dst, endpoint=0, dte_tokens=0)
        before(leave, done)
        chains.append(dict(tx=tx, rx=rx, source_read=source_read, data_ready=received,
                           destination_write=write, write_complete=write_done,
                           first_received_read=reads[src], reduction_reads=reads,
                           output_write=output, consumer_exit=leave,
                           rx_token_release=rx_release, tx_token_release=tx_release,
                           worker_done=done))

    all_active = {(r["core"], r["request"]) for r in by_event["sram_active_release"]}
    check(all_active == active_requests and
          all(len(by_event[e]) == len(active_requests) for e in
              ("sram_request", "sram_service", "sram_active_release", "sram_return")),
          "unclosed_active_reference", "unexpected or unmatched scoped SRAM requests")
    declared = {(r["core"], r["lease"]) for r in by_event["sram_lease_enter"]}
    released = {(r["core"], r["lease"]) for r in by_event["sram_lease_exit"]}
    check(leases <= declared == released and len(declared) == len(by_event["sram_lease_enter"])
          == len(by_event["sram_lease_exit"]), "unclosed_lease", [sorted(declared), sorted(released)])
    for core, lease in declared:
        end = one("sram_lease_exit", core=core, lease=lease, remaining_refs=0)
        before(one("sram_lease_enter", core=core, lease=lease), end)

    terminal = [one("core_terminal", core=i, endpoint=0, dte_tokens=0, event_pending=0,
                    sram_outstanding=0, source_busy=0, comm_busy=0, output_busy=0)
                for i in (0, 1)]
    terminal.extend((
        one("protocol_terminal", endpoint=0, timing=0, dte_tokens=0, event_pending=0,
            reserved=0, group_reserved=0, watchdog=0),
        one("router_terminal", residual=0, data_balanced=1, ctrl_balanced=1),
        one("link_terminal", residual=0),
    ))
    first_terminal = min(terminal, key=lambda r: r["seq"])
    for chain in chains:
        before(chain["worker_done"], first_terminal)
    for row in by_event["sram_active_release"] + by_event["sram_lease_exit"]:
        before(row, first_terminal)
    check(len({(r["tick"], r["delta"]) for r in terminal}) == 1,
          "missing_synchronization", "terminal traversal spans multiple simulation edges")
    end_ticks = dict(result_safe_visible=max(c["output_write"]["returned"]["tick"] for c in chains),
                     last_consumer_exit=max(c["consumer_exit"]["tick"] for c in chains),
                     drain=first_terminal["tick"])
    selected_visible = chains[0]["first_received_read"]["returned"]["tick"]
    both_visible = max(c["first_received_read"]["returned"]["tick"] for c in chains)
    spans = dict(main=max(end_ticks.values()) - marker["tick"],
                 selected_actual_visible=selected_visible - marker["tick"],
                 both_actual_visible=both_visible - marker["tick"])
    windows = {name: {"raw_ticks": ticks, "ns_exact": str(Fraction(ticks, ticks_per_ns)),
                      "ns_floor": ticks // ticks_per_ns} for name, ticks in spans.items()}
    return dict(marker=marker, chain=chains[0], reverse_dependency=chains[1], terminal=terminal,
                main_components_tick=end_ticks, windows=windows,
                quantization=dict(raw_tick_error=0, ns_floor_error_lt=1,
                                  resolution_ns=str(Fraction(1, ticks_per_ns))),
                sram_service=dict(sum_ticks=sum(b - a for a, b in intervals),
                                  union_ticks=union_ticks(intervals), intervals=intervals),
                lease=dict(observed=len(declared), applicable=bool(declared)),
                d2d="Both endpoints map to die 0 in both profiles. Scoped traffic stays on die.")


def offline_examples(edges, probe, descriptor):
    selected = next(r for r in edges if r["event"] == "sram_return"
                    and (r["core"], r["initiator"], r["address"]) == (1, 0, COMM[0]))
    submit = next(r for r in edges if r["event"] == "rx_submit" and r["core"] == 1)
    release = next(r for r in edges if r["event"] == "sram_active_release"
                   and (r["core"], r["request"]) == (1, selected["request"]))
    mutations = {
        "missing_synchronization": [{**r, "domain": "unbound"} if r is selected else r for r in edges],
        "missing_real_visibility": [r for r in edges if r is not selected],
        "token_generation": edges[:-1] + [{**submit, "tick": edges[-1]["tick"],
                                           "delta": edges[-1]["delta"]}, edges[-1]],
        "unclosed_active_reference": [r for r in edges if r is not release],
    }
    for expected, rows in mutations.items():
        try:
            recompute([{**r, "seq": i} for i, r in enumerate(rows, 1)], probe, descriptor)
        except TraceError as error:
            check(error.code == expected, "offline_wrong_rejection", str(error))
        else:
            raise TraceError("offline_accepted", expected)
    check(union_ticks([(2, 5), (2, 5), (4, 8), (10, 11)]) == 7,
          "offline_union", "half-open overlap with a duplicate")
    return {"rejected": list(mutations), "overlap_deduplicated": True}


def wave_clock(path, result):
    waveform = path.read_text(errors="replace")
    sections = re.split(r"\$enddefinitions\s+\$end", waveform, maxsplit=1)
    check(len(sections) == 2, "missing_synchronization", "VCD definitions absent")
    header, changes = sections
    scale = re.search(r"\$timescale\s+(\d+)\s+(fs|ps|ns)\s+\$end", header)
    signals = re.findall(r"(?m)^\$var\s+wire\s+1\s+(\S+)\s+common_clock\s+\$end$", header)
    marker = result["marker"]
    fs = {"fs": 1, "ps": 1000, "ns": 1000000}
    check(scale and int(scale[1]) * fs[scale[2]] * marker["ticks_per_ns"] == 1000000 and
          len(signals) == 1, "missing_synchronization", "common VCD clock or tick scale")
    signal = signals[0]
    tick = 0
    level = None
    rising = []
    initial = None
    for line in changes.splitlines():
        if line.startswith("#"):
            following = int(line[1:])
            check(following > tick, "missing_synchronization", "non-increasing VCD time")
            tick = following
        elif line[1:] == signal and line[:1] in ("0", "1"):
            value = int(line[0])
            if level is None:
                initial = (tick, value)
            elif level == 0 and value == 1:
                rising.append(tick)
            level = value

    cycle = marker["cycle_ticks"]
    terminal = result["main_components_tick"]["drain"]
    check(tick == terminal and initial == (marker["tick"], 1) and len(rising) >= 2 and
          rising[0] - marker["tick"] == cycle and
          all(b - a == cycle for a, b in zip(rising, rising[1:])) and
          0 <= terminal - rising[-1] <= cycle,
          "missing_synchronization", "clock epoch, period, continuity or terminal tick differs")
    window_edges = {}
    for name, window in result["windows"].items():
        absolute = marker["tick"] + window["raw_ticks"]
        before_or_at = max((edge for edge in rising if edge <= absolute),
                           default=marker["tick"])
        after_or_at = min((edge for edge in rising if edge >= absolute),
                          default=terminal)
        check(marker["tick"] <= before_or_at <= absolute <= after_or_at <= terminal and
              after_or_at - before_or_at <= cycle,
              "missing_synchronization", [name, absolute, before_or_at, after_or_at])
        window_edges[name] = dict(absolute_tick=absolute, at_or_after_tick=after_or_at,
                                  at_or_before_tick=before_or_at)
    return dict(signal="common_clock", vcd_id=signal, initial_tick=initial[0],
                resolution=f"{scale[1]} {scale[2]}", terminal_tick=tick,
                period_ticks=rising[1] - rising[0], rising_ticks=rising,
                window_end_brackets=window_edges)


def raw_checks(work, receipt, descriptor):
    log = (work / RAW[0]).read_text(errors="replace")
    probe = read_json(work / "probe-p6.json")
    exe.verify_run(SimpleNamespace(case="common", profile=descriptor["profile"]),
                   work, receipt, log, receipt["npusim"]["exit"], probe,
                   FIXED["program.npup"], FIXED["program.npup"], False)
    edges = parse_common(log)
    result = recompute(edges, probe, descriptor)
    marker = result["marker"]
    terminal_tick = result["main_components_tick"]["drain"]
    makespan = exe.n0.marker_rows(log, "[SIM_RESULT] ")
    check(makespan == [{"makespan_cycles": str(terminal_tick // marker["cycle_ticks"])}],
          "heartbeat_mismatch", makespan)
    result["wave_clock"] = wave_clock(work / RAW[2], result)
    result["offline"] = offline_examples(edges, probe, descriptor)
    return result, edges


def execute(args):
    work = Path.cwd()
    receipt = {"schema": "p1-common-trace-receipt-v1", "result": "failed",
               "cwd": str(work), "managed_run": os.environ["WAFERCTL_RUN_DIR"]}
    try:
        plan = json.loads(exe.bound(args.plan, args.plan_sha256))
        approval_path = Path(os.environ["WAFERCTL_APPROVAL_RECORD"])
        approval = read_json(approval_path)
        check(plan["schema"] == "p1-common-case-plan-v1" and
              plan["card_sha256"] == approval["task_card_sha256"] and
              plan["role"] == args.role and plan["case"] == args.case and
              plan["attempt"] == args.attempt and plan["run"] == approval["run_id"],
              "plan_identity", args.plan)
        exe.bound(Path(approval["task_card_path"]), plan["card_sha256"])
        check(exe.ROOT == Path(approval["roles"][args.role]) ==
              Path(os.environ["WAFERCTL_SOURCE_ROOT"]), "role_worktree", exe.ROOT)
        head = subprocess.check_output(["git", "-C", str(exe.ROOT), "rev-parse", "HEAD"],
                                       text=True).strip()
        check(head == plan["candidate"], "candidate", head)
        profile = plan["profile"]
        if plan["card_sha256"] == TRACE_CARD:
            check(args.case == f"p1-trace-common-{profile}", "trace_case", args.case)
        descriptor = {"schema": "p1-common-observation-v1",
                      **{k: plan[k] for k in ("run", "case", "role", "profile", "attempt")}}
        receipt.update(descriptor, schema="p1-common-trace-receipt-v1", candidate=head,
                       plan=file_identity(args.plan), approval=file_identity(approval_path))
        wanted = {**FIXED, "hardware.json": exe.CONFIGS[profile],
                  "observation.json": exe.digest(exe.encode(descriptor))}
        check(plan["files"].keys() == wanted.keys(), "single_case_files", plan["files"].keys())
        receipt["inputs"] = {}
        for name, digest in wanted.items():
            entry = plan["files"][name]
            check(entry["sha256"] == digest, "input_binding", name)
            target = work / name
            with target.open("xb") as output:
                output.write(exe.bound(Path(entry["path"]), digest))
            receipt["inputs"][name] = file_identity(target)
        tools = {"npusim": Path(os.environ["WAFERCTL_NPUSIM"]),
                 "fixture": Path(os.environ["WAFERCTL_PROGRAM_FIXTURE"])}
        for name, binary in tools.items():
            actual = file_identity(binary)
            check(actual == plan["tools"][name], "tool_identity", name)
            receipt["inputs"][name] = actual
        probe = read_json(work / "probe-p6.json")
        receipt["resource_checks"] = exe.requests(
            probe, read_json(work / "hardware.json"), False,
            source=exe.CONFIG_SOURCE_PATHS[profile])
        for name, key in (("input.json", "initializations"),
                          ("expected-output.json", "verifications")):
            check(exe.encode(probe[key]) == (work / name).read_bytes(), "probe_oracle", name)
        argv = [str(tools["npusim"]), "--program", str(work / "program.npup"),
                "--program-expected-sha256", FIXED["program.npup"],
                "--hardware-config", str(work / "hardware.json"),
                "--simulation-config", str(work / "simulation.json"),
                "--mapping-config", str(work / "mapping.spec"), "--trace-window", "1000000",
                "--p6-memory-probe", str(work / "probe-p6.json"),
                "--p1-common-observation", str(work / "observation.json")]
        receipt["npusim"] = {"argv": argv, "cwd": str(work)}
        # The enclosing managed runner enforces the single lock and hard timeout.
        with (work / RAW[0]).open("xb") as output:
            receipt["npusim"]["exit"] = subprocess.run(
                argv, stdout=output, stderr=subprocess.STDOUT, check=False).returncode
        check(all((work / name).is_file() for name in RAW), "raw_missing", RAW)
        check(sum((work / name).stat().st_size for name in RAW) <= RAW_BUDGET,
              "raw_budget_exceeded", "original files preserved")
        result, edges = raw_checks(work, receipt, descriptor)
        with (work / "common.edges.jsonl").open("x") as output:
            for row in edges:
                output.write(json.dumps(row, sort_keys=True) + "\n")
        write_json(work / "common.recomputed.json", result)
        receipt["result"] = "passed"
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        receipt.update(result="failed", failure=str(error))
    finally:
        receipt["outputs"] = {name: file_identity(work / name)
                              for name in (*RAW, "common.edges.jsonl", "common.recomputed.json")
                              if (work / name).is_file()}
        write_json(work / "p1-trace-receipt.json", receipt)
    print(f'{args.case} {receipt["result"]} {receipt.get("failure", "")}', flush=True)
    return 0 if receipt["result"] == "passed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", type=Path)
    mode.add_argument("--recompute", type=Path, metavar="RUN_WORK_DIR")
    parser.add_argument("--plan-sha256")
    parser.add_argument("--role", choices=("developer", "reviewer"))
    parser.add_argument("--case")
    parser.add_argument("--attempt", type=int, choices=(1, 2))
    args = parser.parse_args()
    if args.recompute:
        work = args.recompute
        receipt = read_json(work / "p1-trace-receipt.json")
        for name in RAW:
            check(file_identity(work / name) == receipt["outputs"][name], "raw_digest", name)
        for name, digest in FIXED.items():
            exe.bound(work / name, digest)
        result, _ = raw_checks(work, receipt, read_json(work / "observation.json"))
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if not all((args.plan_sha256, args.role, args.case, args.attempt)):
        parser.error("managed execution requires the single-case plan digest, role, case and attempt")
    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
