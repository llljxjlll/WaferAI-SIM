#!/usr/bin/env python3
"""Run the controlled HWIF contract or replay a digest-bound live case."""
import argparse
import base64
import json
from fractions import Fraction
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import run_p1_trace as trace
import run_p1_flow_program as flow

HERE = Path(__file__).resolve().parent
ROOT = trace.exe.ROOT
CHECK = trace.check
READ = trace.read_json
WRITE = trace.write_json
REF = trace.file_identity


def service_measurement(rows, clocks):
    """Use raw ticks and independent exact arithmetic for half-open intervals."""
    pairs = {}
    for row in rows:
        if row["edge"] not in ("service_begin", "service_end"):
            continue
        key = (row["parent"], row["fragment"])
        pair = pairs.setdefault(key, {})
        CHECK(row["edge"] not in pair, "duplicate_service_edge", key)
        pair[row["edge"]] = row
    absent = [list(key) for key, edges in pairs.items() if len(edges) != 2]
    unknown = sorted({row["domain"] for edges in pairs.values() for row in edges.values()}
                     - clocks.keys())
    if absent or unknown or not pairs:
        return {"status": "不可比较", "missing_edges": absent or ([] if pairs else ["service"]),
                "missing_timebases": unknown}

    def convert(row):
        scale = clocks[row["domain"]]
        CHECK(scale["unit"] == "ns" and scale["numerator"] > 0 and scale["denominator"] > 0,
              "invalid_timebase", scale)
        return row["tick"] * Fraction(scale["numerator"], scale["denominator"])

    intervals = []
    owners = {}
    for begin, end in ((pair["service_begin"], pair["service_end"]) for pair in pairs.values()):
        CHECK(begin["owner"] == end["owner"] and begin["domain"] == end["domain"],
              "changed_service_owner", begin)
        left, right = convert(begin), convert(end)
        CHECK(left < right, "invalid_service_interval", [begin, end])
        intervals.append((left, right))
        owners.setdefault(begin["owner"], []).append([str(left), str(right)])
    return {"status": "comparable", "owners": owners,
            "intervals_ns": [[str(left), str(right)] for left, right in sorted(intervals)],
            "union_ns": str(trace.union_ticks(intervals))}


def check_contract(result, fixture):
    expected = fixture["expected"]
    effective = result["effective"]
    aliased = result["aliased"]
    CHECK(effective["resources"] == aliased["resources"] and effective["ports"] == aliased["ports"]
          and aliased["aliases"] == {**effective["aliases"], "test.additional": expected["paths"][0]},
          "alias_changed_budget", aliased["aliases"])
    rows = result["events"]
    responses = [row for row in rows if row["edge"] == "response"]
    transactions = fixture["transactions"]
    CHECK([(row["parent"], row["fragment"], row["response"]) for row in responses] ==
          [(tx["parent"], tx["fragment"], tx["response"]) for tx in transactions],
          "response_identity", responses)
    CHECK([row["path"] for row in responses] == list(map(list, zip(expected["paths"], expected["owners"]))),
          "resource_paths", responses)
    for row, tx in zip(responses, transactions):
        CHECK(all(row[name] == tx[name] for name in ("direction", "address", "mask")),
              "request_preservation", row)
    for actual, requested, resource in zip(result["negative"], fixture["negative"],
                                            expected["diagnostic_keys"]):
        CHECK(actual["name"] == requested["name"] and actual["field"] == requested["field"] and
              actual["resource"] == resource and actual["value"] == requested["value"] and
              actual["reason"] and not (actual["dispatched"] or actual["writes"] or actual["residual"]),
              "negative", actual)
    CHECK(len(result["negative"]) == len(fixture["negative"]), "negative_count", result["negative"])
    CHECK(rows[-1]["edge"] == "drain" and rows[-1]["residual"] == 0, "fixture_drain", rows[-1])
    measurement = service_measurement(rows, result["clocks"])
    CHECK(measurement["union_ns"] == str(expected["union_ns"]) and
          measurement["intervals_ns"] == [[str(value) for value in pair]
                                          for pair in expected["intervals_ns"]],
          "fixture_union", measurement)
    missing_clock = service_measurement(rows, {"fast": result["clocks"]["fast"]})
    missing_edge = service_measurement(
        [row for row in rows if not (row["edge"] == "service_end" and row["fragment"] == 1)],
        result["clocks"])
    CHECK(missing_clock == {"status": "不可比较", "missing_edges": [], "missing_timebases": ["slow"]}
          and missing_edge == {"status": "不可比较", "missing_edges": [["copy-1", 1]],
                               "missing_timebases": []}, "fixture_absence", [missing_clock, missing_edge])
    return {"service": measurement, "missing_clock": missing_clock, "missing_edge": missing_edge}


def contract(binary, output):
    fixture_path = HERE / "p2_hwif_requests.json"
    fixture = READ(fixture_path)
    # The wafer memspec uses the existing ../DRAMSys/configs convention.
    # Preserve the managed test sandbox's bind at the source path.
    configs = output / "DRAMSys" / "configs"
    configs.parent.mkdir()
    configs.symlink_to(ROOT / "DRAMSys" / "configs", target_is_directory=True)
    for name in ("tx8_reference", "wafer_research"):
        work = output / name
        work.mkdir()
        argv = [str(binary), "--p2-hwif-contract", str(fixture_path),
                "--hardware-config", str(HERE / f"p2_hwif_{name}.json"),
                "--simulation-config", str(ROOT / "llm/test/sram/simulation.json"),
                "--mapping-config", str(ROOT / "llm/test/default/mapping.spec")]
        WRITE(work / "argv.json", {"argv": argv, "cwd": str(work)})
        with (work / "contract.log").open("xb") as log:
            status = subprocess.run(argv, cwd=work, stdout=log, stderr=subprocess.STDOUT).returncode
        WRITE(work / "exit.json", {"exit": status})
        CHECK(status == 0, "contract_process", [name, status])
        prefix = "[P2 HWIF CONTRACT] "
        matches = [line[len(prefix):] for line in (work / "contract.log").read_text().splitlines()
                   if line.startswith(prefix)]
        CHECK(len(matches) == 1, "contract_marker", len(matches))
        result = json.loads(matches[0])
        WRITE(work / "contract.json", result)
        WRITE(work / "recomputed.json", check_contract(result, fixture))
    print("P2 HWIF contract passed")


def live_checks(work, expected_program, run, probe):
    table = READ(work / "hwif.jsonl.effective.json")
    CHECK(REF(work / "hwif.jsonl.effective.json")["sha256"] ==
          REF(work / "hwif.jsonl.repeated.json")["sha256"], "effective_digest", work)
    rows = [json.loads(line) for line in (work / "hwif.jsonl").read_text().splitlines()]
    CHECK([(row["seq"], row["run_id"]) for row in rows] ==
          [(seq, run) for seq in range(1, len(rows) + 1)], "run_identity", work)
    ticks = [(row["tick"], row["delta"]) for row in rows]
    CHECK(ticks == sorted(ticks), "raw_order", work)

    def one(edge, **fields):
        selected = [row for row in rows if row["edge"] == edge and
                    all(row.get(key) == value for key, value in fields.items())]
        CHECK(len(selected) == 1, "live_edge", [edge, fields, len(selected)])
        return selected[0]

    def order(*edges):
        positions = [row["seq"] for row in edges]
        CHECK(positions == sorted(set(positions)), "live_causality", positions)

    submitted = one("submit", scope="program")
    terminal = one("complete", scope="program")
    order(one("program_bound", program_sha256=expected_program), submitted,
          one("accept", scope="program"), terminal)
    CHECK(not any(row["edge"] == "failure" for row in rows), "live_failure", work)
    for row in (row for row in rows if row["edge"] == "service_begin"):
        port, owner = row["path"]
        tile = table["tile"][f'tile/{row["tile"]}']
        bank = row["address"] // tile["spm"]["bank_interleave_bytes"]["final"]
        bank %= tile["spm"]["bank_count"]["final"]
        CHECK(table["ports"][port]["resource"] == port and table["resources"][owner]["bank"] == bank
              and table["ports"][port]["tile"] == row["tile"] and row["owner"] == owner and
              len(row["mask"]) == row["bytes"] and set(row["mask"]) <= {0, 1},
              "service_bindings", row)
        common = dict(tile=row["tile"], waiter=row["waiter"], owner=owner)
        order(one("enqueue", **common), one("grant", **common), row,
              one("service_end", **common), one("beat_release", **common))

    for tile_id in (0, 1):
        peer_id = 1 - tile_id
        payload = next(item for item in probe["initializations"]
                       if item["core"] == peer_id and item["region"] == "double_b")
        expected_bytes = list(base64.b64decode(payload["bytes_base64"]))
        address = trace.COMM[peer_id]
        read = one("read", tile=peer_id, initiator="dte", address=trace.SOURCE[peer_id],
                   bytes=len(expected_bytes))
        write = one("write", tile=tile_id, initiator="noc_rx", address=address,
                    bytes=len(expected_bytes))
        consume = one("read", tile=tile_id, initiator="compute", address=address,
                      bytes=len(expected_bytes))
        visible = one("visible", tile=tile_id, address=address, process=write["process"])
        order(read, write, one("response", parent=write["parent"]), visible, consume,
              one("last_consume", tile=tile_id), one("drain", scope="tile", tile=tile_id,
                                                  sram_outstanding=0, endpoint=0,
                                                  dte_tokens=0, event_pending=0))
        for row in (read, write, consume):
            CHECK(row["payload"] == expected_bytes and row["mask"] == [1] * len(expected_bytes),
                  "live_payload_and_mask", row)
            CHECK(one("release", parent=row["parent"])["residual_refs"] == 0,
                  "live_reference", row)
    one("drain", scope="router", residual=0, data_balanced=True, ctrl_balanced=True)
    one("drain", scope="link", residual=0)
    one("drain", scope="protocol", endpoint=0, timing=0, dte_tokens=0,
        event_pending=0, reserved=0, group_reserved=0, watchdog=False)
    systemc = table["clocks"]["systemc"]
    elapsed = (terminal["tick"] - submitted["tick"]) * Fraction(systemc["numerator"],
                                                               systemc["denominator"])
    return {"effective_sha256": REF(work / "hwif.jsonl.effective.json")["sha256"],
            "program_window_ns": str(elapsed), "edge_count": len(rows), "service": service_measurement(rows, table["clocks"]),
            "unobserved": {edge: reason for edge, reason in (
                ("blocked", "no blocking edge in this representative execution"),
                ("failure", "positive live execution")) if not any(row["edge"] == edge for row in rows)}}


def bound_plan(args, schema, case, attempt):
    plan = json.loads(trace.exe.bound(args.plan, args.plan_sha256))
    approval = READ(Path(os.environ["WAFERCTL_APPROVAL_RECORD"]))
    CHECK(plan["schema"] == schema and
          (plan["role"], plan["case"], plan["attempt"]) == (args.role, case, attempt) and
          plan["card_sha256"] == approval["task_card_sha256"] and plan["run"] == approval["run_id"],
          "plan_identity", args.plan)
    trace.exe.bound(Path(approval["task_card_path"]), plan["card_sha256"])
    CHECK(ROOT == Path(approval["roles"][args.role]) == Path(os.environ["WAFERCTL_SOURCE_ROOT"])
          and subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD", "HEAD^{tree}"],
                                      text=True).split() == [plan["candidate"], plan["tree"]],
          "candidate", ROOT)
    return plan, approval


def live(args):
    work = Path.cwd()
    receipt = {"schema": "p2-hwif-live-v1", "result": "failed", "cwd": str(work),
               "managed_run": os.environ["WAFERCTL_RUN_DIR"]}
    try:
        plan, approval = bound_plan(args, "p2-hwif-live-plan-v1", args.case, args.attempt)
        CHECK(bool(args.inject_postcheck_fault) == (args.case == "hwif-postcheck-fault"),
              "postcheck_vector", args.case)
        if args.inject_postcheck_fault:
            CHECK(approval.get("task") == "P2-HWIF-001" and approval.get("revision") in (3, 4)
                  and plan["profile"] == "tx8" and args.attempt == 1, "postcheck_approval", args.plan)
        profile = plan["profile"]
        config_name = {"tx8": "tx8_reference", "wafer": "wafer_research"}[profile]
        expected = {**trace.FIXED,
                    "hardware.json": REF(HERE / f"p2_hwif_{config_name}.json")["sha256"]}
        CHECK(plan["files"].keys() == expected.keys(), "input_paths", plan["files"].keys())
        for name, digest in expected.items():
            item = plan["files"][name]
            CHECK(item["sha256"] == digest, "input_digest", name)
            with (work / name).open("xb") as output:
                output.write(trace.exe.bound(Path(item["path"]), digest))
        binary = Path(os.environ["WAFERCTL_NPUSIM"])
        CHECK(REF(binary) == plan["tools"]["npusim"], "binary_digest", binary)
        probe = READ(work / "probe-p6.json")
        for filename, key in (("input.json", "initializations"), ("expected-output.json", "verifications")):
            CHECK(trace.exe.encode(probe[key]) == (work / filename).read_bytes(), "probe_oracle", filename)
        program = expected["program.npup"]
        run = f'{plan["run"]}/{args.role}/{args.case}/{args.attempt}'
        argv = [str(binary), "--program", str(work / "program.npup"),
                "--program-expected-sha256", program, "--hardware-config", str(work / "hardware.json"),
                "--simulation-config", str(work / "simulation.json"),
                "--mapping-config", str(work / "mapping.spec"), "--trace-window", "1000000",
                "--p6-memory-probe", str(work / "probe-p6.json"),
                "--p2-hwif-events", str(work / "hwif.jsonl"), "--p2-hwif-run", run]
        receipt.update(candidate=plan["candidate"], tree=plan["tree"], run_id=run,
                       inputs={name: REF(work / name) for name in expected}, binary=REF(binary),
                       npusim={"argv": argv, "cwd": str(work)})
        WRITE(work / "simulator-launch.json", receipt)
        with (work / "npusim.log").open("xb") as output:
            receipt["npusim"]["exit"] = subprocess.run(argv, stdout=output, stderr=subprocess.STDOUT).returncode
        log = (work / "npusim.log").read_text(errors="replace")
        actual = trace.exe.digest((work / "program.npup").read_bytes())
        trace.exe.verify_run(SimpleNamespace(case="common", profile=profile), work, receipt,
                             log, receipt["npusim"]["exit"], probe, program, actual, False)
        receipt["p6_result"] = receipt.pop("result")
        receipt["result"] = "failed"
        if args.inject_postcheck_fault == "raw-missing":
            raw_path = work / "hwif.jsonl"
            retained = work / "hwif.jsonl.injected-original"
            CHECK(raw_path.is_file() and not retained.exists(), "postcheck_injection_input", raw_path)
            raw_path.rename(retained)
            receipt["postcheck_injection"] = {"source": str(raw_path), "retained": REF(retained)}
        raw = ("npusim.log", "events.json", "hwif.jsonl", "hwif.jsonl.effective.json",
               "hwif.jsonl.repeated.json")
        missing = [str(work / name) for name in raw if not (work / name).is_file()]
        CHECK(not missing, "raw_missing", missing)
        if (work / "Cchip_1.vcd").is_file():
            raw += ("Cchip_1.vcd",)
        CHECK(sum((work / name).stat().st_size for name in raw) <= trace.RAW_BUDGET, "raw_budget", raw)
        WRITE(work / "hwif-recomputed.json", live_checks(work, program, run, probe))
        receipt.update(result="passed", outputs={name: REF(work / name) for name in raw})
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        receipt["result"] = "failed"
        receipt["failure"] = str(error)
    finally:
        WRITE(work / "p2-hwif-receipt.json", receipt)
    print(receipt["result"], receipt.get("failure", ""), flush=True)
    return 0 if receipt["result"] == "passed" else 1


def one(rows, **fields):
    found = [row for row in rows if all(row.get(key) == value for key, value in fields.items())]
    CHECK(len(found) == 1, "edge_count", [fields, len(found)])
    return found[0]


def check_bank_fault(rows, lost, table):
    # Reconcile actual release state against all observed acquisitions, even
    # when another waiter is granted immediately by ReleaseBeat.
    active_banks = {}
    ports = {}
    for row in rows:
        edge = row["edge"]
        if edge == ("grant_notified" if lost["edge"] == "grant" else "grant"):
            identity = {key: row[key] for key in ("tile", "waiter", "owner")}
            start = one(rows, edge="service_begin", **identity)
            owner, port = start["owner"], start["path"][0]
            CHECK(owner not in active_banks, "bank_double_grant", row)
            active_banks[owner] = row["waiter"]
            ports[port] = ports.get(port, 0) + 1
            limit = table["resources"][port]["count"]["final"]
            CHECK(0 < ports[port] <= limit, "port_oversubscribed", row)
            if edge == "grant_notified":
                CHECK(row["bank_busy"] and row["port"] == port and row["port_users"] == ports[port],
                      "grant_notify_state", row)
        elif edge == "beat_freed":
            owner, port = row["owner"], row["port"]
            CHECK(active_banks.pop(owner) == row["waiter"] and not row["bank_busy"],
                  "bank_release_state", row)
            ports[port] -= 1
            CHECK(row["port_users"] == ports[port] >= 0, "port_release_state", row)
    CHECK(not active_banks and not any(ports.values()), "bank_port_drain", ports)
    key = {name: lost[name] for name in ("tile", "waiter", "owner")}
    start = one(rows, edge="service_begin", **key)
    freed = one(rows, edge="beat_freed", **key)
    ended = one(rows, edge="service_end", **key) if lost["edge"] == "grant" else lost
    release = one(rows, edge="beat_release", **key)
    response = one(rows, edge="response", parent=start["parent"])
    one(rows, edge="release", parent=start["parent"], residual_refs=0)
    tile = table["tile"][f'tile/{start["tile"]}']["spm"]
    overhead = tile[f'{start["direction"]}_base_latency_cycles']["final"] if start["fragment"] == 0 else 0
    clock = table["clocks"]["systemc"]
    interval = Fraction((ended["tick"] - start["tick"]) * clock["numerator"], clock["denominator"])
    CHECK(interval == 2 * (1 + overhead) and
          start["seq"] < ended["seq"] < freed["seq"] < release["seq"] < response["seq"],
          "service_and_release", key)
    if lost["edge"] == "grant":
        notify = one(rows, edge="grant_notified", **key)
        CHECK(lost["seq"] < notify["seq"] < start["seq"], "grant_notify_order", key)
    reused = [row for row in rows if row["edge"] == "service_begin" and
              row["owner"] == start["owner"] and row["seq"] > freed["seq"]]
    CHECK(reused, "bank_reuse", key)
    return {"first_use": start, "freed": freed, "reused": reused[0], "final_port_users": ports}


VISIBLE_KEYS = ("fsm", "tile", "generation", "slot", "address", "bytes")


def load_healthy_reference(plan, binary):
    reference = plan["healthy_reference"]
    managed = Path(reference["managed_run"])
    work = managed / "work"
    run = f'{plan["run"]}/{plan["role"]}/hwif-live-tx8/1'
    CHECK(managed != Path(os.environ["WAFERCTL_RUN_DIR"]), "healthy_managed_run", managed)
    paths = {"manifest": managed / "manifest.json",
             "supervisor": managed / "tmp/target-exit-status.json",
             "receipt": work / "p2-hwif-receipt.json",
             "launch": work / "simulator-launch.json",
             "case_evidence": Path(reference["case_evidence"]["path"])}
    for name, path in paths.items():
        CHECK(reference[name] == REF(path), "healthy_original_digest", path)
    receipt = READ(paths["receipt"])
    manifest = READ(paths["manifest"])
    supervisor = READ(paths["supervisor"])
    launch = READ(paths["launch"])
    evidence = READ(paths["case_evidence"])
    CHECK(evidence["case"] == "hwif-live-tx8" and evidence["verdict"] == "passed" and
          evidence["outer_exit"] == evidence["managed_exit"] == evidence["simulator_exits"]["npusim"] == 0 and
          (evidence["candidate"], evidence["tree"], evidence["managed_run"]) ==
          (plan["candidate"], plan["tree"], str(managed)), "healthy_case_verdict", evidence)
    CHECK(receipt["result"] == receipt["p6_result"] == "passed" and
          receipt["npusim"]["exit"] == manifest["result"]["exit_code"] == supervisor["exit_status"] == 0 and
          not (supervisor["signaled"] or supervisor["timed_out"] or manifest["worktree"]["dirty"]) and
          receipt["candidate"] == manifest["worktree"]["head"] == plan["candidate"] and
          receipt["tree"] == plan["tree"] and manifest["worktree"]["top"] == str(ROOT) and
          receipt["binary"] == launch["binary"] == binary and
          receipt["managed_run"] == str(managed) and manifest["run_id"] == managed.name and
          receipt["cwd"] == supervisor["cwd"] == str(work) and
          receipt["run_id"] == launch["run_id"] == run and
          receipt["inputs"] == launch["inputs"] and
          launch["npusim"] == {key: receipt["npusim"][key] for key in ("argv", "cwd")},
          "healthy_execution_identity", managed)
    CHECK(receipt["inputs"].keys() == trace.FIXED.keys() | {"hardware.json"} and
          receipt["outputs"].keys() >= {"hwif.jsonl", "hwif.jsonl.effective.json",
                                        "hwif.jsonl.repeated.json", "events.json", "npusim.log"},
          "healthy_original_set", managed)
    for kind in ("inputs", "outputs"):
        CHECK(reference[kind] == receipt[kind], "healthy_original_binding", kind)
        for name, expected in reference[kind].items():
            CHECK(REF(work / name) == expected, "healthy_original_digest", name)
    rows = [json.loads(line) for line in (work / "hwif.jsonl").read_text().splitlines()]
    CHECK([(row["seq"], row["run_id"]) for row in rows] ==
          [(seq, run) for seq in range(1, len(rows) + 1)] and
          "[HWIF TEST SINK FAILED]" not in (work / "npusim.log").read_text(),
          "healthy_raw_identity", managed)
    return work, receipt, rows


def visible_ack_chain(work, rows, visible, probe, table):
    tile, fsm = visible["tile"], visible["fsm"]
    CHECK(tile in (0, 1), "visible_destination", visible)
    peer = 1 - tile
    source = one(probe["initializations"], core=peer, region="double_b")
    destination = one(probe["initializations"], core=tile, region="comm")
    data = base64.b64decode(source["bytes_base64"])
    size = len(data)
    payload = list(data)
    address = trace.COMM[peer]
    checksum = flow.crc32c(data)
    CHECK(visible["generation"] > 0 and
          (fsm, visible["slot"], visible["address"], visible["bytes"]) ==
          (trace.FSM[peer], trace.RECV[tile], address, size) and
          checksum == source["checksum"] and data ==
          base64.b64decode(destination["expected_after_bytes_base64"])[peer * size:(peer + 1) * size],
          "visible_transaction", visible)
    source_read = one(rows, edge="read", tile=peer, initiator="dte",
                      address=trace.SOURCE[peer], bytes=size)
    keys = {"tile": tile, "address": address, "bytes": size}
    write = one(rows, edge="write", initiator="noc_rx", **keys)
    returned = one(rows, edge="response", parent=write["parent"], **keys)
    consumed = one(rows, edge="read", initiator="compute", **keys)
    submitted = one(rows, edge="submit", parent=consumed["parent"], **keys)
    last = one(rows, edge="last_consume", tile=tile)
    drain = one(rows, edge="drain", scope="tile", tile=tile, sram_outstanding=0,
                endpoint=0, dte_tokens=0, event_pending=0)
    stages = (source_read, write, returned, visible, submitted, consumed, last, drain)
    seq = [row["seq"] for row in stages]
    CHECK(seq == sorted(set(seq)) and write["process"] == returned["process"] == visible["process"] and
          consumed["process"] == submitted["process"] and consumed["process"].endswith(".task_logic") and
          all(row["payload"] == payload and row["mask"] == [1] * size
              for row in (source_read, write, consumed)) and returned["payload"] == payload,
          "write_visibility_consume", stages)

    # Chrome trace uses microseconds (Event_engine.cpp); preserve its decimal
    # timestamps and convert both sources to rational nanoseconds.
    events = json.loads((work / "events.json").read_bytes(), parse_float=str)["traceEvents"]
    flow_events = [row for row in events if row.get("args", {}).get("fsm_id") == fsm]
    acks = [row for row in flow_events if row.get("name") == "P2P_completion_ack"]
    sent = one(acks, cat=f"Core {tile:03d}", ph="i")
    received = one(acks, cat=f"Core {peer:03d}", ph="i")
    local = one(flow_events, name="P2P_rx_local_complete", cat=sent["cat"], ph="i")

    def ns(row):
        scale = table["clocks"][row["domain"]]
        CHECK(scale["unit"] == "ns" and scale["numerator"] > 0 and scale["denominator"] > 0,
              "invalid_timebase", scale)
        return Fraction(row["tick"] * scale["numerator"], scale["denominator"])

    def trace_ns(row):
        return 1000 * Fraction(row["ts"])

    times = (ns(visible), trace_ns(sent), trace_ns(received), ns(consumed))
    CHECK(len(acks) == 2 and sent["args"]["bytes"] == size and sent["args"]["checksum"] == checksum and
          received["args"]["bytes"] == received["args"]["checksum"] == 0 and
          local["args"]["bytes"] == size and local["args"]["checksum"] == checksum and
          flow_events.index(local) < flow_events.index(sent) < flow_events.index(received) and
          ns(source_read) <= ns(write) <= ns(returned) <= times[0] <= trace_ns(local) <= times[1] <
          times[2] <= ns(submitted) <= times[3] <= ns(last) <= ns(drain),
          "completion_ack_order", [local, *acks])
    return {"write": write, "visible": visible, "consumer_read": consumed, "ack_send": sent,
            "ack_receive": received, "local_complete": local, "checksum": checksum,
            "times_ns": [str(time) for time in times],
            "adjacent_ns": [str(right - left) for left, right in zip(times, times[1:])]}


def check_visible_fault(work, rows, lost, probe, table, healthy):
    baseline, receipt, original_rows = healthy
    for name, expected in receipt["inputs"].items():
        CHECK((work / name).read_bytes() == (baseline / name).read_bytes(),
              "visible_input_bytes", expected)
    effective = "hwif.jsonl.effective.json"
    CHECK((work / effective).read_bytes() == (baseline / effective).read_bytes(),
          "visible_effective_resources", work)
    original_argv = receipt["npusim"]["argv"]
    fault_argv = READ(work / "simulator-launch.json")["argv"]
    relocated = [str(work / Path(arg).name) if Path(arg).parent == baseline else arg for arg in original_argv]
    relocated[relocated.index("--p2-hwif-run") + 1] = lost["run_id"]
    CHECK(fault_argv == relocated + ["--p2-hwif-test-sink-edge", "visible"], "visible_fault_only", fault_argv)
    original_visible = one(original_rows, edge="visible", fsm=lost["fsm"])
    CHECK(all(original_visible[key] == lost[key] for key in VISIBLE_KEYS),
          "visible_reference_transaction", original_visible)
    observed = sorted([*rows, lost], key=lambda row: row["seq"])
    ticks = [(row["tick"], row["delta"]) for row in observed]
    CHECK(ticks == sorted(ticks), "visible_fault_raw_order", lost)
    CHECK(not any(row["edge"] == "visible" and row["fsm"] == lost["fsm"] for row in rows),
          "visible_drop_unique", lost)
    normal = visible_ack_chain(baseline, original_rows, original_visible, probe, READ(baseline / effective))
    injected = visible_ack_chain(work, rows, lost, probe, table)
    CHECK(normal["adjacent_ns"] == injected["adjacent_ns"], "completion_ack_adjacent_deltas",
          {"healthy": normal["adjacent_ns"], "injected": injected["adjacent_ns"]})
    return {"healthy": normal, "injected": injected}


def check_sink_child(work, child, status, log, binary, healthy=None):
    edge = child["edge"]
    CHECK(status == child["expected_functional_exit"], "functional_exit", [edge, status])
    prefix = "[HWIF TEST SINK FAILED] "
    faults = [json.loads(line[len(prefix):]) for line in log.splitlines() if line.startswith(prefix)]
    CHECK(len(faults) == 1 and faults[0]["edge"] == edge and
          "[HWIF OBSERVATION FAILED]" not in log, "sink_injection", [edge, faults])
    lost, = faults
    rows = [json.loads(line) for line in (work / "hwif.jsonl").read_text().splitlines()]
    CHECK([row["seq"] for row in rows] == [seq for seq in range(1, len(rows) + 2) if seq != lost["seq"]]
          and {row["run_id"] for row in rows} == {lost["run_id"]}, "dropped_sink_row", lost)
    program = REF(work / "program.npup")
    one(rows, edge="program_bound", program_sha256=program["sha256"])
    one(rows, edge="submit", scope="program")
    one(rows, edge="accept", scope="program")
    table = READ(work / "hwif.jsonl.effective.json")
    result = {"fault": lost, "observation_result": "sink_write_failed",
              "functional_exit": status, "binary": binary, "program": program}
    if edge in ("lease_release", "failure"):
        descriptor = READ(work / "observation.json")
        ledger = [flow.parse_edge(line) for line in log.splitlines() if line.startswith("[P1_FLOW] ")]
        original_errors = [line for line in log.splitlines() if "[PROTO_WAIT]" in line]
        flow_receipt = {"attempt": descriptor["attempt"], "inputs": {"program.npup": program},
                        "npusim_markers": ["[PROTO_WAIT]"] if original_errors else []}
        flow.verify(descriptor["case"], status, ledger, READ(work / "expected-output.json"), flow_receipt)
        result["flow"] = flow_receipt
        if edge == "failure":
            terminal = flow_receipt["blocker"]["terminal"]
            CHECK((terminal["watchdog_cycle"], terminal["last_progress_cycle"]) == (20365, 364)
                  and lost["scope"] == "program" and lost["watchdog"] and lost["functional_exit"] == 3
                  and log.index("[PROTO_WAIT]") < log.index(prefix), "original_watchdog", terminal)
            result["first_functional_error"] = original_errors[0]
            return result
        notify = one(rows, edge="lease_notified", **{key: lost[key] for key in ("tile", "lease", "address", "bytes")})
        first, second = flow_receipt["transaction_chain"]
        CHECK(not notify["in_active"] and notify["in_leases"] == 0 and
              lost["seq"] < notify["seq"] and lost["tick"] == notify["tick"] ==
              first["reader_retire"]["tick"] and lost["lease"] == first["reader_retire"]["lease"] and
              notify["tick"] <= second["write_return"]["tick"] < second["first_and_last_sram_read"]["tick"],
              "lease_wakeup", [lost, notify])
        result["lease_notify"] = notify
    else:
        probe = READ(work / "probe-p6.json")
        for filename, key in (("input.json", "initializations"), ("expected-output.json", "verifications")):
            CHECK(trace.exe.encode(probe[key]) == (work / filename).read_bytes(), "probe_oracle", filename)
        p6 = {}
        trace.exe.verify_run(SimpleNamespace(case="common", profile="tx8"), work, p6,
                             log, status, probe, program["sha256"], program["sha256"], False)
        result["p6"] = p6
        result["functional_witness"] = (check_visible_fault(work, rows, lost, probe, table, healthy)
                                        if edge == "visible" else check_bank_fault(rows, lost, table))
    one(rows, edge="complete", scope="program", functional_exit=0, correct_exit=True)
    one(rows, edge="drain", scope="protocol", endpoint=0, timing=0, dte_tokens=0, event_pending=0)
    one(rows, edge="drain", scope="router", residual=0, data_balanced=True, ctrl_balanced=True)
    one(rows, edge="drain", scope="link", residual=0)
    return result


def fault_sink(args):
    work = Path.cwd()
    report = {"result": "failed", "children": [], "managed_run": os.environ["WAFERCTL_RUN_DIR"]}
    try:
        plan, approval = bound_plan(args, "p2-hwif-sink-plan-v1", "hwif-sink-fault", 1)
        CHECK(approval.get("task") == "P2-HWIF-001" and approval.get("revision") == 4,
              "sink_approval", args.plan)
        template_path = Path(approval["task_card_path"]).with_name("FAULT-PLAN-TEMPLATE.json")
        template = json.loads(trace.exe.bound(template_path, approval["frozen"][template_path.name]))
        children = template["faults"][args.role]
        binary = REF(Path(os.environ["WAFERCTL_NPUSIM"]))
        CHECK(binary == plan["tools"]["npusim"] and {item["edge"] for item in children} ==
              plan["inputs"].keys(), "fault_binding", args.plan)
        healthy = load_healthy_reference(plan, binary)
        report["healthy_reference"] = plan["healthy_reference"]
        for child in children:
            edge = child["edge"]
            cwd = Path(child["cwd"].replace("@managed_work@", str(work)))
            argv = [arg.replace("@managed_work@", str(work)) for arg in child["argv"]]
            CHECK(cwd.parent == work and argv[0] == binary["path"], "sink_child_location", cwd)
            cwd.mkdir()
            bound = plan["inputs"][edge]
            CHECK(bound.keys() == {("program.npup" if name == "program" else name) for name in child["inputs"]},
                  "sink_child_inputs", edge)
            for name, original in child["inputs"].items():
                data = trace.exe.bound(Path(original["path"]), original["sha256"])
                name = "program.npup" if name == "program" else name
                if name == "hardware.json" and child["hardware_derivation"]["mode"] == "add_only_hwif_object":
                    source = child["hardware_derivation"]["source"]
                    config = json.loads(data)
                    CHECK("hwif" not in config, "existing_hwif_object", edge)
                    config["hwif"] = json.loads(trace.exe.bound(Path(source["path"]), source["sha256"]))["hwif"]
                    data = trace.exe.encode(config)
                CHECK(bound[name]["sha256"] == trace.exe.digest(data) and bound[name]["bytes"] == len(data),
                      "sink_child_input_digest", name)
                with (cwd / name).open("xb") as output:
                    output.write(data)
            launch = {"argv": argv, "cwd": str(cwd), "inputs": {name: REF(cwd / name) for name in bound}}
            WRITE(cwd / "simulator-launch.json", launch)
            with (cwd / "npusim.log").open("xb") as output:
                status = subprocess.run(argv, cwd=cwd, stdout=output, stderr=subprocess.STDOUT).returncode
            WRITE(cwd / "simulator-exit.json", {"exit": status})
            result = check_sink_child(cwd, child, status,
                                      (cwd / "npusim.log").read_text(errors="replace"), binary, healthy)
            WRITE(cwd / "validated.json", result)
            report["children"].append({"edge": edge, "exit": status, "witness": REF(cwd / "validated.json")})
        report["result"] = "passed"
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        report["failure"] = str(error)
    finally:
        WRITE(work / "fault-sink-receipt.json", report)
    print(report["result"], report.get("failure", ""), flush=True)
    return 0 if report["result"] == "passed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    controlled = commands.add_parser("contract")
    controlled.add_argument("--npusim", type=Path, required=True)
    replay = commands.add_parser("live")
    replay.add_argument("--role", required=True)
    replay.add_argument("--case", required=True)
    replay.add_argument("--attempt", type=int, required=True)
    replay.add_argument("--plan", type=Path, required=True)
    replay.add_argument("--plan-sha256", required=True)
    replay.add_argument("--inject-postcheck-fault", choices=("raw-missing",))
    sink = commands.add_parser("fault-sink")
    sink.add_argument("--role", required=True)
    sink.add_argument("--plan", type=Path, required=True)
    sink.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    if args.mode == "live":
        return live(args)
    if args.mode == "fault-sink":
        return fault_sink(args)
    # CTest preserves the exact output directory path in its log.
    output = Path(tempfile.mkdtemp(prefix="p2-hwif-contract-", dir=Path.cwd()))
    print(f"HWIF contract evidence {output}", flush=True)
    contract(args.npusim.resolve(), output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
