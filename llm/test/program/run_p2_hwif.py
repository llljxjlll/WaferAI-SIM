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


def live(args):
    work = Path.cwd()
    receipt = {"schema": "p2-hwif-live-v1", "result": "failed", "cwd": str(work),
               "managed_run": os.environ["WAFERCTL_RUN_DIR"]}
    try:
        plan = json.loads(trace.exe.bound(args.plan, args.plan_sha256))
        approval = READ(Path(os.environ["WAFERCTL_APPROVAL_RECORD"]))
        CHECK(plan["schema"] == "p2-hwif-live-plan-v1" and
              (plan["role"], plan["case"], plan["attempt"]) == (args.role, args.case, args.attempt) and
              plan["card_sha256"] == approval["task_card_sha256"] and plan["run"] == approval["run_id"],
              "plan_identity", args.plan)
        trace.exe.bound(Path(approval["task_card_path"]), plan["card_sha256"])
        CHECK(ROOT == Path(approval["roles"][args.role]) == Path(os.environ["WAFERCTL_SOURCE_ROOT"])
              and subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD", "HEAD^{tree}"],
                                          text=True).split() == [plan["candidate"], plan["tree"]],
              "candidate", ROOT)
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
        raw = ("npusim.log", "events.json", "hwif.jsonl", "hwif.jsonl.effective.json",
               "hwif.jsonl.repeated.json")
        missing = [name for name in raw if not (work / name).is_file()]
        CHECK(not missing, "raw_missing", missing)
        if (work / "Cchip_1.vcd").is_file():
            raw += ("Cchip_1.vcd",)
        CHECK(sum((work / name).stat().st_size for name in raw) <= trace.RAW_BUDGET, "raw_budget", raw)
        WRITE(work / "hwif-recomputed.json", live_checks(work, program, run, probe))
        receipt.update(result="passed", outputs={name: REF(work / name) for name in raw})
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        receipt["failure"] = str(error)
    finally:
        WRITE(work / "p2-hwif-receipt.json", receipt)
    print(receipt["result"], receipt.get("failure", ""), flush=True)
    return 0 if receipt["result"] == "passed" else 1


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
    args = parser.parse_args()
    if args.mode == "live":
        return live(args)
    # CTest preserves the exact output directory path in its log.
    output = Path(tempfile.mkdtemp(prefix="p2-hwif-contract-", dir=Path.cwd()))
    print(f"HWIF contract evidence {output}", flush=True)
    contract(args.npusim.resolve(), output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
