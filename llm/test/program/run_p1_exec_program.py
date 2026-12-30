#!/usr/bin/env python3
"""Freeze P1 inputs and run one case through the managed npusim entry."""

import argparse
import base64
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

import run_p5_endpoint_program as p5

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "llm/test/frontend/integration"))
import run_n0_backend_gate as n0

COMMON = "p1_exec_local_reduce"
CROSS = "cross_die_sram_sync_128"
CONFIGS = {
    "tx8": "518e1f4eb1846a34ea5d785e7f857dcd6309aec76dfd1f47381f084f189a6136",
    "wafer": "941d42c2e8fdd2f60665339a1d7ab9b4baeeefc662d350d0dfe34ca5aa68c55b",
}
SIMULATION = ROOT / "llm/test/sram/simulation.json"
MAPPING = ROOT / "llm/test/default/mapping.spec"
ORACLE = ROOT / "llm/test/program/p5_endpoint_oracle.json"
CONFIG_SOURCE_PATHS = {
    "tx8": "llm/test/program/p1_tx8_reference.json",
    "wafer": "llm/test/program/p1_wafer_research.json",
}
PROBE_SOURCE = "llm/src/isa/p5_memory_probe.cpp:VerifyAfterSimulation"
DEPENDENCIES = {
    SIMULATION: "32bce414f159454eff62612d46ffb2d9b85d75fad8e31973af94329bb7b5ce3c",
    MAPPING: "99a357b646bc6d0d81ac188c8bfffcbf6ab8f8f72a5d262fe81624f6f9a9a66c",
    ORACLE: "831e6c467c1710156cdd83ee838a0e07dcb514109384141467b5db2d19ee0c58",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def identity(path):
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": checksum}


def encode(document):
    return (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()


def require(condition, resource_key, field_path, expected, actual, source,
            stage="preflight"):
    if not condition:
        raise ValueError(dict(stage=stage, resource_key=resource_key,
                              field_path=field_path, expected=expected,
                              actual=actual, source=str(source)))


def bound(path, expected):
    data = path.read_bytes()
    actual = digest(data)
    require(actual == expected, "binding", "sha256", expected, actual, path)
    return data


def reference_inputs(directory):
    """Use the unchanged N0 CPU oracle, rebinding its second actor to core 1."""
    sizes = {"double_a": 2048, "double_b": 2048, "comm": 4096}
    regions = {name: {"size_bytes": size} for name, size in sizes.items()}
    probe = n0.sidecar_document({"scenario": COMMON}, regions, 64, 0xa5)
    for item in probe["initializations"] + probe["verifications"]:
        if item["core"] == 16:
            item["core"] = 1
    with (directory / "probe-p6.json").open("xb") as output:
        output.write(encode(probe))
    with (directory / "input.json").open("xb") as output:
        output.write(encode(probe["initializations"]))
    with (directory / "expected-output.json").open("xb") as output:
        output.write(encode(probe["verifications"]))
    return probe


def launch(argv, log, timeout, receipt, key):
    record = {"argv": argv, "cwd": str(Path.cwd()), "status": "starting"}
    receipt[key] = record
    with log.open("xb") as output:
        try:
            completed = subprocess.run(argv, stdout=output, stderr=subprocess.STDOUT,
                                       timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            record["status"] = "timeout"
        except OSError as error:
            record.update(status="launch_failure", error=str(error))
        else:
            record.update(status="signal" if completed.returncode < 0 else "exited",
                          exit_code=completed.returncode)
    record["log"] = identity(log)
    return log.read_text(errors="replace"), record.get("exit_code")


def freeze_programs(work, receipt):
    fixture = Path(os.environ["WAFERCTL_PROGRAM_FIXTURE"])
    receipt["fixture"] = identity(fixture)
    for scenario, option in ((COMMON, "--p1-exec-common"),
                             (CROSS, "--p5-cross-die-sram-sync-128")):
        artifact = work / f"{scenario}.npup"
        raw, status = launch([str(fixture), str(artifact), option],
                             work / f"{scenario}.fixture.log", 30, receipt, scenario)
        require(status == 0 and artifact.is_file() and artifact.stat().st_size > 0,
                scenario, "fixture", "nonempty fixture and exit 0", status,
                f"{scenario}.fixture.log")
        if scenario == CROSS:
            p5.verify_manifest(CROSS, json.loads(ORACLE.read_bytes())[CROSS],
                               p5.parse_manifest(raw))
        receipt[scenario]["artifact"] = identity(artifact)


def requests(probe, hardware, cross, *, source):
    regions = {entry["name"]: entry for entry in hardware["memory"]["sram"]["regions"]}
    bindings = (
        [(probe["source"], "dte", "offset_bytes", "length_bytes", 0),
         (probe["destination"], "noc_rx", "payload_offset_bytes", "payload_length_bytes", 1)]
        if cross else
        [(item, "dte" if item["region"] == "double_b" else "noc_rx",
          "offset_bytes", "length_bytes", item["core"])
         for item in probe["initializations"]] +
        [(item, "compute", "payload_offset_bytes", "payload_length_bytes", item["core"])
         for item in probe["verifications"]]
    )
    result = []
    for item, access, offset_key, length_key, rank in bindings:
        name = item["region"]
        offset, length = item[offset_key], item[length_key]
        entry = regions.get(name, {})
        size = entry.get("size_bytes")
        key = dict(actor_rank=rank, region=name, offset_bytes=offset,
                   len_bytes=length, access=access, dep_id=probe["scenario"])
        valid = (size == item.get("region_size_bytes", size)
                 and access in entry.get("access", ())
                 and 0 < offset < offset + length < size
                 and (cross or offset % 2 == 0))
        require(valid, key, f"memory.sram.regions.{name}",
                "matching region with access and two nonempty guards", entry, source)
        start = entry["base_bytes"] + offset
        result.append({**key, "core": item["core"], "address_unit": "byte",
                       "absolute_range_bytes": [start, start + length]})
    return result


def common_trace(events, output):
    signatures = n0.marker_rows(output, n0.HOSTSIG_PREFIX)
    require(len(signatures) == 1 and
            n0.signature_counts(signatures[0].get("done", ""), 2) == [(0, 1), (1, 1)],
            COMMON, "done", [[0, 1], [1, 1]], signatures, "npusim.log", "postflight")
    core0 = [event["pid"] for event in events if event.get("ph") == "M"
             and event.get("name") == "process_name"
             and event.get("args", {}).get("name") == p5.trace_category(0)]
    require(len(core0) == 1, COMMON, "trace.core0", "one process",
            core0, "events.json", "postflight")
    phases = Counter(event["ph"] for event in events
                     if event.get("pid") == core0[0]
                     and event.get("name") == "Collective_data_v1_prim"
                     and event.get("ph") in {"B", "E"})
    require(phases == {"B": 1, "E": 1}, COMMON, "trace.core0.local_reduce",
            {"B": 1, "E": 1}, phases, "events.json", "postflight")
    return {"core0_local_reduce_intervals": 1, "verified_output_cores": [0, 1]}


def verify_run(args, work, receipt, output, status, probe, expected, actual, cross):
    rows = n0.marker_rows(output, "[P1 PROGRAM IDENTITY] ")
    negative = args.case == "identity-negative"
    loaded = "Loaded Program Format" in output
    completed = "End DONE reception" in output and "[PROTO_WAIT]" not in output
    trace = work / "events.json"
    receipt.update(loaded=loaded, completed=completed,
                   simulation_submission="observed" if completed else "unverified")
    identity_row = {"stage": "program_identity", "resource_key": "npup",
                    "field_path": "sha256", "source": "--program-expected-sha256",
                    "expected": expected, "actual": actual,
                    "bytes": str((work / "program.npup").stat().st_size),
                    "pass": "0" if negative else "1"}
    require(rows == [identity_row], "npup", "identity_marker", identity_row, rows,
            "npusim.log", "postflight")
    receipt["program_identity"] = rows[0]
    if negative:
        require(status == 2 and not loaded and not completed and not trace.exists(),
                "npup", "loader_rejection", "exit 2 before decode/InitPlatform",
                [status, loaded, completed, trace.exists()], "npusim.log", "postflight")
        receipt.update(simulation_submission="zero", output="not_applicable",
                       result="expected_loader_front_rejection")
        return
    require(status == 0 and loaded and completed and trace.is_file(), args.case,
            "completion", "exit 0, loaded Program, DONE and trace",
            [status, loaded, completed, trace.is_file()], "npusim.log", "postflight")
    events = json.loads(trace.read_bytes())["traceEvents"]
    sites = [row for row in n0.marker_rows(output, "[D2D] ") if "link_sites" in row]
    count = "0" if args.profile == "tx8" else "4"
    expected_sites = [{"link_sites": count, "link_units": count}]
    require(sites == expected_sites, args.case, "loader.d2d_links", expected_sites,
            sites, "npusim.log", "postflight")
    receipt["loader_d2d_links"] = sites[0]
    if cross:
        receipt["checks"] = p5.verify_runtime_trace(
            CROSS, json.loads(ORACLE.read_bytes())[CROSS], output, events,
            False, probe["expected_payload_checksum"])
        data = n0.marker_rows(output, "[D2D_DATA] ")
        counts = [(row.get("in_pkts"), row.get("out_pkts"),
                   row.get("out_end_length")) for row in data]
        require(counts == [("8", "8", "128")],
                CROSS, "d2d_data", [["8", "8", "128"]], counts, "npusim.log", "postflight")
        receipt["checks"]["d2d_data"] = data[0]
        entries = [probe["destination"]]
    else:
        receipt["memory"] = n0.validate_memory(output, probe)
        receipt["checks"] = common_trace(events, output)
        entries = probe["verifications"]
    drains = n0.marker_rows(output, n0.GLOBAL_DRAIN_PREFIX)
    expected_drains = [{"router_residual": "0"}, {"d2d_link_residual": "0"}]
    require(drains == expected_drains, args.case, "global_drain", expected_drains,
            drains, "npusim.log", "postflight")
    receipt["checks"]["global_drain"] = drains
    receipt["guards"] = [
        dict(core=item["core"], region=item["region"],
             before_bytes=item["payload_offset_bytes"],
             after_bytes=item["region_size_bytes"] - item["payload_offset_bytes"]
             - item["payload_length_bytes"],
             method="complete C++ payload and both sentinel ranges passed",
             source=PROBE_SOURCE)
        for item in entries
    ]
    receipt.update(output="full_payload_and_guards_passed", result="passed")


def run_case(args, work, receipt):
    cross = args.case == "wafer-cross-die"
    scenario = CROSS if cross else COMMON
    artifact = work / "program.npup"
    artifact.write_bytes(bound(args.program, args.program_sha256))
    hardware = work / "hardware.json"
    hardware.write_bytes(bound(args.hardware, CONFIGS[args.profile]))
    for path, checksum in DEPENDENCIES.items():
        bound(path, checksum)
    receipt["config_sha256"] = CONFIGS[args.profile]
    origin = CONFIG_SOURCE_PATHS[args.profile]
    source_commit = subprocess.check_output(
        ["git", "-C", str(ROOT), "log", "-1", "--format=%H", receipt["commit"], "--", origin],
        text=True).strip()
    source_blob = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", f"{receipt['commit']}:{origin}"],
        text=True).strip()
    source_bytes = subprocess.check_output(
        ["git", "-C", str(ROOT), "cat-file", "blob", source_blob])
    source_sha256 = digest(source_bytes)
    require(source_commit and source_sha256 == CONFIGS[args.profile],
            "binding", "config_source_sha256", CONFIGS[args.profile],
            source_sha256, origin)
    receipt.update(config_source_commit=source_commit, config_source_path=origin,
                   config_source_blob=source_blob, config_source_sha256=source_sha256)
    receipt["effective_mapping"] = {"actor_rank_to_core": {0: 0, 1: 16 if cross else 1},
                                    "address_unit": "byte", "policy": "static fixture",
                                    "selection": "not_applicable", "fallback": "not_applicable"}
    receipt["dependencies"] = (
        {"0_to_16": "synchronous SEND and RECV"} if cross else
        {"0_to_1": {"fsm_id": 0x4e100001, "send_wait": 0x4e200002,
                    "recv_wait": 0x4e200003},
         "1_to_0": {"fsm_id": 0x4e100002, "send_wait": 0x4e200004,
                    "recv_wait": 0x4e200001},
         "rank0_and_rank1": ["RECV", "SEND", "WAIT_RECV", "WAIT_SEND", "LOCAL_REDUCE"]}
    )
    receipt["guard_status"] = "unverified"
    if cross:
        oracle = json.loads(ORACLE.read_bytes())[CROSS]
        probe_path, _ = p5.write_memory_probe(work, CROSS, oracle)
        probe = json.loads(probe_path.read_bytes())
        payload = base64.b64encode(p5.payload_pattern(oracle)).decode("ascii")
        (work / "input.json").write_bytes(encode({"source": probe["source"], "bytes_base64": payload}))
        (work / "expected-output.json").write_bytes(encode(
            {"destination": probe["destination"], "bytes_base64": payload}))
    else:
        probe_path = work / "probe-p6.json"
        probe_path.write_bytes(bound(args.probe, args.probe_sha256))
        probe = json.loads(probe_path.read_bytes())
        require(probe["scenario"] == scenario, "probe", "scenario", scenario,
                probe["scenario"], args.probe)
        (work / "input.json").write_bytes(encode(probe["initializations"]))
        (work / "expected-output.json").write_bytes(encode(probe["verifications"]))
    receipt["resource_checks"] = requests(
        probe, json.loads(hardware.read_bytes()), cross, source=origin)
    receipt["preflight"] = "passed"

    executable = Path(os.environ["WAFERCTL_NPUSIM"])
    actual = digest(artifact.read_bytes())
    # Replace one digit only. All files and the remaining simulator argv are shared.
    expected = ("1" if actual[0] == "0" else "0") + actual[1:] if (
        args.case == "identity-negative") else actual
    argv = [str(executable), "--program", str(artifact),
            "--program-expected-sha256", expected,
            "--hardware-config", str(hardware), "--simulation-config", str(SIMULATION),
            "--mapping-config", str(MAPPING), "--trace-window", "1000000",
            "--p5-memory-probe" if cross else "--p6-memory-probe", str(probe_path)]
    receipt["inputs"] = {
        name: identity(path) for name, path in {
            "npusim": executable, "npup": artifact, "hardware": hardware,
            "simulation": SIMULATION, "mapping": MAPPING, "probe": probe_path,
            "raw_input": work / "input.json", "expected_output": work / "expected-output.json",
            "oracle": ORACLE if cross else Path(n0.__file__),
            "probe_generator": Path(p5.__file__) if cross else args.probe,
        }.items()
    }
    output, status = launch(argv, work / "npusim.log", 540, receipt, "npusim")
    verify_run(args, work, receipt, output, status, probe, expected, actual, cross)
    if receipt["result"] == "passed":
        receipt["guard_status"] = "complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-inputs", type=Path)
    mode.add_argument("--freeze-programs", action="store_true")
    mode.add_argument("--case", choices=("common", "identity-negative", "wafer-cross-die"))
    parser.add_argument("--profile", choices=tuple(CONFIGS))
    for arg in ("hardware", "program", "probe"):
        parser.add_argument(f"--{arg}", type=Path)
    parser.add_argument("--program-sha256")
    parser.add_argument("--probe-sha256")
    parser.add_argument("--attempt", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.prepare_inputs is not None:
        args.prepare_inputs.mkdir()
        reference_inputs(args.prepare_inputs)
        return 0
    work = Path.cwd().resolve()
    run = Path(os.environ["WAFERCTL_RUN_DIR"]).resolve()
    approval = Path(os.environ["WAFERCTL_APPROVAL_RECORD"])
    if (work != run / "work" or os.environ.get("WAFERCTL_STRICT_UTC") != "1"
            or Path(os.environ["WAFERCTL_SOURCE_ROOT"]) != ROOT):
        parser.error("strict managed work directory required")
    if args.case and (not all((args.profile, args.hardware, args.program, args.program_sha256))
                      or (args.case == "wafer-cross-die" and args.profile != "wafer")
                      or (args.case != "wafer-cross-die" and not (args.probe and args.probe_sha256))):
        parser.error("provide profile, hardware, Program and expected SHA, and for common inputs the P6 probe and SHA")
    approved = json.loads(approval.read_bytes())
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD", "HEAD^{tree}"],
                                     text=True).splitlines()
    receipt = dict(schema_version=1, run_id=approved["run_id"], managed_run_dir=str(run),
                   epoch_utc=datetime.now(timezone.utc).isoformat(), attempt=args.attempt,
                   case=args.case or "freeze-programs", profile=args.profile, commit=commit[0],
                   tree=commit[1], approval=identity(approval), argv=sys.argv, cwd=str(work),
                   phase="fixture" if args.freeze_programs else "preflight")
    receipt_path = work / "p1-exec-receipt.json"
    try:
        if args.freeze_programs:
            freeze_programs(work, receipt)
            receipt["result"] = "frozen"
        else:
            run_case(args, work, receipt)
        return 0
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        receipt.update(result="failed", error=error.args[0])
        print(f"P1 EXEC failure: {error}", file=sys.stderr)
        return 1
    finally:
        if "npusim" in receipt:
            receipt["phase"] = "simulator_invoked"
        paths = [work / name for name in
                 ("events.json", "simulation_result_df_pd.txt", "Cchip_1.vcd")]
        receipt["outputs"] = [identity(path) for path in paths if path.is_file()]
        receipt["missing"] = [path.name for path in paths if not path.is_file()]
        with receipt_path.open("xb") as stream:
            stream.write(encode(receipt))


if __name__ == "__main__":
    sys.exit(main())
