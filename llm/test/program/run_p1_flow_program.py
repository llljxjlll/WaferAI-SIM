#!/usr/bin/env python3
"""Freeze and adjudicate the five managed P1 FLOW Program vectors."""

import argparse
import base64
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import re
import subprocess

from run_p5_endpoint_program import crc32c, payload_pattern


ROOT = Path(__file__).resolve().parents[3]
RUN = "run_cb1f0192070b"
CARD = "bd1efb26df25f11f05c5f08d93bd81f520d20bcbad68caec134b5807969f0e92"
BASE = {
    "hardware.json": ("llm/test/program/p1_wafer_research.json",
                      "941d42c2e8fdd2f60665339a1d7ab9b4baeeefc662d350d0dfe34ca5aa68c55b"),
    "simulation.json": ("llm/test/sram/simulation.json",
                        "32bce414f159454eff62612d46ffb2d9b85d75fad8e31973af94329bb7b5ce3c"),
    "mapping.spec": ("llm/test/default/mapping.spec",
                     "99a357b646bc6d0d81ac188c8bfffcbf6ab8f8f72a5d262fe81624f6f9a9a66c"),
}
ORACLE = ROOT / "llm/test/program/p5_endpoint_oracle.json"
ORACLE_SHA = "831e6c467c1710156cdd83ee838a0e07dcb514109384141467b5db2d19ee0c58"
CASES = {
    "p1-flow-normal": ("--p1-flow-normal", 128, 0, 0),
    "p1-flow-bounded": ("--p1-flow-fill", 2048, 0, 1024),
    "p1-flow-persistent": ("--p1-flow-fill", 2048, 0, -1),
    "p1-flow-early-reuse": ("--p1-flow-early-reuse", 2048, 128, 0),
    "p1-flow-behavioral": ("--p1-flow-fill", 2048, 0, 1024),
}
SOURCE_OFFSET = 17
SLOT_OFFSET = 19
SLOT_ADDRESS = 12288 + SLOT_OFFSET
SECOND_SOURCE_OFFSET = 2305
REGION = 4096
SENTINEL = 165
FIRST_FSM = 0x50015001


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def identity(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest, "bytes": path.stat().st_size}


def bound(path, digest):
    require(identity(path)["sha256"] == digest, f"identity changed: {path}")
    return path.read_bytes()


def write_json(path, document):
    with path.open("x") as stream:
        json.dump(document, stream, sort_keys=True, indent=2)
        stream.write("\n")


def encoded(payload):
    return base64.b64encode(payload).decode("ascii")


def vector(case):
    fixture, first_size, second_size, reopen = CASES[case]
    historical = json.loads(bound(ORACLE, ORACLE_SHA))["cross_die_sram_sync_128"]
    require((historical["source_core"], historical["destination_core"],
             historical["source_offset_bytes"], historical["destination_offset_bytes"],
             historical["destination_sentinel_byte"]) == (0, 16, SOURCE_OFFSET,
                                                         SLOT_OFFSET, SENTINEL),
            "historical P5 vector changed")
    seeded_size = (SECOND_SOURCE_OFFSET - SOURCE_OFFSET + second_size
                   if second_size else first_size)
    seed_bytes = payload_pattern(dict(historical, send_length_bytes=seeded_size))
    first = seed_bytes[:first_size]
    second = seed_bytes[-second_size:] if second_size else b""
    require(not second_size or first[:second_size] != second,
            "reuse generations must differ at the same destination address")
    final = second + first[second_size:]
    if reopen == -1:
        final = bytes([SENTINEL]) * first_size
    source = bytearray([SENTINEL]) * REGION
    source[SOURCE_OFFSET:SOURCE_OFFSET + seeded_size] = seed_bytes
    destination = bytearray([SENTINEL]) * REGION
    destination_payload = (bytes(value ^ 0xff for value in final)
                           if reopen == -1 else final)
    destination[SLOT_OFFSET:SLOT_OFFSET + len(final)] = destination_payload
    consumers = {str(0x110000): first.hex()}
    if second_size:
        consumers[str(0x112000)] = second.hex()
    if reopen == -1:
        consumers = {}
    probe = {
        "version": 1, "format": "p6-p5-compatible-multi-region-v1",
        "scenario": fixture.removeprefix("--"),
        "initializations": [{
            "space": "SRAM", "core": 0, "region": "input",
            "region_size_bytes": REGION, "offset_bytes": SOURCE_OFFSET,
            "length_bytes": seeded_size, "prefill_byte": SENTINEL,
            "pattern": {"kind": "affine_u8_v1",
                        "seed": historical["payload_pattern_seed"],
                        "multiplier": historical["payload_pattern_multiplier"],
                        "quarter_step": 1, "reduction_boundary_patch": False},
            "bytes_base64": encoded(seed_bytes), "checksum": crc32c(seed_bytes),
        }],
        "verifications": [{
            "core": 16, "region": "comm", "region_size_bytes": REGION,
            "payload_offset_bytes": SLOT_OFFSET,
            "payload_length_bytes": len(final), "prefill_byte": SENTINEL,
            "expected_bytes_base64": encoded(final),
            "expected_checksum": crc32c(final),
            "verify_all_bytes_outside_payload": True,
        }],
    }
    return probe, {"source": source.hex(), "destination": destination.hex(),
                   "consumers": consumers, "generations": [first.hex()] +
                   ([second.hex()] if second_size else [])}


def config_deltas(base):
    hardware = json.loads(base["hardware.json"])
    simulation = json.loads(base["simulation.json"])
    c2c = hardware["die_ports"]["c2c"]
    deltas = []
    for field in ("mode", "safety", "saf_buffer_depth", "link_inflight_depth",
                  "rx_buffer_depth", "ctrl_buffer_depth"):
        deltas.append({"file": "hardware.json", "path": f"die_ports.c2c.{field}",
                       "before": c2c.pop(field), "operation": "remove"})
    c2c["backend"] = "behavioral"
    deltas.append({"file": "hardware.json", "path": "die_ports.c2c.backend",
                   "after": "behavioral", "operation": "add"})
    require(simulation["noc"]["use_beha_noc"] is False, "base is not cycle NoC")
    simulation["noc"]["use_beha_noc"] = True
    deltas.append({"file": "simulation.json", "path": "noc.use_beha_noc",
                   "before": False, "after": True, "operation": "replace"})
    return hardware, simulation, deltas


def freeze(directory, attempt):
    directory.mkdir()
    base = {name: bound(ROOT / path, digest)
            for name, (path, digest) in BASE.items()}
    plan = {
        "schema": "p1-flow-vectors-v1", "run": RUN, "attempt": attempt,
        "card_sha256": CARD,
        "base_files": {name: identity(ROOT / path)
                       for name, (path, _) in BASE.items()},
        "p5_oracle": identity(ORACLE), "vectors": {},
        "static_reuse_control_option": "--p1-flow-ordered-reuse",
    }
    for name, (fixture, first, second, reopen) in CASES.items():
        case_dir = directory / name
        case_dir.mkdir()
        deltas = []
        if name == "p1-flow-behavioral":
            hardware, simulation, deltas = config_deltas(base)
            write_json(case_dir / "hardware.json", hardware)
            write_json(case_dir / "simulation.json", simulation)
        else:
            for file in ("hardware.json", "simulation.json"):
                (case_dir / file).write_bytes(base[file])
        (case_dir / "mapping.spec").write_bytes(base["mapping.spec"])
        probe, expected = vector(name)
        write_json(case_dir / "probe.json", probe)
        write_json(case_dir / "input.json", probe["initializations"])
        write_json(case_dir / "expected-output.json", expected)
        write_json(case_dir / "observation.json",
                   {"run": RUN, "case": name, "attempt": attempt})
        plan["vectors"][name] = {
            "files": {path.name: identity(path) for path in sorted(case_dir.iterdir())},
            "fixture_option": fixture, "source_core": 0, "destination_core": 16,
            "directed_routers": [11, 24], "source_offset_bytes": SOURCE_OFFSET,
            "destination_offset_bytes": SLOT_OFFSET, "slot_address": SLOT_ADDRESS,
            "payload_bytes": [first] + ([second] if second else []),
            "first_gate_cycle": 1 if reopen else None,
            "first_open_cycle": reopen if reopen > 0 else None,
            "persistent_gate": reopen < 0, "config_deltas": deltas,
        }
    write_json(directory / "plan.json", plan)


def parse_edge(line):
    fields = dict(token.split("=", 1) for token in line.split()[1:])
    for key, value in fields.items():
        if key != "payload" and key != "valid" and re.fullmatch(r"-?[0-9]+", value):
            fields[key] = int(value)
    return fields


def wire_key(edge):
    return tuple(edge.get(field) for field in
                 ("wire", "type", "src", "dst", "tag", "subflow", "seq", "tail"))


def check_links(edges, catalog, behavioral, positive):
    """Reconcile the registered boundaries in simulation event order."""
    router_out = {(link["src_router"], link["src_dir"]): link["link"]
                  for link in catalog.values()}
    router_in = {(link["dst_router"], link["dst_dir"]): link["link"]
                 for link in catalog.values()}
    counts = defaultdict(Counter)
    wires = defaultdict(Counter)
    maxima = defaultdict(Counter)
    for edge in edges:
        event = edge["event"]
        idx = edge.get("link")
        if "router" in edge:
            direction = (edge["router"], edge["dir"])
            idx = (router_in if event.endswith("_ingress") else router_out)[direction]
        if idx not in catalog:
            continue
        link = catalog[idx]
        values = counts[idx]
        values[event] += 1
        if "wire" in edge:
            wires[idx, event][wire_key(edge)] += 1
        if behavioral:
            if event in ("behavioral_data_release", "behavioral_ctrl_release"):
                require(edge["maturity_cycle"] * catalog[idx]["cycle_ticks"] <= edge["tick"],
                        f"behavioral release before maturity on link {idx}")
            if event == "link_state":
                for kind, occupancy in (("data", "inflight"), ("ctrl", "control")):
                    cap = link["event_capacity"]
                    if kind == "data":
                        next_ready = edge["next_ready"]
                    else:
                        next_ready = edge["next_ctrl_ready"]
                    require(edge[occupancy] + edge[f"{kind}_commit"] + next_ready <= cap,
                            f"behavioral ready overcommitted {kind} on link {idx}")
                    require(edge[occupancy] == values[f"behavioral_{kind}_capture"] -
                            values[f"behavioral_{kind}_release"],
                            f"behavioral {kind} occupancy differs on link {idx}")
                    valid = edge["in_valid"] if kind == "data" else edge["in_ctrl_valid"]
                    require(not valid or edge[f"{kind}_grant"],
                            f"behavioral {kind} registered grant missing on link {idx}")
                    maxima[idx][occupancy] = max(maxima[idx][occupancy], edge[occupancy])
            if event in ("router_data_send", "router_ctrl_send"):
                require(edge["ready"] == 1, f"behavioral send with ready low on link {idx}")
            continue

        for kind, capture, release, cap_field in (
            ("data", "saf_capture", "saf_release_credit_emit", "saf_capacity"),
            ("ctrl", "ctrl_capture", "ctrl_release_credit_emit", "ctrl_capacity"),
        ):
            sent = values[f"router_{kind}_send"]
            received = values[f"router_{kind}_credit_receive"]
            capacity = link[cap_field]
            available = capacity - sent + received
            launched = sent - values[capture]
            occupied = values[capture] - values[release]
            returned = values[release] - received
            require(min(available, launched, occupied, returned) >= 0 and
                    available + launched + occupied + returned == capacity,
                    f"credit conservation failed on link {idx} {kind} at {edge['tick']}")
            if event in (f"router_{kind}_send", f"router_{kind}_credit_receive"):
                require(edge["available"] == available,
                        f"router credit differs from recomputation on link {idx} {kind}")
        inflight = values["saf_release_credit_emit"] - values["inflight_arrive"]
        rx = values["inflight_arrive"] - values["rx_release"]
        require(0 <= inflight <= link["inflight_capacity"] and 0 <= rx <= link["rx_capacity"],
                f"inflight/RX conservation failed on link {idx}")
        if event == "inflight_arrive":
            require(edge["maturity_cycle"] * link["cycle_ticks"] <= edge["tick"],
                    f"inflight arrival before maturity on link {idx}")
        if event == "link_state":
            occupancy = {
                "saf": values["saf_capture"] - values["saf_release_credit_emit"],
                "inflight": inflight, "rx": rx,
                "control": values["ctrl_capture"] - values["ctrl_release_credit_emit"],
            }
            for field, amount in occupancy.items():
                require(edge[field] == amount, f"{field} disagrees with edges on link {idx}")
                maxima[idx][field] = max(maxima[idx][field], amount)
        if event == "link_terminal":
            require(edge["saf"] == values["saf_capture"] - values["saf_release_credit_emit"]
                    and edge["inflight"] == inflight and edge["rx"] == rx
                    and edge["control"] == values["ctrl_capture"] - values["ctrl_release_credit_emit"],
                    f"terminal link queues differ on link {idx}")
        if event == "router_terminal":
            for kind, cap_field in (("data", "saf_capacity"), ("ctrl", "ctrl_capacity")):
                require(edge[f"{kind}_available"] == link[cap_field] -
                        values[f"router_{kind}_send"] + values[f"router_{kind}_credit_receive"],
                        f"terminal router {kind} credits differ on link {idx}")

    if positive:
        for idx in catalog:
            for events in (
                ("router_data_send", "behavioral_data_capture",
                 "behavioral_data_release", "router_data_ingress")
                if behavioral else
                ("router_data_send", "saf_capture", "saf_release_credit_emit",
                 "inflight_arrive", "rx_release", "router_data_ingress"),
                ("router_ctrl_send", "behavioral_ctrl_capture",
                 "behavioral_ctrl_release", "router_ctrl_ingress")
                if behavioral else
                ("router_ctrl_send", "ctrl_capture", "ctrl_release_credit_emit",
                 "router_ctrl_ingress"),
            ):
                require(all(wires[idx, name] == wires[idx, events[0]] for name in events),
                        f"wire identity changed across link {idx}: {events}")
    return {"event_counts": counts, "occupancy_maxima": maxima}


def verify(case, status, edges, expected, receipt):
    by_event = defaultdict(list)
    for edge in edges:
        by_event[edge["event"]].append(edge)

    def one(event, **key):
        matches = [edge for edge in by_event[event]
                   if all(edge.get(field) == value for field, value in key.items())]
        require(len(matches) == 1, f"expected one {event} {key}, observed {len(matches)}")
        return matches[0]

    marker = one("program_before_submit")
    require(marker["tick"] == 0 and marker["run"] == RUN and marker["case"] == case
            and marker["attempt"] == receipt["attempt"]
            and marker["program_sha256"] == receipt["inputs"]["program.npup"]["sha256"]
            and marker["cycle_ticks"] == 2 * marker["ticks_per_ns"],
            "Program start marker differs from frozen binding")
    terminal = one("simulation_terminal")
    p = case == "p1-flow-persistent"
    behavioral = case == "p1-flow-behavioral"
    _, first_size, second_size, reopen = CASES[case]
    require(marker["gate_reopen_cycle"] == reopen and marker["behavioral"] == behavioral,
            "effective gate/backend differs from frozen case")
    link = one("link_binding", selected=1)
    require(link["src_router"] == 11 and link["dst_router"] == 24,
            "selected directed port does not match the frozen route")
    catalog = {entry["link"]: dict(entry, cycle_ticks=marker["cycle_ticks"])
               for entry in by_event["link_binding"]}
    require(len(catalog) == 4 and len(by_event["link_terminal"]) == 4,
            "full directed link mapping or terminal state missing")
    receipt["link_ledger"] = check_links(edges, catalog, behavioral, not p)

    selected = link["link"]
    release = "behavioral_data_release" if behavioral else "rx_release"
    delivered = [edge for edge in by_event[release]
                 if edge["link"] == selected and edge.get("endpoint") == 1]
    blocked = [edge for edge in by_event["router_data_block"]
               if (edge["router"], edge["dir"]) == (11, link["src_dir"])]
    states = [edge for edge in by_event["link_state"] if edge["link"] == selected]
    if reopen:
        require(any(edge["gate"] and edge["remote_ready"] for edge in states),
                "no observed closed gate over actual downstream ready")
        require(bool(by_event["admission_ack_receive"]) and bool(blocked),
                "no independent admission/visible upstream backpressure while gated")
    if reopen > 0:
        reopen_tick = reopen * marker["cycle_ticks"]
        require(any(edge["tick"] < reopen_tick for edge in blocked) and
                all(edge["tick"] >= reopen_tick for edge in delivered),
                "missing stop/resume at the frozen window")
    if reopen and not behavioral:
        require(any(edge["gate"] and edge["saf"] == link["saf_capacity"]
                    and edge["inflight"] == link["inflight_capacity"]
                    and edge["rx"] == link["rx_capacity"] for edge in states)
                and any(edge["available"] == 0 for edge in blocked),
                "closed gate did not propagate through RX/inflight/SAF to source credit")
    if behavioral:
        require(link["group_service"] == 0 and
                any(edge["gate"] and edge["mature"] and
                    not edge["next_ready"] and edge["inflight"] > 0 for edge in states),
                "behavioral endpoint maturity and registered backpressure missing")

    source = one("sram_terminal", core=0)
    destination = one("sram_terminal", core=16)
    require(source["payload"] == expected["source"] and source["valid"] == "01" * REGION,
            "source byte layout or either guard differs")
    require(destination["payload"] == expected["destination"] and
            destination["valid"] == "01" * REGION,
            "destination byte layout or either guard differs")
    if p:
        require(status == 3 and terminal["watchdog"] == 1 and
                terminal["watchdog_cycle"] - terminal["last_progress_cycle"] >
                marker["watchdog_cycles"] and
                not delivered and one("link_terminal", link=selected)["residual"] > 0
                and one("consumer_terminal", epoch=1)["present"] == 0
                and "[PROTO_WAIT]" in receipt["npusim_markers"],
                "persistent vector did not reach the simulator's protocol watchdog")
        receipt["blocker"] = {"link": selected, "router": 11, "dir": link["src_dir"],
                              "terminal": terminal, "last_router_block": blocked[-1]}
        return

    require(status == 0 and terminal["watchdog"] == 0, f"unexpected simulator exit {status}")
    require(len(delivered) == (first_size + second_size) // 16,
            "wrong number of delivered physical fragments")
    require(all(edge["residual"] == 0 for edge in by_event["link_terminal"] +
                by_event["router_terminal"]) and
            source["endpoint_residual"] == destination["endpoint_residual"] == 0,
            "link, router or endpoint residual at successful end")
    for binding in catalog.values():
        router = one("router_terminal", router=binding["src_router"], dir=binding["src_dir"])
        require(router["data_available"] == binding["saf_capacity"] and
                router["ctrl_available"] == binding["ctrl_capacity"] and
                router["data_queued"] == router["ctrl_queued"] == 0,
                "terminal credit or output queue imbalance")
    chain = []
    for epoch, payload in enumerate(expected["generations"], start=1):
        fsm = FIRST_FSM + epoch - 1
        tx = one("tx_submit", core=0, fsm=fsm)
        rx = one("rx_submit", core=16, fsm=fsm)
        write = one("noc_write_request", core=16, fsm=fsm)
        visible = one("noc_write_return", core=16, fsm=fsm)
        admission = one("admission_ack_send", core=16, fsm=fsm)
        admitted = one("admission_ack_receive", core=0, fsm=fsm)
        completion = one("completion_ack_send", core=16, fsm=fsm)
        completed = one("completion_ack_receive", core=0, fsm=fsm)
        release_wait = one("endpoint_wait_exit", core=16, fsm=fsm)
        one("endpoint_wait_exit", core=0, fsm=fsm)
        reads = [edge for edge in by_event["sram_return"]
                 if edge["core"] == 16 and edge["initiator"] == 2
                 and edge["command"] == 0 and edge["address"] == SLOT_ADDRESS]
        require(len(reads) >= epoch, f"epoch {epoch} consumer did not read SRAM")
        read = reads[epoch - 1]
        source_reads = [edge for edge in by_event["sram_return"]
                        if edge["core"] == 0 and edge["initiator"] == 1
                        and edge["command"] == 0 and edge["payload"] == payload
                        and edge["tick"] <= tx["tick"]]
        require(len(source_reads) == 1, f"epoch {epoch} actual source SRAM bytes missing")
        retire = one("sram_lease_exit", core=16, lease=read["lease"])
        hbm = one("consumer_terminal", epoch=epoch)
        fragments = [edge for edge in delivered if edge["tag"] == tx["tag"]]
        require(len(fragments) == len(payload) // 32 and
                [edge["seq"] for edge in fragments] == list(range(1, len(fragments) + 1))
                and fragments[-1]["tail"] == 1,
                f"epoch {epoch} fragment order/tail mismatch")
        require(write["address"] == visible["address"] == rx["address"] == SLOT_ADDRESS
                and write["token"] == visible["token"] == rx["token"]
                and write["generation"] == visible["generation"] == rx["generation"]
                and tx["generation"] > 0 and rx["generation"] > 0,
                f"epoch {epoch} SRAM slot/token/generation binding missing")
        require(marker["tick"] <= tx["tick"] <= admission["tick"] <= admitted["tick"]
                <= fragments[0]["tick"] <= fragments[-1]["tick"] <= write["tick"]
                <= visible["tick"] <= completion["tick"] <= completed["tick"]
                and visible["tick"] <= release_wait["tick"] <= read["tick"] <= retire["tick"],
                f"epoch {epoch} ACK/write/read causality differs")
        require(read["payload"] == payload and
                hbm["present"] == len(payload) // 2 and
                hbm["payload"] == expected["consumers"][str(hbm["address"])] == payload,
                f"epoch {epoch} actual SRAM or consumer HBM bytes differ")
        observed_writes = [edge for edge in by_event["sram_return"]
                           if edge["initiator"] == 3 and edge["address"] == SLOT_ADDRESS
                           and edge["tick"] == visible["tick"] and edge["payload"] == payload]
        require(len(observed_writes) == 1, f"epoch {epoch} SRAM write bytes missing")
        chain.append({"epoch": epoch, "write_request": write,
                      "write_return": visible, "first_and_last_sram_read": read,
                      "source_read": source_reads[0],
                      "reader_retire": retire, "admission_ack": [admission, admitted],
                      "completion_ack": [completion, completed], "terminal_consumer": hbm})
    receipt["transaction_chain"] = chain
    if second_size:
        first, second = chain
        require(second["write_request"]["tick"] < first["reader_retire"]["tick"]
                <= second["write_return"]["tick"],
                "second write did not request early and remain pending until reader retirement")
        require(any(edge["core"] == 16 and
                    edge["blocking_lease"] == first["reader_retire"]["lease"] and
                    second["write_request"]["tick"] <= edge["tick"] <
                    first["reader_retire"]["tick"]
                    for edge in by_event["sram_hazard_wait"]),
                "no recorded second-write wait on the generation-one reader lease")


def execute(args):
    work = Path.cwd()
    receipt = {"schema": "p1-flow-case-v1", "run": RUN, "case": args.case,
               "role": args.role, "attempt": args.attempt,
               "managed_run": os.environ["WAFERCTL_RUN_DIR"], "cwd": str(work),
               "result": "failed", "inputs": {}}
    try:
        plan = json.loads(bound(args.plan, args.plan_sha256))
        require((plan["run"], plan["attempt"], plan["card_sha256"]) ==
                (RUN, args.attempt, CARD), "plan differs from approved run/card/attempt")
        for name, entry in plan["vectors"][args.case]["files"].items():
            require(Path(name).name == name, f"unsafe planned file name {name}")
            target = work / name
            with target.open("xb") as stream:
                stream.write(bound(Path(entry["path"]), entry["sha256"]))
            receipt["inputs"][name] = identity(target)
        artifact = work / "program.npup"
        with artifact.open("xb") as stream:
            stream.write(bound(args.program, args.program_sha256))
        receipt["inputs"]["program.npup"] = identity(artifact)
        executable = Path(os.environ["WAFERCTL_NPUSIM"])
        fixture = Path(os.environ["WAFERCTL_PROGRAM_FIXTURE"])
        receipt["inputs"]["npusim"] = identity(executable)
        receipt["inputs"]["fixture"] = identity(fixture)
        require(receipt["inputs"]["npusim"]["sha256"] == args.npusim_sha256 and
                receipt["inputs"]["fixture"]["sha256"] == args.fixture_sha256,
                "managed build executable identity differs from written authorization")
        argv = [str(executable), "--program", str(artifact),
                "--program-expected-sha256", args.program_sha256,
                "--hardware-config", str(work / "hardware.json"),
                "--simulation-config", str(work / "simulation.json"),
                "--mapping-config", str(work / "mapping.spec"),
                "--trace-window", "1000000", "--p6-memory-probe", str(work / "probe.json"),
                "--p1-flow-observation", str(work / "observation.json")]
        receipt["npusim"] = {"argv": argv, "cwd": str(work)}
        with (work / "npusim.stdout").open("xb") as out, (work / "npusim.stderr").open("xb") as err:
            completed = subprocess.run(argv, stdout=out, stderr=err, check=False)
        receipt["npusim"]["exit"] = completed.returncode
        raw = (work / "npusim.stdout").read_text(errors="replace")
        errors = (work / "npusim.stderr").read_text(errors="replace")
        receipt["npusim_markers"] = [token for token in ("[PROTO_WAIT]", "[HOSTSIG]")
                                      if token in raw or token in errors]
        with (work / "flow.edges.jsonl").open("x") as ledger:
            edges = [parse_edge(line) for line in raw.splitlines() if line.startswith("[P1_FLOW] ")]
            for edge in edges:
                ledger.write(json.dumps(edge, sort_keys=True) + "\n")
        require(all((work / name).is_file() and (work / name).stat().st_size > 0
                    for name in ("events.json", "Cchip_1.vcd")),
                "events or VCD missing; inspect simulator logs and exit")
        expected = json.loads((work / "expected-output.json").read_bytes())
        verify(args.case, completed.returncode, edges, expected, receipt)
        receipt["result"] = "passed"
    except (OSError, ValueError, KeyError) as error:
        receipt["failure"] = str(error)
    finally:
        receipt["outputs"] = {name: identity(work / name)
                              for name in ("npusim.stdout", "npusim.stderr",
                                           "flow.edges.jsonl", "events.json", "Cchip_1.vcd")
                              if (work / name).is_file()}
        write_json(work / "p1-flow-receipt.json", receipt)
    print(f"{args.case}: {receipt['result']} {receipt.get('failure', '')}", flush=True)
    return 0 if receipt["result"] == "passed" else 1


def selftest():
    bounded_probe, bounded_reference = vector("p1-flow-bounded")
    require(vector("p1-flow-behavioral") == (bounded_probe, bounded_reference),
            "behavioral case must share the bounded logical input and expected output")
    require(vector("p1-flow-persistent")[0]["initializations"] ==
            bounded_probe["initializations"], "persistent source differs from bounded source")
    _, early = vector("p1-flow-early-reuse")
    require(len(early["consumers"]) == 2 and
            early["generations"][0][:256] != early["generations"][1],
            "reuse input does not distinguish writer generations")
    catalog = {0: {"link": 0, "src_router": 11, "src_dir": 1, "dst_router": 24, "dst_dir": 0,
                   "saf_capacity": 1, "inflight_capacity": 1, "rx_capacity": 1,
                   "ctrl_capacity": 1, "cycle_ticks": 2}}
    send = {"event": "router_data_send", "router": 11, "dir": 1, "available": 0, "tick": 2}
    capture = {"event": "saf_capture", "link": 0, "tick": 4}
    release = {"event": "saf_release_credit_emit", "link": 0, "tick": 6}
    returned = dict(send, event="router_data_credit_receive", available=1, tick=8)
    check_links([send, capture, release, returned], catalog, False, False)
    try:
        check_links([send, capture, returned], catalog, False, False)
    except ValueError:
        print("P1 FLOW runner selftest passed (no simulator activity)")
        return 0
    raise ValueError("credit recomputation accepted a return before queue release")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    entry = parser.add_mutually_exclusive_group(required=True)
    entry.add_argument("--freeze", type=Path)
    entry.add_argument("--case", choices=CASES)
    entry.add_argument("--selftest", action="store_true")
    parser.add_argument("--attempt", type=int, choices=(1, 2))
    parser.add_argument("--role", choices=("developer", "reviewer"))
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--program", type=Path)
    parser.add_argument("--program-sha256")
    parser.add_argument("--npusim-sha256")
    parser.add_argument("--fixture-sha256")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if args.attempt is None:
        parser.error("--attempt is required for vector freezing and managed execution")
    if args.freeze:
        freeze(args.freeze.resolve(), args.attempt)
        return 0
    if not all((args.role, args.plan, args.plan_sha256, args.program, args.program_sha256,
                args.npusim_sha256, args.fixture_sha256)):
        parser.error("managed execution requires role, plan, Program and all artifact digests")
    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
