# P2 HWIF v1

The TX81 reference and wafer research inputs extend the respective P1 hardware
files with a HWIF object. The inherited small SRAM capacity, widths, and timing
are P1 simulator assumptions. The TX81 specification and measurement entries
record pending values and versions. The tile mask accepts "all" or a list of
enabled global tile IDs.

| Field | Meaning |
| --- | --- |
| die, tile, initiator, spm | Topology and endpoint references. Tile IDs are global. |
| ports, resources, aliases | Logical directed port definitions, canonical resource records, and alternate spellings of a directed port. Aliases do not allocate capacity. |
| owner, shared_group | Canonical physical service owner and contention identity. Each SRAM bank is shared across read and write directions. Directional initiator port budgets are counted once per canonical port. |
| regions | Software address ranges and initiator access policy. Region IDs and bank IDs have separate namespaces. NCC dependency groups use a separate namespace with unresolved TX81 geometry. |
| default, override, final, unit, source | Parameter provenance. Derived values record their owning simulator source. |
| run_id, parent, tile, source_domain, destination_domain, bytes, dependencies, slot, generation | Run and command context. A live parent identifies one SRAM access. Material unavailable at the observation point is null. |
| fragment, direction, address, mask, path, response | Fragment identity within the parent, byte address and per-byte enable values, selected resources and response identity. Live fragments are existing SRAM beats. |
| tick, domain, delta, seq | Raw domain tick, timebase key, SystemC delta or authored fixture delta, and unique run-local sequence. |
| clocks | Exact rational scale in ns per tick. Missing timebase makes cross-domain service totals incomparable. |

## Edges and ownership

submit, accept, enqueue, grant, service_begin, service_end, write, response,
visible, read, last_consume, release, drain, blocked, and failure describe the
point named by the emitting backend. Fragment enqueue and grant share the SRAM
waiter sequence. Address, path and mask come from the actual SRAM request and
beat. Only the existing bank service wait owns a live service interval. Port
pressure and resource hold time can overlap the interval and do not create
another service charge. Intervals are half-open. Write and read edges occur at
storage access. A response describes bytes at the SRAM API. Receiver visibility
and consumer retirement require their own edges.

The controlled request file specifies a two-fragment command, negative cases,
and independently authored interval endpoints. Fragment 0 has raw ticks 4 and
12 in fast at 1/2 ns per tick. Fragment 1 has ticks 2 and 4 in slow at 2 ns per
tick. The half-open union is [2,8) ns with duration 6 ns. These clocks and
intervals belong only to the controlled request backend.

## Replay inputs

Live HWIF runs use the hash-bound common P1 Program, original P6 probe and
CPU expectations, and the selected P2 hardware. The before/after P1 VCD
comparison uses the legacy configuration and its original hash-bound observation
flag. Live causal order and service ownership come from HWIF JSONL.

The controlled CTest stages the repository DRAMSys config path inside its
evidence workspace so the wafer fixture resolves the same relative memspec
reference as the managed live execution.
The live event sink isolates field construction, serialization and writes
from simulator control flow. Functional terminal records include the existing
simulator return code and `correct_exit`. Sink errors are reported separately
on stderr. A failed live postcheck leaves the completed P6 result in
`p6_result`, reports the first postcheck failure and exits nonzero.

The rev3 fault matrix uses the explicit `--p2-hwif-test-sink-edge` option.
The first matching serialization encounters a stream error before the row is
written. Its rejected row appears in the diagnostic and is absent from the
raw event stream, with a corresponding sequence gap. Test-only resource rows
record actual notify calls and Bank, port or lease state at the original
transition. The checker also uses the original P6 verifier, FLOW ledger or
P2P ACK trace for the applicable case. The separate raw-missing test retains
the original event stream after P6 succeeds and checks the original raw path.
