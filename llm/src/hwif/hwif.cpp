#include "hwif/hwif.h"

#include "defs/spec.h"
#include "die/port.h"
#include "memory/sram/sram_region.h"

#include <systemc>
#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>

namespace hwif {
namespace {

std::ofstream events;
std::string output_path;
std::string run;
Json effective;
Json repeated;
uint64_t sequence = 0;
bool enabled = false;
bool sink_failed = false;
std::string test_sink_edge;
bool test_fault_fired = false;

std::string TileKey(uint64_t tile) {
    return "tile/" + std::to_string(tile);
}

Json File(const std::string &path) {
    std::ifstream stream(path);
    if (!stream)
        throw std::runtime_error("HWIF cannot open " + path);
    return Json::parse(stream);
}

Json Provenance(const Json &fallback, const Json &node, const char *field,
                const Json &value, const char *unit, const std::string &source) {
    const bool override = node.contains(field);
    return {{"default", fallback}, {"override", override ? node.at(field) : Json()},
            {"final", value}, {"unit", unit},
            {"source", override ? source + "/" + field : "simulator default"}};
}

Json Raw(const std::string &identity, const char *edge, const std::string &domain,
         uint64_t tick, uint64_t delta, uint64_t seq, Json fields) {
    fields.update(Json{{"run_id", identity}, {"edge", edge}, {"domain", domain},
                       {"tick", tick}, {"delta", delta}, {"seq", seq}});
    return fields;
}

} // namespace

std::string PortKey(int tile, sram::Initiator initiator, sram::Command command) {
    return TileKey(tile) + "/spm/" + sram::ToString(initiator) +
           (command == sram::Command::kRead ? "/read" : "/write");
}

std::string BankKey(int tile, uint64_t bank) {
    return TileKey(tile) + "/spm/bank/" + std::to_string(bank);
}

std::string AccessKey(int tile, uint64_t request) {
    return TileKey(tile) + "/access/" + std::to_string(request);
}

Json Expand(const Json &hardware) {
    const auto &spec = hardware.at("hwif");
    if (spec.at("schema") != "p2-hwif-config-v1")
        throw std::invalid_argument("HWIF unsupported hwif.schema " + spec.at("schema").dump());
    const auto &mask = spec.at("tile_mask");
    std::set<int> enabled;
    if (mask != "all") {
        if (!mask.is_array())
            throw std::invalid_argument("HWIF hwif.tile_mask requires all or an array");
        for (const auto &item : mask) {
            if (!item.is_number_integer() || item < 0 || item >= TOTAL_CORES ||
                !enabled.insert(item.get<int>()).second)
                throw std::invalid_argument("HWIF hwif.tile_mask invalid tile/" + item.dump());
        }
    }

    const auto empty = Json::object();
    const auto memory = hardware.value("memory", empty);
    const auto global_sram = memory.value("sram", empty);
    auto &registry = sram::ConfigRegistry::Instance();
    Json table = {{"schema", "p2-hwif-effective-v1"}, {"profile", spec.at("profile")},
                  {"version", spec.at("version")}, {"reference", spec.at("reference")},
                  {"tile_mask", mask}, {"tile", empty}, {"ports", empty},
                  {"resources", empty}, {"aliases", spec.at("aliases")},
                  {"edge_endpoints", empty}, {"die", empty}};
    table["backend"] = {{"spm", "systemc_access_unit"},
                         {"d2d", g_d2d_cfg.backend == BACKEND_CYCLE ? "cycle" : "behavioral"},
                         {"memory", g_memory_system_active ? "distributed_hbm" : "legacy_private"}};
    table["counts"] = {{"dies", DIE_COUNT}, {"tiles", TOTAL_CORES},
                       {"host_lanes", g_host_attach.n_lanes},
                       {"d2d_directions", g_d2d_links.size()}, {"hbm_stacks", g_hbm_stacks.size()}};
    for (int die = 0; die < DIE_COUNT; ++die)
        table["die"][std::to_string(die)] = {{"x", die % DIE_X}, {"y", die / DIE_X}};
    for (int tile = 0; tile < TOTAL_CORES; ++tile) {
        const std::string key = TileKey(tile);
        const auto &cfg = registry.ForCore(tile);
        auto resolved_sram = global_sram;
        Json core_sram = empty;
        size_t override_index = 0;
        const auto &cores = hardware.at("cores");
        for (size_t index = 0; index < cores.size(); ++index) {
            const auto &core = cores.at(index);
            if (core.value("id", static_cast<int>(index)) == tile && core.contains("sram")) {
                core_sram = core.at("sram");
                override_index = index;
                resolved_sram.merge_patch(core_sram);
            }
        }
        const auto parameter = [&](const char *field, const Json &fallback,
                                   const Json &value, const char *unit) {
            const std::string source = core_sram.contains(field)
                ? "/cores/" + std::to_string(override_index) + "/sram" : "/memory/sram";
            return Provenance(fallback, resolved_sram, field, value, unit, source);
        };
        const sram::Config defaults;
        Json spm = {
            {"capacity_bytes", parameter("capacity_bytes", memory.value("sram_size", uint64_t{0}),
                                         cfg.capacity_bytes, "B")},
            {"bank_count", parameter("bank_count", defaults.bank_count, cfg.bank_count, "bank")},
            {"bank_interleave_bytes", parameter("bank_interleave_bytes",
                                   defaults.bank_interleave_bytes, cfg.bank_interleave_bytes, "B")},
            {"allocation_alignment_bytes", parameter("allocation_alignment_bytes",
                             defaults.allocation_alignment_bytes, cfg.allocation_alignment_bytes, "B")},
            {"queue_depth", parameter("queue_depth", defaults.queue_depth, cfg.queue_depth, "request")},
            {"read_base_latency_cycles", parameter("read_base_latency_cycles",
                         defaults.read_base_latency_cycles, cfg.read_base_latency_cycles, "cycle")},
            {"write_base_latency_cycles", parameter("write_base_latency_cycles",
                         defaults.write_base_latency_cycles, cfg.write_base_latency_cycles, "cycle")},
            {"real_data_path", parameter("real_data_path", false, cfg.real_data_path, "boolean")}
        };
        if (!resolved_sram.contains("capacity_bytes") && memory.contains("sram_size"))
            spm["capacity_bytes"] = Provenance(0, memory, "sram_size", cfg.capacity_bytes,
                                               "B", "/memory");
        Json regions = Json::array();
        for (const auto &region : cfg.regions) {
            Json access = Json::array();
            for (const auto initiator : region.access)
                access.push_back(sram::ToString(initiator));
            regions.push_back({{"name", region.name}, {"base", region.base_bytes},
                               {"bytes", region.size_bytes}, {"access", access}});
        }
        table["tile"][key] = {{"die", tile / CORES_PER_DIE}, {"tile", tile},
                               {"enabled", mask == "all" || enabled.count(tile) != 0},
                               {"spm", spm}, {"regions", regions},
                               {"host_gateway", g_host_attach.core_lane.at(tile)}};
        for (uint64_t bank = 0; bank < cfg.bank_count; ++bank) {
            const auto owner = BankKey(tile, bank);
            table["resources"][owner] = {{"kind", "spm_bank"}, {"bank", bank},
                                         {"shared_group", owner}, {"directions", {"read", "write"}}};
        }
        const std::array<std::pair<sram::Initiator, sram::InitiatorPortConfig>, 5> ports = {{
            {sram::Initiator::kCompute, cfg.compute}, {sram::Initiator::kDte, cfg.dte},
            {sram::Initiator::kLsu, cfg.lsu}, {sram::Initiator::kNocRx, cfg.noc_rx},
            {sram::Initiator::kLegacy, cfg.legacy}
        }};
        for (const auto &[initiator, port] : ports) {
            const std::string name = sram::ToString(initiator);
            for (const auto cmd : {sram::Command::kRead, sram::Command::kWrite}) {
                const std::string direction = sram::ToString(cmd);
                const auto canonical = PortKey(tile, initiator, cmd);
                const auto &selected = cmd == sram::Command::kRead ? port.read : port.write;
                const auto values = resolved_sram.value("ports", empty).value(name, empty)
                                      .value(direction, empty);
                const auto local_values = core_sram.value("ports", empty).value(name, empty)
                                      .value(direction, empty);
                const auto value = [&](const char *field, uint32_t fallback,
                                       uint32_t selected_value, const char *unit) {
                    const std::string source = local_values.contains(field)
                        ? "/cores/" + std::to_string(override_index) + "/sram" : "/memory/sram";
                    return Provenance(fallback, values, field, selected_value, unit,
                                      source + "/ports/" + name + "/" + direction);
                };
                table["ports"][canonical] = {{"tile", tile}, {"initiator", name},
                    {"direction", direction}, {"resource", canonical}, {"endpoint", key + "/spm"}};
                table["resources"][canonical] = {{"kind", "spm_port"}, {"shared_group", canonical},
                    {"count", value("count", 1, selected.count, "port")},
                    {"width", value("width_bits", 128, selected.width_bits, "bit/beat")}};
            }
        }
    }
    if (!table["aliases"].is_object())
        throw std::invalid_argument("HWIF hwif.aliases must be an object");
    for (const auto &[alias, target] : table["aliases"].items()) {
        if (alias.empty() || table["ports"].contains(alias) || !target.is_string() ||
            !table["ports"].contains(target.get<std::string>()))
            throw std::invalid_argument("HWIF hwif.aliases." + alias + " invalid port " + target.dump());
    }

    for (size_t lane = 0; lane < g_host_attach.lane_tile.size(); ++lane)
        table["edge_endpoints"]["host/" + std::to_string(lane)] = {
            {"tile", g_host_attach.lane_tile.at(lane)}, {"role", "host_gateway"},
            {"source", g_host_attach.legacy ? "legacy host attachment" : "die_ports"}};
    for (const auto &link : g_d2d_links) {
        const auto &port = g_die_ports.ports.at(link.local_port);
        const auto &peer = g_die_ports.ports.at(link.remote_port);
        const auto key = "die/" + std::to_string(link.local_die) + "/edge/" +
                         std::to_string(link.local_port) + "/tx";
        const auto group = link.link_group < 0 ? key : "die/" +
            std::to_string(link.local_die) + "/direction/" + std::to_string(port.dir) +
            "/group/" + std::to_string(link.link_group);
        table["edge_endpoints"][key] = {
            {"tile", link.local_die * CORES_PER_DIE + port.tile},
            {"remote_tile", link.remote_die * CORES_PER_DIE + peer.tile},
            {"remote_port", link.remote_port}, {"role", "c2c"},
            {"direction", "tx"}, {"shared_group", group},
            {"bandwidth", {{"default", nullptr}, {"override", port.bw},
                            {"final", link.tx_bw}, {"unit", "packet/cycle"},
                            {"source", "/die_ports"}}}};
    }
    for (const auto &channel : g_hbm_channels) {
        const auto stack = std::find_if(g_hbm_stacks.begin(), g_hbm_stacks.end(),
            [&](const auto &entry) { return entry.stack_id == channel.stack_id; });
        table["edge_endpoints"]["hbm/" + std::to_string(channel.stack_id) +
                                "/channel/" + std::to_string(channel.channel_id)] = {
            {"tile", stack->compute_die_id * CORES_PER_DIE + channel.mem_tile},
            {"role", "memory_controller"}, {"source", "/memory_system"}};
    }
    return table;
}

Diagnostic Inject(const Json &table, const Command &command, const Transaction &tx,
                  const std::function<void(const Binding &)> &dispatch) {
    const auto tile_key = TileKey(command.tile);
    const auto &tiles = table.at("tile");
    if (!tiles.contains(tile_key) || !tiles.at(tile_key).at("enabled").get<bool>())
        return {"tile", tile_key, command.tile, "unknown or disabled tile"};
    const auto &aliases = table.at("aliases");
    const auto port = aliases.value(tx.endpoint, tx.endpoint);
    const auto &ports = table.at("ports");
    if (!ports.contains(port) || ports.at(port).at("tile") != command.tile)
        return {"endpoint", port, tx.endpoint, "unknown endpoint for tile"};
    const auto &direction = ports.at(port);
    if (direction.at("direction") != tx.direction)
        return {"direction", port, tx.direction, "direction differs from selected port"};
    if (command.id.empty() || tx.parent != command.id)
        return {"parent", port, tx.parent, "transaction parent differs from command"};
    if (tx.response.empty())
        return {"response", port, tx.response, "response identity is required"};
    const auto &tile = tiles.at(tile_key);
    const auto &spm = tile.at("spm");
    const uint64_t width = table.at("resources").at(port).at("width").at("final").get<uint64_t>() / 8;
    if (tx.mask.empty() || tx.mask.size() > width || tx.mask.size() > command.bytes ||
        std::any_of(tx.mask.begin(), tx.mask.end(), [](uint8_t byte) { return byte > 1; }))
        return {"mask", port, tx.mask, "invalid byte enables or mask width"};
    const uint64_t length = tx.mask.size();
    const uint64_t capacity = spm.at("capacity_bytes").at("final");
    const auto &regions = tile.at("regions");
    const bool permitted = std::any_of(regions.begin(), regions.end(), [&](const Json &region) {
        const uint64_t base = region.at("base"), size = region.at("bytes");
        const auto &access = region.at("access");
        return tx.address >= base && length <= size && tx.address - base <= size - length &&
            std::find(access.begin(), access.end(), direction.at("initiator")) != access.end();
    });
    if (length > capacity || tx.address > capacity - length || !permitted)
        return {"address", port, tx.address, "out of range, crosses region, or lacks permission"};
    const uint64_t stride = spm.at("bank_interleave_bytes").at("final");
    const uint64_t banks = spm.at("bank_count").at("final");
    if (length > stride - tx.address % stride)
        return {"address", port, tx.address, "fragment crosses bank stripe"};
    dispatch({port, BankKey(command.tile, (tx.address / stride) % banks),
              static_cast<unsigned int>(command.tile), {}});
    return {};
}

bool Enabled() noexcept { return enabled; }
bool SinkAvailable() noexcept { return enabled && !sink_failed; }
bool TestEdge(const char *edge) noexcept { return test_sink_edge == edge; }

void Begin(const std::string &path, const std::string &run_id,
           const std::string &fault_edge) {
    if (path.empty() || run_id.empty())
        throw std::invalid_argument("HWIF observation path and run ID are required");
    if (!fault_edge.empty() && fault_edge != "grant" && fault_edge != "service_end" &&
        fault_edge != "lease_release" && fault_edge != "visible" && fault_edge != "failure")
        throw std::invalid_argument("HWIF unknown test sink edge " + fault_edge);
    output_path = path;
    run = run_id;
    test_sink_edge = fault_edge;
    enabled = true;
    events.open(path);
    if (!events)
        RecordObservationError("open", "cannot open event stream");
}

void Configure(const Json &hardware) {
    if (!hardware.contains("hwif")) {
        if (Enabled())
            throw std::invalid_argument("HWIF observation requires hwif configuration");
        return;
    }
    effective = Expand(hardware);
    if (Enabled())
        repeated = Expand(hardware);
}

void RequireTile(uint64_t tile) {
    const auto key = TileKey(tile);
    if (!effective.at("tile").contains(key) || !effective.at("tile").at(key).at("enabled").get<bool>()) {
        Observe("failure", [&] { return Json{{"field", "tile"}, {"resource", key},
            {"value", tile}, {"reason", "unknown or disabled tile"}}; });
        throw std::invalid_argument("HWIF tile disabled or unknown " + key);
    }
}

void BindProgram(const std::string &digest) {
    Observe("program_bound", [&] { return Json{{"program_sha256", digest}}; });
}

void WriteEffective() {
    try {
        const Json clocks = {
            {"systemc", {{"numerator", 1}, {"denominator", sc_core::sc_time(1, sc_core::SC_NS).value()},
                         {"unit", "ns"}}}};
        const auto write = [&](const std::string &path, Json table) {
            table["clocks"] = clocks;
            std::ofstream output(path);
            output << table.dump(2) << '\n';
            output.close();
            if (!output)
                throw std::runtime_error("HWIF cannot save " + path);
        };
        write(output_path + ".effective.json", effective);
        write(output_path + ".repeated.json", repeated);
    } catch (const std::exception &error) {
        RecordObservationError("effective", error.what());
    } catch (...) {
        RecordObservationError("effective", "unknown observation exception");
    }
}

void RecordObservationError(const char *edge, const char *reason) noexcept {
    sink_failed = true;
    std::fprintf(stderr, "[HWIF OBSERVATION FAILED] edge=%s reason=%s\n", edge, reason);
    std::fflush(stderr);
}

void WriteEvent(const char *edge, Json fields) {
    const auto tick = sc_core::sc_time_stamp().value();
    const auto delta = sc_core::sc_delta_count();
    const uint64_t next = sequence + 1;
    const auto row = Raw(run, edge, "systemc", tick, delta, next, std::move(fields));
    const auto serialized = row.dump();
    const bool inject = TestEdge(edge) && !test_fault_fired;
    if (inject) {
        test_fault_fired = true;
        events.setstate(std::ios::badbit);
    }
    events << serialized << std::endl;
    if (!events) {
        if (!inject)
            throw std::runtime_error("HWIF cannot save event stream");
        // The injected stream error is one-shot. Preserve the rejected row
        // separately and keep observing the real downstream edges.
        std::fprintf(stderr, "[HWIF TEST SINK FAILED] %s\n", serialized.c_str());
        std::fflush(stderr);
        events.clear();
    }
    sequence = next;
}

void RunContract(const std::string &hardware_path, const std::string &request_path) {
    auto hardware = File(hardware_path);
    auto result = effective;
    if (result.is_null())
        throw std::runtime_error("HWIF contract requires a resolved hardware configuration");
    hardware["hwif"]["aliases"]["test.additional"] = "tile/0/spm/dte/read";
    auto aliased = Expand(hardware);
    auto fixture = File(request_path);
    if (fixture.at("schema") != "p2-hwif-requests-v1")
        throw std::invalid_argument("HWIF unsupported request fixture");
    const auto &c = fixture.at("command");
    const Command command{c.at("id"), c.at("tile"), c.at("source_domain"),
                          c.at("destination_domain"), c.at("bytes"), c.at("dependencies"),
                          c.at("slot"), c.at("generation")};
    const auto parse = [](const Json &t) -> Transaction {
        return {t.at("parent"), t.at("fragment"), t.at("endpoint"), t.at("direction"),
                t.at("address"), t.at("mask"), t.at("response")};
    };
    Json edges = Json::array();
    uint64_t seq = 0;
    const auto emit = [&](const char *edge, const std::string &clock, uint64_t tick,
                          const Json &fields) {
        edges.push_back(Raw(fixture.at("run_id"), edge, clock, tick, 0, ++seq, fields));
    };
    emit("submit", "fast", 0, {{"command", c}, {"parent", command.id}});
    emit("accept", "fast", 0, {{"parent", command.id}});
    std::set<uint64_t> fragments;
    std::set<std::string> responses;
    for (const auto &entry : fixture.at("transactions")) {
        const auto tx = parse(entry);
        if (!fragments.insert(tx.fragment).second || !responses.insert(tx.response).second)
            throw std::invalid_argument("HWIF duplicate fragment or response");
        const auto diagnostic = Inject(result, command, tx, [&](const Binding &binding) {
            const auto clock = entry.at("clock").get<std::string>();
            const uint64_t begin = entry.at("begin"), end = entry.at("end");
            const Json fields = {{"parent", tx.parent}, {"fragment", tx.fragment},
                {"path", {binding.port, binding.owner}}, {"owner", binding.owner},
                {"direction", tx.direction}, {"address", tx.address},
                {"mask", tx.mask}, {"response", tx.response}};
            emit("enqueue", clock, begin, fields);
            emit("grant", clock, begin, fields);
            emit("service_begin", clock, begin, fields);
            emit("service_end", clock, end, fields);
            emit(tx.direction == "write" ? "write" : "read", clock, end, fields);
            emit("response", clock, end, fields);
            emit("release", clock, end, fields);
        });
        if (diagnostic)
            throw std::runtime_error("HWIF valid fixture rejected: " + diagnostic.reason);
    }
    Json negative = Json::array();
    for (const auto &entry : fixture.at("negative")) {
        auto candidate = result;
        auto t = fixture.at("transactions").at(entry.at("fragment").get<size_t>());
        const auto field = entry.at("field").get<std::string>();
        if (field == "tile")
            candidate["tile"][TileKey(command.tile)]["enabled"] = false;
        else
            t[field] = entry.at("value");
        unsigned dispatched = 0;
        const auto d = Inject(candidate, command, parse(t), [&](const Binding &) { ++dispatched; });
        negative.push_back({{"name", entry.at("name")}, {"field", d.field},
            {"resource", d.resource}, {"value", d.value}, {"reason", d.reason},
            {"dispatched", dispatched}, {"writes", 0}, {"residual", 0}});
    }
    emit("drain", "slow", 4, {{"parent", command.id}, {"residual", 0}});
    std::cout << "[P2 HWIF CONTRACT] " << Json{{"effective", result}, {"aliased", aliased},
        {"clocks", fixture.at("clocks")}, {"events", edges}, {"negative", negative}}.dump() << '\n';
}

} // namespace hwif
