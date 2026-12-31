#pragma once

#include "memory/sram/sram_types.h"

#include <nlohmann/json.hpp>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace hwif {

using Json = nlohmann::json;

struct Command {
    std::string id;
    uint64_t tile;
    std::string source_domain;
    std::string destination_domain;
    uint64_t bytes;
    std::vector<std::string> dependencies;
    uint64_t slot;
    uint64_t generation;
};

struct Transaction {
    std::string parent;
    uint64_t fragment;
    std::string endpoint;
    std::string direction;
    uint64_t address;
    std::vector<uint8_t> mask;
    std::string response;
};

struct Diagnostic {
    std::string field;
    std::string resource;
    Json value;
    std::string reason;
    explicit operator bool() const { return !field.empty(); }
};

struct Binding {
    std::string port;
    std::string owner;
    unsigned int tile = 0;
    Diagnostic diagnostic;
};

// The callback is invoked once after validation. A rejected injection has no
// backend effects. The caller owns the response and services the transaction.
Diagnostic Inject(const Json &effective, const Command &command,
                  const Transaction &transaction,
                  const std::function<void(const Binding &)> &dispatch);

Json Expand(const Json &hardware);
void Configure(const Json &hardware);
void Begin(const std::string &path, const std::string &run_id);
void BindProgram(const std::string &digest);
void RequireTile(uint64_t tile);
void WriteEffective();
bool Enabled();
void Observe(const char *edge, Json fields = Json::object());
std::string PortKey(int tile, sram::Initiator initiator,
                    sram::Command command);
std::string BankKey(int tile, uint64_t bank);
std::string AccessKey(int tile, uint64_t request);
void RunContract(const std::string &hardware, const std::string &requests);

} // namespace hwif
