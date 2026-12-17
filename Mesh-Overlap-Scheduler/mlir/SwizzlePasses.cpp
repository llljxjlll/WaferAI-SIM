#include "SwizzlePasses.h"
#include "swizzle.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/Pass/Pass.h"
#include <algorithm>
#include <cstring>
#include <string>

using namespace mlir;
namespace {
struct CostDrivenSwizzlePass
    : public PassWrapper<CostDrivenSwizzlePass, OperationPass<ModuleOp>> {
  StringRef getArgument() const final { return "swizzle-cost-model"; }
  StringRef getDescription() const final {
    return "WiGHT partition/overlap pruning using the canonical paper searcher";
  }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    SwzMesh mesh{};
    mesh.rows = mesh.cols = 2;
    mesh.link_bandwidth_bytes_s = 1e12;
    mesh.peak_flops_s = 131.072e12;
    mesh.startup_s = 80e-9;
    mesh.sram_bytes = 256 * 1024 * 1024;
    mesh.max_slices = 256;
    mesh.max_buffers = 4;
    module.walk([&](Operation *op) {
      if (op->getName().getStringRef() != "swizzle.mesh") return;
      auto integer = [&](StringRef key, int64_t fallback) -> int64_t {
        if (auto attr = op->getAttrOfType<IntegerAttr>(key)) return attr.getInt();
        return fallback;
      };
      auto real = [&](StringRef key, double fallback) {
        if (auto attr = op->getAttrOfType<FloatAttr>(key)) return attr.getValueAsDouble();
        return fallback;
      };
      mesh.rows = integer("rows", mesh.rows);
      mesh.cols = integer("cols", mesh.cols);
      int64_t capacity = integer("sram_bytes", mesh.sram_bytes);
      if (capacity <= 0) {
        op->emitError("SRAM capacity must be positive");
        signalPassFailure();
        return;
      }
      mesh.sram_bytes = static_cast<size_t>(capacity);
      mesh.max_slices = integer("max_slices", mesh.max_slices);
      mesh.max_buffers = integer("max_buffers", mesh.max_buffers);
      mesh.link_bandwidth_bytes_s = real("link_bw", mesh.link_bandwidth_bytes_s);
      mesh.link_bw_x = real("link_bw_x", 0);
      mesh.link_bw_y = real("link_bw_y", 0);
      mesh.startup_s = real("startup_s", mesh.startup_s);
      mesh.peak_flops_s = real("peak_flops", mesh.peak_flops_s);
    });
    SwzIR1 ir1 = swz_make_ir1(&mesh, nullptr, 0);
    module.walk([&](Operation *op) {
      if (op->getName().getStringRef() != "swizzle.fusion") return;
      auto string = [&](StringRef key, StringRef fallback) -> StringRef {
        if (auto attr = op->getAttrOfType<StringAttr>(key)) return attr.getValue();
        return fallback;
      };
      auto integer = [&](StringRef key, int fallback) {
        if (auto attr = op->getAttrOfType<IntegerAttr>(key)) return int(attr.getInt());
        return fallback;
      };
      auto real = [&](StringRef key) {
        if (auto attr = op->getAttrOfType<FloatAttr>(key)) return attr.getValueAsDouble();
        return 0.0;
      };
      SwzFusionOp fusion{};
      fusion.m = integer("m", 0);
      fusion.n = integer("n", 0);
      fusion.k = integer("k", 0);
      fusion.element_bytes = integer("element_bytes", 2);
      fusion.participants = integer("participants", mesh.rows * mesh.cols);
      fusion.experts = integer("experts", 0);
      fusion.payload_bytes = real("payload_bytes");
      fusion.payload_p95_bytes = real("payload_p95_bytes");
      StringRef kind = string("kind", "AG_GEMM");
      if (kind != "AG_GEMM" && kind != "GEMM_AR" && kind != "GEMM_RS" &&
          kind != "DISPATCH_GEMM" && kind != "GEMM_COMBINE") {
        op->emitError("unsupported collective/GEMM kind");
        signalPassFailure();
        return;
      }
      fusion.kind = kind == "GEMM_AR" ? SWZ_GEMM_AR :
                    kind == "GEMM_RS" ? SWZ_GEMM_RS :
                    kind == "DISPATCH_GEMM" ? SWZ_DISPATCH_GEMM :
                    kind == "GEMM_COMBINE" ? SWZ_GEMM_COMBINE : SWZ_AG_GEMM;
      StringRef sigma = string("sigma", "tp1d");
      if (sigma != "tp1d" && sigma != "tp2d" && sigma != "ep") {
        op->emitError("unsupported partition family");
        signalPassFailure();
        return;
      }
      fusion.sigma = sigma == "ep" ? SWZ_SIGMA_EP :
                     sigma == "tp2d" ? SWZ_SIGMA_TP2D : SWZ_SIGMA_TP1D;
      StringRef flow = string("dataflow", "os");
      fusion.dataflow = (flow == "is" || flow == "ls") ? SWZ_DATAFLOW_IS :
                        (flow == "ws" || flow == "rs") ? SWZ_DATAFLOW_WS : SWZ_DATAFLOW_OS;
      StringRef split = string("split_dim", "auto");
      if (split == "m" || split == "n" || split == "k") fusion.split_dim = split.front();
      StringRef comm = string("sigma_comm", "");
      if (comm.size() >= sizeof(fusion.sigma_comm)) {
        op->emitError("sigma_comm does not fit the canonical partition interface");
        signalPassFailure();
        return;
      }
      std::memcpy(fusion.sigma_comm, comm.data(), comm.size());
      SwzIR0 ir0 = swz_make_ir0(&fusion);
      SwzPlan plan{};
      if (!swz_choose_plan(&ir0, &ir1, &plan)) {
        op->emitError("no canonical paper schedule: check expert count, divisibility, SRAM and Python adapter");
        signalPassFailure();
        return;
      }
      auto str = [&](const char *value) { return StringAttr::get(op->getContext(), value); };
      auto i64 = [&](int64_t value) { return IntegerAttr::get(IntegerType::get(op->getContext(), 64), value); };
      auto f64 = [&](double value) { return FloatAttr::get(FloatType::getF64(op->getContext()), value); };
      op->setAttr("swizzle.model", str("wight-paper-section4"));
      op->setAttr("swizzle.pattern", str(swz_pattern_name(plan.pattern)));
      op->setAttr("swizzle.sigma_comp", str(plan.split_dims));
      op->setAttr("swizzle.sigma_comm", str(plan.sigma_comm));
      op->setAttr("swizzle.phi", i64(plan.phi));
      op->setAttr("swizzle.mu_x", str(swz_mu_name(plan.mu_x)));
      if (plan.slices_y) op->setAttr("swizzle.mu_y", str(swz_mu_name(plan.mu_y)));
      op->setAttr("swizzle.axis_order", str(plan.axis_order));
      for (int axis = 0; axis < (plan.slices_y ? 2 : 1); ++axis) {
        const std::string suffix = axis ? "_y" : "_x";
        char dimension[2] = {plan.slicing_dim[axis], '\0'};
        op->setAttr("swizzle.d" + suffix, str(dimension));
        op->setAttr("swizzle.slices" + suffix, i64(axis ? plan.slices_y : plan.slice_count));
        op->setAttr("swizzle.block_bytes" + suffix, f64(plan.block_bytes[axis]));
        op->setAttr("swizzle.buffers" + suffix, i64(plan.buffers[axis]));
      }
      op->setAttr("swizzle.cost_s", f64(plan.total_time_s));
      op->setAttr("swizzle.objective_s", f64(plan.objective_s));
      op->setAttr("swizzle.compute_busy_s", f64(plan.t_comp_s));
      op->setAttr("swizzle.communication_busy_s", f64(plan.t_comm_s));
      op->setAttr("swizzle.head_tail_s", f64(plan.head_tail_s));
      op->setAttr("swizzle.order_delay_s", f64(plan.order_delay_s));
      op->setAttr("swizzle.resident_bytes", i64(plan.initial_memory_bytes_per_die));
      op->setAttr("swizzle.working_set_bytes", i64(plan.working_set_bytes_per_die));
      op->setAttr("swizzle.partitions_pruned", i64(plan.partitions_pruned));
      op->setAttr("swizzle.structures_pruned", i64(plan.structures_pruned));
    });
  }
};
} // namespace
namespace mlir::swizzle {
std::unique_ptr<Pass> createCostDrivenSwizzlePass() {
  return std::make_unique<CostDrivenSwizzlePass>();
}
void registerSwizzlePasses() { PassRegistration<CostDrivenSwizzlePass>(); }
} // namespace mlir::swizzle
