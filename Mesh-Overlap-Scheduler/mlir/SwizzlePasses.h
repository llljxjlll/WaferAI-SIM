#ifndef SWIZZLE_PASSES_H
#define SWIZZLE_PASSES_H

#include <memory>

namespace mlir {
class Pass;
namespace swizzle {
std::unique_ptr<Pass> createCostDrivenSwizzlePass();
void registerSwizzlePasses();
} // namespace swizzle
} // namespace mlir

#endif
