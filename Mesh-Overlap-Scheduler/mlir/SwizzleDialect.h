#ifndef SWIZZLE_DIALECT_H
#define SWIZZLE_DIALECT_H

#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"

namespace swizzle {

class SwizzleDialect : public mlir::Dialect {
public:
  explicit SwizzleDialect(mlir::MLIRContext *context);
  static llvm::StringRef getDialectNamespace() { return "swizzle"; }
};

} // namespace swizzle

#define GET_OP_CLASSES
#include "SwizzleOps.h.inc"

#endif
