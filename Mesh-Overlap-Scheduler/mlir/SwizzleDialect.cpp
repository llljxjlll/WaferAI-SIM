#include "SwizzleDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"

using namespace mlir;

swizzle::SwizzleDialect::SwizzleDialect(MLIRContext *context)
    : Dialect(getDialectNamespace(), context, TypeID::get<SwizzleDialect>()) {
  addOperations<
#define GET_OP_LIST
#include "SwizzleOps.cpp.inc"
      >();
}

#define GET_OP_CLASSES
#include "SwizzleOps.cpp.inc"
