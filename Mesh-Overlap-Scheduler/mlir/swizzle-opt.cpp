#include "SwizzleDialect.h"
#include "SwizzlePasses.h"

#include "mlir/Support/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registry.insert<swizzle::SwizzleDialect>();
  mlir::swizzle::registerSwizzlePasses();
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "swizzle optimizer\n", registry));
}
