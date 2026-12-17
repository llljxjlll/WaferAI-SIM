cmake_minimum_required(VERSION 3.20)
project(swizzle_mlir LANGUAGES C CXX)

find_package(MLIR REQUIRED CONFIG)
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
include(AddMLIR)
include(TableGen)
add_subdirectory(../c ${CMAKE_CURRENT_BINARY_DIR}/paper-c)

include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${CMAKE_CURRENT_BINARY_DIR})

set(LLVM_TARGET_DEFINITIONS SwizzleDialect.td)
mlir_tablegen(SwizzleOps.h.inc -gen-op-decls -name Swizzle)
mlir_tablegen(SwizzleOps.cpp.inc -gen-op-defs -name Swizzle)
add_public_tablegen_target(MLIRSwizzleIncGen)

add_executable(swizzle-opt
  swizzle-opt.cpp
  SwizzleDialect.cpp
  SwizzlePasses.cpp
)
add_dependencies(swizzle-opt MLIRSwizzleIncGen)
target_link_libraries(swizzle-opt PRIVATE
  swizzle_paper
  MLIRIR
  MLIROptLib
  MLIRPass
)
