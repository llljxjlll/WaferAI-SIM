cmake_minimum_required(VERSION 3.16)
project(swizzle_c_demo C)
if(NOT UNIX)
  message(FATAL_ERROR "The shared scheduler adapter requires a POSIX environment (Linux/WSL).")
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)

add_library(swizzle_paper STATIC src/swizzle.c)
target_include_directories(swizzle_paper PUBLIC include)
target_link_libraries(swizzle_paper PUBLIC m)
get_filename_component(SWZ_PAPER_SCHEDULER
  "${CMAKE_CURRENT_SOURCE_DIR}/../python/paper_scheduler.py" ABSOLUTE)
target_compile_definitions(swizzle_paper PRIVATE
  SWZ_PAPER_SCHEDULER="${SWZ_PAPER_SCHEDULER}"
  SWZ_PYTHON_EXECUTABLE="${Python3_EXECUTABLE}")
add_executable(swizzle_c_demo src/main.c)
target_link_libraries(swizzle_c_demo PRIVATE swizzle_paper)
enable_testing()
add_executable(swizzle_adapter_test src/test_adapter.c)
target_link_libraries(swizzle_adapter_test PRIVATE swizzle_paper)
# Keep adapter assertions enabled in Release builds too.
if(NOT MSVC)
  target_compile_options(swizzle_adapter_test PRIVATE -UNDEBUG)
  target_link_libraries(swizzle_adapter_test PRIVATE m)
endif()
add_test(NAME paper_adapter COMMAND swizzle_adapter_test)

target_include_directories(swizzle_c_demo PRIVATE include)

if (MSVC)
  target_compile_options(swizzle_c_demo PRIVATE /W4)
else()
  target_compile_options(swizzle_c_demo PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_options(swizzle_paper PRIVATE -Wall -Wextra -Wpedantic)
  target_link_libraries(swizzle_c_demo PRIVATE m)
endif()
