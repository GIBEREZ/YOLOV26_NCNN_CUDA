# Copyright 2026 GIBEREZ
# SPDX-License-Identifier: BSD-3-Clause

add_executable(test_yolo26 EXCLUDE_FROM_ALL test_yolo26.cpp)
target_link_libraries(test_yolo26 PRIVATE yolo26)
set_property(TARGET test_yolo26 PROPERTY VS_DEBUGGER_WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")

add_custom_target(benchmark_yolo26
    COMMAND "${CMAKE_COMMAND}" "-DEXE=$<TARGET_FILE:test_yolo26>" -P "${CMAKE_CURRENT_SOURCE_DIR}/benchmark.cmake"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    DEPENDS test_yolo26
    VERBATIM USES_TERMINAL)
