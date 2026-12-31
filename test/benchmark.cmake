# Copyright 2026 GIBEREZ
# SPDX-License-Identifier: BSD-3-Clause

cmake_minimum_required(VERSION 3.25)

if(NOT EXISTS "${EXE}")
    message(FATAL_ERROR "Set EXE to the test_yolo26 executable")
endif()
if(NOT DEFINED REPEATS)
    set(REPEATS 20)
endif()
if(NOT REPEATS MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "REPEATS must be a positive integer")
endif()
if(NOT DEFINED IMAGE)
    if("$ENV{YOLO26_WEIGHTS}" STREQUAL "")
        set(IMAGE "weights/bus.jpg")
    else()
        set(IMAGE "$ENV{YOLO26_WEIGHTS}/bus.jpg")
    endif()
endif()
if(NOT EXISTS "${IMAGE}")
    message(FATAL_ERROR "Missing input image: ${IMAGE}")
endif()

string(TIMESTAMP stamp "%Y%m%d-%H%M%S")
set(dir "runs/benchmark-${stamp}")
if(EXISTS "${dir}")
    message(FATAL_ERROR "Output already exists: ${dir}")
endif()
file(MAKE_DIRECTORY "${dir}")
file(WRITE "${dir}/timings.csv"
    "model,task,size,repeats,cpu_ms,vulkan_ms,cuda_ms,cuda_fps,vs_vulkan,vs_cpu,"
    "cuda_max_abs,cuda_relative_l2,vulkan_max_abs,vulkan_relative_l2\n")
message(STATUS "Results: ${dir}/timings.csv")

# Give each model a fresh process and keep the raw per-frame timings in its log.
set(failures "")
foreach(size n s m l x)
    foreach(suffix "" -seg -pose -obb -cls -sem -depth)
        set(model "yolo26${size}${suffix}")
        execute_process(
            COMMAND "${EXE}" "${model}" "${IMAGE}" bench "${REPEATS}" "${dir}"
            RESULT_VARIABLE status
            OUTPUT_VARIABLE row OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_FILE "${dir}/${model}.log")
        if(status STREQUAL "0" AND row MATCHES "^${model},")
            file(APPEND "${dir}/timings.csv" "${row}\n")
            message(STATUS "${row}")
        else()
            list(APPEND failures "${model}")
            message(WARNING "See ${dir}/${model}.log")
        endif()
    endforeach()
endforeach()
if(failures)
    message(FATAL_ERROR "Failed models: ${failures}")
endif()
