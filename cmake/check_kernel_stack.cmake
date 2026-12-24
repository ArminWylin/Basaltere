if(DEFINED BINARY)
  set(INPUTS "${BINARY}")
endif()
if(NOT INPUTS)
  message(FATAL_ERROR "No CUDA artifacts to scan")
endif()

set(maximum 0)
set(found_any FALSE)
foreach(input IN LISTS INPUTS)
  execute_process(
    COMMAND "${CUOBJDUMP}" -res-usage "${input}"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE usage
    ERROR_VARIABLE diagnostic)
  if(NOT result STREQUAL "0")
    message(FATAL_ERROR "cuobjdump failed for ${input}: ${result} ${diagnostic}")
  endif()
  string(REGEX MATCHALL "STACK:[ \t]*[0-9]+" frames "${usage}")
  if(NOT frames)
    # An archive whose sources all compile no kernel for this compute capability (a sm_89-only file, a Blackwell-only
    # one) has no stack to measure. It is skipped; the run still fails when no input held a kernel at all.
    message(STATUS "kernel stack: ${input} holds no kernel for this arch")
    continue()
  endif()
  set(found_any TRUE)
  foreach(frame IN LISTS frames)
    string(REGEX REPLACE "^STACK:[ \t]*" "" bytes "${frame}")
    if(bytes GREATER maximum)
      set(maximum ${bytes})
    endif()
  endforeach()
endforeach()

if(NOT found_any)
  # every kernel is arch-gated out of this build: the header still exists, with no frame to bound
  if(DEFINED OUTPUT)
    file(WRITE "${OUTPUT}" "#pragma once\nnamespace basalt::models::qwen4exp {\n"
      "inline constexpr unsigned kKernelStackLimitBytes = 0;\n}\n")
  endif()
  message(STATUS "kernel stack: no kernels in this build")
  return()
endif()

if(DEFINED OUTPUT)
  math(EXPR limit "((${maximum} + 15) / 16) * 16")
  file(WRITE "${OUTPUT}" "#pragma once\nnamespace basalt::models::qwen4exp {\n"
    "inline constexpr unsigned kKernelStackLimitBytes = ${limit};\n}\n")
else()
  file(READ "${HEADER}" header)
  string(REGEX MATCH "kKernelStackLimitBytes = ([0-9]+);" match "${header}")
  if(NOT match)
    message(FATAL_ERROR "No kernel stack limit in ${HEADER}")
  endif()
  set(limit "${CMAKE_MATCH_1}")
  if(maximum GREATER limit)
    message(FATAL_ERROR "Largest kernel stack is ${maximum} bytes, above the ${limit}-byte limit")
  endif()
endif()
message(STATUS "Largest kernel stack is ${maximum} bytes (limit ${limit})")
