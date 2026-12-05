include_guard(GLOBAL)

# torch-npu selects its libtorch build by presence, not by boolean value.
if(DEFINED BUILD_LIBTORCH)
  message(FATAL_ERROR "Symmetric memory kernels are not supported with BUILD_LIBTORCH")
endif()

function(_skip_symm_mem_kernels level reason)
  if(TORCHNPU_INSTALL_LIBDIR)
    file(REMOVE "${TORCHNPU_INSTALL_LIBDIR}/libtorch_npu_symm_mem.so")
  endif()
  message(${level} "${reason}; skipping optional symmetric memory kernels")
endfunction()

if(NOT DEFINED NPU_SYMM_MEM_ARCH)
  set(NPU_SYMM_MEM_ARCH "$ENV{NPU_SYMM_MEM_ARCH}")
endif()
if("${NPU_SYMM_MEM_ARCH}" STREQUAL "")
  _skip_symm_mem_kernels(STATUS "NPU_SYMM_MEM_ARCH is not set")
  return()
endif()

if(NOT DEFINED ASCEND_HOME_PATH)
  set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
endif()
# Explicit compiler choices never silently fall back. Auto-discovery is repeated
# on configure so switching SDKs cannot retain a stale find_program cache entry.
if(DEFINED BISHENG)
  set(_symm_mem_compiler "${BISHENG}")
elseif(NOT "$ENV{BISHENG}" STREQUAL "")
  set(_symm_mem_compiler "$ENV{BISHENG}")
else()
  unset(_symm_mem_bisheng CACHE)
  find_program(_symm_mem_bisheng NAMES bisheng
    HINTS "${ASCEND_HOME_PATH}/bin" "${ASCEND_HOME_PATH}/compiler/ccec_compiler/bin")
  set(_symm_mem_compiler "${_symm_mem_bisheng}")
  unset(_symm_mem_bisheng CACHE)
  if(NOT _symm_mem_compiler)
    _skip_symm_mem_kernels(STATUS "BiSheng compiler not found")
    return()
  endif()
endif()

if(NOT EXISTS "${_symm_mem_compiler}" OR IS_DIRECTORY "${_symm_mem_compiler}")
  message(FATAL_ERROR "Invalid BiSheng compiler: ${_symm_mem_compiler}")
endif()

get_filename_component(_compiler_real "${_symm_mem_compiler}" REALPATH)
get_filename_component(_compiler_dir "${_compiler_real}" DIRECTORY)
set(_sdk "${ASCEND_HOME_PATH}")
if(NOT _sdk)
  foreach(_root "${_compiler_dir}/.." "${_compiler_dir}/../../..")
    if(EXISTS "${_root}/lib64/libacl_rt.so")
      get_filename_component(_sdk "${_root}" ABSOLUTE)
      break()
    endif()
  endforeach()
endif()
set(_acl_rt "${_sdk}/lib64/libacl_rt.so")
if(NOT _sdk OR NOT EXISTS "${_acl_rt}" OR NOT EXISTS "${_sdk}/include/acl/acl_rt.h")
  _skip_symm_mem_kernels(WARNING "CANN ACL runtime headers or library not found")
  return()
endif()

function(_check_symm_mem_acl_launch)
  include(CheckCXXSymbolExists)
  set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
  set(CMAKE_REQUIRED_INCLUDES "${_sdk}/include")
  set(CMAKE_REQUIRED_LIBRARIES "${_acl_rt}")
  set(CMAKE_REQUIRED_LINK_OPTIONS "-Wl,--allow-shlib-undefined")
  unset(_symm_mem_has_acl_launch CACHE)
  check_cxx_symbol_exists(aclrtLaunchKernelWithArgsArray "acl/acl_rt.h" _symm_mem_has_acl_launch)
endfunction()
_check_symm_mem_acl_launch()
if(NOT _symm_mem_has_acl_launch)
  _skip_symm_mem_kernels(WARNING "CANN SDK lacks a linkable aclrtLaunchKernelWithArgsArray")
  return()
endif()

set(_symm_mem_extension "${TORCH_NPU_SOURCE_DIR}/torch_npu/utils/_npu_extension.py")
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_LIST_DIR}/resolve_npu_symm_mem_arch.py"
    "${_symm_mem_extension}" "${NPU_SYMM_MEM_ARCH}"
  RESULT_VARIABLE _symm_mem_arch_result
  OUTPUT_VARIABLE _symm_mem_arch
  ERROR_VARIABLE _symm_mem_arch_error
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_STRIP_TRAILING_WHITESPACE)
if(NOT _symm_mem_arch_result EQUAL 0)
  message(FATAL_ERROR "Cannot resolve NPU_SYMM_MEM_ARCH: ${_symm_mem_arch_error}")
endif()
if(_symm_mem_arch_error)
  message(WARNING "${_symm_mem_arch_error}")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_LIST_DIR}/resolve_npu_symm_mem_arch.py" "${_symm_mem_extension}")

# Use the same pinned device headers as the main build.
# Keep devkit outside acl_src, which generate_code.sh cleans after staging ACL.
set(_symm_mem_devkit "${TORCH_NPU_SOURCE_DIR}/third_party/asc-devkit")
set(_symm_mem_acl_include "${TORCH_NPU_SOURCE_DIR}/third_party/acl/inc")
set(_symm_mem_tiling_script "${_symm_mem_devkit}/impl/adv_api/cmake/scripts/gen_kernel_tiling_data_def.py")
foreach(_required "${_symm_mem_acl_include}/acl/acl.h"
    "${_symm_mem_devkit}/include/kernel_operator.h" "${_symm_mem_tiling_script}")
  if(NOT EXISTS "${_required}" OR IS_DIRECTORY "${_required}")
    message(FATAL_ERROR "Missing symmetric memory build dependency: ${_required}; check BISHENG, asc-devkit submodule and main ACL header preparation")
  endif()
endforeach()

set(_symm_mem_source_dir "${TORCH_NPU_SOURCE_DIR}/torch_npu/csrc/distributed/symm_mem")
set(_symm_mem_source "${_symm_mem_source_dir}/NPUSHMEMSymmetricMemoryKernels.asc")
set(_symm_mem_object_dir "${CMAKE_CURRENT_BINARY_DIR}/symm_mem/${_symm_mem_arch}")
set(_symm_mem_object "${_symm_mem_object_dir}/NPUSHMEMSymmetricMemoryKernels.o")
set(_symm_mem_generated_dir "${CMAKE_CURRENT_BINARY_DIR}/symm_mem/generated")
set(_symm_mem_tiling_header "${_symm_mem_generated_dir}/kernel_tiling/kernel_tiling.h")
# Match the devkit source-tree layout without invoking its top-level CMake.
# BiSheng prepends SDK paths to -I; quoted includes must search the pinned
# source headers first, while retaining compiler builtin and standard headers.
set(_symm_mem_include_flags "-iquote" "${TORCH_NPU_SOURCE_DIR}" "-iquote" "${_symm_mem_acl_include}")
foreach(_include "${_symm_mem_devkit}" "${_symm_mem_devkit}/include"
    "${_symm_mem_devkit}/include/basic_api" "${_symm_mem_devkit}/include/simt_api"
    "${_symm_mem_devkit}/impl" "${_symm_mem_devkit}/impl/basic_api"
    "${_symm_mem_devkit}/impl/simt_api" "${_symm_mem_generated_dir}")
  list(APPEND _symm_mem_include_flags "-iquote" "${_include}")
endforeach()
file(GLOB_RECURSE _symm_mem_headers CONFIGURE_DEPENDS
  "${_symm_mem_devkit}/include/*.h" "${_symm_mem_devkit}/include/*.hpp"
  "${_symm_mem_devkit}/impl/*.h" "${_symm_mem_devkit}/impl/*.hpp"
  "${_symm_mem_acl_include}/*.h")
set(_symm_mem_compile_command "${CMAKE_COMMAND}" -E env "ASCEND_HOME_PATH=${_sdk}"
  "${_symm_mem_compiler}" -x asc --cce-aicore-only -c
  "--npu-arch=${_symm_mem_arch}" -std=c++17 -fPIC -O2 ${_symm_mem_include_flags})
set(_symm_mem_probe "${CMAKE_CURRENT_LIST_DIR}/check_npu_symm_mem_device.asc")
set(_symm_mem_probe_output "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/symm_mem_device_probe")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${_symm_mem_probe}" "${_symm_mem_compiler}" ${_symm_mem_headers})
execute_process(
  COMMAND ${_symm_mem_compile_command} "${_symm_mem_probe}" -o "${_symm_mem_probe_output}.o"
  RESULT_VARIABLE _symm_mem_probe_result
  OUTPUT_FILE "${_symm_mem_probe_output}.log" ERROR_FILE "${_symm_mem_probe_output}.log")
if(NOT _symm_mem_probe_result STREQUAL "0")
  _skip_symm_mem_kernels(WARNING
    "BiSheng could not compile the symmetric memory device probe for ${_symm_mem_arch} (see ${_symm_mem_probe_output}.log)")
  return()
endif()

set(_device_link_flags -m aicorelinux -Ttext=0 -q -static)
set(_device_linker "")
set(_link_skip_reason "BiSheng device linker ld.lld not found")
foreach(_candidate "${_compiler_dir}/ld.lld" "${_sdk}/bin/ld.lld")
  if(EXISTS "${_candidate}" AND NOT IS_DIRECTORY "${_candidate}")
    execute_process(
      COMMAND "${_candidate}" ${_device_link_flags} "${_symm_mem_probe_output}.o" -o "${_symm_mem_probe_output}.bin"
      RESULT_VARIABLE _link_result
      OUTPUT_FILE "${_symm_mem_probe_output}.link.log" ERROR_FILE "${_symm_mem_probe_output}.link.log")
    if(_link_result STREQUAL "0")
      set(_device_linker "${_candidate}")
      break()
    endif()
    set(_link_skip_reason "BiSheng device link probe failed with ${_candidate} (see ${_symm_mem_probe_output}.link.log)")
  endif()
endforeach()
if(NOT _device_linker)
  _skip_symm_mem_kernels(WARNING "${_link_skip_reason}")
  return()
endif()

file(GLOB_RECURSE _symm_mem_tiling_inputs CONFIGURE_DEPENDS
  "${_symm_mem_devkit}/include/adv_api/*tilingdata.h")
# Make, unlike Ninja, does not track changed command lines. This content-stable
# stamp also handles A -> B -> A architecture/toolchain switches and removals
# from the header list. Header contents are tracked by the file dependencies.
string(SHA256 _symm_mem_header_list_hash "${_symm_mem_headers}")
set(_symm_mem_config "${CMAKE_CURRENT_BINARY_DIR}/symm_mem/build-config.txt")
file(CONFIGURE OUTPUT "${_symm_mem_config}"
  CONTENT "${_symm_mem_arch}\n${_symm_mem_compiler}\n${_device_linker}\n${ASCEND_HOME_PATH}\n${Python3_EXECUTABLE}\n${_symm_mem_include_flags}\n${_symm_mem_header_list_hash}\n" @ONLY)
add_custom_command(
  OUTPUT "${_symm_mem_tiling_header}"
  COMMAND "${Python3_EXECUTABLE}" -B "${_symm_mem_tiling_script}"
    "${_symm_mem_devkit}/include/adv_api" "${_symm_mem_tiling_header}"
  DEPENDS "${_symm_mem_tiling_script}" ${_symm_mem_tiling_inputs} "${_symm_mem_config}"
  COMMENT "Generating Ascend C kernel tiling headers"
  VERBATIM)

# ASC stays C++17, independent of the framework's C++20/LTO/ABI flags.
# The kernel source checks the required primitive capabilities.
add_custom_command(
  OUTPUT "${_symm_mem_object}"
  COMMAND ${CMAKE_COMMAND} -E make_directory "${_symm_mem_object_dir}"
  COMMAND ${_symm_mem_compile_command} "${_symm_mem_source}" -o "${_symm_mem_object}"
  DEPENDS "${_symm_mem_source}"
    "${_symm_mem_source_dir}/NPUSHMEMSymmetricMemoryKernels.hpp"
    "${_symm_mem_tiling_header}" ${_symm_mem_headers}
    "${_symm_mem_compiler}" "${_symm_mem_config}" "${CMAKE_CURRENT_LIST_FILE}"
  COMMENT "Compiling symmetric memory kernels for ${_symm_mem_arch}"
  VERBATIM)

set(_image_object "${_symm_mem_object_dir}/signal_image.o")
add_custom_command(
  OUTPUT "${_image_object}"
  COMMAND "${_device_linker}" ${_device_link_flags} "${_symm_mem_object}" -o signals.bin
  COMMAND "${CMAKE_LINKER}" -r -b binary signals.bin -o signals.raw.o
  COMMAND "${CMAKE_OBJCOPY}" --localize-symbol=_binary_signals_bin_size
    --redefine-sym _binary_signals_bin_start=torch_npu_symm_image_start
    --redefine-sym _binary_signals_bin_end=torch_npu_symm_image_end
    --rename-section .data=.rodata,alloc,load,readonly,data,contents signals.raw.o "${_image_object}"
  WORKING_DIRECTORY "${_symm_mem_object_dir}"
  BYPRODUCTS "${_symm_mem_object_dir}/signals.bin" "${_symm_mem_object_dir}/signals.raw.o"
  DEPENDS "${_symm_mem_object}" "${_device_linker}"
  VERBATIM)

add_library(torch_npu_symm_mem_kernels SHARED "${_image_object}")
set_target_properties(torch_npu_symm_mem_kernels PROPERTIES OUTPUT_NAME torch_npu_symm_mem LINKER_LANGUAGE CXX SKIP_BUILD_RPATH TRUE)
target_link_options(torch_npu_symm_mem_kernels PRIVATE "-Wl,-z,defs,-z,noexecstack")
