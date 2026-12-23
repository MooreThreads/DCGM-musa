# Standalone bounded build for the existing dcgmproftester waitCycles kernel.
# The regular DCGM build and its CUDA/PTX artifacts are intentionally separate.
cmake_minimum_required(VERSION 3.18)
project(dcgmproftester_wait_cycles_musa LANGUAGES CXX)

if(NOT CMAKE_GENERATOR MATCHES "Ninja")
    message(FATAL_ERROR "The MUSA language module requires the Ninja generator")
endif()

set(MUSA_TOOLKIT_ROOT_DIR "/usr/local/musa" CACHE PATH "MUSA toolkit root")
list(APPEND CMAKE_MODULE_PATH "${MUSA_TOOLKIT_ROOT_DIR}/cmake")
include(EnableMUSALanguage)
find_package(MUSAToolkit REQUIRED)
enable_language(MUSA)
find_package(MUSA REQUIRED)

set(MUSA_MCC_FLAGS --offload-arch=mp_31)
set(MUSA_PROPAGATE_HOST_FLAGS OFF)
set(MUSA_LINK_LIBRARIES_KEYWORD PRIVATE)

MUSA_ADD_EXECUTABLE(dcgmproftester_wait_cycles_musa
    ../DcgmProfTesterKernels.cu
    ../DcgmProfTesterMusaWaitCyclesHarness.cu)
target_compile_definitions(dcgmproftester_wait_cycles_musa PRIVATE DCGM_USE_MUSA=1)
target_include_directories(dcgmproftester_wait_cycles_musa PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_link_libraries(dcgmproftester_wait_cycles_musa PRIVATE MUSA::musart)
set_target_properties(dcgmproftester_wait_cycles_musa PROPERTIES
    BUILD_RPATH "${MUSA_TOOLKIT_ROOT_DIR}/lib"
    INSTALL_RPATH "${MUSA_TOOLKIT_ROOT_DIR}/lib")

message(STATUS "MUSA waitCycles harness: mcc=${MUSA_MCC_EXECUTABLE}")
message(STATUS "MUSA waitCycles harness: toolkit=${MUSA_TOOLKIT_ROOT_DIR}")
message(STATUS "MUSA waitCycles harness: architecture=mp_31")
