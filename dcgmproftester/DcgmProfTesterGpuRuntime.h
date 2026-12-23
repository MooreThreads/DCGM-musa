/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#pragma once

/* The production dcgmproftester remains CUDA/PTX.  The direct waitCycles
 * smoke harness uses this narrow allocation/runtime seam when built by MCC. */
#if defined(DCGM_USE_MUSA)
#include <musa_runtime.h>
#define DCGM_GPU_RUNTIME_NAME "MUSA"
#define DCGM_GPU_ERROR musaError_t
#define DCGM_GPU_SUCCESS musaSuccess
#define DCGM_GPU_GET_ERROR_STRING musaGetErrorString
#define DCGM_GPU_GET_DEVICE_COUNT musaGetDeviceCount
#define DCGM_GPU_GET_DEVICE musaGetDevice
#define DCGM_GPU_SET_DEVICE musaSetDevice
#define DCGM_GPU_GET_DEVICE_PROPERTIES musaGetDeviceProperties
#define DCGM_GPU_GET_DRIVER_VERSION musaDriverGetVersion
#define DCGM_GPU_GET_RUNTIME_VERSION musaRuntimeGetVersion
#define DCGM_GPU_MALLOC musaMalloc
#define DCGM_GPU_FREE musaFree
#define DCGM_GPU_MEMCPY musaMemcpy
#define DCGM_GPU_MEMCPY_H2D musaMemcpyHostToDevice
#define DCGM_GPU_MEMCPY_D2H musaMemcpyDeviceToHost
#define DCGM_GPU_DEVICE_SYNCHRONIZE musaDeviceSynchronize
#else
#include <cuda_runtime.h>
#define DCGM_GPU_RUNTIME_NAME "CUDA"
#define DCGM_GPU_ERROR cudaError_t
#define DCGM_GPU_SUCCESS cudaSuccess
#define DCGM_GPU_GET_ERROR_STRING cudaGetErrorString
#define DCGM_GPU_GET_DEVICE_COUNT cudaGetDeviceCount
#define DCGM_GPU_GET_DEVICE cudaGetDevice
#define DCGM_GPU_SET_DEVICE cudaSetDevice
#define DCGM_GPU_GET_DEVICE_PROPERTIES cudaGetDeviceProperties
#define DCGM_GPU_GET_DRIVER_VERSION cudaDriverGetVersion
#define DCGM_GPU_GET_RUNTIME_VERSION cudaRuntimeGetVersion
#define DCGM_GPU_MALLOC cudaMalloc
#define DCGM_GPU_FREE cudaFree
#define DCGM_GPU_MEMCPY cudaMemcpy
#define DCGM_GPU_MEMCPY_H2D cudaMemcpyHostToDevice
#define DCGM_GPU_MEMCPY_D2H cudaMemcpyDeviceToHost
#define DCGM_GPU_DEVICE_SYNCHRONIZE cudaDeviceSynchronize
#endif

namespace dcgm
{
namespace gpu_runtime
{
using Error = DCGM_GPU_ERROR;
#if defined(DCGM_USE_MUSA)
using DeviceProperties = musaDeviceProp;
#else
using DeviceProperties = cudaDeviceProp;
#endif

inline bool ok(Error error)
{
    return error == DCGM_GPU_SUCCESS;
}

inline const char *errorString(Error error)
{
    return DCGM_GPU_GET_ERROR_STRING(error);
}
} // namespace gpu_runtime
} // namespace dcgm
