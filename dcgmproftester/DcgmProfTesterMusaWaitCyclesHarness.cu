/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "DcgmProfTesterGpuRuntime.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

/* This is the existing production symbol, not a harness replacement. */
extern "C" __global__ void waitCycles(uint64_t *d_A, uint32_t waitInCycles);

namespace
{
constexpr uint64_t kGuard = UINT64_C(0xD1A6E5EED0C0A11A);
constexpr uint32_t kWaitValues[] = { 0u, 1u, 17u, 100000u };

bool check(dcgm::gpu_runtime::Error error, const char *operation)
{
    if (!dcgm::gpu_runtime::ok(error))
    {
        std::cerr << operation << " failed: " << dcgm::gpu_runtime::errorString(error) << '\n';
        return false;
    }
    return true;
}

bool parsePhysicalDevice(const char *visible, int &physical)
{
    // MTHREADS_VISIBLE_DEVICES is a comma-separated physical list.  Logical
    // device zero maps to its first entry; reject malformed/unscoped values.
    char *end = nullptr;
    const unsigned long value = std::strtoul(visible, &end, 10);
    if (end == visible || (*end != '\0' && *end != ',')
        || value > static_cast<unsigned long>(std::numeric_limits<int>::max()))
        return false;
    physical = static_cast<int>(value);
    return true;
}

bool runCase(uint32_t count, uint32_t blockThreads, uint32_t waitInCycles,
             uint32_t leadingGuard, uint32_t trailingGuard)
{
    const uint32_t gridBlocks = count == 0 ? 0u : (count + blockThreads - 1u) / blockThreads;
    if (count != 0 && gridBlocks * blockThreads != count)
    {
        std::cerr << "internal geometry error for count=" << count << " block=" << blockThreads << '\n';
        return false;
    }

    const size_t total = static_cast<size_t>(leadingGuard) + count + trailingGuard;
    std::vector<uint64_t> hostOutput(total, kGuard);
    uint64_t *deviceOutput = nullptr;
    const size_t bytes = total * sizeof(uint64_t);
    bool passed = check(DCGM_GPU_MALLOC(reinterpret_cast<void **>(&deviceOutput), bytes),
                        "device output allocation");
    if (passed)
        passed = check(DCGM_GPU_MEMCPY(deviceOutput, hostOutput.data(), bytes, DCGM_GPU_MEMCPY_H2D),
                       "output seed");

    if (passed && count != 0)
    {
        waitCycles<<<gridBlocks, blockThreads>>>(deviceOutput + leadingGuard, waitInCycles);
        passed = check(DCGM_GPU_DEVICE_SYNCHRONIZE(), "waitCycles synchronize");
    }
    if (passed)
        passed = check(DCGM_GPU_MEMCPY(hostOutput.data(), deviceOutput, bytes, DCGM_GPU_MEMCPY_D2H),
                       "output copy");

    size_t leadingBad = 0;
    size_t trailingBad = 0;
    size_t mismatches = 0;
    if (passed)
    {
        for (size_t i = 0; i < leadingGuard; ++i)
            leadingBad += hostOutput[i] != kGuard;
        for (uint32_t i = 0; i < count; ++i)
        {
            // Original wait<TIMER_CLOCK64> uses clockMultiplier=1, so every
            // in-range element is exactly the requested waitingTime.
            const uint64_t expected = static_cast<uint64_t>(waitInCycles);
            mismatches += hostOutput[leadingGuard + i] != expected;
        }
        for (size_t i = static_cast<size_t>(leadingGuard) + count; i < total; ++i)
            trailingBad += hostOutput[i] != kGuard;
        passed = leadingBad == 0 && mismatches == 0 && trailingBad == 0;
    }

    if (!check(DCGM_GPU_FREE(deviceOutput), "device output release"))
        passed = false;
    std::cout << "case count=" << count << " block_threads=" << blockThreads
              << " grid_blocks=" << gridBlocks << " waitInCycles=" << waitInCycles
              << " launch=" << (count == 0 ? "skipped_zero_work" : "waitCycles")
              << " mismatches=" << mismatches << " leading_guard_bad=" << leadingBad
              << " trailing_guard_bad=" << trailingBad << " result=" << (passed ? "PASS" : "FAIL")
              << '\n';
    return passed;
}
} // namespace

int main()
{
    const char *visible = std::getenv("MTHREADS_VISIBLE_DEVICES");
    if (visible == nullptr || visible[0] == '\0')
    {
        std::cerr << "MTHREADS_VISIBLE_DEVICES must be set; refusing an unscoped GPU run\n";
        return 2;
    }
    int physicalDevice = -1;
    if (!parsePhysicalDevice(visible, physicalDevice))
    {
        std::cerr << "MTHREADS_VISIBLE_DEVICES must begin with a physical device index: " << visible << '\n';
        return 2;
    }

    int deviceCount = 0;
    if (!check(DCGM_GPU_GET_DEVICE_COUNT(&deviceCount), "device count") || deviceCount < 1)
    {
        std::cerr << "no visible MUSA device for MTHREADS_VISIBLE_DEVICES=" << visible << '\n';
        return 3;
    }
    if (!check(DCGM_GPU_SET_DEVICE(0), "set logical device 0"))
        return 4;
    int logicalDevice = -1;
    if (!check(DCGM_GPU_GET_DEVICE(&logicalDevice), "get logical device"))
        return 5;

    dcgm::gpu_runtime::DeviceProperties properties{};
    if (!check(DCGM_GPU_GET_DEVICE_PROPERTIES(&properties, logicalDevice), "device properties"))
        return 6;
    int driverVersion = 0;
    int runtimeVersion = 0;
    if (!check(DCGM_GPU_GET_DRIVER_VERSION(&driverVersion), "driver version")
        || !check(DCGM_GPU_GET_RUNTIME_VERSION(&runtimeVersion), "runtime version"))
        return 7;

    std::cout << "runtime=" << DCGM_GPU_RUNTIME_NAME << " visible_devices=" << visible
              << " physical_device_for_logical_0=" << physicalDevice
              << " logical_device=" << logicalDevice << " visible_count=" << deviceCount
              << " name=" << properties.name << " compute_capability=" << properties.major << '.'
              << properties.minor << " driver_version=" << driverVersion
              << " runtime_version=" << runtimeVersion << '\n';
    std::cout << "kernel=waitCycles path=wait<TIMER_CLOCK64> readTimer<TIMER_CLOCK64> clock64"
              << " getFlatIdx=threadIdx.x+blockDim.x*blockIdx.x"
              << " oracle=independent_cpu waitingTime=waitInCycles guard=0x" << std::hex << kGuard
              << std::dec << '\n';

    bool passed = true;
    // block dimensions equal the requested count for the warp-boundary cases;
    // count=257 uses one thread per block so the original no-bounds-check
    // kernel writes exactly the guarded in-range span across many blocks.
    constexpr uint32_t counts[] = { 0u, 1u, 31u, 32u, 33u, 257u };
    constexpr uint32_t blocks[] = { 1u, 1u, 31u, 32u, 33u, 1u };
    uint32_t caseCount = 0;
    for (size_t c = 0; c < sizeof(counts) / sizeof(counts[0]); ++c)
    {
        const size_t waits = counts[c] == 0 ? 1 : sizeof(kWaitValues) / sizeof(kWaitValues[0]);
        for (size_t w = 0; w < waits; ++w)
        {
            const uint32_t leading = 3u + (caseCount % 5u);
            const uint32_t trailing = 4u + (caseCount % 7u);
            passed = runCase(counts[c], blocks[c], kWaitValues[w], leading, trailing) && passed;
            ++caseCount;
        }
    }
    std::cout << "summary=" << (passed ? "PASS" : "FAIL") << " cases=" << caseCount
              << " cpu_oracle=" << (passed ? "PASS" : "FAIL")
              << " guard_checks=" << (passed ? "PASS" : "FAIL") << '\n';
    return passed ? 0 : 1;
}
