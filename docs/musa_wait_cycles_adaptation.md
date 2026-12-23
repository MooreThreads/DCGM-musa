# Bounded MUSA adaptation: dcgmproftester `waitCycles`

This adaptation compiles and directly launches the existing
`DcgmProfTesterKernels.cu::waitCycles` symbol.  Its production path remains:

`waitCycles` -> `wait<TIMER_CLOCK64>` -> `readTimer<TIMER_CLOCK64>` -> `clock64`,
with output indexed by the original `getFlatIdx` implementation.  The harness
adds no diagnostic kernel and the checked-in CUDA PTX is unchanged.

MCC selects `musa_fp16.h`; CUDA still selects `cuda_fp16.h`.  MUSA builds omit
only the CUDA-PTX `%globaltimer` specialization and its nanosecond/workload
kernels because no faithful MUSA global-timer equivalent is used here.  The
CUDA source path, including `TIMER_GLOBAL`, `waitNs`, and the existing workload
kernels, stays enabled for NVCC.

Build and run the bounded target with:

```console
export PATH=/usr/local/musa/bin:$PATH
cmake -S dcgmproftester/musa -B build/dcgmproftester-wait-cycles-musa -G Ninja -DCMAKE_BUILD_TYPE=Release -DMUSA_TOOLKIT_ROOT_DIR=/usr/local/musa -DMUSA_VERBOSE_BUILD=ON
cmake --build build/dcgmproftester-wait-cycles-musa --verbose
MTHREADS_VISIBLE_DEVICES=<allocated-physical-index> OMP_NUM_THREADS=2 ./build/dcgmproftester-wait-cycles-musa/dcgmproftester_wait_cycles_musa
```

The harness refuses to run if `MTHREADS_VISIBLE_DEVICES` is absent.  It seeds
leading and trailing output sentinels, skips the invalid zero-thread launch,
and independently checks each in-range `uint64_t` against the original
`clockMultiplier * waitInCycles` definition (`clockMultiplier` is one).

The retained run and toolchain identity are in
`docs/musa_wait_cycles_evidence.txt`.  NVML, hostengine, CUPTI, NVLink, NCCL,
full NVVS/plugin packaging, MUSA `TIMER_GLOBAL`/`waitNs`, and performance
calibration are explicitly outside this bounded result.
