# Benchmark tools

Replay exported kernels, verify their LLVM inputs, and collect corpus metadata.
The architecture directories contain the generated kernel files and manifests.

## Verify LLVM inputs

```bash
buck2 run @fbcode//mode/opt-amd-gpu fbcode//triton/benchmarks/tools:verify_llir -- \
  --arch gfx942 --out ../fbexperimental_triton_tlx_ops
```

Recompiles each `kernel.llir` through the Triton Beta backend (AMD or
NVIDIA, per `--arch`) and compares it with the saved reference output
(`kernel.amdgcn` / `kernel.ptx`) where one is present. `--skip-round-trip`
runs structural checks. The corpus stores only the LLIR input, not the
backend output: cases without a reference get structural checks only.

## Replay kernels on GPU

```bash
buck2 run @fbcode//mode/opt-amd-gpu fbcode//triton/benchmarks/tools:launch_hip -- \
  --arch gfx942 --out ../fbexperimental_triton_tlx_ops --limit 5
buck2 run fbcode//triton/benchmarks/tools:launch_cuda -- \
  --arch sm100 --out ../fbexperimental_triton_tlx_ops --limit 5
```

The launchers build HSACO (HIP) or CUBIN (CUDA) from LLVM IR, allocate the
recorded inputs, launch through the runtime, and report latency and output
finiteness. Replay requires valid launch metadata in `compile.json`.
Grouped kernels declare their indirect buffers in `launch.buffers`, and
replay rebuilds each pointer table from fresh allocations; records don't
carry addresses, and an undeclared or raw pointer table is refused.
`case_schema.py` owns the exact schema and the legacy ratchet.

## Prune location info

```bash
python3 prune_loc.py --arch gfx942 --out ../fbexperimental_triton_tlx_ops
```

Strips MLIR `#loc`, LLVM `!dbg`/`!DI*`, and assembler `.file`/`.loc` debug
info from every `kernel.*` artifact and refreshes the recorded file hashes.
Artifacts become host-independent, so regenerations only diff on real IR
changes. `--dry-run` reports the saving without writing.

## Collect metadata

From this directory:

```bash
python3 collect_metadata.py --arch gfx942 --out ../fbexperimental_triton_tlx_ops
```

Writes per-case FLOPs, argument and indirect-buffer sizes, and replay
readiness to `metadata.json`.
The tools support `gfx942`, `gfx950`, `gfx1250`, `sm90`, and `sm100`.
Use the CUDA launcher on an H100 for `sm90` kernels.
