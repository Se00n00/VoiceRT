# 07 — Inference

Retired. The custom paged runtime (`src/inference/`: paged KV cache,
FCFS admission, continuous batching, prefix cache, chunked prefill,
CUDA graphs, `QwenRunner`) is deleted, with it `benchmarks/engine_bench.py`,
the `use_paged` / `llm_paged*` flags and the `paged_attention` kernel.

Triton/torch inference legs and llama.cpp sidecars are retired; offline
compute now runs in the pure-Rust `src/models/inference/` engine
(`voicert-infer serve`), one request at a time over JSON-lines RPC. The last
measured legacy numbers stay in [README Benchmarks](../../README.md)
and [benchmarks.md](../benchmarks.md) for history. Numbering kept so
the series index does not shift.

## Removed surface

The 2026-09-12 dead-surface sweep also deleted `engine/executor.py`,
`engine/generation.py`, `engine/pipeline.py`, the unwired
`runtime/{stream,graph,event,allocator,batcher,request}.py`,
`runtime/memory.py:MemoryBudget`, and the orphan
`triton_kernels/{embedding,matmul,reductions}.py`. Kept on purpose: eager TTS
(measured faster than dynamic compile), ONNX VAD (RTF 0.01), and cuDNN conv
(Triton showed no speedup).

## See also

- [05-models.md](05-models.md) — what actually runs
- [06-processes.md](06-processes.md) — where the legs are hosted
