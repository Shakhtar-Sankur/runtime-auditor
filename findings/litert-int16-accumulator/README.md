# LiteRT: int16 average pooling, mean and sum overflow a 32-bit total

**Status:** found 26 December 2026 in ai-edge-litert 2.5.0; the same code is on `main` that day. Reported as [google-ai-edge/LiteRT#13504](https://github.com/google-ai-edge/LiteRT/issues/13504); not yet confirmed by the LiteRT team.

| Input (every pixel the same) | Correct mean | AVERAGE_POOL_2D | MEAN |
|---|---:|---:|---:|
| int16, 512 x 512, value 8000 | 8000 | 8000 | 8000 |
| int16, 512 x 512, value 8200 | 8200 | **-8184** | **-8184** |
| int16, 512 x 512, value 16384 | 16384 | **0** | **0** |
| int16, 2 x 32769, value 32767 | 32767 | **-32766** | 32767 |

The reference, optimised and XNNPACK-enabled interpreters return the same wrong values, with no error. Quantised `SUM` has the same problem.

**Cause.** `AveragePool` in `tflite/kernels/internal/reference/integer_ops/pooling.h` keeps `int32_t acc`. `reduce.cc` allocates an int32 scratch tensor for int16 `MEAN` and `SUM`. An int16 total can pass 2^31 once more than 65,536 values are added. Average pooling fails slightly earlier, because it adds half the count for rounding before dividing.

**When it matters.** The total has to pass 2^31. For a 512 x 512 window that means a mean above a quarter of full scale; for 1024 x 1024, one sixteenth. Ordinary classifiers pool over 7 x 7 maps and are not affected. Long 16-bit audio and full-resolution 16x8 models are the plausible cases. The 8-bit types have the same limit, but only near 16.8 million (int8) or 8.4 million (uint8) values.

**Possible fix.** A 64-bit total for int16. Not tested here.

**Related.** Pull request 13183 fixes a different overflow in int16 `MEAN`, in the rescaling after the sum. It keeps the 32-bit total and does not change pooling or `SUM`.

**Not checked.** Only x86-64 was run. The models were built directly with the schema, not produced by a converter.

Run `python repro.py`; the recorded output is in `output.txt`.
