<img src="assets/banner.jpg" alt="Runtime Auditor: 1.6 million results from on-device AI engines compared with exact answers" width="100%">

# Runtime Auditor

By **[Sankur Kundu](https://shakhtar-sankur.github.io)**

Phones, laptops and cars run AI models through a small number of on-device engines. This project checks the arithmetic inside four of them against exact answers: Google LiteRT, Apple MLX, Meta ExecuTorch and Microsoft ONNX Runtime.

Most tests that compare engines can only say that two of them disagree. Here the correct answer is computed separately with Python integers and fractions, so a mismatch says which one is wrong. Curved functions such as `exp` use 64-bit floating point as the reference, which is far finer than one 16-bit output step.

## Results so far (26 December 2026, CPU, x86-64)

| Engine | Version | Values compared | What was found |
|---|---|---:|---|
| Google LiteRT | ai-edge-litert 2.5.0 | 1,330,911 | **New:** int16 average pool, mean and sum overflow on large inputs |
| Microsoft ONNX Runtime | 1.32.0 | 85,793 | **New:** one integer division kills the process. Already reported by others: `ReduceSum` (33579) and `Pow` (33290) lose int64 precision |
| Apple MLX | 0.33.0 | 171,262 | No wrong values. A crash dividing the minimum integer by -1 was already reported (4797) |
| Meta ExecuTorch | 1.7.0 | 18,123 | `pow` on large int64 values is inexact; a fix was already open (27106) |

"New" means no earlier report was found in that project's issue tracker. Neither finding has been confirmed by its maintainers yet.

- [LiteRT: int16 totals overflow](findings/litert-int16-accumulator/), reported as [google-ai-edge/LiteRT#13504](https://github.com/google-ai-edge/LiteRT/issues/13504)
- [ONNX Runtime: `Div` crash](findings/onnxruntime-int-div-crash/), reported as [microsoft/onnxruntime#34947](https://github.com/microsoft/onnxruntime/issues/34947)

## What was not counted as a bug

- LiteRT's int16 `LOG` and `RSQRT` can be thousands of steps out for very small inputs. They read a table with few points where the curve is steepest. That is a precision limit of the design, and worth knowing before using them.
- Int16 `EXP`, `GELU`, `SOFTMAX`, `TANH` and `LOGISTIC` differ by about 2 to 20 steps out of 65,536.
- Results that do not fit the output type are skipped, because the formats do not define them.

## Limits

Only CPU kernels on one x86-64 machine were run. No GPU, phone or neural accelerator was tested. LiteRT's third mode enables XNNPACK, but operators it does not support fall back to the built-in code. ExecuTorch was tested on its portable integer kernels only.

## Run it

```
pip install ai-edge-litert flatbuffers onnxruntime onnx "mlx[cpu]" numpy
python tests/test_harness.py
python auditor/lite_linear.py 1 a.pkl && python auditor/summary.py a.pkl
python auditor/lite_curved.py 1 b.pkl && python auditor/summary.py b.pkl
python auditor/lite_large.py int16
python auditor/int_elementwise.py
python auditor/int_shapes.py mlx
python auditor/int_shapes.py ort
python auditor/executorch_int.py      # also needs torch and executorch
```

Recorded results are in `results/`. MIT licence.
