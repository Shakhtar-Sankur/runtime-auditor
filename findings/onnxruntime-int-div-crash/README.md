# ONNX Runtime: integer Div of the minimum value by -1 kills the process

**Status:** found 26 December 2026 in onnxruntime 1.32.0 (CPU, x86-64); the same code is on `main` that day. Reported as [microsoft/onnxruntime#34947](https://github.com/microsoft/onnxruntime/issues/34947); not yet confirmed by the ONNX Runtime team.

| Input | int32 | int64 |
|---|---|---|
| `Div(min, -1)` | **process killed, SIGFPE** | **process killed, SIGFPE** |
| `Mod(min, -1)` | 0 | 0 |
| `Div(7, 0)` | clean error | clean error |

**Cause.** The true quotient does not fit the type, and on x86-64 the divide instruction traps. `Div<T>::Compute` in `element_wise_ops.cc` checks the divisor for zero (added in pull request 27693) but not for this pair. `Mod` in the same file does handle it, in `TruncatingRemainder`.

**Why it matters.** ONNX does not define the overflowing result, so any returned value would be acceptable. Ending the host process is the problem: a program that passes user data into an int32 or int64 `Div` cannot catch it.

**Possible fix.** Return the wrapped value for that pair, as int8 and int16 already do. Not tested here.

Run `python repro.py`; the recorded output is in `output.txt`.
