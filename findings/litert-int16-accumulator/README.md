# LiteRT: int16 average pooling, mean and sum overflow a 32-bit total

**Status:** found 26 December 2026 in ai-edge-litert 2.5.0; the same code is on `main` that day. Reported as [google-ai-edge/LiteRT#13504](https://github.com/google-ai-edge/LiteRT/issues/13504); under discussion there. A LiteRT engineer replied that a 64-bit total was avoided because most NPUs have no 64-bit math, and asked for a real model where this matters: see below.

| Input (every pixel the same) | Correct mean | AVERAGE_POOL_2D | MEAN |
|---|---:|---:|---:|
| int16, 512 x 512, value 8000 | 8000 | 8000 | 8000 |
| int16, 512 x 512, value 8200 | 8200 | **-8184** | **-8184** |
| int16, 512 x 512, value 16384 | 16384 | **0** | **0** |
| int16, 2 x 32769, value 32767 | 32767 | **-32766** | 32767 |

The reference, optimised and XNNPACK-enabled interpreters return the same wrong values, with no error. Quantised `SUM` has the same problem.

**Cause.** `AveragePool` in `tflite/kernels/internal/reference/integer_ops/pooling.h` keeps `int32_t acc`. `reduce.cc` allocates an int32 scratch tensor for int16 `MEAN` and `SUM`. An int16 total can pass 2^31 once more than 65,536 values are added. Average pooling fails slightly earlier, because it adds half the count for rounding before dividing.

**When it matters.** The total has to pass 2^31. For a 512 x 512 window that means a mean above a quarter of full scale; for 1024 x 1024, one sixteenth. Ordinary classifiers pool over 7 x 7 maps and are not affected. Long 16-bit audio and full-resolution 16x8 models are the plausible cases. The 8-bit types have the same limit, but only near 16.8 million (int8) or 8.4 million (uint8) values.

**Possible fix.** A 64-bit total for int16, or the 32-bit method below.

**Related.** Pull request 13183 fixes a different overflow in int16 `MEAN`, in the rescaling after the sum. It keeps the 32-bit total and does not change pooling or `SUM`.

## Real models and real photos

[NAFNet](https://github.com/megvii-research/NAFNet) restores photos. It averages each feature map over the whole image, so the number of values grows with the photo. The published weights were run in float32 with only those averages in int16, each layer scaled by its largest value on that photo. "Exact" and "int32" say how the sum was kept.

| Model | Photo | Size | Exact, against float | int32, against float | Layers past 2^31 |
|---|---|---|---:|---:|---:|
| GoPro-width32, blur | the authors' own demo, `demo/blurry.jpg` | 1280 x 720 | 95.2 dB | 52.0 dB | 1 |
| GoPro-width32, blur | [Unsplash, Jerry Adney](https://unsplash.com/photos/_WiFMBRT7Aw) | 3008 x 2000 | 81.4 dB | **8.9 dB** | 4 |
| GoPro-width32, blur | [Unsplash, Luke Chesser](https://unsplash.com/photos/KR2mdHJ5qMg) | 3008 x 2000 | 81.7 dB | **37.2 dB** | 3 |
| SIDD-width32, noise | the Jerry Adney photo | 1920 x 1264 | 88.5 dB | 42.4 dB | 3 |
| SIDD-width32, noise | the Luke Chesser photo | 1920 x 1264 | 103.6 dB | 57.9 dB | 3 |
| SIDD-width32, noise | [Unsplash, Go Wild](https://unsplash.com/photos/V0yAek6BgGk) | 1920 x 1264 | 89.4 dB | 45.8 dB | 1 |

The Jerry Adney photo, exact on the left and int32 on the right:

![exact total and int32 total](nafnet_case.jpg)

`nafnet_case.py` repeats the test for either set of weights. It also gives the real activations of the first such layer to the released ai-edge-litert 2.5.0, as `AVERAGE_POOL_2D` and as `MEAN`; they come back wrong there too, most with the wrong sign (`nafnet_case_output.txt`). On the authors' demo photo the correct average is 3121 and LiteRT returns -1539.

**Limits of this test.**
- The size of the damage varies: at 52 dB nobody would see it.
- It depends on calibration. With scales taken from six more photos as well, the two 3008 x 2000 rows gave 31.3 dB and 39.0 dB instead of 8.9 dB and 37.2 dB.
- Six 768 x 512 photos never passed 2^31 in the noise-removal model.
- Results where the float model itself broke the picture were left out. The blur model does that on some photos that are already sharp.
- The network was not converted to a full 16x8 model; only the averages are int16.
- The published LiteRT versions of NAFNet are not affected: they take 256 x 256 inputs and average height and width in two separate steps. Cutting a photo into small tiles also stays below the limit.

## A fix without 64-bit math

`AVERAGE_POOL_2D` can be exact with 32-bit integers only: add at most 65,535 values at a time, which cannot overflow, and fold each block into a quotient and a remainder. The code is in the issue. As a standalone function it matched a 128-bit reference on 16,685 cases. It does not carry over directly to `MEAN` and `SUM`, which rescale the total.

**Not checked.** Only x86-64 was run. The models were built directly with the schema, not produced by a converter.

Run `python repro.py`; the recorded output is in `output.txt`.
