# GPU-Accelerated Image Processing using CUDA
Course: Parallel and Distributed Computing | Topic 02 | Track: GPU (CUDA)

Group: Rabbia Nawaz (BITF24M506), Malaika Usman (BITF24M518), Laiba Hanif (BITF24M521), Sadia Nadeem (BITF24M523)

Grayscale, 3x3 box blur and Sobel edge detection as CUDA kernels, compared against a sequential C++ CPU baseline.
The final report (PDF and Word) is in the main folder of this repo.

## Key results (Tesla T4, Google Colab)
- Kernel-only speedup over one CPU thread: 13x to 362x.
- Speedup including host-device copies: 1.3x to 25x. Copies take 84-98% of GPU time.
- Amdahl's law: the copies are the sequential bottleneck; every run reaches 84-98% of the speedup they allow.
- All GPU outputs match the CPU within 1 grey level (blur and Sobel are identical).
## Understanding Benchmark CSV Results

The benchmark results are stored in CSV files inside the `results/` directory. These files contain performance measurements for different image-processing operations performed using the CPU and GPU.

### CSV Columns Explanation

| Column | Description |
|---|---|
| `image` | Name of the image being processed. |
| `width` | Width of the input image in pixels. |
| `height` | Height of the input image in pixels. |
| `filter` | Image-processing operation being performed (grayscale, blur or Sobel). |
| `cpu_ms` | Time taken by the CPU to process the image, in milliseconds. |
| `h2d_ms` | Time required to transfer image data from host memory (CPU) to device memory (GPU). |
| `kernel_ms` | Time taken by the GPU kernel to perform the image-processing operation. |
| `d2h_ms` | Time required to transfer processed image data from GPU memory back to host memory. |
| `gpu_total_ms` | Total GPU processing time, including memory transfers and kernel execution. |
| `speedup_kernel` | Performance speedup of the GPU kernel compared to CPU execution. |
| `speedup_total` | Performance speedup considering the total GPU time, including memory transfers. |
| `max_diff` | Maximum absolute pixel-value difference between CPU and GPU outputs. |

### Benchmark Files

The `results/` directory contains the following benchmark datasets:

- `sizes.csv`: Performance measurements for different image resolutions, ranging from 256×256 to 4096×4096.
- `batch_1.csv`: Results for processing images with a batch size of 1.
- `batch_10.csv`: Results for processing images with a batch size of 10.
- `batch_50.csv`: Results for processing images with a batch size of 50.
- `batch_100.csv`: Results for processing images with a batch size of 100.

### Understanding the Measurements

- A higher speedup value indicates better GPU performance compared to the CPU.
- `speedup_kernel` measures kernel performance without including memory-transfer overhead.
- `speedup_total` provides a more complete comparison by including memory-transfer time.
- A `max_diff` value of 0 indicates identical CPU and GPU pixel values, while a value of 1 indicates a difference of only one pixel intensity level.
## Project structure
```
include/common.h        shared contract: function signatures + rules (READ FIRST)
include/cuda_utils.h    CUDA_CHECK error macro
src/cpu_filters.cpp     CPU baseline                          (Member B)
src/gpu_filters.cu      CUDA kernels + wrappers + timing      (A: grayscale/timing, C: blur, D: sobel)
src/main.cu             batch loop, benchmark, CSV output     (D: batch, A: timing)
src/test_small.cu       5x5 hand-checked correctness test     (B)
src/stb_impl.cpp        stb_image implementation
scripts/make_test_images.py   generates test images
scripts/plot_results.py       makes report plots              (B)
results/                CSVs, plots and sample output images
```

## Conventions (everyone must follow, see include/common.h)
- Border rule: clamp coordinates in CPU and GPU. Blur: (sum+4)/9. Sobel: sqrt(gx^2+gy^2) clamped to 255.
- Max allowed CPU/GPU pixel difference: 1 (rounding). Wrap every CUDA call in CUDA_CHECK.
- Every reported time is the mean of 3 trials after one untimed warm-up run.

## Run on Google Colab (Runtime -> Change runtime type -> T4 GPU)
```
!git clone https://github.com/rabbianawaz45-glitch/cuda-image-processing.git
%cd cuda-image-processing
!nvidia-smi
!make deps
!make test && ./bin/test_small        # 5x5 correctness test
!python scripts/make_test_images.py
!make
!./bin/pdc_image images/sizes results/sizes.csv --trials 3 --save images/output
!./bin/pdc_image images/batch results/batch_1.csv   --batch 1   --trials 3
!./bin/pdc_image images/batch results/batch_10.csv  --batch 10  --trials 3
!./bin/pdc_image images/batch results/batch_50.csv  --batch 50  --trials 3
!./bin/pdc_image images/batch results/batch_100.csv --batch 100 --trials 3
!python scripts/plot_results.py
```
On a lab machine: `make ARCH=sm_XX` (check the compute capability with `nvidia-smi`, e.g. sm_86).

## Fallback
If no GPU is available, the CSVs, plots and output images in `results/` contain the full measured results,
and the CPU baseline still builds and runs.
