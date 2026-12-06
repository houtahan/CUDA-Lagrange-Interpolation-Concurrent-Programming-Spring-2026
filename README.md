# CUDA Lagrange Interpolation

A reproducible performance and numerical-accuracy study comparing a serial CPU implementation with a CUDA GPU implementation of direct Lagrange polynomial interpolation.

The project uses **Python, Numba, and NVIDIA CUDA**. It includes a fully executed Jupyter notebook, archived benchmark measurements, performance and accuracy figures, a high-precision numerical-stability diagnostic, and a LaTeX report.

## Project overview

The target function is

$$
f(x)=\sin(x), \qquad x\in[0,\pi].
$$

For \(n\) equally spaced interpolation nodes
\((x_i,y_i)\), the Lagrange interpolating polynomial is

$$
P_{n-1}(x)=\sum_{i=0}^{n-1}y_i\,\ell_i(x),
$$

where the Lagrange basis functions are

$$
\ell_i(x)=
\prod_{k=0,\,k\ne i}^{n-1}
\frac{x-x_k}{x_i-x_k}.
$$

The implementations evaluate this polynomial at independent query points:

- **CPU:** serial execution compiled with Numba's `@njit`.
- **GPU:** a Numba CUDA kernel; each CUDA thread evaluates the polynomial at one query point.
- **Validation:** computed values are compared with \(\sin(x)\), and a separate 100-decimal-digit barycentric calculation is used to diagnose numerical stability.

The direct-product evaluation performs \(O(n^2)\) work per query point. The experiment therefore studies both the number of interpolation nodes and the number of query points.

## Experimental configuration

| Parameter | Values |
|---|---|
| Interpolation nodes \(n\) | 8, 16, 32, 64 |
| Query points \(m\) | 10,000; 100,000; 1,000,000 |
| Main CUDA block size | 256 threads |
| Block sizes compared | 64, 128, 256, 512 |
| Measured repetitions | 7 per CPU/GPU configuration |
| Workload-specific GPU warm-ups | 8 per configuration |
| Block-size experiment | \(n=32,\ m=1,000,000\) |
| High-precision diagnostic | 100 decimal digits, 257 query points |

Two preliminary CPU/GPU warm-up passes are performed to trigger JIT compilation. The eight workload-specific GPU warm-ups are excluded from the recorded benchmark samples. Summary tables report medians, standard deviations, and interquartile ranges (IQR).

GPU kernel time is measured with CUDA events. End-to-end GPU time is measured with a host wall clock and includes device allocation, host-to-device transfers, kernel execution, synchronization, and output retrieval. The CPU timing covers the compiled interpolation function; these timing scopes are stated explicitly because they are not perfectly symmetric.

## Main results

The table below highlights representative cases from the recorded experiment. Times are medians in milliseconds.

| Nodes \(n\) | Queries \(m\) | CPU time | GPU kernel | GPU end-to-end | End-to-end speedup | CPU max error | GPU max error |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 10,000 | 0.619 | 0.216 | 1.247 | 0.50× | \(2.44\times10^{-5}\) | \(2.44\times10^{-5}\) |
| 16 | 1,000,000 | 186.764 | 7.006 | 11.712 | 15.95× | \(2.07\times10^{-13}\) | \(1.99\times10^{-13}\) |
| 32 | 1,000,000 | 880.500 | 19.835 | 24.569 | 35.84× | \(4.32\times10^{-9}\) | \(4.11\times10^{-9}\) |
| 64 | 1,000,000 | 4,552.060 | 78.126 | 83.165 | 54.74× | 6.335 | 6.344 |

End-to-end speedup is defined as

$$
S_{\mathrm{e2e}}=
\frac{T_{\mathrm{CPU,median}}}
     {T_{\mathrm{GPU,total,median}}}.
$$

**Important numerical-stability qualification:** the \(n=64\) case is severely inaccurate with this direct-product formula and equally spaced nodes. Its apparent 54.74× speedup must not be interpreted as acceleration of a reliable interpolation result. The \(n=32,\ m=10^6\) case is a more meaningful performance result: it achieves 35.84× measured end-to-end speedup while retaining a maximum GPU interpolation error of approximately \(4.11\times10^{-9}\).

For the smallest tested workload (\(n=8,\ m=10^4\)), end-to-end GPU execution is slower than the CPU baseline because allocation and data-transfer overhead exceed the benefit of parallel execution.

### CUDA block-size experiment

The block-size study uses \(n=32\) and \(m=1,000,000\).

| Threads per block | Median kernel time (ms) | Median total GPU time (ms) |
|---:|---:|---:|
| 64 | 19.878 | 24.612 |
| 128 | 19.806 | 24.464 |
| 256 | 19.894 | 24.549 |
| 512 | 19.796 | 24.676 |

The kernel-time minimum occurs at 512 threads, while the end-to-end minimum occurs at 128 threads. The differences are small relative to the measured variability, so the experiment does **not** establish a statistically meaningful winner. The main benchmark retains 256 threads as its fixed baseline configuration; it is not claimed to be optimal.

## Visual results

### End-to-end speedup

![End-to-end CUDA speedup versus query count](results/figures/speedup_vs_m.png)

### Interpolation error

![Maximum interpolation error versus node count](results/figures/error_vs_n.png)

### CUDA block-size comparison

![CUDA block-size benchmark](results/figures/block_size_effect.png)

### Interpolated functions

The plots below compare the original sine function with the direct-product Lagrange interpolants for the tested node counts.

| \(n=8\) | \(n=16\) |
|---|---|
| ![Interpolation with 8 nodes](results/figures/interpolation_n_8.png) | ![Interpolation with 16 nodes](results/figures/interpolation_n_16.png) |

| \(n=32\) | \(n=64\) |
|---|---|
| ![Interpolation with 32 nodes](results/figures/interpolation_n_32.png) | ![Interpolation with 64 nodes](results/figures/interpolation_n_64.png) |

## Numerical-stability finding

The direct-product Lagrange formula becomes numerically unstable for the largest tested node count. A separate diagnostic evaluates the interpolating polynomial using a 100-decimal-digit barycentric reference on 257 query points.

For \(n=64\), the high-precision reference polynomial itself has a maximum difference of approximately \(1.18\times10^{-1}\) from \(\sin(x)\) on that diagnostic grid. The direct-product CPU and GPU evaluations differ from the high-precision reference by approximately 1.32 and 1.06, respectively. This separates the approximation behavior of the equally spaced interpolant from additional floating-point error in direct-product evaluation.

The 257-point diagnostic is separate from the million-query performance benchmark; their error values should not be conflated.

## Recorded environment

The benchmark was executed in Google Colab on an NVIDIA Tesla T4 GPU.

| Component | Recorded environment |
|---|---|
| CPU | Intel Xeon CPU @ 2.00 GHz |
| Logical CPU count | 2 |
| GPU | NVIDIA Tesla T4 |
| GPU compute capability | 7.5 |
| GPU multiprocessors | 40 |
| NVIDIA driver | 580.82.07 |
| Python | 3.13.16 |
| Numba | 0.64.0 |
| NumPy | 2.4.6 |
| pandas | 2.2.3 |

The environment metadata is preserved in [`results/environment.json`](results/environment.json). Hosted-runtime scheduling and resource variability affect timings, so the reported speedups are measurements from this particular environment, not hardware-independent guarantees.

## Repository structure

```text
CUDA-Lagrange-Interpolation/
├── README.md
├── .gitignore
├── requirements.txt
├── notebooks/
│   └── Lagrange_CUDA_Interpolation.ipynb
├── results/
│   ├── README.md
│   ├── environment.json
│   ├── cpu_gpu_results.csv
│   ├── cpu_gpu_benchmark_samples.csv
│   ├── table_1_interpolation_errors.csv
│   ├── table_2_cpu_gpu_times.csv
│   ├── table_3_block_size_effect.csv
│   ├── block_size_benchmark_samples.csv
│   ├── high_precision_stability_check.csv
│   └── figures/
└── docs/
    ├── README.md
    ├── report.tex
    ├── report.pdf
    └── figures/
```

## Requirements

- Python 3.13 (the recorded experiment used Python 3.13.16)
- A CUDA-capable NVIDIA GPU
- A compatible NVIDIA driver and CUDA runtime/toolkit environment
- Python packages listed in `requirements.txt`

The CUDA target is provided by NVIDIA's separately maintained `numba-cuda` package, while the code continues to use the `numba.cuda` namespace. See the [Numba CUDA documentation](https://numba.readthedocs.io/en/stable/cuda/overview.html).

## Running the notebook

Google Colab with a GPU runtime is the simplest way to reproduce the experiment.

1. Open `notebooks/Lagrange_CUDA_Interpolation.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** (or another compatible NVIDIA GPU, if available).
3. From the repository root, install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the notebook from top to bottom.

The notebook checks CUDA availability and stops with an explanatory error if no CUDA device is available. It writes generated tables, CSV files, figures, and environment metadata to `results/`.

To rebuild the PDF report after editing the LaTeX source, use a LaTeX distribution with `pdflatex`:

```bash
cd docs
pdflatex -interaction=nonstopmode report.tex
pdflatex -interaction=nonstopmode report.tex
```

## Limitations and future work

- Direct-product Lagrange evaluation with equally spaced nodes is numerically unstable at \(n=64\). A barycentric evaluation method and/or better-conditioned node placement (for example, Chebyshev nodes) would be a suitable numerical improvement.
- CPU and GPU timing scopes differ: the GPU end-to-end time includes allocation and transfers, while the CPU timing covers the interpolation function.
- The benchmark was collected on one hosted GPU environment with two logical CPU cores. Results may differ on other hardware and under different runtime load.
- The block-size study is based on seven measured repetitions per configuration and does not establish a statistically significant block-size winner.

## Report

- [Read the compiled report (PDF)](docs/report.pdf)
- [View the LaTeX source](docs/report.tex)
- [Browse the executed notebook](notebooks/Lagrange_CUDA_Interpolation.ipynb)
