[:octocat:](https://github.com) / [`cpknight`](https://github.com/cpknight) / [`Sisu-FLOPS-benchmark`](https://github.com/cpknight/Sisu-FLOPS-benchmark)

# Sisu FLOPS Benchmark Suite 🚀

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![C](https://img.shields.io/badge/c-%2300599C.svg?style=flat&logo=c&logoColor=white)](https://en.wikipedia.org/wiki/C_(programming_language))
[![Python](https://img.shields.io/badge/python-3670A0?style=flat&logo=python&logoColor=ffdd54)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/platform-linux%20%7C%20macos%20%7C%20WSL-lightgrey)](https://github.com/cpknight/Sisu-FLOPS-benchmark)

A comprehensive floating-point performance benchmark suite that automatically detects system capabilities and runs appropriate tests. **Sisu** (Finnish for "determination" or "grit") reflects the persistent pursuit of maximum computational performance.

![CLI output of python3 benchmark_runner.py on a 13th Gen Intel Core i5-1335U](docs/screenshot.png)

*Recorded on this machine (Linux, 10 cores / 12 hardware threads, 23.3 GB). OpenCL headers are not installed, so the GPU binary is left out and `make` still finishes.*

## ✨ Features

- 🔍 **Capability Detection**: Runs a small probe before enabling OpenMP, AVX2/FMA, or OpenCL. A flag the compiler accepts but the CPU cannot execute is left off.
- 🏎️ **Multiple Benchmark Types**: 
  - Single-threaded scalar operations
  - Multi-threaded with OpenMP
  - Vectorized operations with AVX2/FMA
  - GPU compute with OpenCL (if available)
- 🎨 **CLI Output**: Rich terminal interface with tables, a status spinner, and colors when `rich` is installed
- 🌐 **Cross-Platform**: Linux, macOS, and WSL. Windows needs a POSIX environment; native MSVC is not supported yet
- 📊 **Comprehensive Results**: Detailed performance analysis with speedup calculations

## Quick Start

### 1. Build Benchmarks
```bash
make
```

### 2. Run Benchmarks
```bash
python3 benchmark_runner.py
```

### 3. Raw logs
```bash
python3 benchmark_runner.py --verbose
```

`--verbose` prints each executable's stdout. Every kernel also emits a `RESULT` line that the table is built from.

### 4. Build and Run in One Command
```bash
python3 benchmark_runner.py --build
```

## Requirements

### Essential
- GCC or Clang
- Make
- Python 3

### Optional (for enhanced features)
- OpenMP support (`libgomp-dev` on Ubuntu)
- Python packages: `rich` (tables and color), `psutil` (core and memory counts), `click` (`--help`)

Install Python dependencies:
```bash
pip3 install rich click psutil
# or
make install-deps
```

## Benchmark Types

### Basic Benchmark
- Single-thread scalar FP64
- Same kernel as the in-binary scalar row, compiled with `-fno-tree-vectorize`

### Vectorized Benchmark
- Four FP64 rows: scalar, AVX2, multi-thread scalar, multi-thread AVX2
- AVX2 uses 4 double-precision lanes and FMA
- Each row has its own duration
- Eight independent accumulators, so the rate is closer to FMA throughput than to one dependency chain

### GPU Benchmark (if available)
- OpenCL FP32
- Uses a GPU on any platform when one exists, otherwise a CPU OpenCL device, and labels which one it timed
- Requires an OpenCL runtime, development headers, and at least one platform

## System Compatibility

The benchmark automatically adapts to your system:

- **No OpenMP, or AVX2/FMA will not run**: `vectorized_benchmark` is left out. `basic_benchmark` is always built. The AVX probe is skipped on non-x86 hosts.
- **No OpenCL header, library, or platform**: `gpu_benchmark` is left out and `make` still succeeds.
- **No `rich`**: plain text tables. **No `psutil`**: the CPU model still comes from `/proc/cpuinfo` on Linux, and the core count falls back to `os.cpu_count()`. **No `click`**: `--verbose` and `--build` still work.

## Expected Performance

On the laptop in the screenshot (i5-1335U):

- **Scalar FP64**: about 17 GFLOPS
- **AVX2, one thread**: about 4x the scalar row
- **AVX2, all hardware threads**: about 250 GFLOPS
- **GPU**: FP32, and only when an OpenCL device is present

Those bands move with clock speed and core count. They describe this kernel, eight independent FMAs per step.

## 📁 Project Structure

```
Sisu-FLOPS-benchmark/
├── src/
│   ├── bench.h                # Timing, finite-result check, shared kernel
│   ├── flops_benchmark.c      # Single-thread scalar FP64
│   ├── vectorized_benchmark.c # Scalar and AVX2, serial and OpenMP
│   ├── gpu_benchmark.c        # OpenCL FP32
│   └── probes/                # Compile-and-run feature probes
├── benchmark_runner.py        # Python CLI wrapper
├── docs/
│   └── screenshot.png         # CLI screenshot used above
├── Makefile                   # Build system
├── README.md
├── LICENSE                    # MIT License
└── .gitignore
```

## Usage Examples

```bash
# Quick run
python3 benchmark_runner.py

# Build and run with detailed output
python3 benchmark_runner.py --build --verbose

# Just build benchmarks
make

# Clean build artifacts
make clean

# Show build configuration
make info
```

## Troubleshooting

### OpenMP Not Available
Install development package:
```bash
# Ubuntu/Debian
sudo apt install libgomp1 libomp-dev

# CentOS/RHEL
sudo yum install libgomp-devel
```

### OpenCL Not Available
`make` enables `gpu_benchmark` only when a probe compiles against the OpenCL headers, links, and `clGetPlatformIDs` finds a platform. On macOS the link line is `-framework OpenCL`. Install headers and a runtime, then rebuild:

```bash
# Ubuntu/Debian
sudo apt install opencl-headers ocl-icd-opencl-dev

# For Intel GPU
sudo apt install intel-opencl-icd
```

### Python Packages Missing
```bash
pip3 install --user rich click psutil
```

## Understanding Results

- **MFLOPS**: Million Floating-Point Operations Per Second
- **GFLOPS**: Billion Floating-Point Operations Per Second  
- **Vs scalar**: FP64 rate divided by the single-thread scalar kernel. Basic is a separate binary, so that cell is left blank. FP32 rows are not divided by the FP64 scalar rate.
- **Duration**: time for that kernel, from `clock_gettime(CLOCK_MONOTONIC)`

Multi-thread rows use every hardware thread the OS reports, with a dynamic schedule so faster cores take more chunks.

## 📈 Sample Results

Same run as the screenshot (13th Gen Intel Core i5-1335U, OpenCL not available):

```
Benchmark     Precision   Performance      Vs scalar   Duration
Basic         fp64        17.23 GFLOPS     —           2.434s
Scalar        fp64        17.09 GFLOPS     1.0x        2.454s
AVX2          fp64        69.17 GFLOPS     4.0x        0.606s
MT scalar     fp64        81.36 GFLOPS     4.8x        0.516s
MT AVX2       fp64        258.38 GFLOPS    15.1x       0.162s

Peak FP64: 258.38 GFLOPS (MT AVX2)
Against the scalar kernel: 15.1x
```

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/cpknight/Sisu-FLOPS-benchmark.git
   cd Sisu-FLOPS-benchmark
   ```

2. **Install Python packages**
   ```bash
   pip3 install click rich psutil
   # or
   make install-deps
   ```

   `rich` and `psutil` improve the tables and the system summary. `click` adds `--help`. The runner still starts without them.

3. **Build and run**
   ```bash
   make
   python3 benchmark_runner.py
   ```

## 🎯 Benchmarks Explained

| Benchmark | Description | Technology | Expected Speedup |
|-----------|-------------|------------|------------------|
| **Basic** | Single-thread scalar FP64 | C, FMA, no autovectorization | separate binary |
| **Scalar** | Same kernel, inside the AVX binary | C, FMA | 1x |
| **AVX2** | 4-wide FMA | AVX2 | about 4x scalar |
| **MT scalar / MT AVX2** | Same kernels on every hardware thread | OpenMP | depends on the core mix |
| **GPU** | OpenCL device, labeled GPU or CPU | OpenCL, FP32 | not compared with FP64 |

## 💻 System Requirements

### Minimum
- GCC 4.9+ or Clang 3.4+
- Make
- POSIX-compliant system (Linux, macOS, WSL)

### Recommended
- GCC 9+ (for best optimization)
- CPU with AVX2 support (2013+)
- OpenMP support
- Python 3.7+ with `rich`, `click`, `psutil`

### Optional
- OpenCL 1.2+ runtime and headers
- GPU with OpenCL support

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. Areas for improvement:

- Additional GPU backends (CUDA, Vulkan Compute)
- ARM NEON vectorization support
- Additional benchmark algorithms (matrix multiplication, FFT)
- Windows MSVC support
- Continuous Integration setup

## 📊 Performance Tips

To get the best performance:

1. **Close other applications** to reduce CPU/memory contention
2. **Set CPU governor to performance**: `sudo cpupower frequency-set -g performance`
3. **Disable CPU throttling** if thermal limits are hit
4. **Read speedups from the Vs scalar column.** That denominator is the in-register scalar kernel built with the same flags as the AVX kernel.
5. **Run multiple times** and take the best result

## 🔬 Technical Details

### Floating-Point Operations Counted
Each step is one FMA on each of eight independent accumulators. An FMA counts as 2 flops, so a scalar step is 16 flops. AVX2 issues the same eight FMAs across 4 lanes and the loop runs one quarter as many times, which keeps the flop total aligned with the scalar kernels.

The scale is `0.999999` and each addend is `seed * (1 - scale)`, so the accumulators stay near their seeds for the whole run. A non-finite sink, or a non-positive elapsed time, makes that kernel exit with an error instead of printing a rate.

### Vectorization
- **AVX2**: 256-bit vectors, 4 double-precision lanes per FMA
- **OpenMP**: one chunk per task, scheduled dynamically across hardware threads

## 📝 Credits

This benchmark suite was created with the assistance of:
- **[Warp Terminal](https://www.warp.dev/)** - The AI-powered terminal that made development seamless
- **Claude 3.5 Sonnet** - AI assistance for code generation and optimization
- **cpknight** - Project creator and maintainer

Special thanks to the open-source community for the foundational libraries:
- **OpenMP** for multi-threading
- **Intel Intrinsics** for vectorization
- **OpenCL** for GPU compute
- **Rich** for beautiful terminal output
