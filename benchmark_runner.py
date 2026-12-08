#!/usr/bin/env python3
"""Command-line runner for the Sisu FLOPS benchmarks."""

import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    from rich import box
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False

try:
    import click
    CLICK_AVAILABLE = True
except ImportError:
    CLICK_AVAILABLE = False

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False


RESULT_RE = re.compile(
    r"^RESULT\s+name=(\S+)\s+precision=(fp32|fp64)\s+threads=(\d+)\s+"
    r"time_s=([0-9.eE+-]+)\s+mflops=([0-9.eE+-]+)\s*$",
    re.MULTILINE,
)

LABELS = {
    "basic": "Basic",
    "scalar": "Scalar",
    "avx2": "AVX2",
    "mt-scalar": "MT scalar",
    "mt-avx2": "MT AVX2",
    "gpu": "GPU",
    "opencl-cpu": "OpenCL CPU",
}

EXECUTABLES = (
    ("basic", "basic_benchmark", "Single-thread scalar FP64"),
    ("vectorized", "vectorized_benchmark", "Scalar and AVX2 kernels, serial and OpenMP"),
    ("gpu", "gpu_benchmark", "OpenCL FP32, GPU when one is present"),
)


class BenchmarkRunner:
    def __init__(self, root: Path):
        self.root = root
        self.console = Console() if RICH_AVAILABLE else None
        self.results = {}
        self.capabilities = self._load_capabilities()

    def _load_capabilities(self) -> Dict:
        path = self.root / "capabilities.json"
        if not path.exists():
            subprocess.run(["make", "capabilities.json"], cwd=self.root)
        features = {
            "openmp": False,
            "avx2": False,
            "fma": False,
            "opencl": False,
            "native": False,
        }
        if not path.exists():
            return {
                "cpu_info": self._cpu_info(),
                "memory_info": self._memory_info(),
                "benchmarks": self._find_benchmarks(),
                "features": features,
            }
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Could not read {path}: {exc}")
            data = {}
        for key in features:
            features[key] = bool(data.get(key))
        return {
            "cpu_info": self._cpu_info(),
            "memory_info": self._memory_info(),
            "benchmarks": self._find_benchmarks(),
            "features": features,
            "cc": data.get("cc", ""),
        }

    def _cpu_info(self) -> Dict:
        info = {
            "model": "Unknown",
            "cores": os.cpu_count() or 1,
            "threads": os.cpu_count() or 1,
        }
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    info["model"] = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
        if PSUTIL_AVAILABLE:
            try:
                info["cores"] = psutil.cpu_count(logical=False) or info["cores"]
                info["threads"] = psutil.cpu_count(logical=True) or info["threads"]
            except Exception:
                pass
        return info

    def _memory_info(self) -> Dict:
        info = {"total_gb": "Unknown"}
        if PSUTIL_AVAILABLE:
            try:
                info["total_gb"] = f"{psutil.virtual_memory().total / (1024 ** 3):.1f}"
            except Exception:
                pass
        return info

    def _find_benchmarks(self) -> Dict:
        found = {}
        for name, filename, description in EXECUTABLES:
            path = self.root / filename
            found[name] = {
                "available": path.is_file(),
                "path": str(path),
                "executable": os.access(path, os.X_OK) if path.exists() else False,
                "description": description,
            }
        return found

    def _run_executable(self, path: str) -> Dict:
        try:
            completed = subprocess.run(
                [path],
                capture_output=True,
                text=True,
                timeout=180,
                cwd=self.root,
            )
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "Benchmark timed out after 180 seconds", "output": ""}
        except OSError as exc:
            return {"success": False, "error": str(exc), "output": ""}

        rows = parse_results(completed.stdout)
        if completed.returncode != 0 or not rows:
            error = completed.stderr.strip() or completed.stdout.strip() or f"exit {completed.returncode}"
            return {"success": False, "error": error, "output": completed.stdout, "rows": rows}
        return {"success": True, "output": completed.stdout, "rows": rows}

    def _print_header(self):
        if RICH_AVAILABLE:
            title = Text("FLOPS Benchmark Suite", style="bold magenta")
            subtitle = Text("Finite FP64 and FP32 throughput", style="dim")
            self.console.print(Panel.fit(f"{title}\n{subtitle}", border_style="blue", padding=(1, 2)))
        else:
            print("=" * 60)
            print("FLOPS Benchmark Suite")
            print("Finite FP64 and FP32 throughput")
            print("=" * 60)

    def _print_system_info(self):
        cpu = self.capabilities["cpu_info"]
        mem = self.capabilities["memory_info"]
        features = self.capabilities["features"]
        if RICH_AVAILABLE:
            table = Table(title="System Information", box=box.ROUNDED)
            table.add_column("Component", style="cyan", width=20)
            table.add_column("Details", style="white")
            table.add_row("CPU Model", cpu["model"])
            table.add_row("CPU", f"{cpu['cores']} cores, {cpu['threads']} hardware threads")
            table.add_row("Memory", f"{mem['total_gb']} GB")
            table.add_row("Platform", f"{platform.system()} {platform.release()}")
            flags = []
            for name, enabled in features.items():
                color = "green" if enabled else "red"
                mark = "✓" if enabled else "✗"
                flags.append(f"[{color}]{mark}[/{color}] {name.upper()}")
            table.add_row("Features", " ".join(flags))
            self.console.print(table)
        else:
            print("\n=== System Information ===")
            print(f"CPU Model: {cpu['model']}")
            print(f"CPU: {cpu['cores']} cores, {cpu['threads']} hardware threads")
            print(f"Memory: {mem['total_gb']} GB")
            print(f"Platform: {platform.system()} {platform.release()}")
            flags = [f"{'✓' if on else '✗'} {name.upper()}" for name, on in features.items()]
            print("Features: " + " ".join(flags))

    def _print_benchmark_status(self):
        benchmarks = self.capabilities["benchmarks"]
        if RICH_AVAILABLE:
            table = Table(title="Available Benchmarks", box=box.ROUNDED)
            table.add_column("Benchmark", style="cyan", width=25)
            table.add_column("Status", style="white", width=18)
            table.add_column("Description", style="dim")
            for name, info in benchmarks.items():
                if info["available"] and info["executable"]:
                    status = "[green]✓ Ready[/green]"
                elif info["available"]:
                    status = "[yellow]Not executable[/yellow]"
                else:
                    status = "[red]✗ Missing[/red]"
                table.add_row(name.title(), status, info["description"])
            self.console.print(table)
        else:
            print("\n=== Available Benchmarks ===")
            for name, info in benchmarks.items():
                if info["available"] and info["executable"]:
                    status = "ready"
                elif info["available"]:
                    status = "not executable"
                else:
                    status = "missing"
                print(f"  {name.title()}: {status} - {info['description']}")

    def run_benchmarks(self, verbose: bool = False) -> int:
        self._print_header()
        self._print_system_info()
        self._print_benchmark_status()

        ready = [
            (name, info)
            for name, info in self.capabilities["benchmarks"].items()
            if info["available"] and info["executable"]
        ]
        if not ready:
            message = "No benchmarks available to run. Run 'make' first."
            if RICH_AVAILABLE:
                self.console.print(f"\n[red]{message}[/red]")
            else:
                print(f"\n{message}")
            return 1

        if RICH_AVAILABLE:
            self.console.print(f"\nRunning {len(ready)} benchmark executable(s)...\n")
        else:
            print(f"\nRunning {len(ready)} benchmark executable(s)...\n")

        rows: List[Dict] = []
        failed = False
        for name, info in ready:
            if RICH_AVAILABLE:
                with self.console.status(f"[bold green]Running {name}...", spinner="dots"):
                    result = self._run_executable(info["path"])
            else:
                print(f"Running {name}...")
                result = self._run_executable(info["path"])

            self.results[name] = result
            if result["success"]:
                rows.extend(result["rows"])
                if verbose:
                    note = f"{name} completed"
                    if RICH_AVAILABLE:
                        self.console.print(f"[green]✓[/green] {note}")
                    else:
                        print(f"✓ {note}")
            else:
                failed = True
                if RICH_AVAILABLE:
                    self.console.print(f"[red]✗[/red] {name} failed: {result['error']}")
                else:
                    print(f"✗ {name} failed: {result['error']}")

        self._display_results(rows)
        if verbose:
            self._display_detailed_output()
        return 1 if failed or not rows else 0

    def _display_results(self, rows: List[Dict]):
        if not rows:
            return
        baseline = _fp64_baseline(rows)

        if RICH_AVAILABLE:
            table = Table(title="Benchmark Results", box=box.HEAVY_EDGE)
            table.add_column("Benchmark", style="cyan", width=16)
            table.add_column("Precision", style="white", width=10)
            table.add_column("Performance", style="white", width=18)
            table.add_column("Vs scalar", style="yellow", width=12)
            table.add_column("Duration", style="dim", width=10)
            for row in rows:
                table.add_row(
                    LABELS.get(row["name"], row["name"]),
                    row["precision"],
                    _format_rate(row["mflops"]),
                    _relative(row, rows, baseline),
                    f"{row['time_s']:.3f}s",
                )
            self.console.print(table)
            self.console.print(Panel(_summary_text(rows, baseline), title="Summary", border_style="green"))
        else:
            print("\n=== Benchmark Results ===")
            print(f"{'Benchmark':<16} {'Precision':<10} {'Performance':<18} {'Vs scalar':<12} {'Duration':<10}")
            print("-" * 70)
            for row in rows:
                print(
                    f"{LABELS.get(row['name'], row['name']):<16} "
                    f"{row['precision']:<10} {_format_rate(row['mflops']):<18} "
                    f"{_relative(row, rows, baseline):<12} {row['time_s']:.3f}s"
                )
            print()
            print(_summary_text(rows, baseline))

    def _display_detailed_output(self):
        if RICH_AVAILABLE:
            self.console.print("\n[bold]Detailed benchmark output[/bold]")
        else:
            print("\n=== Detailed benchmark output ===")
        for name, result in self.results.items():
            output = result.get("output") or ""
            if not output:
                continue
            if RICH_AVAILABLE:
                self.console.print(Panel(output.rstrip(), title=name.title(), border_style="blue"))
            else:
                print(f"\n--- {name.title()} ---")
                print(output.rstrip())


def parse_results(output: str) -> List[Dict]:
    rows = []
    for match in RESULT_RE.finditer(output):
        name, precision, threads, time_s, mflops = match.groups()
        try:
            parsed = {
                "name": name,
                "precision": precision,
                "threads": int(threads),
                "time_s": float(time_s),
                "mflops": float(mflops),
            }
        except ValueError:
            continue
        if parsed["time_s"] > 0.0 and parsed["mflops"] == parsed["mflops"] and parsed["mflops"] != float("inf"):
            rows.append(parsed)
    return rows


def _fp64_baseline(rows: List[Dict]) -> Optional[float]:
    for preferred in ("scalar", "basic"):
        for row in rows:
            if row["name"] == preferred and row["precision"] == "fp64" and row["mflops"] > 0.0:
                return row["mflops"]
    return None


def _relative(row: Dict, rows: List[Dict], baseline: Optional[float]) -> str:
    has_scalar = any(item["name"] == "scalar" and item["precision"] == "fp64" for item in rows)
    if row["precision"] != "fp64" or not baseline:
        return "—"
    # The separate basic binary is not the speedup denominator once the
    # in-register scalar kernel is present.
    if row["name"] == "basic" and has_scalar:
        return "—"
    return f"{row['mflops'] / baseline:.1f}x"


def _format_rate(mflops: float) -> str:
    if mflops >= 1000.0:
        return f"{mflops / 1000.0:.2f} GFLOPS"
    return f"{mflops:.2f} MFLOPS"


def _summary_text(rows: List[Dict], baseline: Optional[float]) -> str:
    fp64 = [row for row in rows if row["precision"] == "fp64"]
    fp32 = [row for row in rows if row["precision"] == "fp32"]
    lines = []
    if fp64:
        best = max(fp64, key=lambda row: row["mflops"])
        lines.append(f"Peak FP64: {_format_rate(best['mflops'])} ({LABELS.get(best['name'], best['name'])})")
        if baseline and best["mflops"] > 0:
            lines.append(f"Against the scalar kernel: {best['mflops'] / baseline:.1f}x")
    if fp32:
        best32 = max(fp32, key=lambda row: row["mflops"])
        lines.append(
            f"Peak FP32: {_format_rate(best32['mflops'])} ({LABELS.get(best32['name'], best32['name'])})"
        )
    return "\n".join(lines) if lines else "No results"


def check_dependencies():
    missing = []
    if not RICH_AVAILABLE:
        missing.append("rich")
    if not PSUTIL_AVAILABLE:
        missing.append("psutil")
    if missing:
        print("Optional packages missing: " + ", ".join(missing))
        print("Install with: pip3 install --user " + " ".join(missing))
        print("Continuing with plain text.\n")


def main(verbose: bool = False, build: bool = False) -> None:
    root = Path(__file__).resolve().parent
    os.chdir(root)
    check_dependencies()

    if build:
        print("Building benchmarks...")
        built = subprocess.run(["make", "all"], cwd=root)
        if built.returncode != 0:
            print(f"Build failed with exit {built.returncode}")
            sys.exit(built.returncode or 1)
        print("Build successful\n")

    runner = BenchmarkRunner(root)
    sys.exit(runner.run_benchmarks(verbose=verbose))


if CLICK_AVAILABLE:
    main = click.option("--build", "-b", is_flag=True, help="Build benchmarks before running")(main)
    main = click.option("--verbose", "-v", is_flag=True, help="Show raw benchmark output")(main)
    main = click.command()(main)


if __name__ == "__main__":
    if CLICK_AVAILABLE:
        main()
    else:
        main(
            verbose="--verbose" in sys.argv or "-v" in sys.argv,
            build="--build" in sys.argv or "-b" in sys.argv,
        )
