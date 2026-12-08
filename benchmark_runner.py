#!/usr/bin/env python3
"""Command-line runner for the Sisu FLOPS benchmarks.

Tables, color, and box drawing use only the Python standard library.
"""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

RESULT_RE = re.compile(
    r"^RESULT\s+name=(\S+)\s+precision=(fp32|fp64)\s+threads=(\d+)\s+"
    r"time_s=([0-9.eE+-]+)\s+mflops=([0-9.eE+-]+)\s*$",
    re.MULTILINE,
)
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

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

STYLES = {
    "bold": "1",
    "dim": "2",
    "italic": "3",
    "red": "31",
    "green": "32",
    "yellow": "33",
    "blue": "34",
    "magenta": "35",
    "cyan": "36",
    "white": "37",
}

LIGHT = {
    "tl": "╭", "tr": "╮", "bl": "╰", "br": "╯",
    "h": "─", "v": "│", "lj": "├", "rj": "┤",
    "tj": "┬", "bj": "┴", "x": "┼",
}
HEAVY = {
    "tl": "┏", "tr": "┓", "bl": "┗", "br": "┛",
    "h": "━", "v": "┃", "lj": "┣", "rj": "┫",
    "tj": "┳", "bj": "┻", "x": "╋",
}

Cell = Union[str, List[Tuple[str, Tuple[str, ...]]]]


def visible_width(text: str) -> int:
    plain = ANSI_RE.sub("", text)
    width = 0
    for ch in plain:
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def _want_color(stream) -> bool:
    if os.environ.get("NO_COLOR") is not None and not os.environ.get("FORCE_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR") or os.environ.get("CLICOLOR_FORCE"):
        return True
    if os.environ.get("TERM", "") == "dumb":
        return False
    return hasattr(stream, "isatty") and stream.isatty()


class Screen:
    def __init__(self, out=None):
        self.out = out or sys.stdout
        self.color = _want_color(self.out)
        self.width = max(40, shutil.get_terminal_size(fallback=(100, 24)).columns)

    def paint(self, text: str, *names: str) -> str:
        if not self.color or not text or not names:
            return text
        code = ";".join(STYLES[name] for name in names)
        return f"\033[{code}m{text}\033[0m"

    def write(self, text: str) -> None:
        self.out.write(text)
        self.out.flush()

    def panel(self, lines: Sequence[str], border: str = "blue", title: str = "", pad: Tuple[int, int] = (1, 2)) -> None:
        pad_y, pad_x = pad
        content_w = max((visible_width(line) for line in lines), default=0)
        inner = content_w + pad_x * 2
        if title:
            inner = max(inner, visible_width(title) + 4)
        parts = [self._rule(LIGHT["tl"], LIGHT["h"], LIGHT["tr"], inner, border, title)]
        blank = self.paint(LIGHT["v"], border) + " " * inner + self.paint(LIGHT["v"], border)
        parts.extend([blank] * pad_y)
        for line in lines:
            gap = inner - pad_x - visible_width(line)
            parts.append(
                self.paint(LIGHT["v"], border)
                + " " * pad_x
                + line
                + " " * max(0, gap)
                + self.paint(LIGHT["v"], border)
            )
        parts.extend([blank] * pad_y)
        parts.append(self._rule(LIGHT["bl"], LIGHT["h"], LIGHT["br"], inner, border, ""))
        self.write("\n".join(parts) + "\n")

    def _rule(self, left: str, mid: str, right: str, inner: int, border: str, title: str) -> str:
        if not title:
            return self.paint(left + mid * inner + right, border)
        label_w = visible_width(title) + 2
        dashes = max(0, inner - label_w)
        left_n = dashes // 2
        right_n = dashes - left_n
        return (
            self.paint(left + mid * left_n, border)
            + " "
            + self.paint(title, "bold")
            + " "
            + self.paint(mid * right_n + right, border)
        )

    def table(
        self,
        title: str,
        headers: Sequence[str],
        rows: Sequence[Sequence[Cell]],
        styles: Sequence[Tuple[str, ...]],
        heavy: bool = False,
        wrap: Optional[Sequence[int]] = None,
    ) -> None:
        box = HEAVY if heavy else LIGHT
        wrap_at = set(wrap or ())
        plain_rows = [[_cell_plain(cell) for cell in row] for row in rows]
        widths = [visible_width(header) for header in headers]
        for row in plain_rows:
            for index, text in enumerate(row):
                if index not in wrap_at:
                    widths[index] = max(widths[index], visible_width(text))
        self._fit_wrapped(widths, wrap_at, plain_rows)
        rendered = []
        for row in rows:
            height = 1
            wrapped: List[List[str]] = []
            for index, cell in enumerate(row):
                lines = _wrap_cell(cell, widths[index] if index in wrap_at else None)
                wrapped.append(lines)
                height = max(height, len(lines))
            block = []
            for line_index in range(height):
                painted = []
                for index, lines in enumerate(wrapped):
                    source = row[index]
                    text = lines[line_index] if line_index < len(lines) else ""
                    if isinstance(source, list):
                        painted.append(self._paint_segments(source) if line_index == 0 else "")
                    else:
                        painted.append(self.paint(text, *styles[index]) if styles[index] else text)
                block.append(self._row(box, widths, painted))
            rendered.append(block)

        full = self._row_width(box, widths)
        if title:
            gap = max(0, full - visible_width(title))
            self.write(" " * (gap // 2) + self.paint(title, "italic") + "\n")
        self.write(self._join(box, widths, "tl", "h", "tj", "tr") + "\n")
        self.write(self._row(box, widths, [self.paint(header, "bold") for header in headers]) + "\n")
        self.write(self._join(box, widths, "lj", "h", "x", "rj") + "\n")
        for block in rendered:
            for line in block:
                self.write(line + "\n")
        self.write(self._join(box, widths, "bl", "h", "bj", "br") + "\n")

    def _fit_wrapped(self, widths: List[int], wrap_at: set, plain_rows: List[List[str]]) -> None:
        if not wrap_at:
            return
        overhead = 1 + len(widths) + sum(2 for _ in widths)
        budget = self.width - overhead - sum(widths[i] for i in range(len(widths)) if i not in wrap_at)
        if budget <= 0:
            return
        natural = []
        for index in sorted(wrap_at):
            longest = max((visible_width(row[index]) for row in plain_rows), default=0)
            longest = max(longest, widths[index])
            natural.append(longest)
        extra = sum(natural)
        if extra <= budget:
            for index, size in zip(sorted(wrap_at), natural):
                widths[index] = size
            return
        share = max(12, budget // len(wrap_at))
        for index in wrap_at:
            widths[index] = max(widths[index], min(share, max((visible_width(row[index]) for row in plain_rows), default=0)))

    def _paint_segments(self, segments: List[Tuple[str, Tuple[str, ...]]]) -> str:
        return "".join(self.paint(text, *style) if style else text for text, style in segments)

    def _row(self, box: Dict[str, str], widths: List[int], cells: Sequence[str]) -> str:
        parts = [box["v"]]
        for width, cell in zip(widths, cells):
            gap = width - visible_width(cell)
            parts.append(" " + cell + " " * (max(0, gap) + 1))
            parts.append(box["v"])
        return "".join(parts)

    def _join(self, box: Dict[str, str], widths: List[int], left: str, mid: str, cross: str, right: str) -> str:
        pieces = [box[left]]
        for index, width in enumerate(widths):
            pieces.append(box[mid] * (width + 2))
            pieces.append(box[right] if index == len(widths) - 1 else box[cross])
        return "".join(pieces)

    def _row_width(self, box: Dict[str, str], widths: List[int]) -> int:
        return visible_width(self._join(box, widths, "tl", "h", "tj", "tr"))


def _cell_plain(cell: Cell) -> str:
    if isinstance(cell, str):
        return cell
    return "".join(text for text, _style in cell)


def _wrap_cell(cell: Cell, width: Optional[int]) -> List[str]:
    text = _cell_plain(cell)
    if width is None or visible_width(text) <= width:
        return [text]
    words = text.split()
    if not words:
        return [""]
    lines: List[str] = []
    current = words[0]
    for word in words[1:]:
        if visible_width(current) + 1 + visible_width(word) <= width:
            current += " " + word
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


class Spinner:
    def __init__(self, screen: Screen, label: str):
        self.screen = screen
        self.label = label
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def __enter__(self):
        isatty = getattr(self.screen.out, "isatty", lambda: False)
        if not isatty():
            self.screen.write(f"Running {self.label}...\n")
            return self
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._thread is None:
            return False
        self._stop.set()
        self._thread.join()
        self.screen.write("\r\033[K")
        return False

    def _spin(self) -> None:
        frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
        index = 0
        while not self._stop.is_set():
            frame = frames[index % len(frames)]
            line = self.screen.paint(f"{frame} Running {self.label}...", "bold", "green")
            self.screen.out.write("\r" + line + "\033[K")
            self.screen.out.flush()
            index += 1
            self._stop.wait(0.08)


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


def _summary_lines(rows: List[Dict], baseline: Optional[float]) -> List[str]:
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
    return lines or ["No results"]


def _sysctl(key: str) -> str:
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", key],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.strip()


def _proc_cpuinfo() -> Optional[Dict]:
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return None
    model = ""
    threads = 0
    cores = set()
    block: Dict[str, str] = {}

    def flush(current: Dict[str, str]) -> None:
        nonlocal threads
        if "processor" in current:
            threads += 1
        phys = current.get("physical id")
        core = current.get("core id")
        if phys is not None and core is not None:
            cores.add((phys, core))
        elif core is not None:
            cores.add(("0", core))

    for line in text.splitlines():
        if not line.strip():
            if block:
                flush(block)
                block = {}
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if key == "model name" and not model:
            model = value
        block[key] = value
    if block:
        flush(block)
    return {"model": model, "threads": threads, "cores": len(cores)}


def _memory_gb() -> str:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                kb = float(line.split()[1])
                return f"{kb / (1024 * 1024):.1f}"
    except (OSError, ValueError, IndexError):
        pass
    memsize = _sysctl("hw.memsize")
    if memsize.isdigit():
        return f"{int(memsize) / (1024 ** 3):.1f}"
    return "Unknown"


def _memory_label(total_gb: str) -> str:
    if total_gb == "Unknown":
        return "Unknown"
    return f"{total_gb} GB"


class BenchmarkRunner:
    def __init__(self, root: Path, screen: Optional[Screen] = None):
        self.root = root
        self.screen = screen or Screen()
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
        data: Dict = {}
        if path.exists():
            try:
                data = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                self.screen.write(f"Could not read {path}: {exc}\n")
                data = {}
        for key in features:
            features[key] = bool(data.get(key))
        return {
            "cpu_info": self._cpu_info(),
            "memory_info": {"total_gb": _memory_gb()},
            "benchmarks": self._find_benchmarks(),
            "features": features,
            "cc": data.get("cc", ""),
        }

    def _cpu_info(self) -> Dict:
        threads = os.cpu_count() or 1
        cores = threads
        model = "Unknown"
        linux = _proc_cpuinfo()
        if linux:
            if linux["model"]:
                model = linux["model"]
            if linux["threads"]:
                threads = linux["threads"]
            if linux["cores"]:
                cores = linux["cores"]
        if model == "Unknown" or platform.system() == "Darwin":
            brand = _sysctl("machdep.cpu.brand_string")
            if brand:
                model = brand
        if platform.system() == "Darwin":
            physical = _sysctl("hw.physicalcpu")
            logical = _sysctl("hw.logicalcpu")
            if physical.isdigit():
                cores = int(physical)
            if logical.isdigit():
                threads = int(logical)
        if model == "Unknown":
            processor = platform.processor()
            if processor:
                model = processor
        return {"model": model, "cores": cores, "threads": threads}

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

    def _print_header(self) -> None:
        lines = [
            self.screen.paint("FLOPS Benchmark Suite", "bold"),
            self.screen.paint("Finite FP64 and FP32 throughput", "dim"),
        ]
        self.screen.panel(lines, border="magenta", pad=(1, 2))

    def _feature_cell(self) -> List[Tuple[str, Tuple[str, ...]]]:
        parts = []
        items = list(self.capabilities["features"].items())
        for index, (name, enabled) in enumerate(items):
            mark = "✓" if enabled else "✗"
            text = f"{mark} {name.upper()}"
            if index != len(items) - 1:
                text += " "
            parts.append((text, ("green",) if enabled else ("red",)))
        return parts

    def _print_system_info(self) -> None:
        cpu = self.capabilities["cpu_info"]
        mem = self.capabilities["memory_info"]
        rows = [
            ["CPU Model", cpu["model"]],
            ["CPU", f"{cpu['cores']} cores, {cpu['threads']} hardware threads"],
            ["Memory", _memory_label(mem["total_gb"])],
            ["Platform", f"{platform.system()} {platform.release()}"],
            ["Features", self._feature_cell()],
        ]
        self.screen.write("\n")
        self.screen.table(
            "System Information",
            ["Component", "Details"],
            rows,
            [("cyan",), ("white",)],
        )

    def _status_cell(self, info: Dict) -> List[Tuple[str, Tuple[str, ...]]]:
        if info["available"] and info["executable"]:
            return [("✓ Ready", ("green",))]
        if info["available"]:
            return [("Not executable", ("yellow",))]
        return [("✗ Missing", ("red",))]

    def _print_benchmark_status(self) -> None:
        rows = []
        for name, info in self.capabilities["benchmarks"].items():
            rows.append([name.title(), self._status_cell(info), info["description"]])
        self.screen.write("\n")
        self.screen.table(
            "Available Benchmarks",
            ["Benchmark", "Status", "Description"],
            rows,
            [("cyan",), (), ("dim",)],
            wrap=(2,),
        )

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
            self.screen.write("\n" + self.screen.paint("No benchmarks available to run. Run 'make' first.", "red") + "\n")
            return 1

        self.screen.write(f"\nRunning {len(ready)} benchmark executable(s)...\n\n")

        rows: List[Dict] = []
        failed = False
        for name, info in ready:
            with Spinner(self.screen, name):
                result = self._run_executable(info["path"])
            self.results[name] = result
            if result["success"]:
                rows.extend(result["rows"])
                if verbose:
                    self.screen.write(self.screen.paint("✓", "green") + f" {name} completed\n")
            else:
                failed = True
                self.screen.write(self.screen.paint("✗", "red") + f" {name} failed: {result['error']}\n")

        self._display_results(rows)
        if verbose:
            self._display_detailed_output()
        return 1 if failed or not rows else 0

    def _display_results(self, rows: List[Dict]) -> None:
        if not rows:
            return
        baseline = _fp64_baseline(rows)
        table_rows = []
        for row in rows:
            table_rows.append([
                LABELS.get(row["name"], row["name"]),
                row["precision"],
                _format_rate(row["mflops"]),
                _relative(row, rows, baseline),
                f"{row['time_s']:.3f}s",
            ])
        self.screen.write("\n")
        self.screen.table(
            "Benchmark Results",
            ["Benchmark", "Precision", "Performance", "Vs scalar", "Duration"],
            table_rows,
            [("cyan",), ("white",), ("white",), ("yellow",), ("dim",)],
            heavy=True,
        )
        summary = [self.screen.paint(line, "white") for line in _summary_lines(rows, baseline)]
        self.screen.write("\n")
        self.screen.panel(summary, border="green", title="Summary", pad=(0, 1))

    def _display_detailed_output(self) -> None:
        self.screen.write("\n" + self.screen.paint("Detailed benchmark output", "bold") + "\n")
        for name, result in self.results.items():
            output = result.get("output") or ""
            if not output:
                continue
            body = [self.screen.paint(line, "white") for line in output.rstrip().splitlines()]
            self.screen.write("\n")
            self.screen.panel(body, border="blue", title=name.title(), pad=(0, 1))


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run the Sisu FLOPS benchmarks and print a results table.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show raw benchmark output")
    parser.add_argument("-b", "--build", action="store_true", help="Build benchmarks before running")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent
    os.chdir(root)

    if args.build:
        print("Building benchmarks...")
        built = subprocess.run(["make", "all"], cwd=root)
        if built.returncode != 0:
            print(f"Build failed with exit {built.returncode}")
            sys.exit(built.returncode or 1)
        print("Build successful\n")

    runner = BenchmarkRunner(root)
    sys.exit(runner.run_benchmarks(verbose=args.verbose))


if __name__ == "__main__":
    main()
