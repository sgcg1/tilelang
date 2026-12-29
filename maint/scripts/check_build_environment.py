"""Preflight a TileLang build directory and Ascend toolchain.

The script is independent of TileLang's Python package so it can run before a
build or installation. It checks the CMake cache, the requested
USE_ASCEND/USE_CUDA combination, Bisheng, and the CANN installation.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


FALSE_VALUES = {"", "0", "FALSE", "NO", "OFF", "N"}
TARGETS = {
    "ascend": (True, False),
    "cuda": (False, True),
    "cpu": (False, False),
    "ascend-cuda": (True, True),
}
TEMP_PATTERNS = (
    re.compile(r"(?:^|[/\\])tmp(?:[/\\]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[/\\])temp(?:[/\\]|$)", re.IGNORECASE),
    re.compile(r"[/\\]var[/\\]tmp(?:[/\\]|$)", re.IGNORECASE),
    re.compile(r"appdata[/\\]local[/\\]temp", re.IGNORECASE),
    re.compile(r"pip-build-env", re.IGNORECASE),
    re.compile(r"pip-req-build", re.IGNORECASE),
    re.compile(r"[.]tmp[0-9a-z_.-]*", re.IGNORECASE),
)
VERSION_FILES = (
    "compiler/version.info",
    "x86_64-linux/ascend_toolkit_install.info",
    "x86_64-linux/ascend_all_cann_install.info",
    "aarch64-linux/ascend_toolkit_install.info",
    "aarch64-linux/ascend_all_cann_install.info",
    "ascend_toolkit_install.info",
    "ascend_all_cann_install.info",
    "opp/version.info",
    "version.info",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check a TileLang CMake cache and Ascend build environment before compiling."
    )
    parser.add_argument(
        "--target",
        choices=sorted(TARGETS),
        required=True,
        help="Expected backend combination. 'ascend' means USE_ASCEND=ON and USE_CUDA=OFF.",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=Path("build"),
        help="Build directory containing CMakeCache.txt, default: build.",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="TileLang source directory, default: repository root.",
    )
    parser.add_argument(
        "--require-cache",
        action="store_true",
        help="Fail when CMakeCache.txt is absent. Without this flag, absence is a warning.",
    )
    return parser.parse_args()


def normalize_path(path: Path) -> Path:
    return path.expanduser().resolve(strict=False)


def print_result(level: str, message: str) -> None:
    print(f"[{level}] {message}")


def parse_cache(cache_path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for raw_line in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("//") or line.startswith("#"):
            continue
        match = re.match(r"([^:=]+):[^=]*=(.*)", line)
        if match:
            entries[match.group(1)] = match.group(2).strip()
    return entries


def value_is_enabled(value: str | None) -> bool | None:
    if value is None:
        return None
    normalized = value.strip().strip('"').upper()
    if normalized in FALSE_VALUES:
        return False
    if normalized in {"1", "TRUE", "YES", "ON", "Y"}:
        return True
    # CMake accepts a toolkit path as an enabled backend value.
    if normalized:
        return True
    return False


def configured_value(name: str, cache: dict[str, str]) -> tuple[str | None, str]:
    if name in cache:
        return cache[name], "CMakeCache.txt"
    return os.environ.get(name), "environment"


def check_backend_flags(cache: dict[str, str], target: str) -> bool:
    expected_ascend, expected_cuda = TARGETS[target]
    ok = True
    for name, expected in (("USE_ASCEND", expected_ascend), ("USE_CUDA", expected_cuda)):
        raw, source = configured_value(name, cache)
        actual = value_is_enabled(raw)
        expected_text = "ON" if expected else "OFF"
        if actual is None:
            print_result("FAIL", f"{name} is not set. Expected {expected_text} for target {target}.")
            ok = False
            continue
        actual_text = "ON" if actual else "OFF"
        if actual != expected:
            print_result(
                "FAIL",
                f"{name}={raw!r} resolves to {actual_text} from {source}, "
                f"expected {expected_text} for target {target}.",
            )
            ok = False
        else:
            print_result("PASS", f"{name}={raw!r} resolves to {actual_text} from {source}.")
    return ok


def check_cache_paths(source_dir: Path, build_dir: Path, cache: dict[str, str]) -> bool:
    ok = True
    expected_source = normalize_path(source_dir)
    expected_build = normalize_path(build_dir)

    cached_source = cache.get("CMAKE_HOME_DIRECTORY")
    if cached_source:
        actual_source = normalize_path(Path(cached_source))
        if actual_source != expected_source:
            print_result("FAIL", f"CMAKE_HOME_DIRECTORY points to {actual_source}, expected {expected_source}.")
            ok = False
        else:
            print_result("PASS", f"CMAKE_HOME_DIRECTORY matches {expected_source}.")
    else:
        print_result("WARN", "CMAKE_HOME_DIRECTORY is absent from CMakeCache.txt.")

    cached_build = cache.get("CMAKE_CACHEFILE_DIR")
    if cached_build:
        actual_build = normalize_path(Path(cached_build))
        if actual_build != expected_build:
            print_result("FAIL", f"CMAKE_CACHEFILE_DIR points to {actual_build}, expected {expected_build}.")
            ok = False
        else:
            print_result("PASS", f"CMAKE_CACHEFILE_DIR matches {expected_build}.")

    suspicious = [
        (key, value)
        for key, value in cache.items()
        if key not in {"CMAKE_HOME_DIRECTORY", "CMAKE_CACHEFILE_DIR"}
        and any(pattern.search(value) for pattern in TEMP_PATTERNS)
    ]
    if suspicious:
        for key, value in suspicious:
            print_result("FAIL", f"CMakeCache contains a temporary path in {key}: {value}")
        ok = False
    else:
        print_result("PASS", "No known temporary path pattern was found in CMakeCache.txt.")
    return ok


def find_bisheng(cann_home: Path | None) -> Path | None:
    candidates: list[Path] = []
    bisheng_home = os.environ.get("BISHENG_HOME")
    if bisheng_home:
        candidates.append(Path(bisheng_home) / "bin" / "bisheng")
    if cann_home:
        candidates.extend((cann_home / "compiler" / "bin" / "bisheng", cann_home / "bin" / "bisheng"))
    found = shutil.which("bisheng")
    if found:
        candidates.append(Path(found))
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    return None


def check_toolchain() -> bool:
    raw_cann = os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_TOOLKIT_HOME")
    if not raw_cann:
        print_result("FAIL", "Neither ASCEND_HOME_PATH nor ASCEND_TOOLKIT_HOME is set.")
        cann_home = None
        cann_ok = False
    else:
        cann_home = normalize_path(Path(raw_cann))
        if not cann_home.is_dir():
            print_result("FAIL", f"CANN root does not exist: {cann_home}")
            cann_ok = False
        else:
            markers = (
                cann_home / "compiler",
                cann_home / "include",
                cann_home / "lib64",
                cann_home / "opp",
                cann_home / "ascend-toolkit",
            )
            present = [path.name for path in markers if path.exists()]
            if not present:
                print_result("FAIL", f"CANN root has no expected components: {cann_home}")
                cann_ok = False
            else:
                print_result("PASS", f"CANN root is available: {cann_home} ({', '.join(present)})")
                cann_ok = True
                for relpath in VERSION_FILES:
                    version_file = cann_home / relpath
                    if version_file.is_file():
                        print_result("INFO", f"CANN version file: {version_file}")
                        break

    bisheng = find_bisheng(cann_home)
    if bisheng is None:
        print_result("FAIL", "Cannot find executable Bisheng through BISHENG_HOME, CANN, or PATH.")
        bisheng_ok = False
    else:
        try:
            completed = subprocess.run(
                [str(bisheng), "--version"],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            print_result("FAIL", f"Bisheng is not usable at {bisheng}: {exc}")
            bisheng_ok = False
        else:
            version = (completed.stdout or completed.stderr).strip().splitlines()
            print_result("PASS", f"Bisheng is usable at {bisheng}: {version[0] if version else 'version unavailable'}")
            bisheng_ok = True
    return cann_ok and bisheng_ok


def main() -> int:
    args = parse_args()
    source_dir = normalize_path(args.source_dir)
    build_dir = normalize_path(args.build_dir)
    cache_path = build_dir / "CMakeCache.txt"

    print(f"TileLang source: {source_dir}")
    print(f"Build directory: {build_dir}")
    print(f"Expected target: {args.target}")

    cache: dict[str, str] = {}
    cache_ok = True
    if not cache_path.is_file():
        level = "FAIL" if args.require_cache else "WARN"
        print_result(level, f"CMakeCache.txt was not found at {cache_path}.")
        cache_ok = not args.require_cache
    else:
        print_result("INFO", f"Reading {cache_path}")
        try:
            cache = parse_cache(cache_path)
        except OSError as exc:
            print_result("FAIL", f"Cannot read CMakeCache.txt: {exc}")
            cache_ok = False
        else:
            cache_ok = check_cache_paths(source_dir, build_dir, cache)

    backend_ok = check_backend_flags(cache, args.target)
    toolchain_ok = check_toolchain() if args.target in {"ascend", "ascend-cuda"} else True
    passed = cache_ok and backend_ok and toolchain_ok
    print_result("PASS" if passed else "FAIL", "Build preflight passed." if passed else "Build preflight failed.")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
