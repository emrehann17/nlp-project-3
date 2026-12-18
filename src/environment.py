"""Local hardware, OS, Python, and Ollama environment inspection utilities.

This module inspects the actual runtime environment and queries local Ollama
model metadata without executing inference or modifying system configuration.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from src.config import PROVISIONAL_OLLAMA_ENDPOINT


def _run_readonly_cmd(args: list[str], timeout: float = 10.0) -> tuple[int, str, str]:
    """Run a read-only diagnostic command and return (returncode, stdout, stderr)."""
    try:
        completed = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return completed.returncode, completed.stdout.strip(), completed.stderr.strip()
    except FileNotFoundError as exc:
        return 127, "", str(exc)
    except subprocess.TimeoutExpired as exc:
        return 124, "", f"Command timed out after {timeout}s: {exc}"


def get_os_info() -> dict[str, Any]:
    """Collect operating system, kernel, distribution, and WSL2 metadata."""
    os_release: dict[str, str] = {}
    os_release_path = Path("/etc/os-release")
    if os_release_path.is_file():
        for line in os_release_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if "=" in line and not line.startswith("#"):
                key, value = line.split("=", 1)
                os_release[key.strip()] = value.strip().strip('"')

    uname = platform.uname()
    is_wsl = "microsoft" in uname.release.lower() or "wsl" in uname.release.lower()
    return {
        "system": uname.system,
        "release": uname.release,
        "version": uname.version,
        "machine": uname.machine,
        "pretty_name": os_release.get("PRETTY_NAME"),
        "distro_id": os_release.get("ID"),
        "distro_version": os_release.get("VERSION_ID"),
        "is_wsl": is_wsl,
    }


def get_python_info() -> dict[str, Any]:
    """Collect Python interpreter metadata."""
    return {
        "version": platform.python_version(),
        "implementation": platform.python_implementation(),
        "executable": sys.executable,
    }


def get_cpu_info() -> dict[str, Any]:
    """Collect CPU model name and logical processor count."""
    model_name: str | None = None
    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.is_file():
        for line in cpuinfo_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                _, val = line.split(":", 1)
                model_name = val.strip()
                break
    return {
        "model_name": model_name or platform.processor() or None,
        "logical_cores": os.cpu_count(),
    }


def get_memory_info() -> dict[str, Any]:
    """Collect Linux/WSL2 visible memory and swap figures from /proc/meminfo."""
    meminfo_path = Path("/proc/meminfo")
    if not meminfo_path.is_file():
        return {"available": False, "reason": "/proc/meminfo not found"}

    parsed_kb: dict[str, int] = {}
    for line in meminfo_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.strip().split()
        if parts and parts[0].isdigit():
            parsed_kb[key.strip()] = int(parts[0])

    def _to_gib(kb: int | None) -> float | None:
        if kb is None:
            return None
        return round(kb / (1024 * 1024), 2)

    return {
        "available": True,
        "mem_total_kb": parsed_kb.get("MemTotal"),
        "mem_available_kb": parsed_kb.get("MemAvailable"),
        "mem_free_kb": parsed_kb.get("MemFree"),
        "swap_total_kb": parsed_kb.get("SwapTotal"),
        "swap_free_kb": parsed_kb.get("SwapFree"),
        "mem_total_gib": _to_gib(parsed_kb.get("MemTotal")),
        "mem_available_gib": _to_gib(parsed_kb.get("MemAvailable")),
        "swap_total_gib": _to_gib(parsed_kb.get("SwapTotal")),
        "note": (
            "In WSL2, /proc/meminfo reports memory allocated to the Linux VM, "
            "which may be lower than total physical host RAM."
        ),
    }


def get_gpu_info() -> dict[str, Any]:
    """Query NVIDIA GPU metadata via nvidia-smi."""
    rc, stdout, stderr = _run_readonly_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ]
    )
    if rc != 0:
        return {
            "available": False,
            "error": stderr or f"nvidia-smi exited with code {rc}",
            "gpus": [],
        }

    gpus: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5:
            gpus.append(
                {
                    "name": parts[0],
                    "driver_version": parts[1],
                    "memory_total_mib": int(parts[2]) if parts[2].isdigit() else parts[2],
                    "memory_used_mib": int(parts[3]) if parts[3].isdigit() else parts[3],
                    "memory_free_mib": int(parts[4]) if parts[4].isdigit() else parts[4],
                }
            )
    return {
        "available": len(gpus) > 0,
        "gpus": gpus,
    }


def _ollama_http_json(
    endpoint: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Perform a read-only metadata request against the local Ollama HTTP API."""
    url = endpoint.rstrip("/") + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_context_length(model_info: dict[str, Any]) -> int | None:
    """Extract reported maximum context length from Ollama model_info dict."""
    for key, value in model_info.items():
        if key.endswith(".context_length") and isinstance(value, int):
            return value
    return None


def _extract_architecture(model_info: dict[str, Any]) -> str | None:
    arch = model_info.get("general.architecture")
    return str(arch) if arch is not None else None


def _extract_parameter_count(model_info: dict[str, Any]) -> int | None:
    count = model_info.get("general.parameter_count")
    return count if isinstance(count, int) else None


def get_ollama_info(endpoint: str = PROVISIONAL_OLLAMA_ENDPOINT) -> dict[str, Any]:
    """Inspect local Ollama CLI version and installed model metadata.

    Only metadata endpoints (/api/version, /api/tags, /api/show) are queried.
    No model inference is performed.
    """
    rc, ver_out, ver_err = _run_readonly_cmd(["ollama", "--version"])
    cli_version = ver_out or ver_err or None

    info: dict[str, Any] = {
        "endpoint": endpoint,
        "cli_version_output": cli_version,
        "server_reachable": False,
        "server_version": None,
        "models": [],
        "error": None,
    }

    try:
        version_resp = _ollama_http_json(endpoint, "/api/version")
        info["server_version"] = version_resp.get("version")
        tags_resp = _ollama_http_json(endpoint, "/api/tags")
        info["server_reachable"] = True
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        info["error"] = f"Could not query Ollama API at {endpoint}: {exc}"
        return info

    models_out: list[dict[str, Any]] = []
    for item in tags_resp.get("models", []):
        name = item.get("name") or item.get("model")
        details = item.get("details", {}) or {}
        model_entry: dict[str, Any] = {
            "name": name,
            "model": item.get("model"),
            "digest": item.get("digest"),
            "size_bytes": item.get("size"),
            "modified_at": item.get("modified_at"),
            "family": details.get("family"),
            "families": details.get("families"),
            "parameter_size": details.get("parameter_size"),
            "quantization_level": details.get("quantization_level"),
            "format": details.get("format"),
            "architecture": None,
            "exact_parameter_count": None,
            "reported_max_context_length": None,
            "capabilities": None,
        }
        if name:
            try:
                show_resp = _ollama_http_json(endpoint, "/api/show", payload={"name": name})
                model_info = show_resp.get("model_info", {}) or {}
                model_entry["architecture"] = _extract_architecture(model_info)
                model_entry["exact_parameter_count"] = _extract_parameter_count(model_info)
                model_entry["reported_max_context_length"] = _extract_context_length(model_info)
                model_entry["capabilities"] = show_resp.get("capabilities")
            except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                model_entry["show_error"] = str(exc)
        models_out.append(model_entry)

    info["models"] = models_out
    return info


def collect_environment_snapshot(endpoint: str = PROVISIONAL_OLLAMA_ENDPOINT) -> dict[str, Any]:
    """Collect a complete JSON-serializable environment snapshot."""
    return {
        "schema_version": "1.0.0",
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "os": get_os_info(),
        "python": get_python_info(),
        "cpu": get_cpu_info(),
        "memory": get_memory_info(),
        "gpu": get_gpu_info(),
        "ollama": get_ollama_info(endpoint=endpoint),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect local environment and Ollama model metadata (no inference)."
    )
    parser.add_argument(
        "--endpoint",
        default=PROVISIONAL_OLLAMA_ENDPOINT,
        help=f"Local Ollama API endpoint (default: {PROVISIONAL_OLLAMA_ENDPOINT}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write JSON environment snapshot.",
    )
    args = parser.parse_args(argv)

    snapshot = collect_environment_snapshot(endpoint=args.endpoint)
    rendered = json.dumps(snapshot, indent=2)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Environment snapshot written to {args.output}")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
