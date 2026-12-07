#!/usr/bin/env python3
"""打印本机实测环境，用于给 benchmark 数字标注前提。无第三方依赖。

    python3 env_report.py            # 人类可读
    python3 env_report.py --json     # 机器可读
"""
import json
import os
import platform
import shutil
import subprocess
import sys


def read(path, default=None):
    try:
        return open(path).read().strip()
    except Exception:
        return default


def cpu_model():
    for line in read("/proc/cpuinfo", "").splitlines():
        if line.lower().startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def flags():
    have = set()
    for line in read("/proc/cpuinfo", "").splitlines():
        if line.lower().startswith("flags"):
            have = set(line.split(":", 1)[1].split())
            break
    return [f for f in ("avx512f", "avx2", "fma", "f16c") if f in have]


def cgroup_cpu_quota():
    v = read("/sys/fs/cgroup/cpu.max")
    if v and v.split()[0] != "max":
        q, p = v.split()
        return round(int(q) / int(p), 2)
    v = read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    if v and v != "-1":
        per = int(read("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "100000"))
        return round(int(v) / per, 2)
    return None


def cgroup_mem_limit():
    v = read("/sys/fs/cgroup/memory.max")
    if v and v != "max":
        return round(int(v) / 2 ** 30, 2)
    v = read("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    if v and int(v) < 2 ** 60:
        return round(int(v) / 2 ** 30, 2)
    return None


def host_mem_gib():
    for line in read("/proc/meminfo", "").splitlines():
        if line.startswith("MemTotal"):
            return round(int(line.split()[1]) / 2 ** 20, 2)
    return None


DISTS = {"opencc": "opencc-python-reimplemented", "av": "av",
         "faster_whisper": "faster-whisper", "ctranslate2": "ctranslate2"}


def pkg_versions():
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for m in ("faster_whisper", "ctranslate2", "av", "numpy", "onnxruntime", "opencc"):
        try:
            out[m] = version(DISTS.get(m, m))
        except PackageNotFoundError:
            try:
                out[m] = getattr(__import__(m), "__version__", None)
            except Exception:
                out[m] = None
    return out


def gpu():
    if shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                                "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
            if r.returncode == 0 and r.stdout.strip():
                return r.stdout.strip()
        except Exception:
            pass
    if os.path.exists("/dev/nvidia0"):
        return "nvidia device present, details unavailable"
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return "Apple Silicon (Metal via CoreML not used by faster-whisper CPU path)"
    return "none"


def os_name():
    for line in read("/etc/os-release", "").splitlines():
        if line.startswith("PRETTY_NAME="):
            return line.split("=", 1)[1].strip().strip('"')
    return platform.platform()


def collect():
    return {
        "cpu_model": cpu_model(),
        "cpu_count_reported": os.cpu_count(),
        "cpu_quota_cores": cgroup_cpu_quota(),
        "cpu_flags": flags(),
        "mem_host_gib": host_mem_gib(),
        "mem_cgroup_limit_gib": cgroup_mem_limit(),
        "os": os_name(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "gpu": gpu(),
        "packages": pkg_versions(),
    }


def main():
    info = collect()
    if "--json" in sys.argv:
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return
    print("实测环境")
    print(f"  CPU          {info['cpu_model']}")
    print(f"  核数         os.cpu_count()={info['cpu_count_reported']}  "
          f"cgroup 配额={info['cpu_quota_cores']} 核  ← 以配额为准")
    print(f"  指令集       {', '.join(info['cpu_flags']) or 'n/a'}")
    print(f"  内存         cgroup 上限={info['mem_cgroup_limit_gib']} GiB  "
          f"（宿主机报 {info['mem_host_gib']} GiB）")
    print(f"  系统         {info['os']} / kernel {info['kernel']}")
    print(f"  Python       {info['python']}")
    print(f"  GPU          {info['gpu']}")
    print("  依赖")
    for k, v in info["packages"].items():
        print(f"    {k:16s} {v or '未安装'}")


if __name__ == "__main__":
    main()
