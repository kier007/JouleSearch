"""Build the extension on Windows/MSVC or Linux, without modifying system settings."""
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
import pybind11

root = Path(__file__).resolve().parents[1]
env = os.environ.copy()
cuda = Path(env.get("JOULESEARCH_CUDA", env.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8")))
nvcc = cuda / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
if not nvcc.exists():
    found = shutil.which("nvcc")
    if not found: raise SystemExit("CUDA Toolkit not found; set JOULESEARCH_CUDA")
    nvcc = Path(found); cuda = nvcc.parent.parent
build = root / "build"
build.mkdir(exist_ok=True)
if os.name == "nt":
    vcvars = Path(env.get("JOULESEARCH_VCVARS", r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"))
    if not vcvars.exists(): raise SystemExit("MSVC build tools missing; set JOULESEARCH_VCVARS")
    output = subprocess.check_output(f'"{vcvars}" >nul && set', shell=True, text=True)
    for line in output.splitlines():
        if "=" in line:
            key, value = line.split("=", 1); env[key] = value
suffix = sysconfig.get_config_var("EXT_SUFFIX")
target = root / "joulesearch" / ("_cuda" + suffix)
args = [str(nvcc), str(root / "native" / "search.cu"), "-o", str(target), "-shared", "-O3", "-std=c++17",
        "-arch=sm_61", "-I" + pybind11.get_include(), "-I" + sysconfig.get_path("include"), "-lcublas"]
if os.name == "nt":
    args += ["-Xcompiler", "/MD,/EHsc", "-L" + str(Path(sys.base_prefix) / "libs"), "-lpython" + str(sys.version_info.major) + str(sys.version_info.minor)]
else:
    args += ["-Xcompiler", "-fPIC"]
print("Building CUDA extension for sm_61", flush=True)
subprocess.run(args, env=env, cwd=build, check=True)
metadata = {"python": sys.version, "platform": platform.platform(), "command": args,
            "nvcc": subprocess.check_output([str(nvcc), "--version"], text=True),
            "extension": target.name}
(build / "build_info.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print(target, flush=True)
