"""JouleSearch research prototype. Novelty and savings are not assumed."""
import os
from pathlib import Path
_dll_handles = []
if os.name == "nt":
    for _candidate in [os.environ.get("JOULESEARCH_CUDA", ""), os.environ.get("CUDA_PATH", ""),
                       r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"]:
        if _candidate and (Path(_candidate) / "bin").is_dir():
            _dll_handles.append(os.add_dll_directory(str(Path(_candidate) / "bin")))
from .index import Config, Index, SearchResult, build, load

__all__ = ["Config", "Index", "SearchResult", "build", "load"]
__version__ = "0.2.0"
