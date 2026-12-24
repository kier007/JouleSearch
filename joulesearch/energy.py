"""Whole-GPU-board telemetry; estimates do not represent wall-plug electricity."""
import threading
import time
import numpy as np
import pynvml as nv


class PowerMonitor:
    def __init__(self, device=0, interval=.1):
        nv.nvmlInit()
        self.handle = nv.nvmlDeviceGetHandleByIndex(device)
        self.interval = interval
        self.samples = []
        self.errors = []
        self.stop_event = threading.Event()

    def sample(self):
        try:
            self.samples.append({"seconds": time.perf_counter(),
                                 "watts": nv.nvmlDeviceGetPowerUsage(self.handle) / 1000,
                                 "used_bytes": int(nv.nvmlDeviceGetMemoryInfo(self.handle).used),
                                 "temperature_c": nv.nvmlDeviceGetTemperature(self.handle, nv.NVML_TEMPERATURE_GPU),
                                 "gpu_utilization": nv.nvmlDeviceGetUtilizationRates(self.handle).gpu})
        except nv.NVMLError as e:
            self.errors.append(str(e))

    def _run(self):
        while not self.stop_event.wait(self.interval): self.sample()

    def __enter__(self):
        self.start = time.perf_counter(); self.sample()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set(); self.thread.join(); self.sample()
        self.end = time.perf_counter()
        nv.nvmlShutdown()

    def result(self):
        if len(self.samples) < 2:
            raise RuntimeError("insufficient GPU power telemetry: " + "; ".join(self.errors))
        t = np.asarray([s["seconds"] for s in self.samples])
        p = np.asarray([s["watts"] for s in self.samples])
        # Extend endpoint samples to the exact window boundaries.
        joules = float(np.trapezoid(np.r_[p[0], p, p[-1]], np.r_[self.start, t, self.end]))
        return {"joules": joules, "seconds": self.end - self.start,
                "average_watts": joules / (self.end - self.start),
                "max_sample_gap_seconds": float(np.diff(t).max()),
                "device_peak_used_bytes": max(s["used_bytes"] for s in self.samples),
                "samples": [{**s, "seconds": s["seconds"] - self.start} for s in self.samples],
                "telemetry_errors": self.errors,
                "scope": "gross GPU board energy estimated from NVML power samples"}


def hardware():
    import platform
    nv.nvmlInit()
    try:
        h = nv.nvmlDeviceGetHandleByIndex(0)
        return {"platform": platform.platform(), "gpu": nv.nvmlDeviceGetName(h),
                "driver": nv.nvmlSystemGetDriverVersion(),
                "memory_bytes": nv.nvmlDeviceGetMemoryInfo(h).total,
                "power_limit_watts": nv.nvmlDeviceGetPowerManagementLimit(h)/1000}
    finally: nv.nvmlShutdown()
