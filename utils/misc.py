# utils/misc.py
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import random
import time
from collections import deque
from typing import Any, Dict

import numpy as np
import torch


# =========================================================
# Seed (재현성)
# =========================================================

def set_seed(seed: int = 42):
    """
    Set random seed for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # deterministic (slower but reproducible)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =========================================================
# Directory
# =========================================================

def ensure_dir(path: str):
    """
    Create directory if not exists.
    """
    if path is None or path == "":
        return
    os.makedirs(path, exist_ok=True)


# =========================================================
# Device
# =========================================================

def get_device():
    """
    Get torch device.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_device(batch: Dict[str, Any], device: torch.device):
    """
    Move batch dict to device.
    """
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


# =========================================================
# Parameter Count
# =========================================================

def count_parameters(model):
    """
    Count trainable parameters.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =========================================================
# Timer
# =========================================================

class Timer:
    def __init__(self):
        self.start_time = None

    def start(self):
        self.start_time = time.time()

    def elapsed(self):
        if self.start_time is None:
            return 0.0
        return time.time() - self.start_time

    def reset(self):
        self.start()


# =========================================================
# AverageMeter (기본)
# =========================================================

class AverageMeter:
    """
    Track average of values.
    """

    def __init__(self, name: str = "meter"):
        self.name = name
        self.reset()

    def reset(self):
        self.val = 0.0
        self.sum = 0.0
        self.count = 0
        self.avg = 0.0

    def update(self, val: float, n: int = 1):
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)

    def __str__(self):
        return f"{self.name}: {self.avg:.4f}"


# =========================================================
# SmoothedValue (sliding window)
# =========================================================

class SmoothedValue:
    """
    Track smoothed values over a window.
    """

    def __init__(self, window_size: int = 20):
        self.window_size = window_size
        self.deque = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0

    def update(self, value: float):
        value = float(value)
        self.deque.append(value)
        self.count += 1
        self.total += value

    @property
    def median(self):
        d = torch.tensor(list(self.deque))
        return d.median().item()

    @property
    def avg(self):
        d = torch.tensor(list(self.deque))
        return d.mean().item()

    @property
    def global_avg(self):
        return self.total / max(self.count, 1)

    def __str__(self):
        return f"{self.avg:.4f} (global {self.global_avg:.4f})"


# =========================================================
# Metric Logger
# =========================================================

class MetricLogger:
    """
    Log multiple metrics.
    """

    def __init__(self):
        self.meters = {}

    def update(self, **kwargs):
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                v = v.item()
            if k not in self.meters:
                self.meters[k] = SmoothedValue()
            self.meters[k].update(v)

    def __str__(self):
        return " | ".join(
            [f"{k}: {str(v)}" for k, v in self.meters.items()]
        )


# =========================================================
# ETA 계산
# =========================================================

def format_time(seconds: float):
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def compute_eta(start_time: float, current_iter: int, total_iter: int):
    elapsed = time.time() - start_time
    if current_iter == 0:
        return "00:00:00"

    avg_time = elapsed / current_iter
    remaining = avg_time * (total_iter - current_iter)
    return format_time(remaining)


# =========================================================
# Debug Test
# =========================================================

if __name__ == "__main__":
    print("=== misc.py test ===")

    set_seed(42)

    device = get_device()
    print("Device:", device)

    meter = AverageMeter("loss")
    for i in range(5):
        meter.update(i)
    print(meter)

    logger = MetricLogger()
    for i in range(10):
        logger.update(loss=i * 0.1, acc=1 - i * 0.05)
    print(logger)

    print("ETA example:", compute_eta(time.time() - 10, 5, 100))