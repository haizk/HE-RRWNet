import argparse
import random
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from models import build_model

INPUT_SIZES = {"RITE": (592, 576), "HRF": (688, 1040)}
CONFIGURATIONS = [
    ("Half-UNet", 0),
    ("H-RRWNet", 6),
    ("H-RRWNet-SE", 6),
    *[("HE-RRWNet", iterations) for iterations in range(1, 7)],
    ("RRWNet", 5),
    ("RRWNet", 6),
]
ROUNDS = 10
SETTLING_PASSES = 2
TIMED_PASSES = 10


def count_macs(model, x):
    macs = 0

    def add_macs(module, inputs, output):
        nonlocal macs
        feature_map = inputs[0] if isinstance(module, nn.ConvTranspose2d) else output
        macs += feature_map.numel() // feature_map.shape[1] * module.weight.numel()

    convolutions = [m for m in model.modules() if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d))]
    handles = [m.register_forward_hook(add_macs) for m in convolutions]
    model(x)
    for handle in handles:
        handle.remove()
    return macs


def profile(name, iterations, x):
    model = build_model(name, iterations).cuda().eval()
    macs = count_macs(model, x)
    torch.cuda.reset_peak_memory_stats()
    model(x)
    return {
        "Model": name,
        "K": iterations,
        "Parameters": sum(p.numel() for p in model.parameters()),
        "GMAC": macs / 1e9,
        "Peak_MiB": torch.cuda.max_memory_allocated() / 2**20,
    }


def forward_ms(model, x):
    torch.cuda.synchronize()
    start = time.perf_counter()
    model(x)
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - start)


def measure_latencies(x, warmup_seconds):
    models = {configuration: build_model(*configuration).cuda().eval() for configuration in CONFIGURATIONS}
    warmup_end = time.perf_counter() + warmup_seconds
    while time.perf_counter() < warmup_end:
        forward_ms(models["RRWNet", 6], x)
    random.seed(0)
    rows = []
    for _ in range(ROUNDS):
        for name, iterations in random.sample(CONFIGURATIONS, len(CONFIGURATIONS)):
            for _ in range(SETTLING_PASSES):
                forward_ms(models[name, iterations], x)
            rows += [{"Model": name, "K": iterations, "Latency_ms": forward_ms(models[name, iterations], x)} for _ in range(TIMED_PASSES)]
    return pd.DataFrame(rows)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Measure parameters, GMAC, peak memory, and latency for one image.")
    parser.add_argument("dataset", choices=INPUT_SIZES)
    parser.add_argument("--warmup-seconds", type=float, default=300)
    parser.add_argument("--output", type=Path, default=Path("cost.csv"))
    settings = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    x = torch.randn(1, 3, *INPUT_SIZES[settings.dataset], device="cuda")
    profiles = pd.DataFrame([profile(*configuration, x) for configuration in CONFIGURATIONS])
    latencies = measure_latencies(x, settings.warmup_seconds).groupby(["Model", "K"]).Latency_ms
    cost = profiles.merge(latencies.agg(Latency_ms="mean", Latency_SD="std").reset_index(), on=["Model", "K"])
    cost.insert(0, "Dataset", settings.dataset)
    cost.to_csv(settings.output, index=False)
    print(cost.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
