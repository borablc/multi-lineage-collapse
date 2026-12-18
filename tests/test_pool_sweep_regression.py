"""Regression test: Pool reproduces every training draw of the IISEC 2027 sweep demo.

explorations/sweep_demo.py ran on an in-script mini pool (new_pool / add_to_pool /
next_generation). Which rows a model draws depends only on the pool's length and the
draw seed, not on the images, so the syn_frac column of all 45 committed CSVs can be
replayed here with zero images and no training. A match is bit-exact (==): the same
randperm call, the same float32 mean, the same Python sum over the N models, and
Python's csv writes repr(float), which reads back to the same number.

Needs CUDA: the sweep drew with CUDA generators, and randperm gives different
numbers on CPU and CUDA.
"""
import csv

import pytest
import torch

from lab.paths import PROJECT_ROOT
from lab.pool import Pool

DEVICE = "cuda"
RUNS_DIR = PROJECT_ROOT / "explorations" / "sweep_demo_ep50_n3_g5" / "runs"

# Sweep demo configuration (frozen, see explorations/sweep_demo.py)
NS = (1, 2, 3)
MR_RATIOS = (0.10, 0.25, 0.50)  # mr_id = index + 1; mr_id 0 is Gen0
SEEDS = (0, 1, 2, 3, 4)
N_GENS = 5
R = 60_000
PURPOSES = {"train": 0, "draw": 1, "generate": 2, "measure": 3}

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the sweep drew with CUDA generators")


def make_seed(seed: int, n: int, mr_id: int, gen: int, k: int, purpose: str) -> int:
    """Copied from explorations/sweep_demo.py. This tests a frozen output: do not change it.

    In step 5 the seed hierarchy moves into lab; this test should then import it from there.
    """
    assert n < 10 and mr_id < 10 and k < 10 and gen < 100
    return seed * 1_000_000 + n * 100_000 + mr_id * 10_000 + gen * 100 + k * 10 + PURPOSES[purpose]


def replay_syn_frac(seed: int, n: int, mr_id: int) -> list[float]:
    """syn_frac of Gen1..Gen N_GENS for one sweep configuration, replayed on a Pool.

    Same order as sweep_demo.next_generation: the Gen (gen - 1) models write first
    (tagged gen - 1), then each Gen gen model draws R rows. Images are 1x1 zeros,
    since only the pool's length matters for the draws.
    """
    m = round(MR_RATIOS[mr_id - 1] * R)
    assert m % n == 0
    pool = Pool(torch.zeros((R, 1, 1), dtype=torch.uint8, device=DEVICE))

    out = []
    for gen in range(1, N_GENS + 1):
        for k in range(n):
            pool.add(torch.zeros((m // n, 1, 1), dtype=torch.uint8, device=DEVICE), source=k, gen=gen - 1)

        total = 0.0
        for k in range(n):
            g = torch.Generator(device=DEVICE).manual_seed(make_seed(seed, n, mr_id, gen, k, "draw"))
            idx = pool.draw(gen, k, R, g)
            total += pool.synthetic_fraction(idx)
        out.append(total / n)
    return out


def load_syn_frac(seed: int, n: int, mr_id: int) -> list[float]:
    """syn_frac column of one committed CSV, ordered by gen (Gen0 included)."""
    pct = round(MR_RATIOS[mr_id - 1] * 100)
    path = RUNS_DIR / f"n{n}_mr{pct}_seed{seed}.csv"
    with open(path, newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda row: int(row["gen"]))
    assert [int(row["gen"]) for row in rows] == list(range(N_GENS + 1)), f"{path.name}: unexpected gens"
    return [float(row["syn_frac"]) for row in rows]


CONFIGS = [(seed, n, mr_id) for seed in SEEDS for n in NS for mr_id in range(1, len(MR_RATIOS) + 1)]
IDS = [f"n{n}_mr{round(MR_RATIOS[mr_id - 1] * 100)}_seed{seed}" for seed, n, mr_id in CONFIGS]


@pytest.mark.parametrize("seed, n, mr_id", CONFIGS, ids=IDS)
def test_pool_reproduces_sweep_demo_draws(seed: int, n: int, mr_id: int):
    expected = load_syn_frac(seed, n, mr_id)

    assert expected[0] == 0.0  # Gen0 trains on real data only
    assert replay_syn_frac(seed, n, mr_id) == expected[1:]