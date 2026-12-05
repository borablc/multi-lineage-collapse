"""Demo sweep (IISEC 2027 paper): conv VAE, accumulate pool, N in {1, 2, 3}, M/R in {10%, 25%, 50%}, 5 seeds.

Exploration script, not the thesis pipeline: no checkpoints, minimal provenance (source, gen per pool row).
"""
import csv
import statistics
import time

import matplotlib.pyplot as plt
import torch
from torchvision.utils import save_image

from lab.data import load_fmnist, preprocess
from lab.judge.model import extract_features, load_judge
from lab.metrics.core import evaluate
from lab.paths import CHECKPOINT_DIR, PROJECT_ROOT
from lab.vae.model import BaseVAE
from lab.vae.train import evaluate_nelbo, generate_uint8, train_vae

ARCH = "conv"
NS = (1, 2, 3)
MR_RATIOS = (0.10, 0.25, 0.50)
SEEDS = (0, 1, 2, 3, 4)
N_GENS = 5  # generations after Gen0, so Gen0...Gen5 are trained and measured
R = 60_000
N_EVAL = 3000  # ecosystem output measured per generation, split evenly across the N models
DEVICE = "cuda"
EPOCHS = 50  # 2 for debugging, 50 (frozen recipe) for the demo
OUT_DIR = PROJECT_ROOT / "explorations" / f"sweep_demo_ep{EPOCHS}_n{len(NS)}_g{N_GENS}"
PURPOSES = {"train": 0, "draw": 1, "generate": 2, "measure": 3}
CSV_COLUMNS = ("gen", "syn_frac", "coverage", "precision", "density", "recall",
               "fid", "class_entropy", "test_nelbo", "seconds")
GRID_SEED = 541
GRID_SIZE = 64

COVERAGE_REAL = 0.9747   # A vs B, sanity baseline (step 2)
COVERAGE_NOISE = 0.0137  # A vs uniform noise, sanity scenario (step 2)
LINE_COLORS = {1: "tab:blue", 2: "tab:orange", 3: "tab:purple"}  # N -> color


def make_seed(seed: int, n: int, mr_id: int, gen: int, k: int, purpose: str) -> int:
    """Deterministic, unique integer seed for one (seed, N, M/R, gen, model, purpose) step.

    mr_id is the index into MR_RATIOS plus 1; Gen0 uses mr_id = 0 because it is shared by all M/R levels.
    purpose separates the random streams of one step (train, draw, generate, measure),
    so e.g. training and sampling of the same model never share a seed.
    Each field gets its own decimal digits so no two steps collide:
        seed * 1_000_000 + n * 100_000 + mr_id * 10_000 + gen * 100 + k * 10 + PURPOSES[purpose]
    """
    assert n < 10 and mr_id < 10 and k < 10 and gen < 100
    return seed * 1_000_000 + n * 100_000 + mr_id * 10_000 + gen * 100 + k * 10 + PURPOSES[purpose]


def check_config() -> None:
    """Fails fast, before any training, if some (N, M/R) combination cannot be split evenly."""
    for n in NS:
        assert N_EVAL % n == 0, f"N_EVAL = {N_EVAL} does not split across {n} models"
        for ratio in MR_RATIOS:
            m = round(ratio * R)
            assert m % n == 0, f"M = {m} (M/R = {ratio}) does not split across {n} models"


def measure(models: list[BaseVAE], judge, feat_a: torch.Tensor,
            x_test: torch.Tensor, generator: torch.Generator) -> dict[str, float]:
    """Measures the ecosystem output of one generation.

    Each model generates N_EVAL // len(models) images (uint8), they are concatenated
    into one (N_EVAL, 28, 28) set and evaluated against reference A.
    test_nelbo is the mean of evaluate_nelbo(model, x_test)["nelbo"] over the models.
    """
    assert N_EVAL % len(models) == 0
    out = []
    total_nelbo = 0.0
    for model in models:
        out.append(generate_uint8(model, N_EVAL // len(models), generator))
        total_nelbo += evaluate_nelbo(model, x_test)["nelbo"]
    samples = torch.cat(out)
    feats = extract_features(judge, samples)
    labels = judge.labels(feats)
    evals = evaluate(feat_a, feats, labels)
    evals["test_nelbo"] = total_nelbo / len(models)

    return evals


def save_grid(models: list[BaseVAE], path, seed: int = GRID_SEED) -> None:
    """Saves a grid of ecosystem samples (GRID_SIZE // N per model) as PNG, for the paper figure."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    per_model = GRID_SIZE // len(models)
    x = torch.cat([generate_uint8(m, per_model, g) for m in models])
    path.parent.mkdir(parents=True, exist_ok=True)
    save_image(preprocess(x), path, nrow=8)


def new_pool(x_real: torch.Tensor) -> dict[str, torch.Tensor]:
    """Pool with only real data. All three tensors live on x_real's device and share length P.

    x: (P, 28, 28) uint8; source: (P,) int64, -1 = real, k = made by model k; gen: (P,) int64, -1 for real.
    """
    tags = torch.full((len(x_real),), -1, dtype=torch.int64, device=x_real.device)
    return {"x": x_real, "source": tags, "gen": tags.clone()}


def add_to_pool(pool: dict[str, torch.Tensor], x_new: torch.Tensor, source: int, gen: int) -> None:
    """Appends x_new (uint8, same device) to the pool in place, tagged with its source model and generation."""
    assert x_new.dtype == torch.uint8
    n_new = len(x_new)
    device = pool["x"].device
    pool["x"] = torch.cat((pool["x"], x_new))
    pool["source"] = torch.cat((pool["source"], torch.full((n_new,), source, dtype=torch.int64, device=device)))
    pool["gen"] = torch.cat((pool["gen"], torch.full((n_new,), gen, dtype=torch.int64, device=device)))


def next_generation(pool: dict[str, torch.Tensor], prev_models: list[BaseVAE], x_seed: int,
                    n: int, mr_id: int, gen: int) -> tuple[list[BaseVAE], float]:
    """One accumulate step: Gen (gen - 1) models write to the pool, then n fresh Gen gen models read from it.

    x_seed is the run seed. Returns the new models and the mean synthetic fraction
    of their training draws.
    """
    assert mr_id >= 1, "mr_id 0 is reserved for Gen0; MR_RATIOS[-1] would silently pick the last ratio"
    assert len(prev_models) == n, f"expected {n} previous models, got {len(prev_models)}"
    m = round(MR_RATIOS[mr_id - 1] * R)
    assert m % n == 0, f"M = {m} must split evenly across {n} models"

    # Previous models write to the pool
    for k, prev in enumerate(prev_models):
        g_seed = make_seed(x_seed, n, mr_id, gen, k, "generate")
        g = torch.Generator(device=DEVICE).manual_seed(g_seed)
        x_new = generate_uint8(prev, m // n, g)
        add_to_pool(pool, x_new, k, gen - 1)

    # New models read from the pool and train
    total_syn_frac = 0.0
    new_models = []
    for k in range(n):
        g_seed = make_seed(x_seed, n, mr_id, gen, k, "draw")
        g = torch.Generator(device=DEVICE).manual_seed(g_seed)
        idx = torch.randperm(len(pool["x"]), generator=g, device=DEVICE)[:R]
        total_syn_frac += (pool["source"][idx] >= 0).float().mean().item()

        t_seed = make_seed(x_seed, n, mr_id, gen, k, "train")
        new_models.append(train_vae(pool["x"][idx], ARCH, t_seed, epochs=EPOCHS))

    return new_models, total_syn_frac / n


def train_gen0(x_train: torch.Tensor, seed: int, n: int) -> list[BaseVAE]:
    """Trains the N Gen0 models on real data only. Shared by every M/R level of (seed, n)."""
    vaes = []
    for k in range(n):
        seed_k = make_seed(seed, n, 0, 0, k, "train")
        vaes.append(train_vae(x_train, ARCH, seed_k, epochs=EPOCHS))
    return vaes


def mr_pct(mr_id: int) -> int:
    """M/R level in percent for mr_id (1-based)."""
    return round(MR_RATIOS[mr_id - 1] * 100)


def csv_path(seed: int, n: int, mr_id: int):
    """OUT_DIR / "runs" / "n2_mr50_seed0.csv" style path for one configuration."""
    return OUT_DIR / "runs" / f"n{n}_mr{mr_pct(mr_id)}_seed{seed}.csv"


def write_csv(path, rows: list[dict]) -> None:
    """Writes rows with CSV_COLUMNS as header. LF line endings (Python's csv default is CRLF)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def timer() -> float:
    """Wall-clock time after waiting for queued GPU work, so measured durations are real."""
    torch.cuda.synchronize()
    return time.perf_counter()


def log_row(seed: int, n: int, mr_id: int, row: dict) -> None:
    print(f"seed: {seed}, n: {n}, mr: {mr_pct(mr_id)}, gen: {row['gen']}, coverage: {row['coverage']:.4f}, "
          f"syn_frac: {row['syn_frac']:.4f}, seconds: {row['seconds']:.2f}", flush=True)


def run_config(data, judge, feat_a, seed: int, n: int, mr_id: int,
               gen0_models: list[BaseVAE], gen0_row: dict) -> list[dict]:
    """Runs Gen1..Gen N_GENS of one (seed, n, M/R) configuration on a fresh pool. Returns all rows incl. Gen0."""
    pool = new_pool(data["x_train"])
    models = gen0_models
    rows = [dict(gen0_row)]

    for gen in range(1, N_GENS + 1):
        start = timer()
        models, syn = next_generation(pool, models, seed, n, mr_id, gen)

        g_seed = make_seed(seed, n, mr_id, gen, 0, "measure")
        g = torch.Generator(device=DEVICE).manual_seed(g_seed)
        row = measure(models, judge, feat_a, data["x_test"], g)
        row.update(gen=gen, syn_frac=syn, seconds=timer() - start)
        log_row(seed, n, mr_id, row)
        rows.append(row)

        if seed == SEEDS[0] and gen == N_GENS:
            save_grid(models, OUT_DIR / "grids" / f"n{n}_mr{mr_pct(mr_id)}_gen{gen}.png")
    return rows


def load_csv(path) -> list[dict[str, float]]:
    """Reads one configuration CSV back as a list of rows with float values, ordered by gen."""
    with open(path, newline="") as f:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(f)]
    return sorted(rows, key=lambda row: row["gen"])


def cell(values: list[float], decimals: int = 1, signed: bool = True) -> str:
    """Formats per-seed values as 'mean ± std' (sample std, n - 1); signed adds an explicit +/- for changes."""
    sign = "+" if signed else ""
    std = statistics.stdev(values) if len(values) > 1 else float("nan")
    return f"{statistics.mean(values):{sign}.{decimals}f} ± {std:.{decimals}f}"


def available_seeds() -> list[int]:
    """Seeds whose CSVs exist for every (N, M/R), so a partially finished sweep still gives complete tables."""
    return [s for s in SEEDS
            if all(csv_path(s, n, mr_id).exists() for n in NS for mr_id in range(1, len(MR_RATIOS) + 1))]


def draw_curves(ax, runs: dict, mr_id: int) -> None:
    """Mean Coverage per generation for every N at one M/R level, with a shaded mean ± std band over seeds."""
    gens = list(range(N_GENS + 1))
    for n in NS:
        cov = [[r["coverage"] for r in rows] for rows in runs[(n, mr_id)]]  # (seeds, gens)
        per_gen = list(zip(*cov))  # (gens, seeds)
        mean = [statistics.mean(v) for v in per_gen]
        std = [statistics.stdev(v) if len(v) > 1 else 0.0 for v in per_gen]
        ax.plot(gens, mean, color=LINE_COLORS[n], marker="o", markersize=4, label=f"N={n}")
        ax.fill_between(gens, [m - s for m, s in zip(mean, std)], [m + s for m, s in zip(mean, std)],
                        color=LINE_COLORS[n], alpha=0.15)
    ax.set_xticks(gens)


def summarize() -> None:
    """Builds the tables (markdown) and Coverage plots from the CSVs of every fully finished seed."""
    seeds = available_seeds()
    if not seeds:
        print("[SUMMARY] no seed is complete yet")
        return
    mr_ids = list(range(1, len(MR_RATIOS) + 1))
    runs = {(n, mr_id): [load_csv(csv_path(s, n, mr_id)) for s in seeds] for n in NS for mr_id in mr_ids}
    pcts = [mr_pct(mr_id) for mr_id in mr_ids]

    # Tables: title -> (per-seed value function, decimals, signed)
    baselines = f"real A vs B: {COVERAGE_REAL}, noise: {COVERAGE_NOISE}"
    tables = {
        f"Coverage at Gen0 ({baselines})":
            (lambda rows: rows[0]["coverage"], 3, False),
        f"Relative Coverage change, Gen0 -> Gen{N_GENS} (%)":
            (lambda rows: 100 * (rows[-1]["coverage"] - rows[0]["coverage"]) / rows[0]["coverage"], 1, True),
        f"Coverage at Gen{N_GENS} ({baselines})":
            (lambda rows: rows[-1]["coverage"], 3, False),
        f"Test NELBO change, Gen{N_GENS} - Gen0 (nats)":
            (lambda rows: rows[-1]["test_nelbo"] - rows[0]["test_nelbo"], 1, True),
        f"FID at Gen{N_GENS} (judge features)":
            (lambda rows: rows[-1]["fid"], 1, False),
        f"Class entropy at Gen{N_GENS} (max ln 10 = 2.303)":
            (lambda rows: rows[-1]["class_entropy"], 3, False),
    }

    lines = [f"Seeds {seeds} ({len(seeds)} of {len(SEEDS)} complete), {EPOCHS} epochs, "
             f"mean ± std (sample std).", ""]
    for title, (fn, dec, signed) in tables.items():
        lines.append(f"### {title}")
        lines.append("")
        lines.append("| N \\ M/R | " + " | ".join(f"{p}%" for p in pcts) + " |")
        lines.append("|---" * (len(pcts) + 1) + "|")
        for n in NS:
            cells = [cell([fn(rows) for rows in runs[(n, mr_id)]], dec, signed) for mr_id in mr_ids]
            lines.append(f"| {n} | " + " | ".join(cells) + " |")
        lines.append("")

    text = "\n".join(lines)
    (OUT_DIR / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)

    # Plots: one column per M/R. Top row full scale with baselines, bottom row zoomed (shared y per row).
    fig, axes = plt.subplots(2, len(mr_ids), figsize=(4 * len(mr_ids), 7), sharey="row", squeeze=False)
    for col, mr_id in enumerate(mr_ids):
        ax_full, ax_zoom = axes[0][col], axes[1][col]

        draw_curves(ax_full, runs, mr_id)
        ax_full.axhline(COVERAGE_REAL, color="tab:green", linestyle=":", label=f"real A vs B ({COVERAGE_REAL})")
        ax_full.axhline(COVERAGE_NOISE, color="tab:red", linestyle=":", label=f"noise ({COVERAGE_NOISE})")
        ax_full.set_ylim(0, 1)
        ax_full.set_title(f"M/R = {pcts[col]}%, full scale")

        draw_curves(ax_zoom, runs, mr_id)
        ax_zoom.set_title(f"M/R = {pcts[col]}%, zoomed")
        ax_zoom.set_xlabel("generation")

    axes[0][0].set_ylabel("Coverage (k = 5, vs reference A)")
    axes[1][0].set_ylabel("Coverage (zoomed, y not from 0)")
    axes[0][-1].legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.94))
    fig.suptitle(f"Conv VAE, accumulate pool, {len(seeds)} seeds, {EPOCHS} epochs, mean ± std")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "coverage_curves.png", dpi=200)
    fig.savefig(OUT_DIR / "coverage_curves.pdf")  # vector version for the paper
    plt.close(fig)


def main():
    check_config()
    data = load_fmnist(device=DEVICE)
    judge = load_judge(CHECKPOINT_DIR / "judge_fmnist.pt", device=DEVICE)
    feat_a = torch.load(CHECKPOINT_DIR / "reference_fmnist.pt")["feat_a"]

    for seed in SEEDS:
        for n in NS:
            paths = {mr_id: csv_path(seed, n, mr_id) for mr_id in range(1, len(MR_RATIOS) + 1)}
            if all(p.exists() for p in paths.values()):
                print(f"[SKIPPED] seed {seed}, n {n}: all {len(paths)} CSVs exist", flush=True)
                continue

            start = timer()
            gen0_models = train_gen0(data["x_train"], seed, n)
            g_seed = make_seed(seed, n, 0, 0, 0, "measure")
            g = torch.Generator(device=DEVICE).manual_seed(g_seed)
            gen0_row = measure(gen0_models, judge, feat_a, data["x_test"], g)
            gen0_row.update(gen=0, syn_frac=0.0, seconds=timer() - start)
            if seed == SEEDS[0]:
                save_grid(gen0_models, OUT_DIR / "grids" / f"n{n}_gen0.png")

            for mr_id in range(1, len(MR_RATIOS) + 1):
                if paths[mr_id].exists():
                    continue
                log_row(seed, n, mr_id, gen0_row)
                rows = run_config(data, judge, feat_a, seed, n, mr_id, gen0_models, gen0_row)
                write_csv(paths[mr_id], rows)

        summarize()  # refreshed after every seed, so a partial sweep always has up-to-date tables


if __name__ == "__main__":
    main()