"""Exploration: does architectural diversity change collapse in a shared pool?

Sweep demo (IISEC 2027) found no detectable effect of N with identical conv VAEs.
Hypothesis from the paper: identical models share their errors (same architecture,
same smoothing), so more of them does not help. Here N = 4 is fixed and the
ecosystem's composition varies:

    conv_homo      4 x conv                       baseline
    conv_alt_homo  4 x conv_alt                   baseline
    mlp_homo       4 x mlp                        baseline
    mlp_alt_homo   4 x mlp_alt                    baseline
    conv_geo       conv, conv, conv_alt, conv_alt within-family diversity
    mlp_geo        mlp, mlp, mlp_alt, mlp_alt     within-family diversity
    mixed          conv, conv_alt, mlp, mlp_alt   across- and within-family diversity

Accumulate pool, M/R = 50%, S = R, Gen0..Gen5, frozen recipe (50 epochs cosine).

Paired design (common random numbers): training, writing, drawing and measuring seeds
depend on (seed, slot k, gen) and, for training, the slot's spec, but never on the
ecosystem. So a slot with the same spec has the identical Gen0 model in every
ecosystem (trained once per seed and reused), every ecosystem draws the same row
indices (pools always have the same length), and Gen0 measurements match exactly.

Readouts (per seed, then mean +- std over seeds):
1. Per model, paired: relative Coverage change of a slot in a mixed ecosystem minus
   the same slot in its spec's homogeneous ecosystem. Primary readout: no measurement
   non-linearity, Gen0 identical. > 0 means the model degrades less among others.
2. Ecosystem level: observed ecosystem output (750 samples per model) minus a
   counterfactual built from the homogeneous runs (the same slots' samples taken from
   each spec's homogeneous ecosystem at the same gen). Coverage of a mixed sample is
   not the average of Coverages, so the counterfactual is measured the same way.
   The difference is 0 at Gen0 by construction (sanity check; ~1e-6 if a run resumed
   in a new process, from GPU float noise).

Exploration script, not the thesis pipeline. Pool provenance (images=False) and the
homogeneous runs' measured features go to runs/ (gitignored); CSVs and summary.md
here. Resume: an (ecosystem, seed) pair whose CSV exists is skipped.
"""
import csv
import statistics
import time

import torch

from lab.data import load_fmnist
from lab.judge.model import extract_features, load_judge
from lab.metrics.core import evaluate
from lab.paths import CHECKPOINT_DIR, PROJECT_ROOT, RUNS_DIR
from lab.pool import Pool
from lab.utils import git_info
from lab.vae.model import BaseVAE
from lab.vae.train import evaluate_nelbo, generate_uint8, train_vae

SPECS = {  # name -> (arch, hidden_dim, latent_dim); None = class default
    "conv": ("conv", None, None),
    "conv_alt": ("conv", 128, 8),
    "mlp": ("mlp", None, None),
    "mlp_alt": ("mlp", 200, 8),
}
SPEC_IDS = {name: i for i, name in enumerate(SPECS)}
HOMO = {spec: f"{spec}_homo" for spec in SPECS}  # spec -> its homogeneous ecosystem
ECOSYSTEMS = {  # homogeneous first: mixtures need their features for the counterfactual
    "conv_homo": ["conv"] * 4,
    "conv_alt_homo": ["conv_alt"] * 4,
    "mlp_homo": ["mlp"] * 4,
    "mlp_alt_homo": ["mlp_alt"] * 4,
    "conv_geo": ["conv", "conv", "conv_alt", "conv_alt"],
    "mlp_geo": ["mlp", "mlp", "mlp_alt", "mlp_alt"],
    "mixed": ["conv", "conv_alt", "mlp", "mlp_alt"],
}
MIXTURES = [eco for eco in ECOSYSTEMS if eco not in HOMO.values()]

N = 4
SEEDS = (0, 1, 2)
N_GENS = 5
R = 60_000
MR = 0.50
M = round(MR * R)
N_EVAL = 3000  # per model; the ecosystem row uses the first N_EVAL // N of each model
EPOCHS = 50  # frozen recipe; 1-2 only for debugging
DEVICE = "cuda"
PURPOSES = {"train": 0, "draw": 1, "generate": 2, "measure": 3}

OUT_DIR = PROJECT_ROOT / "explorations" / "hetero_explore"
ARTIFACT_DIR = RUNS_DIR / "hetero_explore"  # gitignored: features and pool provenance
METRICS = ("coverage", "precision", "density", "recall", "fid", "class_entropy")
CSV_COLUMNS = ("eco", "seed", "gen", "model", "spec", "syn_frac", *METRICS, "test_nelbo", "seconds")


def make_seed(seed: int, gen: int, k: int, purpose: str, spec: str | None = None) -> int:
    """seed * 1e6 + spec_id * 1e5 + gen * 100 + k * 10 + purpose. Never depends on the ecosystem.

    spec is used only for training seeds, so a slot's Gen0 model depends on (seed, spec, k) alone.
    """
    assert gen < 100 and k < 10
    spec_part = SPEC_IDS[spec] * 100_000 if spec is not None else 0
    return seed * 1_000_000 + spec_part + gen * 100 + k * 10 + PURPOSES[purpose]


def generator(seed: int) -> torch.Generator:
    return torch.Generator(device=DEVICE).manual_seed(seed)


def check_config() -> None:
    """Fails fast, before any training."""
    assert all(len(slots) == N for slots in ECOSYSTEMS.values()), "every ecosystem needs N slots"
    assert all(spec in SPECS for slots in ECOSYSTEMS.values() for spec in slots)
    assert M % N == 0, f"M = {M} does not split across {N} models"
    assert N_EVAL % N == 0, f"N_EVAL = {N_EVAL} does not split across {N} models"
    for eco in MIXTURES:  # the counterfactual takes slot k from HOMO[spec]; it must exist
        assert all(HOMO[spec] in ECOSYSTEMS for spec in ECOSYSTEMS[eco])


def train(x_uint8: torch.Tensor, spec: str, seed: int) -> BaseVAE:
    arch, hidden_dim, latent_dim = SPECS[spec]
    return train_vae(x_uint8, arch, seed, epochs=EPOCHS, hidden_dim=hidden_dim, latent_dim=latent_dim)


def timer() -> float:
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def measure_model(model: BaseVAE, judge, feat_a: torch.Tensor, x_test: torch.Tensor,
                  seed: int, gen: int, k: int) -> tuple[dict, torch.Tensor]:
    """N_EVAL samples of one model vs reference A, plus its real test NELBO.

    Returns the metric dict and the (N_EVAL, 128) float32 CPU features (for the ecosystem
    and counterfactual rows). The measure seed depends only on (seed, gen, k), so identical
    models give identical samples.
    """
    samples = generate_uint8(model, N_EVAL, generator(make_seed(seed, gen, k, "measure")))
    feats = extract_features(judge, samples)
    row = evaluate(feat_a, feats, judge.labels(feats))
    row["test_nelbo"] = evaluate_nelbo(model, x_test)["nelbo"]
    return row, feats


def ecosystem_row(judge, feat_a: torch.Tensor, feats: list[torch.Tensor]) -> dict:
    """Metrics of the ecosystem output: the first N_EVAL // N samples of every model."""
    joint = torch.cat([f[:N_EVAL // N] for f in feats])
    return evaluate(feat_a, joint, judge.labels(joint))


def feats_path(eco: str, seed: int):
    return ARTIFACT_DIR / f"feats_{eco}_seed{seed}.pt"


def csv_path(eco: str, seed: int):
    return OUT_DIR / "runs" / f"{eco}_seed{seed}.csv"


def write_csv(path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_ecosystem(eco: str, seed: int, data: dict, judge, feat_a: torch.Tensor,
                  gen0_cache: dict) -> list[dict]:
    """Gen0..N_GENS of one ecosystem. Returns all CSV rows; saves features (homogeneous runs)
    and pool provenance under ARTIFACT_DIR."""
    slots = ECOSYSTEMS[eco]
    homo_feats = {}  # spec -> (N_GENS + 1, N, N_EVAL, 128), only for mixtures
    if eco in MIXTURES:
        for spec in set(slots):
            path = feats_path(HOMO[spec], seed)
            assert path.is_file(), f"{eco} needs {path.name}; run {HOMO[spec]} for seed {seed} first"
            homo_feats[spec] = torch.load(path, weights_only=True)

    pool = Pool(data["x_train"])
    all_feats = torch.empty((N_GENS + 1, N, N_EVAL, 128))
    rows = []
    models: list[BaseVAE] = []

    for gen in range(N_GENS + 1):
        start = timer()
        if gen == 0:
            for k, spec in enumerate(slots):
                key = (spec, k)
                if key not in gen0_cache:  # identical in every ecosystem: train once per seed
                    t0 = timer()
                    gen0_cache[key] = (train(data["x_train"], spec, make_seed(seed, 0, k, "train", spec)),
                                       timer() - t0)
                models.append(gen0_cache[key][0])
            syn = [0.0] * N
            train_seconds = [gen0_cache[(spec, k)][1] for k, spec in enumerate(slots)]
        else:
            # Gen (gen - 1) writes M / N each, then every Gen gen model draws R and trains
            for k, model in enumerate(models):
                x_new = generate_uint8(model, M // N, generator(make_seed(seed, gen, k, "generate")))
                pool.add(x_new, source=k, gen=gen - 1)
            new_models, syn, train_seconds = [], [], []
            for k, spec in enumerate(slots):
                idx = pool.draw(gen, k, R, generator(make_seed(seed, gen, k, "draw")))
                syn.append(pool.synthetic_fraction(idx))
                t0 = timer()
                new_models.append(train(pool.x[idx], spec, make_seed(seed, gen, k, "train", spec)))
                train_seconds.append(timer() - t0)
            models = new_models

        # Per-model rows
        nelbos = []
        for k, (spec, model) in enumerate(zip(slots, models)):
            row, all_feats[gen, k] = measure_model(model, judge, feat_a, data["x_test"], seed, gen, k)
            nelbos.append(row["test_nelbo"])
            rows.append(dict(row, eco=eco, seed=seed, gen=gen, model=k, spec=spec,
                             syn_frac=syn[k], seconds=train_seconds[k]))
            print(f"seed {seed} | {eco:13s} | gen {gen} | model {k} ({spec:8s}) | "
                  f"coverage {row['coverage']:.4f} | nelbo {row['test_nelbo']:.2f} | "
                  f"syn {syn[k]:.4f} | {train_seconds[k]:.0f} s", flush=True)

        # Ecosystem row, and for mixtures the counterfactual from the homogeneous runs
        row = ecosystem_row(judge, feat_a, list(all_feats[gen]))
        rows.append(dict(row, eco=eco, seed=seed, gen=gen, model="eco", spec="all",
                         syn_frac=statistics.mean(syn), test_nelbo=statistics.mean(nelbos),
                         seconds=timer() - start))
        line = f"seed {seed} | {eco:13s} | gen {gen} | ECOSYSTEM coverage {row['coverage']:.4f}"
        if eco in MIXTURES:
            cf = ecosystem_row(judge, feat_a, [homo_feats[spec][gen, k] for k, spec in enumerate(slots)])
            rows.append(dict(cf, eco=eco, seed=seed, gen=gen, model="counterfactual", spec="all",
                             syn_frac=float("nan"), test_nelbo=float("nan"), seconds=0.0))
            line += f" | counterfactual {cf['coverage']:.4f}"
        print(line, flush=True)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    pool.save(ARTIFACT_DIR / f"pool_{eco}_seed{seed}.pt", images=False)
    if eco not in MIXTURES:
        torch.save(all_feats, feats_path(eco, seed))
    return rows


# ---------------------------------------------------------------- summary

def load_rows(eco: str, seed: int) -> list[dict]:
    with open(csv_path(eco, seed), newline="") as f:
        return list(csv.DictReader(f))


def pick(rows: list[dict], gen: int, model: str, key: str = "coverage") -> float:
    """Value of one metric for (gen, model); model is "0".."3", "eco" or "counterfactual"."""
    hits = [float(r[key]) for r in rows if int(r["gen"]) == gen and r["model"] == model]
    assert len(hits) == 1, f"expected one row for gen {gen}, model {model}, got {len(hits)}"
    return hits[0]


def rel(rows: list[dict], model: str, key: str = "coverage") -> float:
    """Relative change Gen0 -> Gen N_GENS in percent."""
    first, last = pick(rows, 0, model, key), pick(rows, N_GENS, model, key)
    return 100 * (last - first) / first


def cell(values: list[float], decimals: int = 1) -> str:
    std = statistics.stdev(values) if len(values) > 1 else float("nan")
    return f"{statistics.mean(values):+.{decimals}f} ± {std:.{decimals}f}"


def summarize() -> None:
    seeds = [s for s in SEEDS if all(csv_path(eco, s).exists() for eco in ECOSYSTEMS)]
    if not seeds:
        print("[SUMMARY] no seed is complete yet")
        return
    runs = {(eco, s): load_rows(eco, s) for eco in ECOSYSTEMS for s in seeds}
    lines = [f"Seeds {seeds} ({len(seeds)} of {len(SEEDS)} complete), N = {N}, M/R = {MR:.0%}, "
             f"{EPOCHS} epochs, Gen0 -> Gen{N_GENS}. mean ± sample std over seeds.", ""]

    lines += ["### Ecosystem output: relative Coverage change (%)", "",
              "| ecosystem | Gen0 Coverage | relative change | Gen5 Coverage |", "|---|---|---|---|"]
    for eco in ECOSYSTEMS:
        r = [runs[(eco, s)] for s in seeds]
        g0 = statistics.mean(pick(x, 0, "eco") for x in r)
        g5 = statistics.mean(pick(x, N_GENS, "eco") for x in r)
        lines.append(f"| {eco} | {g0:.3f} | {cell([rel(x, 'eco') for x in r])} | {g5:.3f} |")
    lines.append("")

    lines += ["### Per model, paired: change in a mixture minus the same slot in its homogeneous run",
              "(percentage points; > 0 = degrades less among others; Gen0 models are identical)", "",
              "| ecosystem | slot | spec | Coverage Δ (pts) | NELBO change Δ (nats) |", "|---|---|---|---|---|"]
    for eco in MIXTURES:
        for k, spec in enumerate(ECOSYSTEMS[eco]):
            m = str(k)
            d_cov = [rel(runs[(eco, s)], m) - rel(runs[(HOMO[spec], s)], m) for s in seeds]
            d_nelbo = [(pick(runs[(eco, s)], N_GENS, m, "test_nelbo") - pick(runs[(eco, s)], 0, m, "test_nelbo"))
                       - (pick(runs[(HOMO[spec], s)], N_GENS, m, "test_nelbo")
                          - pick(runs[(HOMO[spec], s)], 0, m, "test_nelbo")) for s in seeds]
            lines.append(f"| {eco} | {k} | {spec} | {cell(d_cov)} | {cell(d_nelbo, 2)} |")
    lines.append("")

    lines += ["### Ecosystem minus counterfactual (same slots from the homogeneous runs)", "",
              "| ecosystem | Gen0 Δ (≈ 0) | Gen5 Coverage Δ | relative change Δ (pts) |", "|---|---|---|---|"]
    for eco in MIXTURES:
        r = [runs[(eco, s)] for s in seeds]
        d0 = [pick(x, 0, "eco") - pick(x, 0, "counterfactual") for x in r]
        d5 = [pick(x, N_GENS, "eco") - pick(x, N_GENS, "counterfactual") for x in r]
        d_rel = [rel(x, "eco") - rel(x, "counterfactual") for x in r]
        lines.append(f"| {eco} | {max(abs(v) for v in d0):.1e} | {cell(d5, 3)} | {cell(d_rel)} |")
    lines.append("")

    text = "\n".join(lines)
    (OUT_DIR / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


def main():
    check_config()
    info = git_info()
    if info["dirty"]:
        print("WARNING: the code has uncommitted changes", flush=True)
    print(f"commit {info.get('commit', '?')}", flush=True)

    data = load_fmnist(device=DEVICE)
    judge = load_judge(CHECKPOINT_DIR / "judge_fmnist.pt", device=DEVICE)
    feat_a = torch.load(CHECKPOINT_DIR / "reference_fmnist.pt", weights_only=True)["feat_a"]

    for seed in SEEDS:
        gen0_cache = {}  # (spec, k) -> (model, train seconds), shared by every ecosystem of this seed
        for eco in ECOSYSTEMS:
            if csv_path(eco, seed).exists():
                print(f"[SKIPPED] {eco}, seed {seed}: CSV exists", flush=True)
                continue
            write_csv(csv_path(eco, seed), run_ecosystem(eco, seed, data, judge, feat_a, gen0_cache))
        del gen0_cache
        summarize()  # refreshed after every seed


if __name__ == "__main__":
    main()