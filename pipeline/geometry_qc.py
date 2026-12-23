import torch
import numpy as np
import pandas as pd
import json
from pathlib import Path

ROOT = Path(__import__("os").environ["BIOGEODIFF_ROOT"])

OUT = ROOT / "results/diffusion_numerical_QC"
OUT.mkdir(parents=True, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(42)

validation = pd.read_parquet(
    ROOT / "dataset/final/biogeodiff_v2/"
    "generative_validation.parquet"
)

T = 1000
beta = torch.linspace(
    0.0001, 0.02, T,
    dtype=torch.float64,
    device=device
)

alpha_bar = torch.cumprod(1 - beta, dim=0)

assert torch.isfinite(alpha_bar).all()
assert (alpha_bar > 0).all()
assert (alpha_bar[1:] < alpha_bar[:-1]).all()

records = []

for entry in validation.Entry.head(64):

    path = ROOT / "dataset/structures" / f"{entry}.npz"

    with np.load(path, allow_pickle=False) as data:
        coords = data["centered_coords"]

    x0 = torch.tensor(
        coords,
        dtype=torch.float64,
        device=device
    ) / 10.0

    assert torch.isfinite(x0).all()

    for t in [0, 99, 499, 999]:

        a = alpha_bar[t]

        noise = torch.randn_like(x0)
        noise -= noise.mean(dim=0, keepdim=True)

        xt = a.sqrt() * x0 + (1-a).sqrt() * noise

        velocity = (
            a.sqrt() * noise
            - (1-a).sqrt() * x0
        )

        recovered = (
            a.sqrt() * xt
            - (1-a).sqrt() * velocity
        )

        recovered_noise = (
            (1-a).sqrt() * xt
            + a.sqrt() * velocity
        )

        coordinate_error = (
            (recovered-x0).square().mean().sqrt()
        ).item() * 10

        noise_error = (
            (recovered_noise-noise)
            .square().mean().sqrt()
        ).item()

        records.append({
            "Entry": entry,
            "Timestep": t,
            "Coordinate_RMSE_A": coordinate_error,
            "Noise_RMSE": noise_error,
            "Finite": bool(torch.isfinite(xt).all()),
            "Passed": (
                coordinate_error < 1e-8
                and noise_error < 1e-8
            )
        })

results = pd.DataFrame(records)

results.to_csv(
    OUT / "numerical_consistency.csv",
    index=False
)

summary = results.groupby("Timestep").agg(
    Proteins=("Entry", "count"),
    Maximum_coordinate_error_A=("Coordinate_RMSE_A", "max"),
    Maximum_noise_error=("Noise_RMSE", "max"),
    All_passed=("Passed", "all")
)

summary.to_csv(OUT / "summary.csv")

status = {
    "proteins": int(results.Entry.nunique()),
    "tests": len(results),
    "numerical_identity_passed": bool(results.Passed.all()),
    "trained_model_modified": False,
    "trained_model_forward_tested": False
}

(OUT / "status.json").write_text(
    json.dumps(status, indent=2)
)

print(summary.to_string())
print(json.dumps(status, indent=2))
print("Saved:", OUT)