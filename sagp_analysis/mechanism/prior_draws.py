"""Draws from the prior of a model cell, for `hyper.contraction_rows` (exploratory, analysis A4).

The draws come from the cell's own `sample`, the function NUTS ran on, so they follow the prior of
the stored runs without a second statement of it here. Unlike the table modules this one imports
`sagp`, and with it jax, numpyro and torch.
"""
from __future__ import annotations

import sys
from pathlib import Path

import jax
import numpy as np
import torch
from numpyro.infer import Predictive

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from sagp.gp import CELLS, CellGP, CellKey  # noqa: E402


def prior_draws(cell_key: CellKey, D: int, n: int, seed: int) -> dict[str, np.ndarray]:
    """`n` prior draws of every latent and deterministic site of the cell in `D` dimensions.

    The arrays are float64 with leading dimension `n`. `alpha` is the cell's default, as in the stored
    runs. The model needs data to be built, two points here, but forward sampling does not condition
    on them; the observed site `Y`, which only repeats them, is dropped.
    """
    train_X = torch.stack([torch.zeros(D), torch.ones(D)]).double()
    train_Y = torch.tensor([[-1.0], [1.0]], dtype=torch.float64)
    model = CellGP(train_X, train_Y, cell=CELLS[cell_key])
    draws = Predictive(model.pyro_model.sample, num_samples=n)(jax.random.PRNGKey(seed))
    del draws["Y"]
    return {site: np.asarray(values, dtype=np.float64) for site, values in draws.items()}
