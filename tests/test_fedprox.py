"""Tests for the FedProx local epoch (src/models/sgd_training.py:train_one_epoch_proximal)."""

import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from config.config import BANK_TRAIN_PATHS, FEDPROX_CHUNK_ROWS, SHARED_SCALER_PATH  # noqa: E402
from src.models.sgd_training import (  # noqa: E402
    create_initialized_model,
    get_model_parameters,
    set_model_parameters,
    train_one_epoch,
    train_one_epoch_proximal,
)
from src.preprocessing.preprocessing import load_scaler, transform  # noqa: E402
from src.utils.imbalance import compute_dampened_class_weight  # noqa: E402

X, Y = transform(pd.read_csv(BANK_TRAIN_PATHS["bank_a"], nrows=6000), load_scaler(SHARED_SCALER_PATH))
WEIGHT = compute_dampened_class_weight(Y)


def start_model():
    """A model holding a non-trivial 'global' starting point (one plain epoch)."""
    model = create_initialized_model(WEIGHT)
    train_one_epoch(model, X, Y, epoch=1, stream=0)
    return model


def distance(params, reference):
    return float(np.sqrt(sum(((np.asarray(p, float) - np.asarray(r, float)) ** 2).sum() for p, r in zip(params, reference))))


def local_round(mu, chunk_rows=FEDPROX_CHUNK_ROWS):
    model = start_model()
    global_params = get_model_parameters(model)
    if mu is None:
        train_one_epoch(model, X, Y, epoch=2, stream=0)
    else:
        train_one_epoch_proximal(model, X, Y, 2, 0, global_params, mu, chunk_rows)
    return get_model_parameters(model), global_params


class FedProxTests(unittest.TestCase):
    def test_mu_zero_control_differs_from_fedavg_only_by_row_order(self):
        # The control (mu = 0) skips partial_fit's internal reshuffle, so it is
        # not bit-identical to FedAvg, but it is just another ordering of the
        # same pass: the result stays close to FedAvg's.
        fedavg, start = local_round(None)
        control, _ = local_round(0.0)
        self.assertLess(distance(control, fedavg), distance(fedavg, start))

    def test_chunking_alone_changes_nothing(self):
        # Up to float32 rounding: each partial_fit call folds sklearn's internal
        # weight scale back into coef_, so more calls round slightly more often.
        small, _ = local_round(0.0, chunk_rows=7)
        whole, _ = local_round(0.0, chunk_rows=len(Y))
        for a, b in zip(small, whole):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-5)

    def test_proximal_term_pulls_toward_global_model(self):
        fedavg, global_params = local_round(None)
        fedprox, _ = local_round(0.01)
        self.assertLess(distance(fedprox, global_params), distance(fedavg, global_params))

    def test_stronger_mu_stays_closer(self):
        distances = [distance(*local_round(mu)) for mu in (0.001, 0.01, 0.1)]
        self.assertEqual(distances, sorted(distances, reverse=True))

    def test_parameters_keep_model_dtype(self):
        model = start_model()
        global_params = get_model_parameters(model)
        set_model_parameters(model, global_params)
        dtype = model.coef_.dtype
        train_one_epoch_proximal(model, X, Y, 2, 0, global_params, 0.01, FEDPROX_CHUNK_ROWS)
        self.assertEqual(model.coef_.dtype, dtype)


if __name__ == "__main__":
    unittest.main()
