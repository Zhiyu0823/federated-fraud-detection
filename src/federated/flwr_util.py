import sys
import os

import pandas as pd
from sklearn.metrics import confusion_matrix, log_loss

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from src.preprocessing.preprocessing import transform
from src.utils.evaluation import metrics_from_confusion_counts
from src.models.model_family import trainer

# Re-exported for the clients, for whichever MODEL_FAMILY is selected.
create_initialized_model = trainer.create_initialized_model
get_model_parameters = trainer.get_model_parameters
set_model_parameters = trainer.set_model_parameters


def load_bank_data(file_path, scaler):
    df = pd.read_csv(file_path)
    return transform(df, scaler)


def evaluate_model(model, X, y, threshold):
    """
    Returns (loss, metrics). `metrics` always includes raw TP/TN/FP/FN
    counts so the server can pool them correctly across clients
    (never average pre-computed F1/precision/recall across clients).
    """

    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()

    loss = float(log_loss(y, y_prob, labels=[0, 1]))

    metrics = metrics_from_confusion_counts(tp=tp, tn=tn, fp=fp, fn=fn)
    metrics["loss"] = loss

    return loss, metrics
