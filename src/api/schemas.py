"""
Request/response schemas for the API (step 24: standardized responses).
The transaction input model is built dynamically from FEATURE_COLUMNS
in config.py, so the schema can never drift out of sync with what the
models were actually trained on.
"""

import os
import sys

from pydantic import create_model, BaseModel

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import FEATURE_COLUMNS

_field_definitions = {
    column: (float, ...) for column in FEATURE_COLUMNS
}

TransactionInput = create_model("TransactionInput", **_field_definitions)


class SuccessResponse(BaseModel):
    success: bool = True


class ErrorResponse(BaseModel):
    success: bool = False
    error: str
