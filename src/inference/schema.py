"""Schema of the per-prompt signal file.

`src.inference.features.run` writes one `SignalRow` per prompt to
`results/<run-id>/signals.jsonl`. Identity and provenance are declared fields with
`extra="forbid"`. `signals` is a plain dict, so adding a signal does not require a schema
change.

`SIGNAL_SCHEMA` is stored in every row. Version 1 denotes one row per prompt with each signal
reduced to one scalar over the answer positions. It must be incremented if the aggregation
level changes or if `signals` becomes a typed model.
"""

from __future__ import annotations

import math
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

SIGNAL_SCHEMA = 1


class SignalRow(BaseModel):
    """One prompt's uncertainty signals and benchmark labels."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    signal_schema: int = SIGNAL_SCHEMA
    # Record schema and decoding parameters of the underlying trajectory.
    record_schema: int
    decoding_key: str

    prompt_id: str
    prompt: str
    answer: str
    model_id: str

    # Dimensions of the trajectory. T and P are properties of the run; signals are computed over
    # the answer up to `content_len`, not over the whole canvas.
    T: int
    P: int
    content_len: int

    # Nested, so that label fields and signals with the same name cannot collide.
    labels: dict[str, Any] = Field(default_factory=dict)
    signals: dict[str, Optional[float]]

    @field_validator("signals", mode="before")
    @classmethod
    def _finite_or_null(cls, v: Any) -> Any:
        """Convert non-finite values to null.

        `json.dumps` writes NaN and infinity as `NaN` and `Infinity`, which are not valid JSON.
        Null denotes a signal without valid cells.
        """
        if not isinstance(v, dict):
            return v
        return {k: (None if x is None or not math.isfinite(float(x)) else float(x))
                for k, x in v.items()}
