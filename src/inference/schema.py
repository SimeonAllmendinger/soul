"""Schema for what a finished run's signals look like on disk.

One `SignalRow` per prompt, appended to `results/<run-id>/signals.jsonl` by
`src.inference.features.run`. Strict envelope, open payload:

- everything identifying the row, and everything saying which trajectory produced it, is
  a declared field with `extra="forbid"`, so the envelope cannot drift;
- `signals` itself stays a plain dict, because the signal set is still a draft and pinning
  the names here would mean a schema bump for every experiment.

`SIGNAL_SCHEMA` is what makes that safe. It is stamped into every row, so a file always
says which definition it was written under, exactly as `record_schema` does for a
trajectory. Version 1 means: one row per prompt, signals reduced to a single scalar each
over the answer positions. When the set settles, `signals` becomes a model of its own and
this goes to 2; when the aggregation level changes, likewise.
"""

from __future__ import annotations

import math
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

SIGNAL_SCHEMA = 1


class SignalRow(BaseModel):
    """One prompt's uncertainty signals, next to the labels they will be scored against."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    signal_schema: int = SIGNAL_SCHEMA
    # Which trajectory vintage these numbers came off, and under which decoding flags.
    # Without them a signals file cannot be traced back to what produced it.
    record_schema: int
    decoding_key: str

    prompt_id: str
    prompt: str
    answer: str
    model_id: str

    # Shape of the trajectory behind the row. T and P are properties of the run, not of
    # the model, and content_len is why the signals are not means over the whole canvas.
    T: int
    P: int
    content_len: int

    # The two payloads are nested rather than flattened into the row. Splatting them
    # together is what forced the old collision check between a stage-2 field named like
    # a signal and the signal itself; nesting makes that unrepresentable.
    labels: dict[str, Any] = Field(default_factory=dict)
    signals: dict[str, Optional[float]]

    @field_validator("signals", mode="before")
    @classmethod
    def _finite_or_null(cls, v: Any) -> Any:
        """Non-finite goes to null, because otherwise the file is not JSON.

        `json.dumps(float("nan"))` emits a bare `NaN` and infinity emits `Infinity`.
        Python reads both back, so the damage only shows up in whatever reads the file
        next. A signal whose mask left nothing behind is genuinely absent, and null is how
        the other stages already say so.
        """
        if not isinstance(v, dict):
            return v
        return {k: (None if x is None or not math.isfinite(float(x)) else float(x))
                for k, x in v.items()}
