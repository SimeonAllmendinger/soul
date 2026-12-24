"""Posterior tensor: the stored reduction of each step's distributions.

Pure numpy, shared by all backends. See the paper, Section 4 for the format.

A backend reduces each step over the vocabulary to four numbers per position:

    max_prob    [P]   max_V(𝒫)
    argmax_id   [P]   argmax_V(𝒫)
    entropy     [P]   entropy_V(𝒫), exact
    psq         [P]   sum_V 𝒫(v)^2, exact

Every signal is based on one of these operators. Other reductions over the vocabulary cannot
be computed after recording.

Every column for which a step produced logits is scored, whether its block is closed, current
or, for samplers that process the whole canvas, still ahead. The set of scored cells thus
reflects what the model computed, not the block schedule, which is stored in `manifest.json`.
The [T, P] plane `held` is 1 where a cell keeps its token for the next step. `mask_id`,
`stop_ids` and `content_len` define how token ids are interpreted.
"""

import os
import re
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

# Increment whenever the set or the meaning of the recorded arrays changes. The value is
# stored in every file, so outdated trajectories can be detected. 11: planes cover all scored
# columns, not only the current block. 12: added `coverage`. 13: added `wrote`.
RECORD_SCHEMA = 13

# File sync services (iCloud, Dropbox) store conflict copies as "<name> 2.npz". `record.slug`
# replaces spaces by "_", so trajectory names never contain one.
_SYNC_COPY = re.compile(r" \d+$")


def trajectory_paths(run_dir) -> list[Path]:
    """A run's trajectory files, sorted, excluding conflict copies created by file sync
    services."""
    return sorted(p for p in (Path(run_dir) / "traj").glob("*.npz") if not _SYNC_COPY.search(p.stem))


class Malformed(RuntimeError):
    """A trajectory whose arrays do not agree with each other."""


@dataclass
class PosteriorTensor:
    """One prompt's recorded trajectory. Defines the array names for writing and reading.

    There are five [T, P] planes. Four hold the reductions over the vocabulary and are NaN (-1
    for the id) where nothing was computed: columns without a forward pass at that step, and
    cells beyond the end of the answer. The fifth, `held`, holds the sampler state.

    `commit_step` is the step at which a column was decided and `final_ids` the token it ended
    on. The sampler's policy (block length, step count) is stored once per run in
    `manifest.json`.
    """

    max_prob: np.ndarray        # float32  [T, P]  max_V(𝒫);      NaN = not scored
    argmax_id: np.ndarray       # int32    [T, P]  argmax_V(𝒫);   -1  = not scored
    entropy: np.ndarray         # float32  [T, P]  exact, full vocabulary
    psq: np.ndarray             # float32  [T, P]  sum P(v)^2, exact, full vocabulary
    held: np.ndarray            # bool     [T, P]  1 = the token is kept for step t+1

    # interpretation of token ids
    mask_id: int                # the mask id; negative if the sampler has no mask token
    stop_ids: np.ndarray        # int32    [n]  ids that end an answer, ascending
    content_len: int            # position of the first stop token; nothing is stored after it

    # identity and provenance
    prompt_id: str
    prompt: str
    answer: str
    extra: str
    prompt_ids: np.ndarray
    model_id: str
    vocab_size: int
    decoding_key: str
    seconds: float
    record_schema: int = RECORD_SCHEMA

    #: int32 [T]: number of answer columns with logits at each step, before the EOS cut.
    #:
    #: Coverage grows by one block at a time and thus identifies the current block. It must be
    #: recorded, because the EOS cut blanks all columns beyond the answer and the width can no
    #: longer be derived from the planes. `None` for trajectories recorded before schema 12.
    coverage: np.ndarray | None = None

    #: bool [T, P]: 1 where the sampler wrote this cell at this step.
    #:
    #: Recorded for the sampler that rewrites slots (LLaDA2.1). Its rule compares a confidence
    #: in the logits' dtype, bf16, with a threshold, whereas `max_prob` is stored in float32.
    #: Close to the threshold the two can disagree (in results/llada21-repro3, 0.501 was stored
    #: for a rewrite the sampler rejected), so the writes cannot be derived from `max_prob`.
    #:
    #: `None` for all other samplers. They write a column once, and `held` shows when.
    wrote: np.ndarray | None = None

    #: The planes holding the reductions over the vocabulary. `held` is sampler state, defined
    #: for every cell, and never NaN.
    PLANES = ("max_prob", "argmax_id", "entropy", "psq")

    # --- shape ---

    @property
    def T(self):
        return self.entropy.shape[0]

    @property
    def P(self):
        return self.entropy.shape[1]

    # --- the cells ---

    def scored(self):
        """[T, P] bool: which cells hold a distribution.

        Derived from `entropy`; `check` verifies that the other planes agree.
        """
        return np.isfinite(self.entropy)

    # --- the canvas, derived ---

    @property
    def commit_step(self):
        """[P] int32: the step at which each position's token was decided, -1 if never.

        With a mask token, or the placeholder used for autoregressive models (Gemma 4), this is
        the first held step of a column: `held` is the state at the end of a step.

        Without a mask token (DiffusionGemma), `held` marks acceptance, which is not monotone.
        A column is final once its canvas is frozen into the KV cache and no longer scored. The
        last scored step is thus the one whose argmax `generate` returns as the answer.
        """
        # If writes were recorded, a column settled at its last write. Without rewriting, this
        # equals the first held step.
        if self.wrote is not None:
            # Trajectories recorded before the EOS cut was applied to `wrote` are True beyond the
            # answer. Only scored cells can have been written.
            wrote = self.wrote & self.scored()
            last = self.T - 1 - wrote[::-1].argmax(0)
            return np.where(wrote.any(0), last, -1).astype(np.int32)
        if self.mask_id >= 0:
            return np.where(self.held.any(0), self.held.argmax(0), -1).astype(np.int32)
        scored = self.scored()
        last = self.T - 1 - scored[::-1].argmax(0)
        return np.where(scored.any(0), last, -1).astype(np.int32)

    @property
    def final_ids(self):
        """[P] int32: the final token of each position, `mask_id` where none.

        The argmax at `commit_step`. Nothing is stored beyond `content_len`, so later positions
        are returned as `mask_id`.
        """
        out = np.full(self.P, self.mask_id, dtype=np.int32)
        t = self.commit_step
        p = np.flatnonzero(t >= 0)
        if len(p):
            out[p] = self.argmax_id[t[p], p]
        return out

    # --- invariants ---

    def check(self):
        """Verify consistency across arrays, which dtypes cannot express.

        Planes that disagree about which cells were scored would otherwise yield values for
        positions without a distribution.
        """
        if self.record_schema != RECORD_SCHEMA:
            raise Malformed(
                f"schema {self.record_schema}, expected {RECORD_SCHEMA}. Re-record it "
                "with `record --redo`, or the whole run with `--redo all`."
            )

        shape = self.entropy.shape
        if len(shape) != 2:
            raise Malformed(f"entropy is {shape}, expected a [T, P] plane")
        for name in self.PLANES + ("held",):
            if getattr(self, name).shape != shape:
                raise Malformed(f"{name} is {getattr(self, name).shape}, entropy is {shape}")

        # All planes must agree on which cells were scored; otherwise a signal could read NaN
        # or -1 as a value.
        scored = self.scored()
        for name in ("max_prob", "psq"):
            if not np.array_equal(np.isfinite(getattr(self, name)), scored):
                raise Malformed(f"{name} is finite on different cells than entropy")
        if not np.array_equal(self.argmax_id >= 0, scored):
            raise Malformed("argmax_id is set on different cells than entropy")

        if ((self.max_prob[scored] < 0) | (self.max_prob[scored] > 1)).any():
            raise Malformed("max_prob outside [0, 1]")
        if ((self.psq[scored] < 0) | (self.psq[scored] > 1)).any():
            raise Malformed("psq outside [0, 1]")
        if (self.entropy[scored] < 0).any():
            raise Malformed("negative entropy")

        if self.wrote is not None and self.wrote.shape != self.entropy.shape:
            raise Malformed(f"wrote is {self.wrote.shape}, entropy is {self.entropy.shape}")

        if self.coverage is not None:
            if self.coverage.shape != (self.T,):
                raise Malformed(f"coverage is {self.coverage.shape}, expected ({self.T},)")
            if (np.diff(self.coverage) < 0).any():
                raise Malformed("coverage shrinks; a block that opened cannot close again")

        if not 0 <= self.content_len <= self.P:
            raise Malformed(f"content_len {self.content_len} outside [0, {self.P}]")
        # EOS cut: the cell of the stop token is kept, all later cells are not.
        if scored[:, self.content_len + 1:].any():
            raise Malformed(f"a cell sits past content_len {self.content_len}")
        if self.held[:, self.content_len + 1:].any():
            raise Malformed(f"held is set past content_len {self.content_len}")
        # `content_len` must point at a stop token. If an adapter defines the wrong stop token,
        # none is found, `content_len` falls back to the canvas width, and finished answers
        # cannot be distinguished from truncated ones.
        if self.content_len < self.P:
            end = int(self.final_ids[self.content_len])
            if end not in set(self.stop_ids.tolist()):
                raise Malformed(
                    f"content_len {self.content_len} points at token {end}, which is not "
                    f"one of the stop tokens {sorted(self.stop_ids.tolist())}"
                )
        return self

    # --- files ---

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            got = {f.name: d[f.name] for f in fields(cls) if f.name in d.files}
        for f in fields(cls):
            if f.type is str:
                got[f.name] = str(got[f.name])
            elif f.type in (int, float):
                got[f.name] = f.type(got[f.name])
        # Check the schema first: files with an older schema also lack fields, and the schema
        # message states how to resolve this.
        if got.get("record_schema") not in (None, RECORD_SCHEMA):
            raise Malformed(
                f"{os.path.basename(path)}: schema {got['record_schema']}, expected "
                f"{RECORD_SCHEMA}. Re-record it with `record --redo`, or the whole run "
                "with `--redo all`."
            )
        # Fields with default None were added later and may be absent from older files.
        optional = {f.name for f in fields(cls) if f.default is None}
        missing = {f.name for f in fields(cls)} - got.keys() - optional
        if missing:
            raise Malformed(f"{os.path.basename(path)} is missing {sorted(missing)}")
        try:
            return cls(**got).check()
        except Malformed as exc:
            # `check` is also used by `save` and does not know the file name.
            raise Malformed(f"{os.path.basename(path)}: {exc}") from None

    def save(self, path):
        """Write atomically: to a temporary file, then rename. An interrupted run therefore
        leaves only complete files and can be resumed."""
        self.check()
        payload = {}
        for f in fields(type(self)):
            v = getattr(self, f.name)
            if v is None:                 # optional array not present in this trajectory
                continue
            payload[f.name] = np.array(v) if not isinstance(v, np.ndarray) else v
        tmp = f"{path}.tmp"
        with open(tmp, "wb") as fh:     # a file handle prevents numpy from appending .npz
            np.savez_compressed(fh, **payload)
        os.replace(tmp, path)
        return path


def replay(cube, editing_threshold=None):
    """(commit_step, final_ids) for any sampler, including one that rewrites slots.

    `editing_threshold` is None for samplers that do not rewrite; the properties of the tensor
    are then returned directly.

    LLaDA2.1 can replace a token written at step 5 at, say, step 30 if its confidence in a
    different token exceeds `editing_threshold`. The first held step then marks when a column
    was first written, not when it settled. The last scored step is not informative either,
    because all columns opened so far are scored at every pass. The settling step is therefore
    taken from `wrote`, and trajectories without this array are rejected.

    `argmax_id` keeps the meaning it has for all other samplers: the token the model preferred
    at that step.
    """
    if editing_threshold is None:
        return cube.commit_step, cube.final_ids

    # `wrote` is required because the sampler's decisions cannot be reconstructed from
    # `max_prob`: the rule uses a confidence in bf16, the stored value is float32, and the two
    # can fall on opposite sides of the threshold.
    if cube.wrote is None:
        raise Malformed(
            f"{cube.prompt_id}: a sampler that rewrites what it wrote has to record what "
            "it wrote, and this trajectory predates that. Reconstructing it from "
            "`max_prob` disagrees with the sampler wherever a confidence lands within "
            "bf16's step of the threshold. Re-record it with `record --redo all`."
        )
    return cube.commit_step, cube.final_ids


def _demo():
    rng = np.random.default_rng(0)
    T, P, V = 3, 4, 500

    logits = rng.normal(size=(T, P, V)) * rng.uniform(0.2, 6.0, size=(T, P, 1))
    lp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    prob = np.exp(lp)

    max_prob = prob.max(-1).astype(np.float32)
    argmax_id = prob.argmax(-1).astype(np.int32)
    entropy = (-(prob * lp).sum(-1)).astype(np.float32)
    psq = (prob ** 2).sum(-1).astype(np.float32)

    # p=3 belongs to a block that never opens and is unscored at every step.
    for plane, blank in ((max_prob, np.nan), (entropy, np.nan),
                         (psq, np.nan), (argmax_id, -1)):
        plane[:, 3] = blank

    def build(held, mask_id):
        return PosteriorTensor(max_prob=max_prob, argmax_id=argmax_id, entropy=entropy, psq=psq,
                     held=held, content_len=P, stop_ids=np.empty(0, np.int32),
                     mask_id=mask_id, prompt_id="demo", prompt="", answer="", extra="",
                     prompt_ids=np.zeros(1, np.int32), model_id="demo",
                     vocab_size=V, decoding_key="demo", seconds=0.0).check()

    # Masked sampler: p=0 commits at step 0, p=1 at step 1, p=2 never. Committed positions
    # remain scored.
    held = np.array([[1, 0, 0, 0],
                     [1, 1, 0, 0],
                     [1, 1, 0, 0]], dtype=bool)
    tensor = build(held, mask_id=99)

    assert (tensor.scored() == np.array([[1, 1, 1, 0]] * 3, dtype=bool)).all(), tensor.scored()
    assert (tensor.commit_step == np.array([0, 1, -1, -1])).all(), tensor.commit_step
    assert (tensor.final_ids == np.array([argmax_id[0, 0], argmax_id[1, 1], 99, 99])).all(), \
        tensor.final_ids
    # a held position is still scored
    assert tensor.scored()[2, 0] and tensor.held[2, 0]

    # Multinomial diffusion: `held` marks acceptance and is not monotone. A column is final at
    # the last step at which it was scored.
    accepted = np.array([[1, 0, 0, 0],
                         [0, 1, 1, 0],
                         [1, 0, 1, 0]], dtype=bool)
    gem = build(accepted, mask_id=-1)

    assert (gem.commit_step == np.array([2, 2, 2, -1])).all(), gem.commit_step
    assert (gem.final_ids == np.array(list(argmax_id[2, :3]) + [-1])).all(), gem.final_ids

    # Editing sampler: the slots hold a token from step 0 and can be rewritten at any later
    # step, which `held` does not show. `replay` therefore requires `wrote`.
    ed = build(np.array([[1, 1, 1, 0]] * 3, dtype=bool), mask_id=99)
    assert (ed.commit_step == np.array([0, 0, 0, -1])).all(), ed.commit_step
    try:
        replay(ed, 0.5)
    except Malformed:
        pass
    else:
        raise AssertionError("replay accepted an editing sampler without `wrote`")

    # Every slot is written at step 0; p=1 is rewritten at step 2 and p=2 at step 1. Each
    # column settles at its last write. p=3 is unscored but marked as written, as in
    # trajectories recorded before the EOS cut was applied to `wrote`, and must be ignored.
    ed.wrote = np.array([[1, 1, 1, 1],
                         [0, 0, 1, 1],
                         [0, 1, 0, 1]], dtype=bool)
    commit, final = replay(ed.check(), 0.5)
    assert (commit == np.array([0, 2, 1, -1])).all(), commit
    want = [argmax_id[0, 0], argmax_id[2, 1], argmax_id[1, 2], 99]
    assert (final == np.array(want)).all(), final

    print("posterior self-check ok")


if __name__ == "__main__":
    _demo()
