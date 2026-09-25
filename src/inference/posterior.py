"""Posterior tensor reduction: what one step's distributions leave behind.

Pure numpy, no MLX and no torch, so the arithmetic that the whole storage format rests on
is tested once and shared by every backend. See the paper, Section 4 for the format.

A backend hands each step in already reduced along `v` -- four full-vocabulary numbers per
position, which is the whole of what is kept:

    max_prob    [P]   max_V(𝒫)
    argmax_id   [P]   argmax_V(𝒫)
    entropy     [P]   entropy_V(𝒫), exact
    psq         [P]   sum_V 𝒫(v)^2, exact

There is no head and no tail. Those four are the V-operator layer of
the paper, Section 4, every signal starts with one of them, and a v-collapse that was not
taken at record time cannot be taken later at all.

Every column a step had logits for is scored -- past, present and, where the sampler runs
the whole canvas every pass, future -- so the shape of the scored set is what the model
was asked to compute, and it carries neither the block schedule nor the commitment record.
The schedule is decoding policy and lives in `manifest.json`. `held` carries the rest: a
stored [T, P] plane, 1 where a cell carries its token into the next step. Beside it, what
is stored is how to read a token id: `mask_id`, `stop_ids`, `content_len`.
"""

import os
import re
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

# Bump whenever the set of recorded arrays changes, or what they hold does. Every file
# carries it, which is what makes a stale trajectory detectable instead of a silent
# half-and-half column later. 11: the planes stopped being block-diagonal. 12: `coverage`,
# the block clock. 13: `wrote`, what the sampler actually wrote.
RECORD_SCHEMA = 13

# A file sync (iCloud, Dropbox) keeps both sides of a conflict, the second as "<name> 2.npz".
# `record.slug` maps every space to "_", so a trajectory's own name never contains one.
_SYNC_COPY = re.compile(r" \d+$")


def trajectory_paths(run_dir) -> list[Path]:
    """A run's trajectory files, sorted, without the conflict copies a file sync leaves
    beside them. Every reader of `traj/` goes through this, so a synced run directory reads
    the same as a clean one."""
    return sorted(p for p in (Path(run_dir) / "traj").glob("*.npz") if not _SYNC_COPY.search(p.stem))


class Malformed(RuntimeError):
    """A trajectory whose arrays do not agree with each other."""


@dataclass
class PosteriorTensor:
    """One prompt's recorded trajectory: the field list, defined once.

    `record` writes through this and anything reading a trajectory goes through it too,
    so the array names live in one place rather than being reconstructed by every consumer.

    Five [T, P] planes. Four hold the V-collapse and are NaN (`-1` for the id) where
    nothing was computed -- a column the step ran no forward pass over, or a cell past the
    end of the answer. The fifth is what the sampler kept. A cell that was never scored is
    a different statement from a distribution that came out flat.

    Nothing here describes the sampler. `commit_step` is where a column stopped being
    decided, `final_ids` is the token it ended on, and the canvas at step `t` is
    `final_ids` where a column has already settled and `argmax_id` where it has not. The
    sampler's *policy* -- block length, step count -- lives once in the run's
    `manifest.json`, not per trajectory.
    """

    max_prob: np.ndarray        # float32  [T, P]  max_V(𝒫);      NaN = not scored
    argmax_id: np.ndarray       # int32    [T, P]  argmax_V(𝒫);   -1  = not scored
    entropy: np.ndarray         # float32  [T, P]  exact, full vocabulary
    psq: np.ndarray             # float32  [T, P]  sum P(v)^2, exact, full vocabulary
    held: np.ndarray            # bool     [T, P]  1 = the token here carries into step t+1

    # how to read a token id
    mask_id: int                # a blank; negative where the canvas does not ratchet
    stop_ids: np.ndarray        # int32    [n]  what ends an answer, ascending
    content_len: int            # the first stop token; nothing is stored past it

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

    #: int32 [T]: how many answer columns the step had logits for, before the EOS cut.
    #:
    #: The block clock, recorded rather than inferred. Coverage grows one block at a time,
    #: so the span between one step's width and the next is the block in flight -- which is
    #: what `replay` needs and what it used to read off the planes. The cut breaks that
    #: reading: everything past the answer is blanked, so for an answer that stops before
    #: the canvas ends the width stops growing and every later block is invisible. A closed
    #: block then looks like it is still in flight, and `replay` rewrites a column the
    #: sampler had finished with.
    #:
    #: `None` on a trajectory recorded before this was stored. Harmless for a sampler that
    #: ratchets, since nothing asks; `replay` refuses rather than guess.
    coverage: np.ndarray | None = None

    #: bool [T, P]: 1 where the sampler wrote this cell on this step.
    #:
    #: Recorded, not derived, for the one sampler that rewrites what it already wrote.
    #: Its rule fires on a confidence it computes in the logits' own dtype, bf16, while
    #: `max_prob` is stored in float32 because the entropy needs the digits. Near the
    #: threshold the two land on opposite sides -- results/llada21-repro3 had 0.501 stored
    #: against a rule that had said no -- so replaying the rule from the stored number
    #: cannot agree with the decision the sampler made on another one.
    #:
    #: `None` where the canvas ratchets, which is every other sampler: such a column is
    #: written once, on the step it stops being blank, and `held` already says when.
    wrote: np.ndarray | None = None

    #: The planes carrying the V-collapse. `held` is not one of them: it is sampler state,
    #: it is defined everywhere, and it is not NaN where a cell went unscored.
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

        One stored fact, read off `entropy`, which `check` holds the other planes to.
        """
        return np.isfinite(self.entropy)

    # --- the canvas, derived ---

    @property
    def commit_step(self):
        """[P] int32: the step each position's token was decided, -1 if it never was.

        Two samplers, two readings, and `mask_id` is what splits them.

        Where the canvas ratchets -- a mask token, or the blank an autoregressive model has
        not generated into yet (Gemma 4) -- a column's first held step is the step it
        committed: `held` is the state at the *end* of a step, so the step a position is
        revealed is the first one it reads 1.

        Where it does not -- DiffusionGemma -- `held` is acceptance, which is not monotone
        and settles nothing: a position is re-noised as readily as it is kept. What ends
        the deciding there is the canvas being frozen into the KV cache, and a frozen
        canvas stops being scored. So a column's last scored step is the step it froze on
        -- the step whose argmax `generate` hands back as the answer.
        """
        # Where the sampler said what it wrote, the last step it wrote a column is where
        # that column settled -- which is the same as the first held step wherever nothing
        # can rewrite, and the only right answer where something can.
        if self.wrote is not None:
            last = self.T - 1 - self.wrote[::-1].argmax(0)
            return np.where(self.wrote.any(0), last, -1).astype(np.int32)
        if self.mask_id >= 0:
            return np.where(self.held.any(0), self.held.argmax(0), -1).astype(np.int32)
        scored = self.scored()
        last = self.T - 1 - scored[::-1].argmax(0)
        return np.where(scored.any(0), last, -1).astype(np.int32)

    @property
    def final_ids(self):
        """[P] int32: the token each position ended up with, `mask_id` where none.

        The argmax of the distribution at the step `commit_step` names. Nothing is stored
        past `content_len`, so those positions come back as `mask_id` rather than padding.
        """
        out = np.full(self.P, self.mask_id, dtype=np.int32)
        t = self.commit_step
        p = np.flatnonzero(t >= 0)
        if len(p):
            out[p] = self.argmax_id[t[p], p]
        return out

    # --- invariants ---

    def check(self):
        """The cross-array agreements that no dtype can express.

        Cheap, and it catches the failures that would otherwise be silent: planes that
        disagree about which cells were scored hand back a distribution for a position
        that never had one.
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

        # "Was this scored" is one fact. The planes are written together and must agree,
        # or a NaN reaches a signal as a real number at whichever plane drifted.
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
        # The EOS cut: the stop token's own cell is kept, everything after it is not.
        if scored[:, self.content_len + 1:].any():
            raise Malformed(f"a cell sits past content_len {self.content_len}")
        if self.held[:, self.content_len + 1:].any():
            raise Malformed(f"held is set past content_len {self.content_len}")
        # What `content_len` means, stated so it cannot quietly be something else. An
        # adapter naming the wrong stop token is otherwise silent: the search finds
        # nothing, the length falls back to the full canvas, and a finished answer is
        # indistinguishable from a cut one.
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
        # Schema first: an older vintage is missing whole arrays, and "re-record it" is a
        # more useful thing to be told than the list of fields this version happens to want.
        if got.get("record_schema") not in (None, RECORD_SCHEMA):
            raise Malformed(
                f"{os.path.basename(path)}: schema {got['record_schema']}, expected "
                f"{RECORD_SCHEMA}. Re-record it with `record --redo`, or the whole run "
                "with `--redo all`."
            )
        # A field defaulting to None is additive: an older file simply does not carry it,
        # and what needs it says so itself rather than being refused here.
        optional = {f.name for f in fields(cls) if f.default is None}
        missing = {f.name for f in fields(cls)} - got.keys() - optional
        if missing:
            raise Malformed(f"{os.path.basename(path)} is missing {sorted(missing)}")
        try:
            return cls(**got).check()
        except Malformed as exc:
            # `check` is shared with `save`, where there is no file to name yet, so the
            # filename gets attached here. A run of hundreds is unreadable without it.
            raise Malformed(f"{os.path.basename(path)}: {exc}") from None

    def save(self, path):
        """Atomic: write beside the target, then rename. That rename is what makes a
        killed run resumable, since only complete files ever appear."""
        self.check()
        payload = {}
        for f in fields(type(self)):
            v = getattr(self, f.name)
            if v is None:                 # an additive array this trajectory does not carry
                continue
            payload[f.name] = np.array(v) if not isinstance(v, np.ndarray) else v
        tmp = f"{path}.tmp"
        with open(tmp, "wb") as fh:     # a handle, else numpy appends its own .npz
            np.savez_compressed(fh, **payload)
        os.replace(tmp, path)
        return path


def replay(cube, editing_threshold=None):
    """(commit_step, final_ids), replayed for a sampler that rewrites slots it already wrote.

    `editing_threshold` is None for every sampler that ratchets, and then this is exactly
    the stored readings -- so callers ask one question here instead of each repeating the
    "does this cube edit?" test.

    `commit_step`'s masked reading -- a column's first held step -- is where the column
    *committed*, which is where it *settled* only if nothing can rewrite it afterwards.
    LLaDA2.1 can: a slot written at step 5 is replaced at step 30 whenever the model's
    confidence in a different token clears `editing_threshold`. `held` cannot say so, since
    the slot holds a token either way, and the mask-free reading is no help either -- that
    sampler runs the whole window every pass, so every column is scored to the last step
    and "last scored" is the same step for all of them.

    So the canvas is replayed rather than stored. The sampler's rule reads `max_prob` and
    `argmax_id`, both already on the planes: walk each column, take the step's argmax where
    the slot stops being a mask, and take it again wherever the column is still in the block
    being edited, the argmax differs from what the slot holds, and the confidence clears the
    threshold. The last step that wrote is where the column settled.

    That keeps `argmax_id` meaning what it means for every other sampler -- the token the
    model would have picked -- and makes what the slot actually held a derived quantity.
    Both survive, which is more than the mask-free samplers manage (the paper, Section 4
    3.5: DiffusionGemma's accepted tokens are not reconstructible at all).

    The threshold is decoding policy, so it comes from the run's `manifest.json` and not
    from the cube, the same way the block schedule does (3.2).
    """
    if editing_threshold is None:
        return cube.commit_step, cube.final_ids

    # Read off `wrote`, which is what the sampler did, rather than what the stored numbers
    # imply it would have done. Its rule turns on a confidence computed in the logits' own
    # dtype, bf16; `max_prob` is float32 because the entropy needs the digits. Near the
    # threshold the two land on opposite sides -- results/llada21-repro3 stored 0.501 for a
    # rewrite the sampler had refused. No window arithmetic fixes that: the question is not
    # which step the rule was applied at, it is which number it was applied to.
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

    # p=3 is in a block that never opens: unscored on every step.
    for plane, blank in ((max_prob, np.nan), (entropy, np.nan),
                         (psq, np.nan), (argmax_id, -1)):
        plane[:, 3] = blank

    def build(held, mask_id):
        return PosteriorTensor(max_prob=max_prob, argmax_id=argmax_id, entropy=entropy, psq=psq,
                     held=held, content_len=P, stop_ids=np.empty(0, np.int32),
                     mask_id=mask_id, prompt_id="demo", prompt="", answer="", extra="",
                     prompt_ids=np.zeros(1, np.int32), model_id="demo",
                     vocab_size=V, decoding_key="demo", seconds=0.0).check()

    # A masked sampler: p=0 commits at step 0, p=1 at step 1, p=2 never. `held` ratchets,
    # and a committed position keeps being scored -- that is the change this format makes
    # over the head-and-tail one.
    held = np.array([[1, 0, 0, 0],
                     [1, 1, 0, 0],
                     [1, 1, 0, 0]], dtype=bool)
    tensor = build(held, mask_id=99)

    assert (tensor.scored() == np.array([[1, 1, 1, 0]] * 3, dtype=bool)).all(), tensor.scored()
    assert (tensor.commit_step == np.array([0, 1, -1, -1])).all(), tensor.commit_step
    assert (tensor.final_ids == np.array([argmax_id[0, 0], argmax_id[1, 1], 99, 99])).all(), \
        tensor.final_ids
    # a held position is still scored, which is what makes the extra cells worth storing
    assert tensor.scored()[2, 0] and tensor.held[2, 0]

    # Multinomial diffusion: `held` is acceptance, so it goes back to 0 as readily as it
    # is set, and says nothing about where a column ended up. The canvas freezing is what
    # ends the deciding, and that is the last step a column was scored.
    accepted = np.array([[1, 0, 0, 0],
                         [0, 1, 1, 0],
                         [1, 0, 1, 0]], dtype=bool)
    gem = build(accepted, mask_id=-1)

    assert (gem.commit_step == np.array([2, 2, 2, -1])).all(), gem.commit_step
    assert (gem.final_ids == np.array(list(argmax_id[2, :3]) + [-1])).all(), gem.final_ids

    # An editing sampler: the slot holds a token from step 0 and can be rewritten at any
    # later step. `held` reads 1 throughout and cannot show it, so the canvas is replayed
    # -- and what the replay finds depends on the threshold the sampler ran with.
    ed = build(np.array([[1, 1, 1, 0]] * 3, dtype=bool), mask_id=99)
    assert (ed.commit_step == np.array([0, 0, 0, -1])).all(), ed.commit_step

    # Nothing clears a threshold above 1, so no edit ever fires and the replay is exactly
    # the first-held reading -- which is what makes this one function serve both samplers.
    commit, final = replay(ed, 1.0)
    assert (commit == ed.commit_step).all(), commit
    assert (final == ed.final_ids).all(), final

    # Everything clears a threshold of 0, so each column settles on the last step whose
    # argmax differed from what the slot held. Derived here the other way round -- the last
    # change down the column -- so it is not the replay agreeing with itself.
    ids = argmax_id[:, :3]
    changed = np.ones(ids.shape, dtype=bool)
    changed[1:] = ids[1:] != ids[:-1]
    want = (ed.T - 1) - changed[::-1].argmax(0)

    commit, final = replay(ed, 0.0)
    assert (commit == np.append(want, -1)).all(), commit
    assert (final == np.append(ids[want, np.arange(3)], 99)).all(), final
    # The whole point: first-held would have answered step 0 and the pre-edit token.
    assert (commit[:3] != ed.commit_step[:3]).any(), "the demo never edits anything"

    print("posterior self-check ok")


if __name__ == "__main__":
    _demo()
