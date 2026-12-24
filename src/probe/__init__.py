"""Convolutional probe over the position-by-time trajectory.

The scalar signals and the curves in `src/signals` aggregate over positions: `catalog.curve`
averages `position_curves`, and every scalar applies `mean_P`, `max_P` or `std_P`. Two answers
with the same total uncertainty, concentrated on one name in the first and spread evenly in
the second, can therefore have the same representation. The probe retains the position axis
and tests whether the location of uncertainty within the answer, jointly with denoising time,
contains additional information about the source:

    tensors   PosteriorTensor -> [C, tau, position], both axes normalized
    cnn       ~6k parameters of learned filters over that array
    evaluate  cross-validation on classify.TASKS, scored by classify.scores

Tasks, folds and metrics are imported from `src/signals`, so probe and signal classifiers are
directly comparable:

    signals + curves   aggregated over positions
    posterior tensor   position axis retained

Equal performance indicates that aggregating over positions loses no relevant information. A
higher score of the probe indicates positional structure that the signals miss;
`evaluate.saliency` localises it in (tau, position).

Results should be compared by `auc_within` and `auc_within_source`, not by accuracy or average
precision: answer length alone separates the classes, and these two metrics control for it.
"""

from src.probe.tensors import CHANNELS, POS, to_array
from src.probe.data import align, arrays

__all__ = ["CHANNELS", "POS", "to_array", "arrays", "align"]
