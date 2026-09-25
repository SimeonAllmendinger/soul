"""Does the *position* axis, which every scalar signal collapses, carry anything?

`src/signals/classify.py` already asks whether the labels are predictable from a trajectory,
and answers it carefully -- length-only baseline, within-stratum AUC, leave-one-source-out,
permutation importance by family. Its richest feature set, `signals + curves`, even carries
the shape of the denoising run: `catalog.CURVES` at 21 points of normalized time.

But those curves are `catalog.curve`, which is `position_curves` **averaged over
positions**. By the time a model sees them the P axis is gone, and two answers whose
uncertainty is identical in total but differently placed -- all of it on one rare name,
versus spread evenly along the sentence -- arrive as the same vector. Every scalar in the
catalog collapses P too (`mean_P`, `max_P`, `std_P`). So the signals are blind to
*where in the answer* its uncertainty sits, jointly with *when* in the denoising.

Stage 5 undoes exactly that collapse and nothing else:

    tensors   PosteriorTensor -> [C, tau, position], both axes normalized
    cnn       ~6k parameters of learned filters over that array
    evaluate  cross-validation on classify.TASKS, scored by classify.scores

Everything about *measurement* is imported from `src/signals` rather than rebuilt, so a CNN row
and a gradient-boosting row in one table mean the same thing, and the comparison between
them is the whole experiment:

    signals + curves   the algebra, P collapsed
    posterior tensor   the same information, P intact

No gain says the collapse was free and the interpretable story is whole -- a real result,
and the more likely one. A gain says there is placement structure the catalog cannot name,
and `evaluate.saliency` says where in (tau, position) it lives.

**Read `auc_within` and `auc_within_source`, never raw accuracy or AP.** Answer length
separates these classes by itself: on the recorded run, length alone beats all 25 signals
on several sources by average precision. `classify.py`'s stratified metrics are what keep a
length detector from topping the table, and they apply here unchanged.
"""

from src.probe.tensors import CHANNELS, POS, to_array
from src.probe.data import align, arrays

__all__ = ["CHANNELS", "POS", "to_array", "arrays", "align"]
