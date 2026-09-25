# Licensing of `data/soul.jsonl`

The benchmark is not under a single licence. **What we made is CC BY 4.0. Each prompt we
did not write keeps the licence of the corpus it came from**, and every row names that
licence in its own `prompt_license` field.

## What is ours

Licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

- the labels `TASK`, `CONTEXT`, `ALEATORIC`, `UNRESOLVED`, `SET`, `CONTROL` and `profile`,
  for all 16,224 prompts;
- the `RARITY` score;
- the 6,221 **authored** prompts (`corpus == "authored"`), which we wrote.

Attribution: the paper is under review; until it appears, link to this repository.

An authored prompt rephrases a fact drawn from a prompt of the corpus whose style it
imitates, named in `authored_style`. Where that corpus is AmbigQA, the share-alike
condition below may reach the authored prompt as well; we have licensed our own
contribution permissively and do not claim it overrides any upstream obligation.

## What is not ours

| Corpus | Prompts | Licence of the prompt text | Verified at |
|---|---:|---|---|
| AmbigQA | 2,297 | **CC BY-SA 3.0** (share-alike) | the dataset card at `huggingface.co/datasets/sewon/ambig_qa` |
| CLAMBER | 1,597 | **Not stated by its authors** — text withheld, see below | no LICENSE in `github.com/zt991211/CLAMBER` or `github.com/SCUNLP/CLAMBER` |
| HaluEval | 797 | MIT | `github.com/RUCAIBox/HaluEval` (LICENSE) |
| KUQ | 2,000 | MIT | `github.com/amayuelas/knowledge-of-knowledge` (LICENSE) |
| PopQA | 1,835 | MIT | `github.com/AlexTMallen/adaptive-retrieval` (LICENSE), which hosts the data |
| SimpleQA | 893 | MIT | `github.com/openai/simple-evals` (LICENSE, and the README's benchmark table) |
| WildChat | 584 | ODC-BY v1.0 | the dataset card at `huggingface.co/datasets/allenai/WildChat` |

Licences were checked on 2026-09-24. Where a corpus's own repository and its dataset card
disagree, the table names the source we relied on.

### AmbigQA is share-alike, and it propagates

AmbigQA derives from Natural Questions, whose **data** is CC BY-SA 3.0 Unported. (The
Natural Questions repository carries an Apache-2.0 LICENSE, but that covers the tooling in
the repository, not the corpus.) A redistributed or modified AmbigQA prompt must stay under
CC BY-SA 3.0. Cite Min et al. (2020) **and** Kwiatkowski et al. (2019): AmbigQA's own terms
ask that the Natural Questions creators be credited as well.

### CLAMBER: the prompt text is withheld

Neither CLAMBER repository carries a licence, and the paper grants no terms, so nothing
authorises us to redistribute its prompts. The 1,597 CLAMBER rows therefore ship with their
labels, `RARITY`, and a `prompt_sha256`, but with `prompt` set to `null`. To restore the
text from the pinned upstream commit:

    python scripts/fetch_clamber.py

The script checks every restored prompt against its recorded hash, so a mismatch is an
error rather than a quiet divergence from the set the paper reports. CLAMBER is itself
built in part on AmbER and AmbiPun, whose terms may also apply.

### WildChat

ODC-BY permits derived databases but requires attribution wherever the database or a
derivative is used publicly. WildChat is real user data, de-identified upstream with
Microsoft Presidio and hand-written rules; keep that de-identification in anything derived
from these prompts.

## Citing the corpora

Using SOUL means using seven corpora. Please cite the ones whose prompts you use:

- **AmbigQA** — Min, Michael, Hajishirzi, Zettlemoyer. *AmbigQA: Answering Ambiguous
  Open-domain Questions*. EMNLP 2020. And **Natural Questions** — Kwiatkowski et al. TACL 2019.
- **CLAMBER** — Zhang, Qin, Deng, Huang, Lei, Liu, Jin, Liang, Chua. *CLAMBER: A Benchmark of
  Identifying and Clarifying Ambiguous Information Needs in Large Language Models*. ACL 2024.
- **HaluEval** — Li, Cheng, Zhao, Nie, Wen. *HaluEval*. EMNLP 2023.
- **KUQ** — Amayuelas, Wong, Pan, Chen, Wang. *Knowledge of Knowledge*. Findings of ACL 2024.
- **PopQA** — Mallen, Asai, Zhong, Das, Khashabi, Hajishirzi. *When Not to Trust Language
  Models*. ACL 2023.
- **SimpleQA** — Wei et al. *Measuring short-form factuality in large language models*. 2024.
- **WildChat** — Zhao, Ren, Hessel, Cardie, Choi, Deng. *WildChat: 1M ChatGPT Interaction Logs
  in the Wild*. ICLR 2024. Credit the Allen Institute for AI.

## If you hold rights in one of these corpora

If you believe this repository redistributes text it should not, tell us and we will remove
it and ship ids and hashes for that corpus instead, as we already do for CLAMBER.
