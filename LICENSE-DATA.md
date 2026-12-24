# Licensing of `data/soul.jsonl`

The benchmark has no single licence. Our own contributions are released under CC BY 4.0. Each
prompt taken from another corpus retains the licence of that corpus, which is given per row in
the `prompt_license` field.

## Our contributions

Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

- the labels `TASK`, `CONTEXT`, `ALEATORIC`, `UNRESOLVED`, `SET`, `CONTROL` and `profile`,
  for all 16,224 prompts;
- the `RARITY` score;
- the 6,221 authored prompts (`corpus == "authored"`), which we wrote.

Attribution: please cite the paper (accepted at ICLR 2027). Until its reference is available in
the README, link to this repository.

An authored prompt rephrases a fact drawn from a prompt of the corpus whose style it
imitates, named in `authored_style`. Where that corpus is AmbigQA, the share-alike
condition below may also apply to the authored prompt. Our licence covers only our own
contribution and does not override any upstream obligation.

## Third-party prompts

| Corpus | Prompts | Licence of the prompt text | Verified at |
|---|---:|---|---|
| AmbigQA | 2,297 | CC BY-SA 3.0 (share-alike) | the dataset card at `huggingface.co/datasets/sewon/ambig_qa` |
| CLAMBER | 1,597 | not stated by its authors; text withheld, see below | no LICENSE in `github.com/zt991211/CLAMBER` or `github.com/SCUNLP/CLAMBER` |
| HaluEval | 797 | MIT | `github.com/RUCAIBox/HaluEval` (LICENSE) |
| KUQ | 2,000 | MIT | `github.com/amayuelas/knowledge-of-knowledge` (LICENSE) |
| PopQA | 1,835 | MIT | `github.com/AlexTMallen/adaptive-retrieval` (LICENSE), which hosts the data |
| SimpleQA | 893 | MIT | `github.com/openai/simple-evals` (LICENSE, and the README's benchmark table) |
| WildChat | 584 | ODC-BY v1.0 | the dataset card at `huggingface.co/datasets/allenai/WildChat` |

Licences were checked on 2026-09-24. Where a corpus's repository and its dataset card disagree,
the table lists the source we relied on.

### AmbigQA: share-alike

AmbigQA is derived from Natural Questions, whose data is licensed under CC BY-SA 3.0 Unported.
(The Apache-2.0 LICENSE in the Natural Questions repository covers its software, not the
corpus.) Redistributed or modified AmbigQA prompts must remain under CC BY-SA 3.0. Cite both
Min et al. (2020) and Kwiatkowski et al. (2019), since AmbigQA's terms ask that the creators of
Natural Questions be credited.

### CLAMBER: prompt text withheld

Neither CLAMBER repository contains a licence, and the paper grants no terms, so we are not
authorised to redistribute its prompts. The 1,597 CLAMBER rows therefore contain the labels,
`RARITY` and a `prompt_sha256`, while `prompt` is `null`. To restore the text from the pinned
upstream commit:

    python scripts/fetch_clamber.py

The script verifies each restored prompt against its recorded hash and stops on a mismatch.
CLAMBER is partly based on AmbER and AmbiPun, whose terms may also apply.

### WildChat

ODC-BY permits derived databases but requires attribution wherever the database or a
derivative is used publicly. WildChat contains real user data, de-identified upstream with
Microsoft Presidio and hand-written rules. This de-identification must be preserved in derived
data.

## Citing the corpora

SOUL contains prompts from seven corpora. Please cite those whose prompts you use:

- AmbigQA: Min, Michael, Hajishirzi, Zettlemoyer. *AmbigQA: Answering Ambiguous
  Open-domain Questions*. EMNLP 2020. And Natural Questions: Kwiatkowski et al. TACL 2019.
- CLAMBER: Zhang, Qin, Deng, Huang, Lei, Liu, Jin, Liang, Chua. *CLAMBER: A Benchmark of
  Identifying and Clarifying Ambiguous Information Needs in Large Language Models*. ACL 2024.
- HaluEval: Li, Cheng, Zhao, Nie, Wen. *HaluEval*. EMNLP 2023.
- KUQ: Amayuelas, Wong, Pan, Chen, Wang. *Knowledge of Knowledge*. Findings of ACL 2024.
- PopQA: Mallen, Asai, Zhong, Das, Khashabi, Hajishirzi. *When Not to Trust Language
  Models*. ACL 2023.
- SimpleQA: Wei et al. *Measuring short-form factuality in large language models*. 2024.
- WildChat: Zhao, Ren, Hessel, Cardie, Choi, Deng. *WildChat: 1M ChatGPT Interaction Logs
  in the Wild*. ICLR 2024. Credit the Allen Institute for AI.

## Rights holders

If you believe that this repository redistributes text without permission, please contact us. We
will remove the text and provide only ids and hashes for that corpus, as for CLAMBER.
