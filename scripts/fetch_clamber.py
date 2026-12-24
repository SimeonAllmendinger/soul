"""Restore the CLAMBER prompt text withheld from `data/soul.jsonl`.

CLAMBER states no licence: neither of its repositories contains a LICENSE file, and the
paper grants no terms. The benchmark therefore distributes its 1,597 CLAMBER rows with
labels, rarity score and prompt hash, but without the prompt text. This script fetches the
text from the pinned upstream commit and writes it back:

    python scripts/fetch_clamber.py                 # in place
    python scripts/fetch_clamber.py --out /tmp/soul.jsonl

Each restored prompt is checked against its recorded `prompt_sha256`; a mismatch raises an
error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

#: Upstream commit the benchmark was built from. CLAMBER wraps each object in a JSON string
#: and has no native ids, so the id is the 1-based line number of the object.
URL = ("https://raw.githubusercontent.com/zt991211/CLAMBER/"
       "26ab703196cb3636e1238db33f765b0b83737e5b/clamber_benchmark.jsonl")
PREFIX = "clamber/benchmark/"


def upstream(url: str = URL) -> dict[int, str]:
    """{line number: question}, from the double-encoded upstream file."""
    with urllib.request.urlopen(url) as response:
        body = response.read().decode("utf-8")
    out = {}
    for lineno, line in enumerate(body.splitlines(), start=1):
        if line.strip():
            out[lineno] = json.loads(json.loads(line))["question"]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/soul.jsonl"))
    ap.add_argument("--out", type=Path, help="default: overwrite --data in place")
    ap.add_argument("--url", default=URL)
    args = ap.parse_args(argv)

    questions = upstream(args.url)
    rows, restored = [], 0
    for line in args.data.read_text().splitlines():
        row = json.loads(line)
        if row["corpus"] == "CLAMBER" and row["prompt"] is None:
            lineno = int(row["id"].removeprefix(PREFIX))
            text = questions.get(lineno)
            if text is None:
                raise SystemExit(f"{row['id']}: line {lineno} is not in {args.url}")
            got = hashlib.sha256(text.encode()).hexdigest()
            if got != row["prompt_sha256"]:
                raise SystemExit(
                    f"{row['id']}: the upstream text hashes to {got[:12]}, the benchmark "
                    f"recorded {row['prompt_sha256'][:12]}. This is not the file the labels "
                    "were made against; check the commit in --url.")
            row["prompt"] = text
            restored += 1
        rows.append(row)

    out = args.out or args.data
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"restored {restored} CLAMBER prompts -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
