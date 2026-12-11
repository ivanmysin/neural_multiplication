"""Rebuild refs.bib from the verified source bibliographies, de-duplicated by key.

Order matters: the first occurrence of a key wins.
"""
from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parse_entries(text: str):
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        key = m.group(2); start = m.start(); depth = 0; j = start
        while j < len(text):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    j += 1; break
            j += 1
        yield key, text[start:j]


def main():
    files = [HERE / "refs-intro.bib", HERE / "refs-discussion.bib",
             HERE / "refs-gain.bib", HERE / "core_extra.bib"]
    seen, order = {}, []
    for f in files:
        if not f.exists():
            continue
        for key, entry in parse_entries(f.read_text(encoding="utf-8")):
            if key not in seen:
                seen[key] = entry; order.append(key)
    (HERE / "refs.bib").write_text("\n\n".join(seen[k] for k in order) + "\n",
                                   encoding="utf-8")
    print(f"merged {len(order)} references into refs.bib")


if __name__ == "__main__":
    main()
