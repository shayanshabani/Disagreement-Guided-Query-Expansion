"""Generator that replays texts produced elsewhere (e.g. on a Colab GPU).

The file is JSON lines ``{"prompt": ..., "outputs": [text, ...]}`` (other keys are
ignored), written by ``colab/dgqe_gpu.ipynb`` from the prompts that
``scripts/export_colab_inputs.py`` exported. Asking for the same prompt n times in
one call returns its first n stored outputs, which is how HyDE and query2doc ask
for n pseudo-documents, so a run with a file generator equals a live run with
the same samples.
"""

from __future__ import annotations

import json
from pathlib import Path


class FileGenerator:
    def __init__(self, file: str | Path, name: str | None = None):
        self.path = Path(file)
        self.outputs: dict[str, list[str]] = {}
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    self.outputs[rec["prompt"]] = [t.strip() for t in rec["outputs"]]
        self.name = name or self.path.stem

    def generate(self, prompts: list[str], max_new_tokens: int = 128) -> list[str]:
        seen: dict[str, int] = {}
        out = []
        for p in prompts:
            if p not in self.outputs:
                raise KeyError(f"prompt not in {self.path}: {p[:80]!r}")
            i = seen.get(p, 0)
            stored = self.outputs[p]
            if i >= len(stored):
                raise IndexError(f"{self.path} has {len(stored)} outputs for a prompt, {i + 1} asked")
            out.append(stored[i])
            seen[p] = i + 1
        return out
