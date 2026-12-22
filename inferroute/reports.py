from __future__ import annotations

import json
import os
from typing import Dict


def write_report(result: Dict[str, object], output_base: str) -> None:
    folder = os.path.dirname(output_base)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(output_base + ".json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    with open(output_base + ".md", "w", encoding="utf-8") as handle:
        handle.write("# InferRoute report\n\n")
        for name, values in result.get("backends", {}).items():
            handle.write("## %s\n\n" % name)
            for key, value in values.items():
                handle.write("- **%s:** %s\n" % (key.replace("_", " "), value))
        if result.get("records"):
            handle.write("\n## Method\n\nWarmups are excluded from records. Trial records are repeated for each query/backend. Memory is process high-water RSS; token counts identify whether they came from a provider/tokenizer or an estimate.\n")
