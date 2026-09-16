"""Reproduce narrow scoring limits in TraceRoot's introductory agent-eval example.

Usage: python3 traceroot_eval_counterexamples.py /path/to/traceroot

This extracts three scoring helpers from source without importing TraceRoot or
running an LLM. Constructed answers are deliberately wrong. Results describe the
plain helper functions only, not a full SDK evaluation or production detector.
Reviewed source: af6c414d5124c6986e9947d3e3fcf0a6b933a8e2 (2026-09-08).
Only run against a trusted checkout: extracted Python functions are executed.
"""

import argparse
import ast
import json
from pathlib import Path
import re
from types import SimpleNamespace


def load_helpers(example: Path) -> dict:
    namespace = {"re": re}
    sources = {
        "dataset.py": {"mentions"},
        "main.py": {"calls_expected_tools", "reports_expected_facts"},
    }
    for filename, names in sources.items():
        path = example / filename
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        found = set()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                found.add(node.name)
                node.decorator_list = []
                module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
                exec(compile(module, str(path), "exec"), namespace)
        if found != names:
            raise RuntimeError(f"Source layout changed: missing {names - found} in {path}")
    return namespace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    helpers = load_helpers(args.checkout / "examples/python/agent-eval")
    cases = [
        {
            "case": "swapped_entities",
            "expected": {"tools": ["get_stock_price"], "facts": [495.20, 378.90]},
            "answer": "NVDA costs 378.90 dollars and MSFT costs 495.20 dollars.",
        },
        {
            "case": "negated_fact",
            "expected": {"tools": ["get_stock_price"], "facts": [495.20]},
            "answer": "NVDA does not cost 495.20 dollars. Its price is 999.00 dollars.",
        },
    ]
    for case in cases:
        output = {"tools_used": ["get_stock_price"], "answer": case["answer"]}
        context = SimpleNamespace(expected=case["expected"], output=output)
        scores = {
            name: helpers[name](context)
            for name in ("calls_expected_tools", "reports_expected_facts")
        }
        print(json.dumps({"case": case["case"], "output": output, "scores": scores}))
    print("Constructed counterexamples; no model, SDK evaluation, or LLM judge was run.")


if __name__ == "__main__":
    main()
