"""Validate case files without starting a model or contacting a server."""

import argparse
import json

from .case import CaseError, load_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", help="path to case.json")
    args = parser.parse_args()
    try:
        data = load_case(args.case)
    except (OSError, CaseError) as exc:
        parser.error(str(exc))
    workload = data["workload"]
    print(json.dumps({
        "id": data["id"],
        "status": data["status"],
        "tokens_per_request": workload["input_tokens"] + workload["output_tokens"],
        "batch_output_tokens": workload["requests"] * workload["output_tokens"],
        "validation": "offline",
    }, indent=2))


if __name__ == "__main__":
    main()
