"""Validate planned inference cases offline. Never import the engine or load weights."""

import json
import re
from pathlib import Path


class CaseError(ValueError):
    """All errors detected during the same validation pass."""

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("\n".join(self.errors))


def _const(expected):
    def check(value):
        if type(value) is not type(expected) or value != expected:
            return f"expected {expected!r}"

    return check


def _positive_int(value):
    if type(value) is not int or value <= 0:
        return "expected a positive integer"


def _warmup(value):
    if value is not None:
        return _positive_int(value)


def _text(value):
    if not isinstance(value, str) or not value.strip():
        return "expected non-empty text"


def _revision(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
        return "expected a full lowercase Git revision"


# Version 1 covers single-device, offline comparisons with the stock engine.
_SPEC = {
    "schema_version": _const(1),
    "id": _text,
    "status": _const("planned"),
    "hardware": {"gpu": _text, "memory_gb": _positive_int, "count": _const(1)},
    "model": {
        "repo": _text,
        "revision": _revision,
        "context_window": _positive_int,
        "usage": _text,
        "note": _text,
    },
    "tokenizer": {"repo": _text, "revision": _revision},
    "engine": {
        "name": _const("vllm"),
        "version": _const("0.36.0"),
        "build": _const("upstream-unmodified"),
        "dtype": _const("float16"),
        "tensor_parallel_size": _positive_int,
        "max_model_len": _positive_int,
        "enable_prefix_caching": _const(False),
    },
    "workload": {
        "mode": _const("offline"),
        "arrival": _const("simultaneous"),
        "distinct_inputs": _const(True),
        "requests": _positive_int,
        "input_tokens": _positive_int,
        "input_includes_special_tokens": _const(True),
        "output_tokens": _positive_int,
        "decoding": _const("greedy"),
        "ignore_eos": _const(True),
    },
    "measurement": {
        "cold_first_request": {
            "process": _const("fresh"),
            "warmup_batches": _const(0),
            "timer_start": _const("process_start"),
            "timer_end": _const("all_outputs_returned"),
            "includes_process_start": _const(True),
            "includes_model_load": _const(True),
            "milestones": _const(["engine_ready", "batch_submitted", "first_token"]),
        },
        "warm_steady_state": {
            "process": _const("reused"),
            "warmup_batches": _warmup,
            "timer_start": _const("batch_submitted"),
            "timer_end": _const("all_outputs_returned"),
            "includes_process_start": _const(False),
            "includes_model_load": _const(False),
        },
        "report_separately": _const(True),
    },
    "target_operator": _const(None),
}


def _walk(value, spec, path, errors):
    if callable(spec):
        message = spec(value)
        if message:
            errors.append(f"{path}: {message}")
        return
    if not isinstance(value, dict):
        errors.append(f"{path}: expected an object")
        return
    for key, child in spec.items():
        if key in value:
            _walk(value[key], child, f"{path}.{key}", errors)
        else:
            errors.append(f"{path}.{key}: missing field")
    for key in value:
        if key not in spec:
            errors.append(f"{path}.{key}: unknown field")


def validate_case(data):
    """Return the input unchanged after checking its schema and cross-field constraints."""
    errors = []
    _walk(data, _SPEC, "case", errors)
    if errors:
        raise CaseError(errors)

    model, tokenizer = data["model"], data["tokenizer"]
    engine, workload = data["engine"], data["workload"]
    for key in ("repo", "revision"):
        if tokenizer[key] != model[key]:
            errors.append(f"case.tokenizer.{key}: must match model.{key}")
    if engine["tensor_parallel_size"] != data["hardware"]["count"]:
        errors.append("case.engine.tensor_parallel_size: must match GPU count")
    if engine["max_model_len"] > model["context_window"]:
        errors.append("case.engine.max_model_len: exceeds model context")
    tokens = workload["input_tokens"] + workload["output_tokens"]
    if tokens > engine["max_model_len"]:
        errors.append(f"case.workload: {tokens} tokens exceed max_model_len")
    suffix = "-b{requests}-s{input_tokens}-g{output_tokens}".format(**workload)
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*" + suffix, data["id"]):
        errors.append(f"case.id: expected a model and device slug ending in {suffix}")
    if errors:
        raise CaseError(errors)
    return data


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise CaseError([f"duplicate key: {key}"])
        result[key] = value
    return result


def load_case(path):
    """Read UTF-8 JSON and reject accidental key overrides before validation."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique)
    except CaseError:
        raise
    except (ValueError, RecursionError) as exc:
        raise CaseError([str(exc)]) from exc
    return validate_case(data)
