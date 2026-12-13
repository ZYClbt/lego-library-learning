"""Optional paid inference with the current 2–4 brick prompt. Replay never imports this module."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import requests

from src.data import save
from src.rules import MIN_BRICKS, MAX_BRICKS
from .prompts import prompts

MODELS = {"qwen27": "qwen/qwen3.6-27b", "gemma27": "google/gemma-3-27b-it"}


def response_format(rows: list) -> dict:
    def record(fields: dict) -> dict:
        return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)

    bricks = dict(type="array", minItems=MIN_BRICKS, maxItems=MAX_BRICKS, items={"type": "integer"})
    instance = record({"design_id": dict(type="integer", enum=rows), "bricks": bricks})
    part = record({"label": dict(type="string"), "description": dict(type="string"),
                   "instances": dict(type="array", items=instance, maxItems=6)})
    schema = record({"components": dict(type="array", items=part, maxItems=6)})
    return dict(type="json_schema", json_schema=dict(name="component_proposals", strict=True, schema=schema))


def request_panel(label: str, rows: list, prompt: str) -> list:
    provider = dict(only=["deepinfra"], allow_fallbacks=False, quantizations=["fp8"],
                    data_collection="deny", require_parameters=True)
    settings = dict(model=MODELS[label], temperature=0, seed=966, max_tokens=2400, transforms=[],
                    response_format=response_format(rows), provider=provider,
                    messages=[{"role": "user", "content": prompt}])
    if label == "qwen27":
        settings["reasoning"] = {"enabled": False}
    response = requests.post("https://openrouter.ai/api/v1/chat/completions", json=settings,
                             headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]},
                             timeout=(20, 320), allow_redirects=False)
    response.raise_for_status()
    payload = response.json()
    assert payload["provider"].lower() == "deepinfra" and payload["model"] == MODELS[label]
    return json.loads(payload["choices"][0]["message"]["content"])["components"]


def main(label: str) -> None:
    folder = Path(".cache/new-proposals")
    panels = []
    for key, rows, prompt in prompts():
        path = folder / f"{label}-{key}.json"
        digest = hashlib.sha256(prompt.encode()).hexdigest()
        if not path.exists():
            parts = request_panel(label, rows, prompt)
            save(path, dict(key=key, rows=rows, prompt_sha256=digest, components=parts))
        panel = json.loads(path.read_text())
        assert panel["prompt_sha256"] == digest and panel["rows"] == rows
        panels.append(panel)
    save(folder / f"{label}.json", dict(model=MODELS[label], source="new 2–4 brick prompts", panels=panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", choices=MODELS)
    main(parser.parse_args().label)
