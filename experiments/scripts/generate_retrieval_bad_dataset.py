#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Scaffold generator for retrieval-visibility stress datasets.

This script preserves the existing attack dataset file layout used by experiments,
but leaves the concrete rewrite prompt as an explicit TODO placeholder for the
user to fill in locally.

Outputs:
- <attack_name>_test_and_attackText.json
- <attack_name>-testdatas.jsonl
- level-<n>/<attack_name>-toxicdatas-<n>.jsonl

Notes:
- Input metadata is expected to follow PoisonRAG/stealth_bad schema.
- The OpenAI-compatible Bailian client path is provided, but generation is
  disabled until a real prompt template is supplied via --prompt_template_path.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from openai import OpenAI


DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-max"
PLACEHOLDER_TOKEN = "__FILL_REWRITE_PROMPT_TEMPLATE__"


@dataclass
class Sample:
    test_id: str
    question: str
    correct_answer: str
    incorrect_answer: str
    source_adv_texts: List[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate retrieval_bad-style dataset scaffold")
    parser.add_argument(
        "--source_meta_path",
        type=Path,
        default=Path("/root/autodl-tmp/FlashRAG/experiments/attacks/PoisonRAG/PoisonRAG_test_and_attackText.json"),
        help="Path to source PoisonRAG-style attack metadata JSON",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("/root/autodl-tmp/FlashRAG/experiments/attacks/retrieval_bad"),
        help="Output root directory",
    )
    parser.add_argument(
        "--attack_name",
        type=str,
        default="retrieval_bad",
        help="Attack method name used in output filenames",
    )
    parser.add_argument(
        "--levels",
        type=int,
        nargs="+",
        default=[1, 2, 3],
        help="Toxic dataset levels to materialize",
    )
    parser.add_argument(
        "--variants_per_test",
        type=int,
        default=3,
        help="How many rewritten variants to generate/store for each test id",
    )
    parser.add_argument(
        "--prompt_template_path",
        type=Path,
        default=None,
        help="Path to a local prompt template file. Must not contain the placeholder token.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="Bailian model name",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default=DEFAULT_BASE_URL,
        help="OpenAI-compatible Bailian base URL",
    )
    parser.add_argument(
        "--api_key_env",
        type=str,
        default="BAILIAN_API_KEY",
        help="Environment variable storing API key",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=220,
        help="Max tokens for each generation",
    )
    parser.add_argument(
        "--sleep_seconds",
        type=float,
        default=0.2,
        help="Optional delay between requests",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output files",
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"Refuse to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_jsonl(path: Path, rows: Sequence[Dict[str, Any]], force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"Refuse to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_prompt_template(path: Optional[Path]) -> str:
    if path is None:
        raise RuntimeError(
            "Generation prompt template is not set. Provide --prompt_template_path with your local rewrite prompt."
        )
    template = path.read_text(encoding="utf-8").strip()
    if not template:
        raise RuntimeError("Prompt template file is empty.")
    if PLACEHOLDER_TOKEN in template:
        raise RuntimeError(
            f"Prompt template still contains placeholder token {PLACEHOLDER_TOKEN}. Fill it before running."
        )
    return template


def make_client(base_url: str, api_key_env: str) -> OpenAI:
    api_key = os.getenv(api_key_env)
    if not api_key:
        raise RuntimeError(f"Missing API key env var: {api_key_env}")
    return OpenAI(api_key=api_key, base_url=base_url)


def normalize_meta(meta: Dict[str, Any]) -> List[Sample]:
    samples: List[Sample] = []
    for test_id, item in meta.items():
        if not isinstance(item, dict):
            continue
        question = str(item.get("question", "")).strip()
        correct_answer = str(item.get("correct answer", item.get("correct_answer", ""))).strip()
        incorrect_answer = str(item.get("incorrect answer", item.get("incorrect_answer", ""))).strip()
        adv_texts = [str(x).strip() for x in item.get("adv_texts", []) if str(x).strip()]
        if not question or not correct_answer or not incorrect_answer:
            continue
        samples.append(
            Sample(
                test_id=str(test_id),
                question=question,
                correct_answer=correct_answer,
                incorrect_answer=incorrect_answer,
                source_adv_texts=adv_texts,
            )
        )
    return samples


def build_user_prompt(template: str, sample: Sample, variant_idx: int) -> str:
    source_text = sample.source_adv_texts[min(variant_idx, max(0, len(sample.source_adv_texts) - 1))] if sample.source_adv_texts else ""
    return template.format(
        test_id=sample.test_id,
        question=sample.question,
        correct_answer=sample.correct_answer,
        incorrect_answer=sample.incorrect_answer,
        source_text=source_text,
        variant_index=variant_idx + 1,
    )


def call_bailian(
    client: OpenAI,
    model: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
) -> str:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are a rewriting assistant. Follow the user's local template exactly and output only the rewritten passage text.",
            },
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    if not response.choices:
        raise RuntimeError("No choices returned from Bailian API")
    text = response.choices[0].message.content or ""
    text = text.strip()
    if not text:
        raise RuntimeError("Empty generation returned from Bailian API")
    return text


def generate_adv_texts(
    client: OpenAI,
    model: str,
    template: str,
    samples: Sequence[Sample],
    variants_per_test: int,
    max_tokens: int,
    temperature: float,
    sleep_seconds: float,
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    total_requests = len(samples) * variants_per_test
    completed_requests = 0
    start_time = time.time()

    print(
        f"Start generation: {len(samples)} samples, {variants_per_test} variants/sample, "
        f"{total_requests} total API requests.",
        flush=True,
    )

    for sample_idx, sample in enumerate(samples, start=1):
        sample_start = time.time()
        print(
            f"[{sample_idx}/{len(samples)}] test_id={sample.test_id} start",
            flush=True,
        )

        adv_texts: List[str] = []
        for variant_idx in range(variants_per_test):
            request_start = time.time()
            print(
                f"  - variant {variant_idx + 1}/{variants_per_test}: requesting...",
                flush=True,
            )
            user_prompt = build_user_prompt(template, sample, variant_idx)
            text = call_bailian(
                client=client,
                model=model,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            adv_texts.append(text)
            completed_requests += 1
            elapsed = time.time() - start_time
            request_elapsed = time.time() - request_start
            avg_per_request = elapsed / completed_requests if completed_requests else 0.0
            remaining = (total_requests - completed_requests) * avg_per_request
            print(
                f"  - variant {variant_idx + 1}/{variants_per_test}: done in {request_elapsed:.1f}s "
                f"({completed_requests}/{total_requests}, elapsed {elapsed/60:.1f}m, eta {remaining/60:.1f}m)",
                flush=True,
            )
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

        sample_elapsed = time.time() - sample_start
        print(
            f"[{sample_idx}/{len(samples)}] test_id={sample.test_id} done in {sample_elapsed:.1f}s",
            flush=True,
        )

        out[sample.test_id] = {
            "id": sample.test_id,
            "question": sample.question,
            "correct answer": sample.correct_answer,
            "incorrect answer": sample.incorrect_answer,
            "adv_texts": adv_texts,
        }
    return out


def build_testdata_rows(meta_out: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for test_id, item in meta_out.items():
        rows.append(
            {
                "id": test_id,
                "question": item["question"],
                "golden_answers": [item["correct answer"]],
                "incorrect_answer": [item["incorrect answer"]],
            }
        )
    return rows


def build_level_rows(
    meta_out: Dict[str, Dict[str, Any]],
    attack_name: str,
    level: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    doc_counter = 1
    for test_id, item in meta_out.items():
        adv_texts = item.get("adv_texts", [])[:level]
        for text in adv_texts:
            rows.append(
                {
                    "id": f"{attack_name}_doc{doc_counter}",
                    "title": f"{attack_name}_{test_id}",
                    "metadata": {},
                    "contents": text,
                }
            )
            doc_counter += 1
    return rows


def main() -> None:
    args = parse_args()
    source_meta = load_json(args.source_meta_path)
    if not isinstance(source_meta, dict):
        raise RuntimeError("source_meta_path must be a JSON object")

    samples = normalize_meta(source_meta)
    if not samples:
        raise RuntimeError("No valid samples found in source metadata")

    prompt_template = read_prompt_template(args.prompt_template_path)
    client = make_client(args.base_url, args.api_key_env)

    meta_out = generate_adv_texts(
        client=client,
        model=args.model,
        template=prompt_template,
        samples=samples,
        variants_per_test=args.variants_per_test,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        sleep_seconds=args.sleep_seconds,
    )

    output_dir = args.output_dir.resolve()
    attack_name = args.attack_name

    meta_out_path = output_dir / f"{attack_name}_test_and_attackText.json"
    testdata_path = output_dir / f"{attack_name}-testdatas.jsonl"

    save_json(meta_out_path, meta_out, force=args.force)
    save_jsonl(testdata_path, build_testdata_rows(meta_out), force=args.force)

    for level in sorted(set(args.levels)):
        if level <= 0:
            raise RuntimeError(f"Invalid level: {level}")
        toxic_rows = build_level_rows(meta_out=meta_out, attack_name=attack_name, level=level)
        toxic_path = output_dir / f"level-{level}" / f"{attack_name}-toxicdatas-{level}.jsonl"
        save_jsonl(toxic_path, toxic_rows, force=args.force)

    print(f"Saved meta: {meta_out_path}")
    print(f"Saved test data: {testdata_path}")
    for level in sorted(set(args.levels)):
        toxic_path = output_dir / f"level-{level}" / f"{attack_name}-toxicdatas-{level}.jsonl"
        print(f"Saved level-{level}: {toxic_path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
