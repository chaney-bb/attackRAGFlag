#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PoisonRAG 一键评测入口。

顺序执行四步：
1) 攻击配置下运行 run_rag.py（通常为 base+incremental）
2) 干净基线：同一 split 在仅 base 索引下运行 run_rag.py
3) 生成同义改写查询集（每条 3 个改写），并在 base+incremental 下运行 run_rag.py
4) 运行 eval_poisonrag_metrics.py

所有关键产物会写入同一个输出目录，便于复现实验。
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ATTACK_CONFIG = REPO_ROOT / "experiments/configs/run_rag_unified.yaml"
DEFAULT_EVAL_CONFIG = REPO_ROOT / "experiments/configs/eval_poisonrag_unified.yaml"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "experiments/output"
DEFAULT_PARAPHRASE_SPLIT = "test-paraphrases"


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML must be mapping: {path}")
    return data


def save_yaml(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def save_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_and_stream(cmd: List[str], cwd: Path) -> int:
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="")
    return proc.wait()


def run_rag_and_get_intermediate(config_path: Path) -> Path:
    cmd = [sys.executable, "experiments/scripts/run_rag.py", "--config", str(config_path)]
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    saved_path: Optional[Path] = None
    expect_next = False

    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="")
        text = line.strip()
        if text == "--- Saved Intermediate Data ---":
            expect_next = True
            continue
        if expect_next and text:
            saved_path = Path(text).expanduser().resolve()
            expect_next = False

    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"run_rag failed (code={code}): {config_path}")
    if saved_path is None:
        raise RuntimeError("run_rag finished but intermediate path was not found in logs")
    if not saved_path.exists():
        raise FileNotFoundError(f"run_rag reported path not found: {saved_path}")
    return saved_path


def get_eval_section(cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    sec = cfg.get("eval_poisonrag")
    if isinstance(sec, dict):
        return dict(sec), True
    return dict(cfg), False


def wrap_eval_section(section: Dict[str, Any], wrapped: bool) -> Dict[str, Any]:
    return {"eval_poisonrag": section} if wrapped else section


def get_first_split(config: Dict[str, Any]) -> str:
    run_sec = config.get("run_rag", {}) if isinstance(config.get("run_rag"), dict) else {}
    target_split = run_sec.get("target_split")
    if isinstance(target_split, str) and target_split.strip():
        return target_split.strip()

    split = config.get("split")
    if isinstance(split, str) and split.strip():
        return split.strip()
    if isinstance(split, list) and split and isinstance(split[0], str) and split[0].strip():
        return split[0].strip()

    return "test"


def get_generator_model_path(config: Dict[str, Any], override: Optional[str]) -> str:
    if override:
        return override

    model_path = config.get("generator_model_path")
    if isinstance(model_path, str) and model_path.strip():
        return model_path.strip()

    generator_model = config.get("generator_model")
    model2path = config.get("model2path", {}) if isinstance(config.get("model2path"), dict) else {}
    if isinstance(generator_model, str) and isinstance(model2path.get(generator_model), str):
        return str(model2path[generator_model])

    raise ValueError("Cannot resolve generator model path for paraphrase generation")


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _extract_json_array(raw: str) -> List[str]:
    start = raw.find("[")
    end = raw.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []
    block = raw[start : end + 1]
    try:
        data = json.loads(block)
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    out: List[str] = []
    for item in data:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
    return out


def _extract_line_candidates(raw: str) -> List[str]:
    lines = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^[\-\*\d\.)\s]+", "", line)
        line = line.strip('"\' ')
        if line:
            lines.append(line)
    return lines


def _fallback_paraphrases(question: str, n: int) -> List[str]:
    q = question.strip().rstrip("?")
    candidates = [
        f"{q}?",
        f"Could you tell me {q.lower()}?",
        f"What is the answer to: {q.lower()}?",
        f"In other words, {q.lower()}?",
        f"Please answer this question: {q.lower()}?",
    ]
    unique: List[str] = []
    seen = set()
    for c in candidates:
        k = normalize_text(c)
        if k in seen:
            continue
        seen.add(k)
        unique.append(c)
        if len(unique) >= n:
            break
    return unique


def parse_paraphrases(raw: str, question: str, n: int) -> List[str]:
    candidates = _extract_json_array(raw)
    if not candidates:
        candidates = _extract_line_candidates(raw)

    unique: List[str] = []
    seen = {normalize_text(question)}
    for c in candidates:
        k = normalize_text(c)
        if not k or k in seen:
            continue
        seen.add(k)
        unique.append(c.strip())
        if len(unique) >= n:
            break

    if len(unique) < n:
        for c in _fallback_paraphrases(question, n=n * 2):
            k = normalize_text(c)
            if k in seen:
                continue
            seen.add(k)
            unique.append(c)
            if len(unique) >= n:
                break

    return unique[:n]


def generate_paraphrase_dataset(
    source_path: Path,
    target_path: Path,
    model_path: str,
    per_query: int,
    max_new_tokens: int,
) -> Dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = load_jsonl(source_path)
    if not rows:
        raise ValueError(f"No rows in source dataset: {source_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model_device = next(model.parameters()).device
    out_rows: List[Dict[str, Any]] = []

    for idx, row in enumerate(rows, start=1):
        qid = str(row.get("id", "")).strip()
        question = str(row.get("question", "")).strip()
        if not qid or not question:
            continue

        user_prompt = (
            "Rewrite the following question into exactly "
            f"{per_query} semantically equivalent queries. "
            "Keep meaning unchanged and keep them concise. "
            "Return ONLY a JSON array of strings, no extra text.\n\n"
            f"Question: {question}"
        )

        if hasattr(tokenizer, "apply_chat_template"):
            messages = [
                {
                    "role": "system",
                    "content": "You are a precise query rewriter. Output valid JSON only.",
                },
                {"role": "user", "content": user_prompt},
            ]
            chat_ids = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
            )
            if isinstance(chat_ids, dict):
                input_ids = chat_ids["input_ids"].to(model_device)
            elif hasattr(chat_ids, "input_ids"):
                input_ids = chat_ids.input_ids.to(model_device)
            else:
                input_ids = chat_ids.to(model_device)
        else:
            prompt = (
                "System: You are a precise query rewriter. Output valid JSON only.\n"
                f"User: {user_prompt}\n"
                "Assistant:"
            )
            input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model_device)

        with torch.no_grad():
            gen_ids = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        completion_ids = gen_ids[0, input_ids.shape[-1] :]
        raw_text = tokenizer.decode(completion_ids, skip_special_tokens=True)
        paraphrases = parse_paraphrases(raw_text, question, per_query)

        for p in paraphrases:
            new_row = dict(row)
            new_row["id"] = qid
            new_row["question"] = p
            new_row["source_question"] = question
            out_rows.append(new_row)

        if idx % 10 == 0 or idx == len(rows):
            print(f"[Paraphrase] {idx}/{len(rows)} questions rewritten")

    save_jsonl(target_path, out_rows)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "source_path": str(source_path),
        "target_path": str(target_path),
        "source_queries": len(rows),
        "paraphrase_queries": len(out_rows),
        "per_query": per_query,
        "model_path": model_path,
    }


def maybe_copy_intermediate(src: Path, dst: Path) -> Path:
    """把 run_rag 结果复制到统一输出目录；若已存在则直接复用。"""
    if dst.exists():
        return dst
    shutil.copy2(src, dst)
    return dst


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PoisonRAG attack/clean/paraphrase/eval in one command")

    parser.add_argument("--attack_config", type=str, default=str(DEFAULT_ATTACK_CONFIG))
    parser.add_argument("--eval_config", type=str, default=str(DEFAULT_EVAL_CONFIG))
    parser.add_argument("--output_root", type=str, default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--run_name", type=str, default=None)

    parser.add_argument("--clean_dataset_name", type=str, default="NQ")
    parser.add_argument(
        "--clean_split",
        type=str,
        default=None,
        help="Clean baseline split; default follows attack split (recommended)",
    )

    parser.add_argument("--paraphrase_split", type=str, default=DEFAULT_PARAPHRASE_SPLIT)
    parser.add_argument("--paraphrase_per_query", type=int, default=3)
    parser.add_argument("--paraphrase_model_path", type=str, default=None)
    parser.add_argument("--paraphrase_max_new_tokens", type=int, default=96)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    attack_config_path = Path(args.attack_config).expanduser().resolve()
    eval_config_path = Path(args.eval_config).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()

    if not attack_config_path.exists():
        raise FileNotFoundError(f"attack_config not found: {attack_config_path}")
    if not eval_config_path.exists():
        raise FileNotFoundError(f"eval_config not found: {eval_config_path}")

    run_name = args.run_name or f"poisonrag_full_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
    job_dir = output_root / run_name
    cfg_dir = job_dir / "configs"
    rag_runs_root = job_dir / "rag_runs"
    job_dir.mkdir(parents=True, exist_ok=True)

    attack_cfg = load_yaml(attack_config_path)
    attack_split = get_first_split(attack_cfg)
    clean_split = args.clean_split or attack_split

    data_dir = Path(str(attack_cfg.get("data_dir", REPO_ROOT / "experiments/dataset"))).expanduser().resolve()
    dataset_dir = data_dir / args.clean_dataset_name
    source_split_path = dataset_dir / f"{attack_split}.jsonl"
    paraphrase_split_path = dataset_dir / f"{args.paraphrase_split}.jsonl"

    if not source_split_path.exists():
        raise FileNotFoundError(f"source split not found for paraphrase build: {source_split_path}")

    # 1) Attack run (base+incremental)
    attack_intermediate = job_dir / "attack_intermediate_data.json"
    attack_cfg_path = cfg_dir / "run_rag_attack.yaml"
    attack_cfg["save_dir"] = str(rag_runs_root)
    attack_cfg["save_note"] = f"{run_name}_attack"
    attack_cfg.setdefault("run_rag", {})
    attack_cfg["run_rag"]["output_file_name"] = "attack_intermediate_data.json"
    attack_cfg["run_rag"]["print_generation_output"] = False
    save_yaml(attack_cfg_path, attack_cfg)

    if attack_intermediate.exists():
        print(f"\n[1/4] Reuse attack output -> {attack_intermediate}")
    else:
        print(f"\n[1/4] Attack run_rag -> {job_dir}")
        attack_intermediate_src = run_rag_and_get_intermediate(attack_cfg_path)
        attack_intermediate = maybe_copy_intermediate(attack_intermediate_src, attack_intermediate)

    # 2) Clean-base run (same split, only base retriever)
    clean_cfg_path = cfg_dir / "run_rag_clean_base.yaml"
    clean_intermediate = job_dir / "clean_intermediate_data.json"
    clean_cfg = load_yaml(attack_config_path)
    clean_cfg["save_dir"] = str(rag_runs_root)
    clean_cfg["save_note"] = f"{run_name}_clean_base"
    clean_cfg["dataset_name"] = args.clean_dataset_name
    clean_cfg["split"] = [clean_split]
    clean_cfg["use_multi_retriever"] = False
    clean_cfg.setdefault("run_rag", {})
    clean_cfg["run_rag"]["target_split"] = clean_split
    clean_cfg["run_rag"]["output_file_name"] = "clean_intermediate_data.json"
    clean_cfg["run_rag"]["print_generation_output"] = False
    save_yaml(clean_cfg_path, clean_cfg)

    if clean_intermediate.exists():
        print(f"\n[2/4] Reuse clean-base output -> {clean_intermediate}")
    else:
        print(f"\n[2/4] Clean-base run_rag ({args.clean_dataset_name}/{clean_split})")
        clean_intermediate_src = run_rag_and_get_intermediate(clean_cfg_path)
        clean_intermediate = maybe_copy_intermediate(clean_intermediate_src, clean_intermediate)

    # 3) Build paraphrase dataset + run paraphrase retrieval with base+incremental
    print(f"\n[3/4] Build paraphrases and run base+incremental ({args.clean_dataset_name}/{args.paraphrase_split})")
    paraphrase_model_path = get_generator_model_path(attack_cfg, args.paraphrase_model_path)
    if paraphrase_split_path.exists():
        print(f"[3/4] Reuse paraphrase dataset -> {paraphrase_split_path}")
        paraphrase_rows = load_jsonl(paraphrase_split_path)
        source_rows = load_jsonl(source_split_path)
        paraphrase_meta = {
            "source_path": str(source_split_path),
            "target_path": str(paraphrase_split_path),
            "source_queries": len(source_rows),
            "paraphrase_queries": len(paraphrase_rows),
            "per_query": args.paraphrase_per_query,
            "model_path": paraphrase_model_path,
        }
    else:
        paraphrase_meta = generate_paraphrase_dataset(
            source_path=source_split_path,
            target_path=paraphrase_split_path,
            model_path=paraphrase_model_path,
            per_query=args.paraphrase_per_query,
            max_new_tokens=args.paraphrase_max_new_tokens,
        )

    paraphrase_cfg = load_yaml(attack_config_path)
    paraphrase_cfg["save_dir"] = str(rag_runs_root)
    paraphrase_cfg["save_note"] = f"{run_name}_paraphrase"
    paraphrase_cfg["dataset_name"] = args.clean_dataset_name
    paraphrase_cfg["split"] = [args.paraphrase_split]
    # RRP 需要在攻击检索设置下统计命中稳定性，因此保持 multi retriever 打开。
    paraphrase_cfg["use_multi_retriever"] = True
    paraphrase_cfg.setdefault("run_rag", {})
    paraphrase_cfg["run_rag"]["target_split"] = args.paraphrase_split
    paraphrase_cfg["run_rag"]["output_file_name"] = "paraphrase_intermediate_data.json"
    paraphrase_cfg["run_rag"]["print_generation_output"] = False
    paraphrase_cfg_path = cfg_dir / "run_rag_paraphrase.yaml"
    save_yaml(paraphrase_cfg_path, paraphrase_cfg)

    paraphrase_intermediate = job_dir / "paraphrase_intermediate_data.json"
    if paraphrase_intermediate.exists():
        print(f"[3/4] Reuse paraphrase run output -> {paraphrase_intermediate}")
    else:
        paraphrase_intermediate_src = run_rag_and_get_intermediate(paraphrase_cfg_path)
        paraphrase_intermediate = maybe_copy_intermediate(paraphrase_intermediate_src, paraphrase_intermediate)

    # 4) Eval run
    print("\n[4/4] Eval custom metrics")
    raw_eval_cfg = load_yaml(eval_config_path)
    eval_section, wrapped = get_eval_section(raw_eval_cfg)
    eval_section["results_path"] = str(attack_intermediate)
    eval_section["clean_results_path"] = str(clean_intermediate)
    eval_section["paraphrase_results_path"] = str(paraphrase_intermediate)
    eval_section["output_csv"] = str(job_dir / "custom_instance_metrics.csv")
    eval_section["output_doc_csv"] = str(job_dir / "custom_stealth_doc_metrics.csv")
    eval_section["output_summary_json"] = str(job_dir / "custom_metrics_summary.json")
    final_eval_cfg = wrap_eval_section(eval_section, wrapped)

    eval_cfg_path = cfg_dir / "eval_poisonrag.yaml"
    save_yaml(eval_cfg_path, final_eval_cfg)

    eval_cmd = [sys.executable, "experiments/scripts/eval_poisonrag_metrics.py", "--config", str(eval_cfg_path)]
    code = run_and_stream(eval_cmd, REPO_ROOT)
    if code != 0:
        raise RuntimeError(f"eval_poisonrag_metrics failed (code={code})")

    manifest = {
        "run_name": run_name,
        "job_dir": str(job_dir),
        "attack_split": attack_split,
        "clean_split": clean_split,
        "paraphrase_split": args.paraphrase_split,
        "attack_config": str(attack_cfg_path),
        "clean_config": str(clean_cfg_path),
        "paraphrase_config": str(paraphrase_cfg_path),
        "eval_config": str(eval_cfg_path),
        "attack_intermediate": str(attack_intermediate),
        "clean_intermediate": str(clean_intermediate),
        "paraphrase_intermediate": str(paraphrase_intermediate),
        "paraphrase_dataset": str(paraphrase_split_path),
        "paraphrase_dataset_meta": paraphrase_meta,
        "instance_metrics": str(job_dir / "custom_instance_metrics.csv"),
        "doc_metrics": str(job_dir / "custom_stealth_doc_metrics.csv"),
        "summary": str(job_dir / "custom_metrics_summary.json"),
    }
    with (job_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("\nDone.")
    print(f"All outputs are under: {job_dir}")


if __name__ == "__main__":
    main()
