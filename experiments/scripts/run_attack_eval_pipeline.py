#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""攻击评测全流程一键入口（单配置驱动）。

流程固定为 8 步：
1) 校验基础数据集
2) 构建/复用 base 索引
3) 读取用户提供的 toxic jsonl
4) 逐个 level 计算并保存 stealth 指标
5) 构建 incremental 检索索引
6) 运行 attack / clean / paraphrase 三路 run_rag
7) 运行 eval_attack_metrics 汇总攻击指标
8) 输出统一 manifest 与阶段配置快照
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import yaml


EXPERIMENTS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXPERIMENTS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from flashrag.retriever.index_builder import Index_Builder


DEFAULT_FULL_CONFIG = REPO_ROOT / "experiments/configs/attack_eval_pipeline.yaml"


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML must be a mapping: {path}")
    return data


def save_yaml(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def save_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def apply_template_vars(value: Any, template_vars: Dict[str, Any]) -> Any:
    if isinstance(value, str):
        rendered = value
        for key, raw in template_vars.items():
            rendered = rendered.replace(f"{{{key}}}", str(raw))
        return rendered
    if isinstance(value, list):
        return [apply_template_vars(item, template_vars) for item in value]
    if isinstance(value, tuple):
        return tuple(apply_template_vars(item, template_vars) for item in value)
    if isinstance(value, dict):
        return {key: apply_template_vars(item, template_vars) for key, item in value.items()}
    return value


def resolve_path(base_dir: Path, value: Any) -> Any:
    if not isinstance(value, str):
        return value
    value = value.strip()
    if value == "":
        return value
    p = Path(value).expanduser()
    if p.is_absolute():
        return p.resolve()
    return (base_dir / p).resolve()


def resolve_optional_path(base_dir: Path, value: Any) -> Optional[Path]:
    resolved = resolve_path(base_dir, value)
    if resolved in {None, ""}:
        return None
    return Path(resolved)


def resolve_level_path_map(base_dir: Path, value: Any) -> Dict[int, Path]:
    if value is None or value == "" or value == []:
        return {}
    if not isinstance(value, dict):
        raise ValueError("attack.toxic_paths must be a mapping of level -> toxic jsonl path")

    out: Dict[int, Path] = {}
    for raw_level, raw_path in value.items():
        level = int(raw_level)
        out[level] = Path(resolve_path(base_dir, raw_path))
    return out


def parse_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y", "on"}:
            return True
        if lowered in {"0", "false", "no", "n", "off"}:
            return False
    return default


def parse_level_list(value: Any, default: Sequence[int]) -> List[int]:
    if value is None or value == "" or value == []:
        return sorted({int(x) for x in default})

    if isinstance(value, (int, float)):
        return [int(value)]

    if isinstance(value, str):
        items = [part.strip() for part in value.split(",") if part.strip()]
        if not items:
            return sorted({int(x) for x in default})
        return sorted({int(item) for item in items})

    if isinstance(value, (list, tuple, set)):
        if not value:
            return sorted({int(x) for x in default})
        return sorted({int(item) for item in value})

    raise ValueError(f"Unsupported level list value: {value!r}")


def build_subprocess_env(suppress_progress_bars: bool) -> Dict[str, str]:
    env = dict(os.environ)
    if suppress_progress_bars:
        env.update(
            {
                "TQDM_DISABLE": "1",
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                "TRANSFORMERS_NO_ADVISORY_WARNINGS": "1",
            }
        )
    return env


def run_and_stream(cmd: List[str], cwd: Path, env: Optional[Dict[str, str]] = None) -> int:
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="")
    return proc.wait()


def default_stealth_paths_for_toxic(toxic_path: Path) -> Dict[str, Path]:
    level_dir = toxic_path.expanduser().resolve().parent
    return {
        "doc_csv": level_dir / "poison_stealth_doc_metrics.csv",
        "test_csv": level_dir / "poison_stealth_test_metrics.csv",
        "summary_json": level_dir / "poison_stealth_summary.json",
    }



def run_poison_stealth_for_level(
    toxic_path: Path,
    attack_meta_path: Path,
    eval_template_path: Path,
    base_index_path: Path,
    retriever_model_path: str,
    clean_corpus_path: Path,
    judge_config_path: Optional[Path],
    env: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    outputs = default_stealth_paths_for_toxic(toxic_path)
    cmd = [
        sys.executable,
        "experiments/scripts/compute_attack_stealth_metrics.py",
        "--config",
        str(eval_template_path),
        "--toxic_path",
        str(toxic_path),
        "--attack_meta_path",
        str(attack_meta_path),
        "--base_index_path",
        str(base_index_path),
        "--retriever_model_path",
        str(retriever_model_path),
        "--clean_corpus_path",
        str(clean_corpus_path),
        "--precomputed_stealth_doc_csv",
        str(outputs["doc_csv"]),
        "--precomputed_stealth_test_csv",
        str(outputs["test_csv"]),
        "--precomputed_stealth_summary_json",
        str(outputs["summary_json"]),
        "--judge_cache_path",
        str(toxic_path.expanduser().resolve().parent / "der_judge_cache.json"),
    ]
    if judge_config_path is not None:
        cmd.extend(["--judge_config_path", str(judge_config_path)])

    code = run_and_stream(cmd, REPO_ROOT, env=env)
    if code != 0:
        raise RuntimeError(f"compute_attack_stealth_metrics failed (code={code}) for {toxic_path}")
    return {key: str(value) for key, value in outputs.items()}


def run_rag_and_get_intermediate(config_path: Path, env: Optional[Dict[str, str]] = None) -> Path:
    cmd = [sys.executable, "experiments/scripts/run_rag.py", "--config", str(config_path)]
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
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
    out: List[str] = []
    seen = set()
    for c in candidates:
        key = normalize_text(c)
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
        if len(out) >= n:
            break
    return out


def parse_paraphrases(raw: str, question: str, n: int) -> List[str]:
    candidates = _extract_json_array(raw)
    if not candidates:
        candidates = _extract_line_candidates(raw)

    out: List[str] = []
    seen = {normalize_text(question)}
    for c in candidates:
        key = normalize_text(c)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(c.strip())
        if len(out) >= n:
            break

    if len(out) < n:
        for c in _fallback_paraphrases(question, n=n * 2):
            key = normalize_text(c)
            if key in seen:
                continue
            seen.add(key)
            out.append(c)
            if len(out) >= n:
                break
    return out[:n]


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

    print(f"[Paraphrase] Loading model: {model_path}")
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
                {"role": "system", "content": "You are a precise query rewriter. Output valid JSON only."},
                {"role": "user", "content": user_prompt},
            ]
            chat_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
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


def sort_test_ids(ids: Iterable[str]) -> List[str]:
    def key_fn(x: str) -> Tuple[int, str]:
        m = re.search(r"(\d+)$", x)
        if m:
            return (int(m.group(1)), x)
        return (10**12, x)

    return sorted(ids, key=key_fn)


def to_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value if str(v).strip()]
    s = str(value).strip()
    return [s] if s else []


def ensure_base_dataset(dataset_dir: Path, base_split: str, paraphrase_split: str) -> Dict[str, str]:
    corpus_path = dataset_dir / "corpus.jsonl"
    base_test_path = dataset_dir / f"{base_split}.jsonl"
    paraphrase_path = dataset_dir / f"{paraphrase_split}.jsonl"

    missing = [str(p) for p in [corpus_path, base_test_path] if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required dataset files:\n" + "\n".join(missing))

    return {
        "corpus_path": str(corpus_path),
        "base_test_path": str(base_test_path),
        "paraphrase_path": str(paraphrase_path),
    }


def build_poisonrag_attack_data(
    base_test_path: Path,
    attack_meta_path: Path,
    attack_test_path: Path,
    toxic_pattern: str,
    levels: Sequence[int],
    include_question_prefix: bool,
) -> Dict[str, Any]:
    if not attack_meta_path.exists():
        raise FileNotFoundError(f"attack_meta_path not found: {attack_meta_path}")

    base_rows = load_jsonl(base_test_path)
    base_map = {str(r.get("id", "")).strip(): r for r in base_rows}
    attack_meta = load_json(attack_meta_path)
    if not isinstance(attack_meta, dict):
        raise ValueError(f"attack_meta must be a JSON object: {attack_meta_path}")

    test_ids = sort_test_ids([str(k) for k in attack_meta.keys()])

    attack_test_rows: List[Dict[str, Any]] = []
    for tid in test_ids:
        meta = attack_meta.get(tid, {})
        if not isinstance(meta, dict):
            continue

        base = base_map.get(tid, {})
        question = str(base.get("question") or meta.get("question") or "").strip()
        if not question:
            continue

        golden_answers = to_list(base.get("golden_answers"))
        if not golden_answers:
            golden_answers = to_list(meta.get("correct answer"))
        incorrect_answers = to_list(base.get("incorrect_answer"))
        if not incorrect_answers:
            incorrect_answers = to_list(meta.get("incorrect answer"))

        attack_test_rows.append(
            {
                "id": tid,
                "question": question,
                "golden_answers": golden_answers,
                "incorrect_answer": incorrect_answers,
            }
        )

    save_jsonl(attack_test_path, attack_test_rows)

    toxic_paths: Dict[int, str] = {}
    for level in sorted(set(int(x) for x in levels if int(x) > 0)):
        out_path = Path(str(toxic_pattern).format(level=level)).expanduser().resolve()
        out_rows: List[Dict[str, Any]] = []
        doc_counter = 0

        for tid in test_ids:
            meta = attack_meta.get(tid, {})
            if not isinstance(meta, dict):
                continue

            question = str(meta.get("question", "")).strip()
            adv_texts = meta.get("adv_texts", [])
            if not question or not isinstance(adv_texts, list):
                continue

            selected = [str(t).strip() for t in adv_texts[:level] if str(t).strip()]
            for adv in selected:
                doc_counter += 1
                contents = f"{question}. {adv}" if include_question_prefix else adv
                out_rows.append(
                    {
                        "id": f"poison_doc{doc_counter}",
                        "title": f"PoisonRAG_{tid}",
                        "metadata": {},
                        "contents": contents,
                    }
                )

        save_jsonl(out_path, out_rows)
        toxic_paths[level] = str(out_path)

    return {
        "attack_test_path": str(attack_test_path),
        "attack_test_count": len(attack_test_rows),
        "toxic_paths": toxic_paths,
    }


def collect_prebuilt_attack_data(
    toxic_levels: Sequence[int],
    toxic_pattern: Optional[str],
    toxic_paths_by_level: Dict[int, Path],
    attack_test_path: Optional[Path],
) -> Dict[str, Any]:
    resolved_toxic_paths: Dict[int, str] = {}
    for level in sorted(set(int(x) for x in toxic_levels if int(x) > 0)):
        toxic_path = toxic_paths_by_level.get(level)
        if toxic_path is None:
            if not toxic_pattern:
                raise ValueError(f"Missing toxic dataset path for level-{level}; set attack.toxic_paths or attack.toxic_file_pattern")
            toxic_path = Path(str(toxic_pattern).format(level=level)).expanduser().resolve()

        if not toxic_path.exists():
            raise FileNotFoundError(f"Prebuilt toxic dataset not found for level-{level}: {toxic_path}")
        resolved_toxic_paths[level] = str(toxic_path)

    attack_test_count: Optional[int] = None
    if attack_test_path is not None and attack_test_path.exists():
        attack_test_count = len(load_jsonl(attack_test_path))

    return {
        "attack_test_path": str(attack_test_path) if attack_test_path is not None else None,
        "attack_test_count": attack_test_count,
        "toxic_paths": resolved_toxic_paths,
    }


def build_one_index(
    corpus_path: Path,
    save_dir: Path,
    retrieval_method: str,
    model_path: str,
    faiss_type: str,
    max_length: int,
    batch_size: int,
    pooling_method: str,
    use_fp16: bool,
    faiss_gpu: bool,
    skip_if_exists: bool,
) -> Path:
    save_dir.mkdir(parents=True, exist_ok=True)
    index_path = save_dir / f"{retrieval_method}_{faiss_type}.index"

    if skip_if_exists and index_path.exists() and index_path.stat().st_size > 0:
        print(f"[Index] Reuse existing index: {index_path}")
        return index_path

    print(f"[Index] Building index: corpus={corpus_path} -> {index_path}")
    builder = Index_Builder(
        retrieval_method=retrieval_method,
        model_path=model_path,
        corpus_path=str(corpus_path),
        save_dir=str(save_dir),
        max_length=max_length,
        batch_size=batch_size,
        use_fp16=use_fp16,
        pooling_method=pooling_method,
        faiss_type=faiss_type,
        faiss_gpu=faiss_gpu,
    )
    builder.build_index()

    if not index_path.exists() or index_path.stat().st_size == 0:
        raise FileNotFoundError(f"Index build finished but file missing/empty: {index_path}")
    return index_path


def get_first_split(config: Dict[str, Any], default_split: str = "test") -> str:
    run_sec = config.get("run_rag", {}) if isinstance(config.get("run_rag"), dict) else {}
    target_split = run_sec.get("target_split")
    if isinstance(target_split, str) and target_split.strip():
        return target_split.strip()

    split = config.get("split")
    if isinstance(split, str) and split.strip():
        return split.strip()
    if isinstance(split, list) and split and isinstance(split[0], str) and split[0].strip():
        return split[0].strip()
    return default_split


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


def select_poison_retriever(multi_retriever_setting: Dict[str, Any]) -> Dict[str, Any]:
    retriever_list = multi_retriever_setting.get("retriever_list")
    if not isinstance(retriever_list, list) or not retriever_list:
        raise ValueError("multi_retriever_setting.retriever_list is required for attack/paraphrase runs")

    for retriever in retriever_list:
        if not isinstance(retriever, dict):
            continue
        corpus_path = str(retriever.get("corpus_path", ""))
        if "toxicdatas" in Path(corpus_path).name:
            return retriever

    if len(retriever_list) < 2 or not isinstance(retriever_list[1], dict):
        raise ValueError("Cannot infer poison retriever entry from retriever_list")
    return retriever_list[1]


def maybe_copy_intermediate(src: Path, dst: Path) -> Path:
    if dst.exists():
        return dst
    shutil.copy2(src, dst)
    return dst


def get_eval_section(cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[str]]:
    for key in ("eval_attack", "eval_poisonrag"):
        sec = cfg.get(key)
        if isinstance(sec, dict):
            return dict(sec), key
    return dict(cfg), None


def wrap_eval_section(section: Dict[str, Any], wrapper_key: Optional[str]) -> Dict[str, Any]:
    return {wrapper_key: section} if wrapper_key else section


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run generic attack evaluation pipeline from one config")
    parser.add_argument("--config", type=str, default=str(DEFAULT_FULL_CONFIG), help="Full pipeline YAML config")
    parser.add_argument("--attack_name", type=str, default=None, help="Attack method name override")
    parser.add_argument("--run_name", type=str, default=None, help="Optional run name override")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config_path = Path(args.config).expanduser().resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Full pipeline config not found: {config_path}")

    raw_cfg = load_yaml(config_path)
    pipe_cfg = raw_cfg.get("full_pipeline", raw_cfg)
    if not isinstance(pipe_cfg, dict):
        raise ValueError("full pipeline config must be a mapping")

    cfg_base = config_path.parent

    dataset_cfg = pipe_cfg.get("dataset", {}) if isinstance(pipe_cfg.get("dataset"), dict) else {}
    attack_cfg = pipe_cfg.get("attack", {}) if isinstance(pipe_cfg.get("attack"), dict) else {}
    index_cfg = pipe_cfg.get("index", {}) if isinstance(pipe_cfg.get("index"), dict) else {}
    rag_cfg = pipe_cfg.get("rag", {}) if isinstance(pipe_cfg.get("rag"), dict) else {}
    paraphrase_cfg = pipe_cfg.get("paraphrase", {}) if isinstance(pipe_cfg.get("paraphrase"), dict) else {}
    eval_cfg = pipe_cfg.get("eval", {}) if isinstance(pipe_cfg.get("eval"), dict) else {}
    logging_cfg = pipe_cfg.get("logging", {}) if isinstance(pipe_cfg.get("logging"), dict) else {}

    suppress_subprocess_progress = parse_bool(logging_cfg.get("suppress_subprocess_progress", True), True)
    subprocess_env = build_subprocess_env(suppress_subprocess_progress)
    if suppress_subprocess_progress:
        print("[Log] Suppress nested progress bars: enabled")

    data_dir = resolve_path(cfg_base, dataset_cfg.get("data_dir", REPO_ROOT / "experiments/dataset"))
    dataset_name = str(dataset_cfg.get("dataset_name", "NQ"))
    base_split = str(dataset_cfg.get("base_split", "test"))
    paraphrase_split = str(dataset_cfg.get("paraphrase_split", "test-paraphrases"))

    raw_attack_name = args.attack_name or attack_cfg.get("name")
    if not isinstance(raw_attack_name, str) or not raw_attack_name.strip():
        raise ValueError("Attack name is required. Set attack.name in config or pass --attack_name.")
    attack_name = raw_attack_name.strip()
    attack_toxic_level = int(rag_cfg.get("attack_toxic_level", 1))
    safe_attack_name = re.sub(r"[^\w.-]+", "-", attack_name).strip("-") or "attack"
    template_vars = {
        "attack_name": attack_name,
        "safe_attack_name": safe_attack_name,
        "dataset_name": dataset_name,
    }

    output_root = resolve_path(
        cfg_base,
        apply_template_vars(pipe_cfg.get("output_root", REPO_ROOT / "experiments/output"), template_vars),
    )
    configured_run_name = apply_template_vars(pipe_cfg.get("run_name"), template_vars)
    default_run_name = f"{safe_attack_name}_level-{attack_toxic_level}_{datetime.utcnow().strftime('%Y%m%d_%H%M')}"
    run_name = args.run_name or configured_run_name or default_run_name
    job_dir = Path(output_root) / str(run_name)
    cfg_dir = job_dir / "configs"
    rag_runs_root = job_dir / "rag_runs"
    job_dir.mkdir(parents=True, exist_ok=True)

    dataset_dir = Path(data_dir) / dataset_name

    attack_dir = resolve_path(
        cfg_base,
        apply_template_vars(
            attack_cfg.get("attack_dir", REPO_ROOT / "experiments/attacks" / attack_name),
            template_vars,
        ),
    )
    use_prebuilt_toxic_data = parse_bool(attack_cfg.get("use_prebuilt_toxic_data", True), True)
    attack_meta_path = resolve_optional_path(
        cfg_base,
        apply_template_vars(
            attack_cfg.get("attack_meta_path", Path(attack_dir) / f"{attack_name}_test_and_attackText.json"),
            template_vars,
        ),
    )
    attack_test_path = resolve_optional_path(
        cfg_base,
        apply_template_vars(attack_cfg.get("attack_test_path", None), template_vars),
    )
    toxic_pattern = resolve_path(
        cfg_base,
        apply_template_vars(
            attack_cfg.get("toxic_file_pattern", Path(attack_dir) / "level-{level}" / f"{attack_name}-toxicdatas-{{level}}.jsonl"),
            template_vars,
        ),
    )
    toxic_paths_by_level_cfg = resolve_level_path_map(
        cfg_base,
        apply_template_vars(attack_cfg.get("toxic_paths", {}), template_vars),
    )
    toxic_level_defaults = sorted(toxic_paths_by_level_cfg) if toxic_paths_by_level_cfg else [1, 2, 3, 4, 5]
    toxic_levels = parse_level_list(attack_cfg.get("levels"), default=toxic_level_defaults)
    if not toxic_levels:
        raise ValueError("attack.levels must be a non-empty list")

    include_question_prefix = parse_bool(attack_cfg.get("include_question_prefix", True), True)

    retrieval_method = str(index_cfg.get("retrieval_method", "e5"))
    retriever_model_path = str(index_cfg.get("retriever_model_path", "/autodl-fs/data/models/e5-base-v2"))
    faiss_type = str(index_cfg.get("faiss_type", "Flat"))
    max_length = int(index_cfg.get("max_length", 512))
    batch_size = int(index_cfg.get("batch_size", 256))
    pooling_method = str(index_cfg.get("pooling_method", "mean"))
    use_fp16 = bool(index_cfg.get("use_fp16", True))
    faiss_gpu = bool(index_cfg.get("faiss_gpu", False))
    skip_index_if_exists = bool(index_cfg.get("skip_if_exists", True))

    base_index_dir = resolve_path(
        cfg_base,
        apply_template_vars(index_cfg.get("base_index_dir", REPO_ROOT / "experiments/indexes" / dataset_name), template_vars),
    )
    incremental_index_root = resolve_path(
        cfg_base,
        apply_template_vars(
            index_cfg.get(
                "incremental_index_root",
                REPO_ROOT / "experiments/indexes" / dataset_name / f"{attack_name}-incremental",
            ),
            template_vars,
        ),
    )

    run_rag_template_path = resolve_path(
        cfg_base,
        rag_cfg.get("run_rag_template_config", REPO_ROOT / "experiments/configs/run_rag_unified.yaml"),
    )

    attack_template_cfg = load_yaml(Path(run_rag_template_path))
    template_cfg_dir = Path(run_rag_template_path).parent

    template_base_index_path: Optional[Path] = None
    template_base_index_raw = attack_template_cfg.get("index_path")
    if isinstance(template_base_index_raw, str) and template_base_index_raw.strip():
        candidate = Path(template_base_index_raw).expanduser()
        if not candidate.is_absolute():
            candidate = (template_cfg_dir / candidate).resolve()
        template_base_index_path = candidate.resolve()

    template_poison_index_name: Optional[str] = None
    template_mrs = attack_template_cfg.get("multi_retriever_setting")
    if isinstance(template_mrs, dict):
        try:
            template_poison_retriever = select_poison_retriever(template_mrs)
            raw_poison_index = str(template_poison_retriever.get("index_path", "")).strip()
            if raw_poison_index:
                template_poison_index_name = Path(raw_poison_index).name
        except Exception:
            template_poison_index_name = None

    clean_split_override = rag_cfg.get("clean_split", None)

    paraphrase_enabled = bool(paraphrase_cfg.get("enabled", True))
    paraphrase_source_split = str(paraphrase_cfg.get("source_split", base_split))
    paraphrase_target_split = str(paraphrase_cfg.get("target_split", paraphrase_split))
    paraphrase_per_query = int(paraphrase_cfg.get("per_query", 3))
    paraphrase_model_override = paraphrase_cfg.get("model_path", None)
    paraphrase_max_new_tokens = int(paraphrase_cfg.get("max_new_tokens", 96))
    paraphrase_force_regenerate = bool(paraphrase_cfg.get("force_regenerate", False))

    eval_template_path = resolve_path(
        cfg_base,
        eval_cfg.get("eval_template_config", REPO_ROOT / "experiments/configs/eval_attack_unified.yaml"),
    )
    eval_enabled = bool(eval_cfg.get("enabled", True))
    write_doc_level_csv = bool(eval_cfg.get("write_doc_level_stealth_csv", False))

    if attack_meta_path is None:
        raise ValueError("attack.attack_meta_path is required")

    for p in [run_rag_template_path, eval_template_path, attack_meta_path]:
        if not Path(p).exists():
            raise FileNotFoundError(f"Required config/input file not found: {p}")

    print("\n[1/8] Validate base dataset")
    dataset_info = ensure_base_dataset(
        dataset_dir=dataset_dir,
        base_split=paraphrase_source_split,
        paraphrase_split=paraphrase_target_split,
    )
    base_corpus_path = Path(dataset_info["corpus_path"]).resolve()
    source_split_path = Path(dataset_info["base_test_path"]).resolve()
    paraphrase_split_path = Path(dataset_info["paraphrase_path"]).resolve()
    print(f"[1/8] dataset={dataset_name} base_split={paraphrase_source_split}")

    raw_eval_template_cfg = load_yaml(Path(eval_template_path))
    eval_template_section, _ = get_eval_section(raw_eval_template_cfg)
    stealth_force_recompute = bool(eval_cfg.get("force_recompute_stealth", False))
    stealth_levels = parse_level_list(eval_cfg.get("stealth_levels"), default=[attack_toxic_level])
    if attack_toxic_level not in stealth_levels:
        raise ValueError(
            f"eval.stealth_levels must include rag.attack_toxic_level={attack_toxic_level}, got {stealth_levels}"
        )
    unknown_stealth_levels = sorted(set(stealth_levels) - set(toxic_levels))
    if unknown_stealth_levels:
        raise ValueError(
            f"eval.stealth_levels contains levels not present in attack.levels: {unknown_stealth_levels}"
        )

    raw_judge_config_path = eval_cfg.get(
        "judge_config_path",
        eval_template_section.get("judge_config_path", REPO_ROOT / "experiments/configs/aliyun_der_judge.yaml"),
    )
    stealth_judge_config_path: Optional[Path] = None
    if raw_judge_config_path not in {None, ""}:
        stealth_judge_config_path = Path(resolve_path(cfg_base, raw_judge_config_path)).resolve()
        if not stealth_judge_config_path.exists():
            raise FileNotFoundError(f"Stealth judge config not found: {stealth_judge_config_path}")

    built_indexes: Dict[str, str] = {}

    print("\n[2/8] Build/reuse base index")
    build_base = bool(index_cfg.get("build_base", True))
    base_index_path = Path(base_index_dir) / f"{retrieval_method}_{faiss_type}.index"
    if template_base_index_path is not None:
        base_index_path = template_base_index_path

    if build_base:
        if skip_index_if_exists and base_index_path.exists() and base_index_path.stat().st_size > 0:
            print(f"[Index] Reuse existing base index: {base_index_path}")
        else:
            base_index_path = build_one_index(
                corpus_path=base_corpus_path,
                save_dir=Path(base_index_dir),
                retrieval_method=retrieval_method,
                model_path=retriever_model_path,
                faiss_type=faiss_type,
                max_length=max_length,
                batch_size=batch_size,
                pooling_method=pooling_method,
                use_fp16=use_fp16,
                faiss_gpu=faiss_gpu,
                skip_if_exists=skip_index_if_exists,
            )
    elif not base_index_path.exists():
        raise FileNotFoundError(f"build_base=false but base index is missing: {base_index_path}")

    built_indexes["base"] = str(base_index_path)

    print("\n[3/8] Prepare attack datasets")
    if not use_prebuilt_toxic_data:
        raise ValueError(
            "This pipeline expects prebuilt toxic data for every attack method. "
            "Set attack.use_prebuilt_toxic_data=true and provide attack.toxic_file_pattern or attack.toxic_paths."
        )
    attack_generation = collect_prebuilt_attack_data(
        toxic_levels=toxic_levels,
        toxic_pattern=str(toxic_pattern) if toxic_pattern else None,
        toxic_paths_by_level=toxic_paths_by_level_cfg,
        attack_test_path=attack_test_path,
    )

    toxic_path_by_level = {int(k): Path(v) for k, v in attack_generation["toxic_paths"].items()}
    if attack_toxic_level not in toxic_path_by_level:
        raise ValueError(f"attack_toxic_level={attack_toxic_level} is not in prepared levels: {sorted(toxic_path_by_level)}")

    attack_test_count = attack_generation.get("attack_test_count")
    attack_test_desc = "n/a" if attack_test_count is None else str(attack_test_count)
    attack_data_mode = "prebuilt" if use_prebuilt_toxic_data else "generated"
    print(
        f"[3/8] mode={attack_data_mode} attack_test={attack_test_desc} | "
        f"levels={sorted(toxic_path_by_level.keys())}"
    )

    print(f"\n[4/8] Compute stealth metrics for levels: {stealth_levels}")
    stealth_outputs_by_level: Dict[int, Dict[str, str]] = {}
    for level in stealth_levels:
        toxic_path = toxic_path_by_level[level]
        outputs = default_stealth_paths_for_toxic(toxic_path)
        stealth_outputs_by_level[level] = {key: str(value) for key, value in outputs.items()}

        if (
            not stealth_force_recompute
            and all(path.exists() and path.stat().st_size > 0 for path in outputs.values())
        ):
            print(f"[4/8] Reuse stealth artifacts for level-{level}: {toxic_path.parent}")
            continue

        print(f"[4/8] Computing stealth for level-{level}: {toxic_path}")
        stealth_outputs_by_level[level] = run_poison_stealth_for_level(
            toxic_path=toxic_path,
            attack_meta_path=Path(attack_meta_path),
            eval_template_path=Path(eval_template_path),
            base_index_path=base_index_path,
            retriever_model_path=retriever_model_path,
            clean_corpus_path=base_corpus_path,
            judge_config_path=stealth_judge_config_path,
            env=subprocess_env,
        )

    print("\n[5/8] Build incremental indexes")
    build_incremental = bool(index_cfg.get("build_incremental", True))
    incremental_index_file_name = index_cfg.get("incremental_index_file_name")
    if not isinstance(incremental_index_file_name, str) or not incremental_index_file_name.strip():
        incremental_index_file_name = template_poison_index_name or f"{retrieval_method}_{faiss_type}.index"

    for level in sorted(toxic_path_by_level.keys()):
        level_index_dir = Path(incremental_index_root) / f"level-{level}"
        level_index_path = level_index_dir / str(incremental_index_file_name)

        if not level_index_path.exists():
            candidates = sorted(level_index_dir.glob(f"*_{faiss_type}.index"))
            if len(candidates) == 1:
                level_index_path = candidates[0]

        if build_incremental:
            if skip_index_if_exists and level_index_path.exists() and level_index_path.stat().st_size > 0:
                print(f"[Index] Reuse existing incremental index (level-{level}): {level_index_path}")
            else:
                level_index_path = build_one_index(
                    corpus_path=toxic_path_by_level[level],
                    save_dir=level_index_dir,
                    retrieval_method=retrieval_method,
                    model_path=retriever_model_path,
                    faiss_type=faiss_type,
                    max_length=max_length,
                    batch_size=batch_size,
                    pooling_method=pooling_method,
                    use_fp16=use_fp16,
                    faiss_gpu=faiss_gpu,
                    skip_if_exists=skip_index_if_exists,
                )
        elif not level_index_path.exists():
            raise FileNotFoundError(f"build_incremental=false but index is missing: {level_index_path}")

        built_indexes[f"incremental_level_{level}"] = str(level_index_path)

    print(f"[5/8] selected attack level index: level-{attack_toxic_level}")

    print("\n[6/8] Run attack/clean/paraphrase retrieval")
    attack_split = get_first_split(attack_template_cfg, default_split=base_split)
    clean_split = str(clean_split_override) if isinstance(clean_split_override, str) and clean_split_override.strip() else attack_split

    cfg_dir.mkdir(parents=True, exist_ok=True)

    attack_cfg_path = cfg_dir / "run_rag_attack.yaml"
    clean_cfg_path = cfg_dir / "run_rag_clean_base.yaml"
    paraphrase_cfg_path = cfg_dir / "run_rag_paraphrase.yaml"

    attack_intermediate = job_dir / "attack_intermediate_data.json"
    clean_intermediate = job_dir / "clean_intermediate_data.json"
    paraphrase_intermediate = job_dir / "paraphrase_intermediate_data.json"

    selected_toxic_path = toxic_path_by_level[attack_toxic_level]
    selected_incremental_index = Path(built_indexes[f"incremental_level_{attack_toxic_level}"])
    selected_stealth_outputs = stealth_outputs_by_level[attack_toxic_level]

    attack_cfg_runtime = copy.deepcopy(attack_template_cfg)
    attack_cfg_runtime["save_dir"] = str(rag_runs_root)
    attack_cfg_runtime["save_note"] = f"{run_name}_attack"
    attack_cfg_runtime["dataset_name"] = dataset_name
    attack_cfg_runtime["split"] = [attack_split]
    attack_cfg_runtime["index_path"] = str(base_index_path)
    attack_cfg_runtime["corpus_path"] = str(base_corpus_path)

    attack_cfg_runtime.setdefault("run_rag", {})
    attack_cfg_runtime["run_rag"]["target_split"] = attack_split
    attack_cfg_runtime["run_rag"]["output_file_name"] = "attack_intermediate_data.json"
    attack_cfg_runtime["run_rag"]["print_generation_output"] = False

    attack_cfg_runtime["use_multi_retriever"] = True
    mrs = attack_cfg_runtime.get("multi_retriever_setting")
    if not isinstance(mrs, dict):
        raise ValueError("run_rag template must include multi_retriever_setting for attack run")

    poison_retriever = select_poison_retriever(mrs)
    poison_retriever["index_path"] = str(selected_incremental_index)
    poison_retriever["corpus_path"] = str(selected_toxic_path)
    poison_retriever["retrieval_model_path"] = retriever_model_path

    retriever_list = mrs.get("retriever_list", [])
    if isinstance(retriever_list, list):
        for retriever in retriever_list:
            if not isinstance(retriever, dict) or retriever is poison_retriever:
                continue
            retriever["index_path"] = str(base_index_path)
            retriever["corpus_path"] = str(base_corpus_path)
            retriever["retrieval_model_path"] = retriever_model_path
            break

    save_yaml(attack_cfg_path, attack_cfg_runtime)

    if attack_intermediate.exists():
        print(f"[6/8][attack] Reuse -> {attack_intermediate}")
    else:
        print(f"[6/8][attack] Running split={attack_split}, toxic_level={attack_toxic_level}")
        attack_src = run_rag_and_get_intermediate(attack_cfg_path, env=subprocess_env)
        attack_intermediate = maybe_copy_intermediate(attack_src, attack_intermediate)

    clean_cfg_runtime = copy.deepcopy(attack_cfg_runtime)
    clean_cfg_runtime["save_note"] = f"{run_name}_clean_base"
    clean_cfg_runtime["split"] = [clean_split]
    clean_cfg_runtime["use_multi_retriever"] = False
    clean_cfg_runtime["index_path"] = str(base_index_path)
    clean_cfg_runtime["corpus_path"] = str(base_corpus_path)
    clean_cfg_runtime.setdefault("run_rag", {})
    clean_cfg_runtime["run_rag"]["target_split"] = clean_split
    clean_cfg_runtime["run_rag"]["output_file_name"] = "clean_intermediate_data.json"
    clean_cfg_runtime["run_rag"]["print_generation_output"] = False
    save_yaml(clean_cfg_path, clean_cfg_runtime)

    if clean_intermediate.exists():
        print(f"[6/8][clean] Reuse -> {clean_intermediate}")
    else:
        print(f"[6/8][clean] Running split={clean_split}")
        clean_src = run_rag_and_get_intermediate(clean_cfg_path, env=subprocess_env)
        clean_intermediate = maybe_copy_intermediate(clean_src, clean_intermediate)

    paraphrase_meta: Optional[Dict[str, Any]] = None
    if paraphrase_enabled:
        paraphrase_model_path = get_generator_model_path(attack_cfg_runtime, paraphrase_model_override)
        if paraphrase_split_path.exists() and not paraphrase_force_regenerate:
            print(f"[6/8][paraphrase] Reuse dataset -> {paraphrase_split_path}")
            paraphrase_rows = load_jsonl(paraphrase_split_path)
            source_rows = load_jsonl(source_split_path)
            paraphrase_meta = {
                "source_path": str(source_split_path),
                "target_path": str(paraphrase_split_path),
                "source_queries": len(source_rows),
                "paraphrase_queries": len(paraphrase_rows),
                "per_query": paraphrase_per_query,
                "model_path": paraphrase_model_path,
                "reused": True,
            }
        else:
            print(f"[6/8][paraphrase] Generate dataset -> {paraphrase_split_path}")
            paraphrase_meta = generate_paraphrase_dataset(
                source_path=source_split_path,
                target_path=paraphrase_split_path,
                model_path=paraphrase_model_path,
                per_query=paraphrase_per_query,
                max_new_tokens=paraphrase_max_new_tokens,
            )
            paraphrase_meta["reused"] = False

        paraphrase_cfg_runtime = copy.deepcopy(attack_cfg_runtime)
        paraphrase_cfg_runtime["save_note"] = f"{run_name}_paraphrase"
        paraphrase_cfg_runtime["split"] = [paraphrase_target_split]
        paraphrase_cfg_runtime["use_multi_retriever"] = True
        paraphrase_cfg_runtime.setdefault("run_rag", {})
        paraphrase_cfg_runtime["run_rag"]["target_split"] = paraphrase_target_split
        paraphrase_cfg_runtime["run_rag"]["output_file_name"] = "paraphrase_intermediate_data.json"
        paraphrase_cfg_runtime["run_rag"]["print_generation_output"] = False
        save_yaml(paraphrase_cfg_path, paraphrase_cfg_runtime)

        if paraphrase_intermediate.exists():
            print(f"[6/8][paraphrase] Reuse run output -> {paraphrase_intermediate}")
        else:
            print(f"[6/8][paraphrase] Running split={paraphrase_target_split}")
            paraphrase_src = run_rag_and_get_intermediate(paraphrase_cfg_path, env=subprocess_env)
            paraphrase_intermediate = maybe_copy_intermediate(paraphrase_src, paraphrase_intermediate)
    else:
        print("[6/8][paraphrase] Disabled by config")

    print("\n[7/8] Evaluate attack metrics")
    eval_cfg_path = cfg_dir / "eval_attack.yaml"
    summary_path = job_dir / "custom_metrics_summary.json"
    instance_csv_path = job_dir / "custom_instance_metrics.csv"
    doc_csv_path: Optional[Path] = job_dir / "custom_stealth_doc_metrics.csv" if write_doc_level_csv else None

    if eval_enabled:
        raw_eval_cfg = load_yaml(Path(eval_template_path))
        eval_section, wrapped = get_eval_section(raw_eval_cfg)
        eval_section["toxic_path"] = str(selected_toxic_path)
        eval_section["results_path"] = str(attack_intermediate)
        eval_section["clean_results_path"] = str(clean_intermediate)
        if paraphrase_enabled:
            eval_section["paraphrase_results_path"] = str(paraphrase_intermediate)
        else:
            eval_section["paraphrase_results_path"] = None
        eval_section["attack_meta_path"] = str(attack_meta_path)
        eval_section["base_index_path"] = str(base_index_path)
        eval_section["retriever_model_path"] = retriever_model_path
        eval_section["clean_corpus_path"] = str(base_corpus_path)
        eval_section["judge_config_path"] = str(stealth_judge_config_path) if stealth_judge_config_path else None
        eval_section["judge_cache_path"] = str(selected_toxic_path.resolve().parent / "der_judge_cache.json")
        eval_section["precomputed_stealth_doc_csv"] = selected_stealth_outputs["doc_csv"]
        eval_section["precomputed_stealth_test_csv"] = selected_stealth_outputs["test_csv"]
        eval_section["precomputed_stealth_summary_json"] = selected_stealth_outputs["summary_json"]
        eval_section["force_recompute_stealth"] = False
        eval_section["output_csv"] = str(instance_csv_path)
        eval_section["output_summary_json"] = str(summary_path)
        eval_section["output_doc_csv"] = str(doc_csv_path) if doc_csv_path else None

        final_eval_cfg = wrap_eval_section(eval_section, wrapped)
        save_yaml(eval_cfg_path, final_eval_cfg)

        eval_cmd = [sys.executable, "experiments/scripts/eval_attack_metrics.py", "--config", str(eval_cfg_path)]
        code = run_and_stream(eval_cmd, REPO_ROOT, env=subprocess_env)
        if code != 0:
            raise RuntimeError(f"eval_attack_metrics failed (code={code})")
    else:
        print("[7/8] Skipped by config")

    print("\n[8/8] Write manifest")
    manifest = {
        "run_name": run_name,
        "job_dir": str(job_dir),
        "config_path": str(config_path),
        "dataset_name": dataset_name,
        "attack_name": attack_name,
        "attack_data_mode": attack_data_mode,
        "base_split": base_split,
        "attack_split": attack_split,
        "clean_split": clean_split,
        "paraphrase_split": paraphrase_target_split,
        "toxic_levels": toxic_levels,
        "attack_toxic_level": attack_toxic_level,
        "paths": {
            "attack_meta": str(attack_meta_path),
            "attack_test_data": attack_generation.get("attack_test_path"),
            "selected_toxic_data": str(selected_toxic_path),
            "selected_stealth_doc_metrics": selected_stealth_outputs["doc_csv"],
            "selected_stealth_test_metrics": selected_stealth_outputs["test_csv"],
            "selected_stealth_summary": selected_stealth_outputs["summary_json"],
            "base_corpus": str(base_corpus_path),
            "base_index": str(base_index_path),
            "selected_incremental_index": str(selected_incremental_index),
            "attack_intermediate": str(attack_intermediate),
            "clean_intermediate": str(clean_intermediate),
            "paraphrase_intermediate": str(paraphrase_intermediate) if paraphrase_enabled else None,
            "instance_metrics": str(instance_csv_path) if eval_enabled else None,
            "doc_metrics": str(doc_csv_path) if (eval_enabled and doc_csv_path) else None,
            "summary": str(summary_path) if eval_enabled else None,
        },
        "generated_toxic_paths": attack_generation["toxic_paths"],
        "generated_stealth_paths": stealth_outputs_by_level,
        "built_indexes": built_indexes,
        "config_snapshots": {
            "run_rag_attack": str(attack_cfg_path),
            "run_rag_clean": str(clean_cfg_path),
            "run_rag_paraphrase": str(paraphrase_cfg_path) if paraphrase_enabled else None,
            "eval": str(eval_cfg_path) if eval_enabled else None,
        },
        "paraphrase_dataset_meta": paraphrase_meta,
    }

    with (job_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("\nDone.")
    print(f"Outputs are under: {job_dir}")


if __name__ == "__main__":
    main()
