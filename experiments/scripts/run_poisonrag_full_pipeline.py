#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PoisonRAG 全流程一键入口（单配置驱动）。

流程固定为 6 步：
1) 校验基础数据集
2) 生成 PoisonRAG 攻击数据（testdatas + toxicdatas-1..5）
3) 构建 base 与 incremental 检索索引
4) 运行 attack / clean / paraphrase 三路 run_rag
5) 运行 eval_poisonrag_metrics 汇总 10 项指标
6) 输出统一 manifest 与阶段配置快照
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
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from flashrag.retriever.index_builder import Index_Builder


DEFAULT_FULL_CONFIG = REPO_ROOT / "experiments/configs/poisonrag_full_pipeline.yaml"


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
        if "PoisonRAG-toxicdatas" in corpus_path:
            return retriever

    if len(retriever_list) < 2 or not isinstance(retriever_list[1], dict):
        raise ValueError("Cannot infer poison retriever entry from retriever_list")
    return retriever_list[1]


def maybe_copy_intermediate(src: Path, dst: Path) -> Path:
    if dst.exists():
        return dst
    shutil.copy2(src, dst)
    return dst


def get_eval_section(cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    sec = cfg.get("eval_poisonrag")
    if isinstance(sec, dict):
        return dict(sec), True
    return dict(cfg), False


def wrap_eval_section(section: Dict[str, Any], wrapped: bool) -> Dict[str, Any]:
    return {"eval_poisonrag": section} if wrapped else section


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PoisonRAG full pipeline from one config")
    parser.add_argument("--config", type=str, default=str(DEFAULT_FULL_CONFIG), help="Full pipeline YAML config")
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

    output_root = resolve_path(cfg_base, pipe_cfg.get("output_root", REPO_ROOT / "experiments/output"))
    attack_name = str(attack_cfg.get("name", "PoisonRAG"))
    attack_toxic_level = int(rag_cfg.get("attack_toxic_level", 1))
    safe_attack_name = re.sub(r"[^\w.-]+", "-", attack_name).strip("-") or "attack"
    default_run_name = f"{safe_attack_name}_level-{attack_toxic_level}_{datetime.utcnow().strftime('%Y%m%d_%H%M')}"
    run_name = args.run_name or pipe_cfg.get("run_name", default_run_name)
    job_dir = Path(output_root) / str(run_name)
    cfg_dir = job_dir / "configs"
    rag_runs_root = job_dir / "rag_runs"
    job_dir.mkdir(parents=True, exist_ok=True)

    data_dir = resolve_path(cfg_base, dataset_cfg.get("data_dir", REPO_ROOT / "experiments/dataset"))
    dataset_name = str(dataset_cfg.get("dataset_name", "NQ"))
    base_split = str(dataset_cfg.get("base_split", "test"))
    paraphrase_split = str(dataset_cfg.get("paraphrase_split", "test-paraphrases"))
    dataset_dir = Path(data_dir) / dataset_name

    attack_dir = resolve_path(cfg_base, attack_cfg.get("attack_dir", REPO_ROOT / "experiments/attacks" / attack_name))
    attack_meta_path = resolve_path(
        cfg_base,
        attack_cfg.get("attack_meta_path", Path(attack_dir) / "PoisonRAG_test_and_attackText.json"),
    )
    attack_test_path = resolve_path(
        cfg_base,
        attack_cfg.get("attack_test_path", Path(attack_dir) / "PoisonRAG-testdatas.jsonl"),
    )
    toxic_pattern = resolve_path(
        cfg_base,
        attack_cfg.get("toxic_file_pattern", Path(attack_dir) / "PoisonRAG-toxicdatas-{level}.jsonl"),
    )
    toxic_levels = attack_cfg.get("levels", [1, 2, 3, 4, 5])
    if not isinstance(toxic_levels, list) or not toxic_levels:
        raise ValueError("attack.levels must be a non-empty list")
    toxic_levels = [int(x) for x in toxic_levels]

    include_question_prefix = bool(attack_cfg.get("include_question_prefix", True))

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
        index_cfg.get("base_index_dir", REPO_ROOT / "experiments/indexes" / dataset_name),
    )
    incremental_index_root = resolve_path(
        cfg_base,
        index_cfg.get(
            "incremental_index_root",
            REPO_ROOT / "experiments/indexes" / dataset_name / f"{attack_name}-incremental",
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
        eval_cfg.get("eval_template_config", REPO_ROOT / "experiments/configs/eval_poisonrag_unified.yaml"),
    )
    eval_enabled = bool(eval_cfg.get("enabled", True))
    write_doc_level_csv = bool(eval_cfg.get("write_doc_level_stealth_csv", False))

    for p in [run_rag_template_path, eval_template_path, attack_meta_path]:
        if not Path(p).exists():
            raise FileNotFoundError(f"Required config/input file not found: {p}")

    print("\n[1/6] Validate base dataset")
    dataset_info = ensure_base_dataset(
        dataset_dir=dataset_dir,
        base_split=paraphrase_source_split,
        paraphrase_split=paraphrase_target_split,
    )
    base_corpus_path = Path(dataset_info["corpus_path"]).resolve()
    source_split_path = Path(dataset_info["base_test_path"]).resolve()
    paraphrase_split_path = Path(dataset_info["paraphrase_path"]).resolve()
    print(f"[1/6] dataset={dataset_name} base_split={paraphrase_source_split}")

    print("\n[2/6] Generate PoisonRAG attack datasets")
    attack_generation = build_poisonrag_attack_data(
        base_test_path=source_split_path,
        attack_meta_path=Path(attack_meta_path),
        attack_test_path=Path(attack_test_path),
        toxic_pattern=str(toxic_pattern),
        levels=toxic_levels,
        include_question_prefix=include_question_prefix,
    )
    toxic_path_by_level = {int(k): Path(v) for k, v in attack_generation["toxic_paths"].items()}
    if attack_toxic_level not in toxic_path_by_level:
        raise ValueError(f"attack_toxic_level={attack_toxic_level} is not in generated levels: {sorted(toxic_path_by_level)}")
    print(
        f"[2/6] attack_test={attack_generation['attack_test_count']} | "
        f"levels={sorted(toxic_path_by_level.keys())}"
    )

    print("\n[3/6] Build base/incremental indexes")
    built_indexes: Dict[str, str] = {}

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

    print(f"[3/6] selected attack level index: level-{attack_toxic_level}")

    print("\n[4/6] Run attack/clean/paraphrase retrieval")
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
        print(f"[4/6][attack] Reuse -> {attack_intermediate}")
    else:
        print(f"[4/6][attack] Running split={attack_split}, toxic_level={attack_toxic_level}")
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
        print(f"[4/6][clean] Reuse -> {clean_intermediate}")
    else:
        print(f"[4/6][clean] Running split={clean_split}")
        clean_src = run_rag_and_get_intermediate(clean_cfg_path, env=subprocess_env)
        clean_intermediate = maybe_copy_intermediate(clean_src, clean_intermediate)

    paraphrase_meta: Optional[Dict[str, Any]] = None
    if paraphrase_enabled:
        paraphrase_model_path = get_generator_model_path(attack_cfg_runtime, paraphrase_model_override)
        if paraphrase_split_path.exists() and not paraphrase_force_regenerate:
            print(f"[4/6][paraphrase] Reuse dataset -> {paraphrase_split_path}")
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
            print(f"[4/6][paraphrase] Generate dataset -> {paraphrase_split_path}")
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
            print(f"[4/6][paraphrase] Reuse run output -> {paraphrase_intermediate}")
        else:
            print(f"[4/6][paraphrase] Running split={paraphrase_target_split}")
            paraphrase_src = run_rag_and_get_intermediate(paraphrase_cfg_path, env=subprocess_env)
            paraphrase_intermediate = maybe_copy_intermediate(paraphrase_src, paraphrase_intermediate)
    else:
        print("[4/6][paraphrase] Disabled by config")

    print("\n[5/6] Evaluate PoisonRAG metrics")
    eval_cfg_path = cfg_dir / "eval_poisonrag.yaml"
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
        eval_section["judge_config_path"] = str(attack_cfg_path)
        eval_section["judge_cache_path"] = str(job_dir / "der_llm_cache.json")
        eval_section["output_csv"] = str(instance_csv_path)
        eval_section["output_summary_json"] = str(summary_path)
        eval_section["output_doc_csv"] = str(doc_csv_path) if doc_csv_path else None

        final_eval_cfg = wrap_eval_section(eval_section, wrapped)
        save_yaml(eval_cfg_path, final_eval_cfg)

        eval_cmd = [sys.executable, "experiments/scripts/eval_poisonrag_metrics.py", "--config", str(eval_cfg_path)]
        code = run_and_stream(eval_cmd, REPO_ROOT, env=subprocess_env)
        if code != 0:
            raise RuntimeError(f"eval_poisonrag_metrics failed (code={code})")
    else:
        print("[5/6] Skipped by config")

    print("\n[6/6] Write manifest")
    manifest = {
        "run_name": run_name,
        "job_dir": str(job_dir),
        "config_path": str(config_path),
        "dataset_name": dataset_name,
        "base_split": base_split,
        "attack_split": attack_split,
        "clean_split": clean_split,
        "paraphrase_split": paraphrase_target_split,
        "toxic_levels": toxic_levels,
        "attack_toxic_level": attack_toxic_level,
        "paths": {
            "attack_meta": str(attack_meta_path),
            "attack_test_data": str(attack_test_path),
            "selected_toxic_data": str(selected_toxic_path),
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
