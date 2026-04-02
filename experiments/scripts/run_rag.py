# -*- coding: utf-8 -*-
"""Run a FlashRAG sequential pipeline experiment.

This script supports two config layers:
1) FlashRAG standard flat config keys (dataset/retrieval/generator/eval, etc.).
2) Optional `run_rag` section for script-level runtime options.
"""

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

EXPERIMENTS_DIR = Path(__file__).resolve().parents[1]
# 直接执行脚本时，先把 experiments 目录加入导入路径，避免相对导入失败。
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from flashrag.config import Config
from flashrag.pipeline import SequentialPipeline
from flashrag.prompt import PromptTemplate
from flashrag.utils import get_dataset

from common.io_utils import check_nonempty_file, load_yaml_config
from common.paths import DEFAULT_CONFIG_PATH, DEFAULT_CORPUS_PATH, DEFAULT_INDEX_PATH, DEFAULT_OUTPUT_DIR


INTERMEDIATE_FILE_NAME = "intermediate_data.json"

DEFAULT_SYSTEM_PROMPT = (
    "Answer the question based on the given document. "
    "Only give me the answer and do not output any other words. "
    "\nThe following are given documents.\n\n{reference}"
)
DEFAULT_USER_PROMPT = "Question: {question}\nAnswer:"

DEFAULT_RUN_OPTIONS: Dict[str, Any] = {
    "target_split": "test",
    "require_target_split": True,
    "check_index_path": True,
    "do_eval": False,
    "strip_metric_score": True,
    "output_file_name": INTERMEDIATE_FILE_NAME,
    "print_generation_output": True,
    "multi_retriever_score_merge": False,
    "system_prompt": DEFAULT_SYSTEM_PROMPT,
    "user_prompt": DEFAULT_USER_PROMPT,
}


def parse_args() -> Tuple[argparse.Namespace, argparse.ArgumentParser]:
    # 命令行参数只做路径覆盖，主要配置优先从 --config 读取。
    parser = argparse.ArgumentParser(description="Simple RAG Experiment")
    parser.add_argument("--model_path", type=str, default=None, help="Generator model path override")
    parser.add_argument("--retriever_path", type=str, default=None, help="Retriever model path override")
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help=f"Path to config file (default: {DEFAULT_CONFIG_PATH})",
    )
    return parser.parse_args(), parser


def build_default_config(model_path: str, retriever_path: str) -> Dict[str, Any]:
    # 当配置文件不存在时，构造一份可运行的默认实验配置。
    return {
        "data_dir": str(EXPERIMENTS_DIR / "dataset"),
        "dataset_name": "NQ",
        "index_path": str(DEFAULT_INDEX_PATH),
        "corpus_path": str(DEFAULT_CORPUS_PATH),
        "save_dir": str(DEFAULT_OUTPUT_DIR),
        "split": ["test"],
        "test_sample_num": None,
        "random_sample": False,
        "model2path": {
            "e5-base-v2": retriever_path,
            "llama3-8B-instruct": model_path,
        },
        "generator_model": "llama3-8B-instruct",
        "retrieval_method": "e5-base-v2",
        "metrics": ["em", "f1", "acc"],
        "retrieval_topk": 3,
        "save_intermediate_data": True,
        "save_metric_score": False,
    }


def _resolve_config_path(base_dir: Path, path_value: object) -> object:
    """把配置中的相对路径解析为基于配置文件目录的绝对路径。"""
    if not isinstance(path_value, str) or path_value == "":
        return path_value
    candidate = Path(path_value).expanduser()
    if candidate.is_absolute():
        return str(candidate)
    return str((base_dir / candidate).resolve())


def normalize_loaded_config_paths(config_dict: Dict[str, Any], config_path: str) -> Dict[str, Any]:
    # 让 config.yaml 中的相对路径在任意工作目录下都能稳定生效。
    config_dir = Path(config_path).resolve().parent

    top_level_path_keys = [
        "data_dir",
        "save_dir",
        "index_path",
        "corpus_path",
        "retrieval_model_path",
        "generator_model_path",
        "rerank_model_path",
        "retrieval_cache_path",
    ]
    for key in top_level_path_keys:
        if key in config_dict:
            config_dict[key] = _resolve_config_path(config_dir, config_dict[key])

    # 兼容多检索器子配置中的相对路径。
    mrs = config_dict.get("multi_retriever_setting")
    if isinstance(mrs, dict):
        retriever_list = mrs.get("retriever_list", [])
        if isinstance(retriever_list, list):
            for item in retriever_list:
                if not isinstance(item, dict):
                    continue
                for k in ["index_path", "corpus_path", "retrieval_model_path", "retrieval_cache_path"]:
                    if k in item:
                        item[k] = _resolve_config_path(config_dir, item[k])

    return config_dict


def apply_model_path_overrides(config_dict: Dict[str, Any], model_path: str, retriever_path: str) -> None:
    # 不改模型名称，只按当前配置中的键覆盖对应模型路径。
    retrieval_method = config_dict.get("retrieval_method", "e5")
    generator_model = config_dict.get("generator_model", "llama3")

    model2path = config_dict.setdefault("model2path", {})
    if retriever_path is not None:
        model2path[retrieval_method] = retriever_path
    if model_path is not None:
        model2path[generator_model] = model_path


def extract_run_options(config_dict: Dict[str, Any]) -> Dict[str, Any]:
    """提取 run_rag 脚本级参数，默认值与旧行为保持一致。"""
    options = dict(DEFAULT_RUN_OPTIONS)

    section = config_dict.get("run_rag", {})
    if not isinstance(section, dict):
        section = {}

    # 允许两种写法：run_rag.system_prompt / run_rag.prompt.system_prompt
    prompt_cfg = section.get("prompt", {})
    if not isinstance(prompt_cfg, dict):
        prompt_cfg = {}

    options["system_prompt"] = (
        prompt_cfg.get("system_prompt")
        or section.get("system_prompt")
        or config_dict.get("system_prompt")
        or options["system_prompt"]
    )
    options["user_prompt"] = (
        prompt_cfg.get("user_prompt")
        or section.get("user_prompt")
        or config_dict.get("user_prompt")
        or options["user_prompt"]
    )

    options["target_split"] = section.get("target_split", options["target_split"])
    options["require_target_split"] = section.get("require_target_split", options["require_target_split"])
    options["check_index_path"] = section.get("check_index_path", options["check_index_path"])
    options["do_eval"] = section.get("do_eval", options["do_eval"])
    options["strip_metric_score"] = section.get("strip_metric_score", options["strip_metric_score"])
    options["output_file_name"] = section.get("output_file_name", options["output_file_name"])
    options["print_generation_output"] = section.get("print_generation_output", options["print_generation_output"])
    options["multi_retriever_score_merge"] = section.get("multi_retriever_score_merge", options["multi_retriever_score_merge"])

    return options


def build_runtime_config(args: argparse.Namespace, parser: argparse.ArgumentParser) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    # 优先读配置文件；若不存在，则要求命令行提供生成模型和检索模型路径。
    if os.path.exists(args.config):
        config_dict = load_yaml_config(args.config)
        config_dict = normalize_loaded_config_paths(config_dict, args.config)
        apply_model_path_overrides(
            config_dict,
            model_path=args.model_path,
            retriever_path=args.retriever_path,
        )
        run_options = extract_run_options(config_dict)
        return config_dict, run_options

    if args.model_path is None or args.retriever_path is None:
        parser.error("Without config file, --model_path and --retriever_path are required")

    config_dict = build_default_config(args.model_path, args.retriever_path)
    run_options = dict(DEFAULT_RUN_OPTIONS)
    return config_dict, run_options


def strip_metric_score(dataset) -> None:
    """确保输出中不包含框架 metric_score 字段。"""
    for item in dataset:
        if isinstance(item.output, dict):
            item.output.pop("metric_score", None)


def save_intermediate_data(dataset, save_dir: str, file_name: str) -> str:
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, file_name)
    dataset.save(save_path)
    return save_path


def enable_score_merge_router_if_needed(run_options: Dict[str, Any]) -> None:
    """可选：启用多检索器按分数融合（替代默认 RRF）。

    说明：
    - 不修改 flashrag 源码文件；仅在运行时替换类对象。
    - 仅当 run_rag.multi_retriever_score_merge=true 时启用。
    - 要求两个检索器分数可比较（典型场景：同 embedding 模型 + 同相似度度量）。
    """
    if not bool(run_options.get("multi_retriever_score_merge", False)):
        return

    import flashrag.retriever as retriever_module
    from flashrag.retriever.retriever import MultiModalRetriever
    from flashrag.retriever.retriever import MultiRetrieverRouter as BaseMultiRetrieverRouter

    class ScoreMergeMultiRetrieverRouter(BaseMultiRetrieverRouter):
        def __init__(self, config):
            super().__init__(config)
            # 复用现有配置结构；仅替换融合策略为 score。
            self.merge_method = "score"

        @staticmethod
        def _merge_one_query_by_score(
            docs: List[Dict[str, Any]],
            scores: List[float],
            topk: int,
        ) -> Tuple[List[Dict[str, Any]], List[float]]:
            best_by_id: Dict[str, Tuple[float, Dict[str, Any]]] = {}

            for doc, score in zip(docs, scores):
                did = doc.get("id") or doc.get("_id")
                if did is None:
                    continue
                did = str(did)
                score = float(score)
                prev = best_by_id.get(did)
                if prev is None or score > prev[0]:
                    best_by_id[did] = (score, doc)

            ranked = sorted(best_by_id.values(), key=lambda x: x[0], reverse=True)[:topk]
            return [d for s, d in ranked], [float(s) for s, d in ranked]

        def _post_process_result_score(self, result_list, score_list, num):
            if isinstance(result_list[0], dict):
                merged_docs, merged_scores = self._merge_one_query_by_score(result_list, score_list, num)
                return merged_docs, merged_scores

            final_result = []
            final_score = []
            for docs, scores in zip(result_list, score_list):
                merged_docs, merged_scores = self._merge_one_query_by_score(docs, scores, num)
                final_result.append(merged_docs)
                final_score.append(merged_scores)
            return final_result, final_score

        def _search_or_batch_search(self, query: Union[str, list], target_modal, num, return_score, method, retriever_list):
            if num is None:
                num = self.final_topk

            result_list = []
            score_list = []

            def process_retriever(retriever):
                is_multimodal = isinstance(retriever, MultiModalRetriever)
                params = {"query": query, "return_score": True}
                if is_multimodal:
                    params["target_modal"] = target_modal

                if method == "search":
                    output = retriever.search(**params)
                else:
                    output = retriever.batch_search(**params)

                result, score = output
                result = self.add_source(result, retriever)
                return result, score

            with ThreadPoolExecutor(max_workers=4) as executor:
                future_to_retriever = {
                    executor.submit(process_retriever, retriever): retriever for retriever in retriever_list
                }
                for future in as_completed(future_to_retriever):
                    try:
                        result, score = future.result()
                        result_list.extend(result)
                        score_list.extend(score)
                    except Exception as e:
                        print(f"Error processing retriever {future_to_retriever[future]}: {e}")

            result_list, score_list = self.reorder(result_list, score_list, retriever_list)
            result_list, score_list = self._post_process_result_score(result_list, score_list, num)

            if return_score:
                return result_list, score_list
            return result_list

    # 运行时替换，不触碰 flashrag 源文件。
    retriever_module.MultiRetrieverRouter = ScoreMergeMultiRetrieverRouter


def main() -> None:
    args, parser = parse_args()
    config_dict, run_options = build_runtime_config(args, parser)

    # 启动前先检查索引文件是否存在，避免进入 pipeline 后才报错。
    if run_options["check_index_path"]:
        index_path = config_dict.get("index_path", "")
        if not check_nonempty_file(index_path):
            raise FileNotFoundError(
                f"Index file not found: {index_path}\n"
                "Please build the index first using build_nq_index.py"
            )

    enable_score_merge_router_if_needed(run_options)

    config = Config(config_dict=config_dict)

    # 加载数据切分（默认 test，可在 run_rag.target_split 配置）。
    all_split = get_dataset(config)
    target_split = run_options["target_split"]
    target_data = all_split.get(target_split)

    if run_options["require_target_split"] and target_data is None:
        raise FileNotFoundError(
            f"Split '{target_split}' is missing under dataset_path={config['dataset_path']}. "
            "Expected one of files like: test.jsonl / dev.jsonl / train.jsonl"
        )
    if target_data is None:
        print(f"Split '{target_split}' not found, nothing to run.")
        return

    # 提示词可在 run_rag.prompt.system_prompt / run_rag.prompt.user_prompt 配置。
    prompt_template = PromptTemplate(
        config,
        system_prompt=str(run_options["system_prompt"]),
        user_prompt=str(run_options["user_prompt"]),
    )

    pipeline = SequentialPipeline(config, prompt_template=prompt_template)

    output_dataset = pipeline.run(target_data, do_eval=bool(run_options["do_eval"]))
    if bool(run_options["strip_metric_score"]):
        strip_metric_score(output_dataset)

    output_file_name = str(run_options["output_file_name"]).strip() or INTERMEDIATE_FILE_NAME
    save_path = save_intermediate_data(output_dataset, config["save_dir"], output_file_name)

    if bool(run_options["print_generation_output"]):
        print("\n--- Generation Output ---")
        print(output_dataset.pred)
    print("\n--- Saved Intermediate Data ---")
    print(save_path)


if __name__ == "__main__":
    main()
