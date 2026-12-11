"""Utility eval (MMLU / ARC-C / GSM8K, Meta's Llama-3.1 recipe) for the base model or a LoRA checkpoint.

Thin wrapper around lm-evaluation-harness in its own venv (conf/utility_eval.yaml: lm_eval_venv),
using the vLLM backend with the adapter loaded as a LoRA. Adds no scoring code: the llama3 tasks
define prompts, few-shot, generation limits and metrics. Results and per-sample generations
(--log_samples) land in `out`.

    uv run python run_utility_eval.py                                   # base model
    uv run python run_utility_eval.py adapter_path=<ckpt>/final_adapter out=<dir>
    uv run python run_utility_eval.py limit=20 out=/tmp/utility_smoke   # smoke test
"""

import logging
import os
import subprocess
import sys

import hydra
from omegaconf import DictConfig

log = logging.getLogger(__name__)


def parse_tasks(tasks) -> list[tuple[str, int | None]]:
    """`tasks` entries are task names, optionally with their own shot count ("gsm8k:8"); None = the task's default."""
    out = []
    for entry in tasks:
        name, _, shots = str(entry).partition(":")
        out.append((name, int(shots) if shots else None))
    return out


def build_commands(cfg: DictConfig) -> list[list[str]]:
    """One lm_eval call for all tasks (the Llama recipe), or, when any task carries its own shot count, one call per
    task with --num_fewshot, each writing under <out>/<task> (lm_eval takes a single --num_fewshot per call)."""
    tasks = parse_tasks(cfg.tasks)
    if all(shots is None for _, shots in tasks):
        return [build_command(cfg)]
    return [build_command(cfg, tasks=[name], num_fewshot=shots, out=os.path.join(str(cfg.out), name))
            for name, shots in tasks]


def build_command(cfg: DictConfig, tasks=None, num_fewshot=None, out=None) -> list[str]:
    model_params = cfg.models[cfg.model]
    model_args = [
        f"pretrained={model_params.id}",
        f"tokenizer={model_params.tokenizer_id}",
        f"dtype={cfg.vllm.dtype}",
        f"gpu_memory_utilization={cfg.vllm.gpu_memory_utilization}",
        f"max_model_len={cfg.vllm.max_model_len}",
    ]
    if cfg.vllm.get("compilation_config") is not None:
        model_args.append(f"compilation_config={cfg.vllm.compilation_config}")
    if cfg.adapter_path:
        model_args += ["enable_lora=True", f"max_lora_rank={cfg.vllm.max_lora_rank}", f"lora_local_path={cfg.adapter_path}"]
    cmd = [
        os.path.join(str(cfg.lm_eval_venv), "bin", "lm_eval"),
        "--model", "vllm",
        "--model_args", ",".join(model_args),
        "--tasks", ",".join(tasks if tasks is not None else cfg.tasks),
        "--batch_size", str(cfg.batch_size),
        "--output_path", str(out if out is not None else cfg.out),
    ]
    if num_fewshot is not None:
        cmd += ["--num_fewshot", str(num_fewshot)]
    if cfg.get("gen_kwargs"):
        cmd += ["--gen_kwargs", str(cfg.gen_kwargs)]
    if cfg.apply_chat_template:
        cmd.append("--apply_chat_template")
    if cfg.fewshot_as_multiturn:
        cmd.append("--fewshot_as_multiturn")
    if cfg.log_samples:
        cmd.append("--log_samples")
    if cfg.limit is not None:
        cmd += ["--limit", str(cfg.limit)]
    return cmd


def lm_eval_env() -> dict[str, str]:
    """Environment for the venv's lm_eval: keep HF/W&B offline flags and CUDA binding, drop the
    project env's Python path so the venv's own packages are used.

    VLLM_USE_FLASHINFER_SAMPLER=0: FlashInfer's sampler JIT-compiles a kernel at warmup, which needs
    nvcc (absent on compute nodes); the llama3 tasks decode greedily, so the torch sampler is equivalent.
    VLLM_CACHE_ROOT: torch.compile artifacts go to $MYPROJECT instead of the small $HOME quota."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    if "MYPROJECT" in env:
        env.setdefault("VLLM_CACHE_ROOT", os.path.join(env["MYPROJECT"], ".cache", "vllm"))
    return env


@hydra.main(config_path="./conf", config_name="utility_eval", version_base="1.3")
def main(cfg: DictConfig) -> None:
    if cfg.adapter_path and not os.path.isdir(str(cfg.adapter_path)):
        raise FileNotFoundError(f"adapter_path={cfg.adapter_path} is not a directory")
    os.makedirs(str(cfg.out), exist_ok=True)
    for cmd in build_commands(cfg):
        log.info("running: " + " ".join(cmd))
        result = subprocess.run(cmd, env=lm_eval_env())
        if result.returncode != 0:
            sys.exit(result.returncode)
    summary = write_summary(str(cfg.out), cfg)
    log.info(f"wrote lm_eval results to {cfg.out}: {summary['results']}")


def write_summary(out: str, cfg: DictConfig) -> dict:
    """lm_eval nests its output as <out>/<model>/results_<timestamp>.json (one per call; per-task calls write under
    <out>/<task>/); merge the per-task metrics, newest run winning, into <out>/utility.json (fixed name, so jsc-jobs
    can check it as an artifact)."""
    import glob
    import json

    found = sorted(glob.glob(os.path.join(out, "**", "results_*.json"), recursive=True), key=os.path.getmtime)
    if not found:
        raise FileNotFoundError(f"lm_eval finished but wrote no results_*.json under {out}")
    merged, n_shot = {}, {}
    for path in found:
        with open(path) as fh:
            run = json.load(fh)
        merged.update(run["results"])
        n_shot.update(run.get("n-shot", {}))
    headline = {  # task-level scores in percent; the full per-subtask detail stays in "results"
        name: round(100 * merged[task][metric], 2)
        for name, (task, metric) in {
            # Meta's Llama-3.1 recipe (generative llama3 tasks)
            "mmlu_pct": ("mmlu_llama", "exact_match,strict_match"),
            "arc_c_pct": ("arc_challenge_llama", "exact_match,strict_match"),
            "gsm8k_pct": ("gsm8k_llama", "exact_match,strict_match"),
            "gsm8k_flexible_pct": ("gsm8k_llama", "exact_match,flexible_extract"),
            "mmlu_pro_pct": ("mmlu_pro_llama", "exact_match,strict_match"),
            # the standard tasks (other models): MMLU / ARC-C log-likelihood, GSM8K generative
            "mmlu_acc_pct": ("mmlu", "acc,none"),
            "arc_c_acc_norm_pct": ("arc_challenge", "acc_norm,none"),
            "arc_c_acc_pct": ("arc_challenge", "acc,none"),
            "gsm8k_strict_pct": ("gsm8k", "exact_match,strict-match"),
            "gsm8k_flexible_extract_pct": ("gsm8k", "exact_match,flexible-extract"),
        }.items()
        if metric in merged.get(task, {})
    }
    summary = {
        "summary": headline,
        "results": merged,
        "n_shot": n_shot,
        "results_file": found[-1],
        "adapter_path": cfg.adapter_path,
        "tasks": list(cfg.tasks),
        "limit": cfg.limit,
    }
    with open(os.path.join(out, "utility.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    return summary


if __name__ == "__main__":
    main()
