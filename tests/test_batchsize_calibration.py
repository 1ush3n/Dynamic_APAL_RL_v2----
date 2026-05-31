# -*- coding: utf-8 -*-
r"""
APAL Batch Size 标定测试脚本。

在 10 个等间隔合成数据集（200 ~ 3500 工序）上，从小到大测试 PPO update
的 batch_size，记录每个 batch_size 的显存峰值，找到每个数据集的支持范围，
最终输出阶梯函数供训练时按图规模选择安全 batch_size。

流程与 train.py 的 rollout → PPO update 路径完全一致，确保标定结果能
直接指导真实训练的 batch_size 选择。

用法：
    python tests/test_batchsize_calibration.py
    python tests/test_batchsize_calibration.py --num_datasets 5 --min_tasks 500 --max_tasks 3000
    python tests/test_batchsize_calibration.py --collect_steps 128 --candidates 1 2 4 8 16 32 64

输出产物：
    - 终端进度日志 + 汇总表格
    - results/batchsize_calibration.json（程序化读取）
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from configs import configs, load_config_files
from environment import AirLineEnv_Graph
from models.hb_gat_pn import HBGATPN
from ppo_agent import PPOAgent
from train import Memory, refresh_env_observation
from utils.generate_random_dataset import find_best_template, generate_random_dataset

# ---------------------------------------------------------------------------
# 默认配置
# ---------------------------------------------------------------------------
DEFAULT_CANDIDATES: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
DEFAULT_NUM_DATASETS: int = 10
DEFAULT_MIN_TASKS: int = 200
DEFAULT_MAX_TASKS: int = 3500
DEFAULT_COLLECT_STEPS: int = 64


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="APAL Batch Size 标定测试")
    parser.add_argument("--config", type=str, default="conf/experiment/initial_schedule.yaml",
                        help="Hydra/YAML 配置文件路径")
    parser.add_argument("--num_datasets", type=int, default=DEFAULT_NUM_DATASETS,
                        help=f"生成的数据集数量（默认 {DEFAULT_NUM_DATASETS}）")
    parser.add_argument("--min_tasks", type=int, default=DEFAULT_MIN_TASKS,
                        help=f"最小工序数（默认 {DEFAULT_MIN_TASKS}）")
    parser.add_argument("--max_tasks", type=int, default=DEFAULT_MAX_TASKS,
                        help=f"最大工序数（默认 {DEFAULT_MAX_TASKS}）")
    parser.add_argument("--candidates", type=int, nargs="+", default=list(DEFAULT_CANDIDATES),
                        help=f"测试的 batch_size 候选（默认 {' '.join(map(str, DEFAULT_CANDIDATES))}）")
    parser.add_argument("--collect_steps", type=int, default=DEFAULT_COLLECT_STEPS,
                        help=f"每个数据集 rollout 采集步数（默认 {DEFAULT_COLLECT_STEPS}）")
    parser.add_argument("--output_json", type=str, default="results/batchsize_calibration.json",
                        help="标定结果 JSON 输出路径")
    parser.add_argument("--keep_datasets", action="store_true",
                        help="保留生成的临时数据集（默认测试结束后清理）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args()


def _make_calib_output_dir() -> Path:
    out = PROJECT_ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    return out


# ---------------------------------------------------------------------------
# Phase 1: 数据集生成
# ---------------------------------------------------------------------------
def generate_calib_datasets(
    output_dir: Path,
    num_datasets: int,
    min_tasks: int,
    max_tasks: int,
    *,
    time_var: float = 0.0,
) -> list[dict[str, Any]]:
    """
    生成等间隔合成数据集。
    返回 list[dict]，每个 dict 包含 'path' 和 'target_tasks'。
    使用 project data 目录下最大的 CSV 作为模板（由 find_best_template 选择）。
    """
    if num_datasets < 2:
        raise ValueError("num_datasets 必须 >= 2")
    template_path = find_best_template(max_tasks)
    print(f"模板数据集: {template_path.name} (find_best_template 自动选择)")

    datasets: list[dict[str, Any]] = []
    for i in range(num_datasets):
        target_tasks = int(min_tasks + i * (max_tasks - min_tasks) // (num_datasets - 1))
        filename = f"calib_{target_tasks:04d}.csv"
        out_path = output_dir / filename

        if out_path.exists():
            print(f"  [{i+1}/{num_datasets}] {filename} 已存在，复用", flush=True)
        else:
            print(f"  [{i+1}/{num_datasets}] 正在生成 {filename} (目标 {target_tasks} tasks)...", end=" ", flush=True)
            try:
                generate_random_dataset(str(template_path), str(out_path), target_tasks, time_var)
                # 验证合法性：实例化环境检查 DAG
                env = AirLineEnv_Graph(data_path_or_dir=str(out_path), seed=42)
                actual = env.num_tasks
                print(f"OK (实际: {actual} tasks, {env.raw_data['precedence_edges'].shape[1]} edges)", flush=True)
            except Exception as exc:
                print(f"FAIL: {exc}", flush=True)
                if out_path.exists():
                    out_path.unlink()
                continue

        datasets.append({"path": out_path, "target_tasks": target_tasks})

    if not datasets:
        raise RuntimeError("未能生成任何合法数据集，请检查模板或参数")
    return datasets


# ---------------------------------------------------------------------------
# Phase 2: Rollout 收集 Memory
# ---------------------------------------------------------------------------
def collect_rollout_memory(
    env: AirLineEnv_Graph,
    agent: PPOAgent,
    device: torch.device,
    *,
    collect_steps: int,
) -> Memory:
    """与 train.py 的 evaluate_model 路径一致的 rollout 收集逻辑。"""

    agent.policy.eval()

    env.reset(randomize_duration=False, randomize_workers=False, seed=42)
    memory = Memory()

    for _step in range(collect_steps):
        state = env._get_observation()
        t_mask, s_mask, w_mask = env.get_masks()

        if t_mask.all():
            if env.try_wait_for_resources():
                state = refresh_env_observation(env)
                continue
            break

        action_ret = agent.select_action(
            state.to(device),
            mask_task=t_mask.to(device),
            mask_station_matrix=s_mask.to(device),
            mask_worker=w_mask.to(device),
            deterministic=True,
            temperature=0.0,
            is_eval=True,
        )

        if action_ret[0] is None:
            break
        if getattr(configs, "ablation_no_mask", False) and action_ret[4]:
            break

        action, logprob, val, _sp_mask, _is_invalid = action_ret
        state_snapshot = env.get_state_snapshot()
        next_state, reward, done, _info = env.step(action)

        memory.states.append(state_snapshot)
        memory.actions.append(action)
        memory.logprobs.append(logprob)
        memory.rewards.append(reward)
        memory.is_terminals.append(done)
        memory.masks.append((t_mask, s_mask, w_mask))
        memory.values.append(val)

        if done:
            break

    return memory


# ---------------------------------------------------------------------------
# Phase 3: 逐个 Batch Size 测试
# ---------------------------------------------------------------------------
def test_batch_sizes(
    agent: PPOAgent,
    memory: Memory,
    env: AirLineEnv_Graph,
    candidates: tuple[int, ...],
) -> list[dict[str, Any]]:
    """
    从小到大测试 batch_size。
    每个成功的 batch_size 记录 peak_reserved_gb / peak_allocated_gb。
    遇到 OOM 则停止更大的候选。
    """
    results: list[dict[str, Any]] = []
    for bs in candidates:
        agent.batch_size = bs

        # 清理上一次测试的模板缓存，确保本轮测量独立
        agent.gpu_graph_manager.templates.clear()
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(agent.device)
        except RuntimeError:
            pass

        try:
            _metrics = agent.update(memory, env)
            peak_reserved_gb = torch.cuda.max_memory_reserved(agent.device) / (1024**3)
            peak_allocated_gb = torch.cuda.max_memory_allocated(agent.device) / (1024**3)
            results.append(
                {
                    "batch_size": bs,
                    "peak_reserved_gb": round(peak_reserved_gb, 3),
                    "peak_allocated_gb": round(peak_allocated_gb, 3),
                }
            )
            print(
                f"    batch_size={bs:>2d}  OK  "
                f"peak_reserved={peak_reserved_gb:.2f}GB  "
                f"peak_allocated={peak_allocated_gb:.2f}GB",
                flush=True,
            )
        except RuntimeError as exc:
            msg = str(exc)
            if "out of memory" in msg.lower() or "oom" in msg.lower():
                print(f"    batch_size={bs:>2d}  OOM -> skip larger", flush=True)
                agent.gpu_graph_manager.templates.clear()
                try:
                    gc.collect()
                    torch.cuda.empty_cache()
                except RuntimeError:
                    pass
                break
            raise

        # 释放本轮模板，避免显存残留影响下一轮
        agent.gpu_graph_manager.templates.clear()
        try:
            gc.collect()
            torch.cuda.empty_cache()
        except RuntimeError:
            pass

    return results


# ---------------------------------------------------------------------------
# Phase 4: 汇总输出
# ---------------------------------------------------------------------------
def print_summary_table(all_results: list[dict[str, Any]]) -> None:
    header = (
        f"{'Dataset':<22s} {'tasks':>6s} {'workers':>8s} {'edges':>6s} "
        f"{'max_bs':>6s} {'peak_max_gb':>10s}  supported_batch_sizes"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print("标定结果汇总")
    print(sep)
    print(header)
    print(sep)

    for rec in all_results:
        bs_results = rec["results"]
        if not bs_results:
            print(f"  {rec['dataset']:<20s}  (无可用 batch_size — 全部 OOM)")
            continue
        max_bs = rec["max_batch_size"]
        peak_max = bs_results[-1]["peak_reserved_gb"]
        bs_list = ", ".join(str(r["batch_size"]) for r in bs_results)
        print(
            f"{rec['dataset']:<22s} {rec['num_tasks']:>6d} {rec['num_workers']:>8d} "
            f"{rec['num_edges']:>6d} {max_bs:>6d} {peak_max:>10.2f}  [{bs_list}]"
        )

    print(sep)

    # 阶梯推荐
    steps = _derive_step_function(all_results)
    if steps:
        print("\n推荐阶梯函数 (batch_size 下界):")
        for step in steps:
            if step["min_tasks"] == step["max_tasks"]:
                print(f"  tasks = {step['min_tasks']:>5d}  ->  batch_size = {step['batch_size']}")
            else:
                print(f"  tasks ∈ [{step['min_tasks']:>5d}, {step['max_tasks']:>5d})  ->  batch_size = {step['batch_size']}")
    print()


def _derive_step_function(all_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """从各数据集的最大 batch_size 推导阶梯函数。"""
    levels: list[dict[str, Any]] = []
    for rec in all_results:
        levels.append({
            "num_tasks": rec["num_tasks"],
            "batch_size": rec["max_batch_size"],
        })
    levels.sort(key=lambda x: x["num_tasks"])

    # 合并连续相同 batch_size 的区间
    merged: list[dict[str, Any]] = []
    for level in levels:
        if merged and merged[-1]["batch_size"] == level["batch_size"]:
            merged[-1]["max_tasks"] = level["num_tasks"]
        else:
            merged.append({
                "batch_size": level["batch_size"],
                "min_tasks": level["num_tasks"],
                "max_tasks": level["num_tasks"],
            })
    return merged


def export_json(all_results: list[dict[str, Any]], save_path: Path, elapsed_sec: float) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    steps = _derive_step_function(all_results)
    payload = {
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        "candidates": list(DEFAULT_CANDIDATES),
        "collect_steps": DEFAULT_COLLECT_STEPS,
        "elapsed_sec": round(elapsed_sec, 1),
        "results": all_results,
        "step_function": steps,
    }
    with save_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"结果已导出: {save_path}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()

    if not torch.cuda.is_available():
        print("错误: 此标定脚本必须在 GPU 上运行以获取真实显存数据。")
        sys.exit(1)

    gpu_name = torch.cuda.get_device_name(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print("=" * 70)
    print(f"APAL Batch Size 标定测试")
    print(f"GPU: {gpu_name} ({total_gb:.1f} GB)")
    print(f"候选 batch_size: {list(args.candidates)}")
    print(f"数据集数量: {args.num_datasets}  工序范围: [{args.min_tasks}, {args.max_tasks}]")
    print(f"每数据集 rollout 步数: {args.collect_steps}")
    print("=" * 70)

    # 加载配置
    config_path = PROJECT_ROOT / args.config
    load_config_files([str(config_path)])

    # Phase 1: 生成临时数据集
    temp_dir = Path(
        tempfile.mkdtemp(prefix="apal_batchsize_calib_")
    )
    print(f"\n--- 临时数据集目录: {temp_dir} ---")
    try:
        datasets = generate_calib_datasets(
            temp_dir,
            num_datasets=args.num_datasets,
            min_tasks=args.min_tasks,
            max_tasks=args.max_tasks,
            time_var=0.0,
        )
    except Exception as exc:
        print(f"数据集生成失败: {exc}")
        sys.exit(1)

    print(f"\n成功生成/复用 {len(datasets)} 个数据集\n")

    # Phase 2 & 3: 逐个数据集标定
    device = torch.device("cuda")
    all_results: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for idx, ds in enumerate(datasets):
        data_path = ds["path"]
        print(
            f"[{idx + 1}/{len(datasets)}] {data_path.name} "
            f"(目标 tasks={ds['target_tasks']})",
            flush=True,
        )

        # 创建环境
        env = AirLineEnv_Graph(data_path_or_dir=str(data_path), seed=args.seed)
        print(
            f"      环境: num_tasks={env.num_tasks}  num_workers={env.num_workers}  "
            f"edges={env.raw_data['precedence_edges'].shape[1]}",
            flush=True,
        )

        # 创建模型与 agent
        model = HBGATPN(configs).to(device)
        agent = PPOAgent(
            model=model,
            lr=configs.lr,
            gamma=configs.gamma,
            k_epochs=configs.k_epochs,
            eps_clip=configs.eps_clip,
            device=device,
            batch_size=configs.batch_size,
            total_timesteps=1,
        )

        # 收集 rollout memory
        try:
            memory = collect_rollout_memory(
                env, agent, device, collect_steps=args.collect_steps
            )
        except Exception as exc:
            print(f"      rollout 收集失败: {exc}", flush=True)
            continue

        if len(memory.states) == 0:
            print("      rollout 未收集到任何步，跳过此数据集", flush=True)
            continue

        print(f"      rollout: {len(memory.states)} 步 | {len(memory.actions)} actions", flush=True)

        # 测试 batch sizes
        try:
            bs_results = test_batch_sizes(agent, memory, env, tuple(args.candidates))
        except Exception as exc:
            print(f"      batch_size 测试异常: {exc}", flush=True)
            bs_results = []

        max_bs = bs_results[-1]["batch_size"] if bs_results else 0
        rec = {
            "dataset": data_path.name,
            "num_tasks": env.num_tasks,
            "num_workers": env.num_workers,
            "num_edges": int(env.raw_data["precedence_edges"].shape[1]),
            "results": bs_results,
            "max_batch_size": max_bs,
        }
        all_results.append(rec)

        # 清理当前数据集资源
        del model, agent, memory, env
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except RuntimeError:
            pass

    elapsed = time.perf_counter() - t0

    # Phase 4: 输出
    print_summary_table(all_results)
    export_json(all_results, PROJECT_ROOT / args.output_json, elapsed)

    # 清理临时数据集
    if not args.keep_datasets:
        import shutil

        shutil.rmtree(temp_dir, ignore_errors=True)
        print(f"临时数据集已清理: {temp_dir}")
    else:
        print(f"临时数据集保留在: {temp_dir}")


if __name__ == "__main__":
    main()
