#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
蜜罐部署优化系统 - 主程序（双阶段：静态 + 增量）

【更新逻辑】：
- Stage 1：每个算法各自求解得到自己的静态解 S1_alg
- Stage 2：每个算法在动态问题上求解时，使用其对应的 S1_alg 作为 prev_solution（pre / warm-start 上下文）
  即：Stage2(alg) 的 prev_solution = Stage1(alg).solution

流程：
  1) 初始评估
  2) 预计算吸引力矩阵（Stage-1）
  3) Stage-1 各算法优化求解 + 静态评估
  4) 增量节点评估（新增节点）
  5) 重新预计算（Stage-2 / updated）
  6) Stage-2 各算法优化求解（每个算法用自己的 Stage-1 解作为 prev_solution）+ 动态评估
"""

import sys
import os
import io
import time
import json
import logging
import contextlib
import random, math, statistics
import re
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Set
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError

# -------------------- 基础初始化 -------------------- #
project_root = Path(__file__).parent.absolute()
sys.path.insert(0, str(project_root))
print(f"[INFO] 项目根路径: {project_root}")

dynrank_path = project_root / "dynrank"
if not dynrank_path.exists():
    print(f"[ERROR] dynrank 目录不存在: {dynrank_path}")
    sys.exit(1)
os.chdir(str(dynrank_path))
print(f"[INFO] 工作目录设置为: {os.getcwd()}")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

# -------------------- 导入子模块 -------------------- #
try:
    # 管线组件（预计算、评估）
    from dynrank.step.initial_analysis import run_initial_analysis
    from dynrank.step.precompute import (
        precompute_matrix_init_honey,
        precompute_matrix_updated_honey,
    )
    from dynrank.step.incremental_evaluation import run_incremental_nodes_eval
    from dynrank.scripts.precompute import (
        run_eval_with_honeypots,
        run_eval_with_honeypots_updated,
    )
    from dynrank.dyn_main import load_config
    import dynrank.main as dynrank_api

    # 优化问题（Stage-1 / Stage-2）
    from optimizer.core.problem import HoneypotOptimizationProblem
    from optimizer.core.problem_dynamic import DynamicHoneypotOptimizationProblem

    # 求解器（SegMIP 主力）
    from optimizer.solvers.heuristic.SegMIPSolver import SegMIPSolver

    print("[OK] 模块导入成功")
except Exception as e:
    print(f"[ERROR] 模块导入失败: {e}")
    sys.exit(1)

# -------------------- 算法编队（Stage-1 & Stage-2 使用同一套名字做 key） -------------------- #
STAGE_ALGORITHMS = [
    ("SegMIP", SegMIPSolver, 10000),
]

def _safe_stage_label(s: str) -> str:
    s = str(s or "").strip()
    if not s:
        return "stage"
    return re.sub(r"[^A-Za-z0-9_-]+", "_", s)

# -------------------- 配置检查 -------------------- #
def check_scenario_config(scenario: str) -> bool:
    """检查 dynrank/config/scenarios.json 中是否存在目标场景，并回显关键文件路径。"""
    config_path = project_root / "dynrank" / "config" / "scenarios.json"
    print(f"[INFO] 检查配置文件: {config_path}")
    if not config_path.exists():
        print(f"[ERROR] 配置文件不存在: {config_path}")
        return False

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

        if scenario not in (config.get("scenarios") or {}):
            print(f"[ERROR] 场景 {scenario} 不在配置文件中")
            print(f"可用场景: {list((config.get('scenarios') or {}).keys())}")
            return False

        scenario_config = config["scenarios"][scenario]
        print(f"[OK] 场景配置: {scenario_config}")

        for key in ["input_file", "and_topology_file", "graph_file"]:
            if key in scenario_config:
                fp = project_root / "dynrank" / scenario_config[key]
                print(f"   {key}: {fp} {'[OK]' if fp.exists() else '[MISSING]'}")
        return True
    except Exception as exc:
        print(f"[ERROR] 读取配置失败: {exc}")
        return False

# -------------------- 求解器统一执行（带超时、日志抓取与预算占用计算） -------------------- #
def run_algorithm_with_timeout(
        alg_name: str,
        solver_class,
        problem,
        max_combination_size: int,
        timeout_seconds: int = 180,
        *,
        stage_label: Optional[str] = None,
) -> Dict[str, Any]:
    """
    仅对 SegMIP 打开内部日志（把 debug/日志路径传进去）；
    其他求解器不写日志、不改行为。
    """
    from optimizer.solvers.heuristic.SegMIPSolver import SegMIPSolver as _RIPS  # 用于判断
    import inspect

    # ---- 预算占用工具 ----
    def _compute_budget_usage(problem, solution):
        cons = getattr(problem, "constraints", {}) or {}
        B = int(cons.get("resource_budget", 0) or 0)
        host_c = int(cons.get("host_honeypot_cost", 2) or 2)
        svc_c = int(cons.get("service_honeypot_cost", 1) or 1)
        used = 0
        breakdown: List[Tuple[int, int, bool]] = []
        try:
            for j in (solution or []):
                try:
                    is_host = bool(problem._is_host(j))
                except Exception:
                    node = getattr(problem, "nodes", {}).get(str(j), {})
                    nt = str(node.get("node_type", "")).lower()
                    is_host = nt in ("host", "machine", "vm", "server")
                cost = host_c if is_host else svc_c
                used += cost
                breakdown.append((int(j), cost, is_host))
        except Exception:
            used = 0
            breakdown = []
        ratio = (used / B) if B > 0 else 0.0
        return used, B, ratio, breakdown

    log_path: Optional[Path] = None  # 仅当是 SegMIP 时才会被赋值

    def _build_solver():
        nonlocal log_path
        # 只处理 SegMIP：构造日志路径 + 按签名传递 debug 参数
        if solver_class is _RIPS or getattr(solver_class, "__name__", "") == "SegMIPSolver":
            log_dir = project_root / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            stage_prefix = _safe_stage_label(stage_label or "stage")
            log_path = log_dir / f"rips_{stage_prefix}_{_safe_stage_label(alg_name)}_{int(time.time())}.log"

            # 读取构造器签名，只传支持的参数，避免 TypeError
            try:
                sig = inspect.signature(solver_class.__init__)
                params = sig.parameters
            except Exception:
                params = {}

            kwargs = {}
            if "max_items" in params:
                kwargs["max_items"] = max_combination_size
            if "debug" in params:
                kwargs["debug"] = True
            if "debug_log_file" in params:
                kwargs["debug_log_file"] = str(log_path)
            if "debug_trace_eval" in params:
                kwargs["debug_trace_eval"] = True
            if "trace_eval_every" in params:
                kwargs["trace_eval_every"] = 1
            if "trace_eval_limit" in params:
                kwargs["trace_eval_limit"] = 20000
            if "greedy_trace_limit" in params:
                kwargs["greedy_trace_limit"] = 1000

            try:
                solver = solver_class(problem, **kwargs)
            except TypeError:
                solver = solver_class(problem)

            print(f"[RIPS-LOG] 写入: {str(log_path)}")
            return solver

        # 其他求解器：不写日志、不改行为
        try:
            solver = solver_class(problem, max_combination_size)
        except TypeError:
            solver = solver_class(problem)
        for attr in ("verbose", "show_progress", "print_output"):
            if hasattr(solver, attr):
                try:
                    setattr(solver, attr, False)
                except Exception:
                    pass
        return solver

    def _run():
        solver = _build_solver()
        preserve_stdout = bool(getattr(solver, "preserve_stdout", False))
        if preserve_stdout:
            try:
                result = solver.solve()
            except Exception as e:
                return {
                    "success": False,
                    "algorithm": str(alg_name),
                    "error": f"solver crash: {e}",
                    "solve_time": None,
                    "timeout_occurred": False,
                    "stdout": "",
                    "stderr": "",
                    "debug_log_path": (str(log_path) if log_path is not None else None),
                }
            out_buf_content = ""
            err_buf_content = ""
        else:
            out_buf, err_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                try:
                    result = solver.solve()
                except Exception as e:
                    return {
                        "success": False,
                        "algorithm": str(alg_name),
                        "error": f"solver crash: {e}",
                        "solve_time": None,
                        "timeout_occurred": False,
                        "stdout": out_buf.getvalue(),
                        "stderr": err_buf.getvalue(),
                        "debug_log_path": (str(log_path) if log_path is not None else None),
                    }
            out_buf_content = out_buf.getvalue()
            err_buf_content = err_buf.getvalue()

        if not isinstance(result, dict):
            result = {"success": False, "algorithm": str(alg_name), "error": "non-dict result"}

        result.setdefault("debug_log_path", (str(log_path) if log_path is not None else None))
        result.setdefault("stdout", out_buf_content)
        result.setdefault("stderr", err_buf_content)

        # 预算统计
        try:
            used, B, ratio, breakdown = _compute_budget_usage(problem, result.get("solution"))
            stats = result.setdefault("statistics", {})
            stats["budget_used"] = used
            stats["budget"] = B
            stats["budget_used_ratio"] = ratio
            stats["budget_breakdown"] = breakdown
        except Exception:
            pass

        # === 变更统计（基于 problem.prev_solution；只展示；不施加约束） ===
        try:
            stats = result.setdefault("statistics", {})
            prev = set(int(x) for x in getattr(problem, "prev_solution", []) or [])
            cur  = set(int(x) for x in (result.get("solution") or []))
            if prev:
                adds    = sorted(cur - prev)
                removes = sorted(prev - cur)
                stats["change_mode"]  = "add_only"
                stats["used_changes"] = len(adds)          # 只记新增数
                stats["adds"]         = adds
                stats["removes"]      = removes
            cons = getattr(problem, "constraints", {}) or {}
            if "max_changes" in cons:
                try:
                    stats["max_changes"] = int(cons.get("max_changes") or 0)
                except Exception:
                    pass
        except Exception:
            pass

        return result

    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(_run)
        try:
            return fut.result(timeout=timeout_seconds)
        except FutureTimeoutError:
            cons = getattr(problem, "constraints", {}) or {}
            try:
                B = int(cons.get("resource_budget", 0) or 0)
            except Exception:
                B = 0
            return {
                "success": False,
                "algorithm": str(alg_name),
                "error": "timeout",
                "solve_time": None,
                "timeout_occurred": True,
                "stdout": "",
                "stderr": "",
                "debug_log_path": (str(log_path) if log_path is not None else None),
                "statistics": {
                    "budget_used": 0,
                    "budget": B,
                    "budget_used_ratio": 0.0,
                }
            }

# -------------------- 展示工具 -------------------- #
def _format_float(v, nd=3):
    try:
        return f"{float(v):.{nd}f}"
    except Exception:
        return "-"

def _format_pct(v):
    try:
        return f"{float(v) * 100:.2f}%"
    except Exception:
        return "-"

def _extract_total(res: Dict[str, Any], label: str) -> float:
    if not isinstance(res, dict):
        return 0.0
    key_total = f"total_risk_reduction_{label}"
    key_share = f"share_risk_{label}"
    val = res.get(key_total, res.get(key_share, 0.0))
    try:
        return float(val)
    except Exception:
        return 0.0

def _format_strategy(sol, max_items: int = 24) -> str:
    """把 solution 列表友好打印；过长则首尾各取一半并显示省略数。"""
    if not isinstance(sol, (list, tuple)):
        return "[]"
    try:
        arr = [int(x) for x in sol]
    except Exception:
        arr = list(sol)
    n = len(arr)
    if n == 0:
        return "[]"
    if n <= max_items:
        return "[" + ", ".join(map(str, arr)) + "]"
    k = max_items // 2
    head = ", ".join(map(str, arr[:k]))
    tail = ", ".join(map(str, arr[-k:]))
    return f"[{head}, ... ({n - 2*k}) ..., {tail}]  (共 {n} 项)"

def _is_budget_filled(result: Dict[str, Any], tolerance: float = 1e-6) -> bool:
    stats = result.get("statistics") or {}
    used = stats.get("budget_used")
    budget = stats.get("budget")
    try:
        used = float(used)
        budget = float(budget)
    except (TypeError, ValueError):
        return False
    if budget <= 0:
        return False
    return used >= budget - max(1.0, abs(budget)) * tolerance

def _format_cost_breakdown(breakdown: List[Tuple[int, int, bool]], max_items: int = 24) -> str:
    if not breakdown:
        return "[]"
    parts = []
    for nid, cost, is_host in breakdown:
        tag = "H" if is_host else "S"
        parts.append(f"{nid}:{cost}({tag})")
    if len(parts) <= max_items:
        return "[" + ", ".join(parts) + "]"
    k = max_items // 2
    head = ", ".join(parts[:k])
    tail = ", ".join(parts[-k:])
    return f"[{head}, ... ({len(parts) - 2*k}) ..., {tail}]"

def _pretty_print_stage_summary(
        title: str,
        rows: List[Tuple[str, Dict[str, Any]]],
        real_scores: Optional[Dict[str, Optional[Tuple[float, float]]]] = None,
        *,
        show_changes: bool = False,
):
    """
    show_changes=True 时：从 result.statistics.used_changes 读取变更列（每行可不同 baseline）
    """
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

    hdr = (
        f"{'算法':<22} | {'Δ_weighted':>14} | {'Δ_common':>14} | {'Δ_expert':>14} | "
        f"{'objective':>12} | {'耗时(s)':>10} | {'预算占用':>10} | {'已用/预算':>14}"
    )
    if show_changes:
        hdr += f" | {'变更数':>8}"
    print(hdr)
    print("-" * 80)

    for name, res in rows:
        stats = res.get("statistics", {}) or {}
        ratio = stats.get("budget_used_ratio", 0.0)
        used = stats.get("budget_used", 0)
        B = stats.get("budget", 0)

        real = (real_scores or {}).get(name) if real_scores else None
        if real:
            col_common = _format_float(real[0], 6)
            col_expert = _format_float(real[1], 6)
        else:
            col_common = _format_float(res.get("objective_value"), 6)
            col_expert = "-"

        # 加权值（common_expert_ratio，缺省 0.5）
        cer = stats.get("common_expert_ratio", 1)
        try:
            cer = float(cer)
        except Exception:
            cer = 0.5
        if real:
            weighted_val = cer * real[0] + (1.0 - cer) * real[1]
        else:
            weighted_val = res.get("objective_value")
        col_weighted = _format_float(weighted_val, 6)
        col_obj = _format_float(res.get("objective_value"), 6)

        solve_time = res.get("solve_time")
        time_str = _format_float(solve_time, 2) if isinstance(solve_time, (int, float)) else "-"
        ratio_str = _format_pct(ratio)

        line = (
            f"{name:<22} | {col_weighted:>14} | {col_common:>14} | {col_expert:>14} | "
            f"{col_obj:>12} | {time_str:>10} | {ratio_str:>10} | {used}/{B:>6}"
        )

        if show_changes:
            uc = stats.get("used_changes", "-")
            line += f" | {str(uc):>8}"

        print(line)

        sol = res.get("solution") or []
        print(f"    └─ 策略: {_format_strategy(sol, max_items=24)}")
        breakdown = stats.get("budget_breakdown")
        if breakdown:
            print(f"       成本: {_format_cost_breakdown(breakdown, max_items=24)}")

    print("-" * 80)

# -------------------- Stage-1：静态优化 -------------------- #
def solve_phase1(scenario: str, init_rank_score_common, init_rank_score_expert) -> Dict[str, Any]:
    print("\n[Stage 1] 预计算吸引力矩阵")
    pre = precompute_matrix_init_honey(scenario, init_rank_score_common, init_rank_score_expert)
    if not pre.get("success"):
        raise RuntimeError(f"Stage 1 预计算失败: {pre.get('error')}")

    pack1 = pre
    try:
        dynrank_api._precomputed_data.setdefault(scenario, {})[dynrank_api.STAGE_INITIAL] = pack1
    except Exception:
        pass

    problem = HoneypotOptimizationProblem(
        scenario,
        init_rank_score_common,
        init_rank_score_expert,
        filter_nonpositive_candidates=True,
    )
    problem._external_candidate_positions = [int(x) for x in (pack1.get("candidate_positions") or [])]
    problem.load_data()

    problem.attach_rips_precomputed(pack1)

    # （可选）把 pack 的候选集合回灌到 problem，确保所有方法用同一批候选
    try:
        meta = (pack1.get("metadata") or {})
        cands = list(map(int, meta.get("candidate_positions") or []))
        if cands:
            problem.candidate_positions = cands
    except Exception:
        pass

    # 安全预筛（保持你的原逻辑）
    try:
        all_cands = list(problem.candidate_positions or [])
        if all_cands:
            risks = problem.initial_risks or {}
            cons = problem.constraints or {}
            host_c = int(cons.get("host_honeypot_cost", 2))
            svc_c = int(cons.get("service_honeypot_cost", 1))
            max_items = max(1, problem.max_items_affordable())
            cap = max(80, min(len(all_cands), 12 * max_items))

            def _ratio(j: int) -> float:
                r = float(risks.get(int(j), 0.0))
                c = host_c if problem._is_host(j) else svc_c
                return r / max(1, c)

            keep = sorted(all_cands, key=_ratio, reverse=True)[:cap]
            if len(keep) < len(all_cands):
                problem.candidate_positions = keep
                print(f"[Stage 1] Prefilter: {len(all_cands)} -> {len(keep)} (cap={cap})")
    except Exception:
        pass

    candidate_count = len(problem.candidate_positions or [])

    results: Dict[str, Dict[str, Any]] = {}
    rows: List[Tuple[str, Dict[str, Any]]] = []
    for alg_name, solver_class, timeout in STAGE_ALGORITHMS:
        res = run_algorithm_with_timeout(
            alg_name, solver_class, problem, candidate_count, timeout,
            stage_label="stage1"
        )
        if not isinstance(res, dict):
            res = {"success": False, "algorithm": alg_name, "error": "non-dict result"}
        results[alg_name] = res
        rows.append((alg_name, res))

    real_scores: Dict[str, Optional[Tuple[float, float]]] = {}
    for alg_name, res in results.items():
        if res.get("success"):
            strategy = list(res.get("solution") or [])
            real_scores[alg_name] = _evaluate_stage1_metrics(
                scenario,
                strategy,
                init_rank_score_common,
                init_rank_score_expert,
            )
        else:
            real_scores[alg_name] = None

    _pretty_print_stage_summary("Stage 1 结果", rows, real_scores=real_scores, show_changes=False)
    return results

# -------------------- Stage-2：增量优化（每个算法使用自己的 Stage-1 解作为 prev_solution） -------------------- #
def solve_phase2_per_algorithm(
        scenario: str,
        init_result: Dict[str, Any],
        stage1_results: Dict[str, Dict[str, Any]],
        init_rank_score_common,
        init_rank_score_expert,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Stage-2：动态优化（关键改动）
      - 只做一次 inc + precompute(updated)，得到统一的 updated pack2 和 ctx_eval
      - 对每个算法 alg：
          prev_solution = stage1_results[alg].solution
          构建独立的 DynamicHoneypotOptimizationProblem(prev_solution=prev_solution)
          仅运行该算法自己的 solver_class
    """
    print("\n[Stage 2] 增量节点评估（新增节点）")
    inc = run_incremental_nodes_eval(scenario, init_result)
    if not inc.get("success"):
        raise RuntimeError("增量节点评估失败")

    nodes = inc["result"]
    edges = inc["edges"]
    honeypot_rank_common = inc["honeypot_rank_common"]
    honeypot_rank_expert = inc["honeypot_rank_expert"]

    print("[Stage 2] 重新预计算吸引力矩阵（updated）")
    pre2 = precompute_matrix_updated_honey(
        scenario,
        nodes,
        edges,
        honeypot_rank_common,
        honeypot_rank_expert,
    )
    if not pre2.get("success"):
        raise RuntimeError(f"Stage 2 预计算失败: {pre2.get('error')}")

    pack2 = pre2
    try:
        dynrank_api._precomputed_data.setdefault(scenario, {})[dynrank_api.STAGE_UPDATED] = pack2
    except Exception:
        pass

    # escape 参数（如有）
    try:
        global_cfg, _ = load_config(scenario)
        esc_cfg = global_cfg.get("honeypot_escape", {}) or {}
        esc_common = float(esc_cfg.get("common", 0.0) or 0.0)
        esc_expert = float(esc_cfg.get("expert", 0.0) or 0.0)
    except Exception:
        esc_common = esc_expert = 0.0

    ctx_eval = {
        "nodes": nodes,
        "edges": edges,
        "honeypot_rank_common": honeypot_rank_common,
        "honeypot_rank_expert": honeypot_rank_expert,
        "honeypot_escape_common": esc_common,
        "honeypot_escape_expert": esc_expert,
    }

    # 用于一致候选回灌（可选）
    try:
        meta2 = (pack2.get("metadata") or {})
        updated_cands = list(map(int, meta2.get("candidate_positions") or []))
    except Exception:
        updated_cands = []

    def build_dynamic_problem(prev_solution: List[int]) -> DynamicHoneypotOptimizationProblem:
        prev_solution = [int(x) for x in (prev_solution or [])]

        problem_dyn = None
        ctor_trials = [
            dict(
                scenario=scenario,
                prev_solution=prev_solution,
                init_rank_score_common=honeypot_rank_common,
                init_rank_score_expert=honeypot_rank_expert,
            ),
            dict(scenario=scenario, prev_solution=prev_solution),
            dict(scenario=scenario),
            dict(
                scenario=scenario,
                init_rank_score_common=honeypot_rank_common,
                init_rank_score_expert=honeypot_rank_expert,
            ),
        ]
        for kwargs in ctor_trials:
            try:
                problem_dyn = DynamicHoneypotOptimizationProblem(**kwargs)
                break
            except TypeError:
                continue
        if problem_dyn is None:
            raise RuntimeError("DynamicHoneypotOptimizationProblem 构造失败：签名不匹配")

        # 强制写入 prev_solution，确保 run_algorithm_with_timeout 能统计 used_changes
        try:
            setattr(problem_dyn, "prev_solution", prev_solution)
        except Exception:
            pass

        # 标记动态（若类里没写，也强制给上）
        try:
            setattr(problem_dyn, "change_size", True)
        except Exception:
            pass

        # 候选注入 + load
        problem_dyn._external_candidate_positions = [int(x) for x in (pack2.get("candidate_positions") or [])]
        problem_dyn.load_data()

        # precomputed 注入（RIPS 用）
        problem_dyn.attach_rips_precomputed(pack2)

        # updated eval 上下文
        problem_dyn.set_updated_eval_kwargs(
            nodes=nodes,
            edges=edges,
            honeypot_escape_common=esc_common,
            honeypot_escape_expert=esc_expert,
        )

        # （可选）回灌 metadata.candidate_positions，统一候选来源
        if updated_cands:
            try:
                problem_dyn.candidate_positions = updated_cands
            except Exception:
                pass

        return problem_dyn

    # --------- Stage-2：逐算法运行（prev_solution=各自 Stage-1 解） --------- #
    results: Dict[str, Dict[str, Any]] = {}
    rows: List[Tuple[str, Dict[str, Any]]] = []

    # 用 updated pack2 的候选规模作为 max_combination_size（每个 problem_dyn 都一致）
    # 但为了稳妥，这里对每个 problem_dyn 再取一次 candidate_count
    for alg_name, solver_class, timeout in STAGE_ALGORITHMS:
        s1 = stage1_results.get(alg_name) or {}
        if not s1.get("success") or not (s1.get("solution") or []):
            results[alg_name] = {
                "success": False,
                "algorithm": alg_name,
                "error": "no stage1 solution (cannot warm-start stage2)",
                "solve_time": None,
                "timeout_occurred": False,
                "stdout": "",
                "stderr": "",
                "debug_log_path": None,
                "statistics": {},
            }
            rows.append((alg_name, results[alg_name]))
            continue

        prev_solution = list(s1.get("solution") or [])
        try:
            problem_dyn = build_dynamic_problem(prev_solution)
        except Exception as e:
            results[alg_name] = {
                "success": False,
                "algorithm": alg_name,
                "error": f"build dynamic problem failed: {e}",
                "solve_time": None,
                "timeout_occurred": False,
                "stdout": "",
                "stderr": "",
                "debug_log_path": None,
                "statistics": {},
            }
            rows.append((alg_name, results[alg_name]))
            continue

        candidate_count = len(getattr(problem_dyn, "candidate_positions", []) or [])
        res = run_algorithm_with_timeout(
            alg_name, solver_class, problem_dyn, candidate_count, timeout,
            stage_label=f"stage2_{_safe_stage_label(alg_name)}",
        )
        if not isinstance(res, dict):
            res = {"success": False, "algorithm": alg_name, "error": "non-dict result"}
        results[alg_name] = res
        rows.append((alg_name, res))

    # --------- Stage-2：真实评估（updated evaluator） --------- #
    real_scores: Dict[str, Optional[Tuple[float, float]]] = {}
    for alg_name, res in results.items():
        if res.get("success"):
            strategy = list(res.get("solution") or [])
            real_scores[alg_name] = _evaluate_stage2_metrics(
                scenario,
                strategy,
                ctx_eval,
                init_rank_score_common,
                init_rank_score_expert,
            )
        else:
            real_scores[alg_name] = None

    _pretty_print_stage_summary(
        "Stage 2 结果（每算法使用自身 Stage 1 解作为 prev_solution）",
        rows,
        real_scores=real_scores,
        show_changes=True,
    )

    return results, ctx_eval

# -------------------- 选择最优 -------------------- #
def pick_best(results: Dict[str, Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    best_name = None
    best_obj = -1e99
    best = {}
    for name, r in results.items():
        if r.get("success") and isinstance(r.get("objective_value"), (int, float)):
            if r["objective_value"] > best_obj:
                best_obj = r["objective_value"]
                best_name = name
                best = r
    return best_name or "N/A", best

def pick_worst(results: Dict[str, Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    worst_name = None
    worst_obj = float("inf")
    worst = {}
    for name, r in results.items():
        if r.get("success") and isinstance(r.get("objective_value"), (int, float)):
            if r["objective_value"] < worst_obj:
                worst_obj = r["objective_value"]
                worst_name = name
                worst = r
    return worst_name or "N/A", worst

# -------------------- 评估封装 -------------------- #
def evaluate_strategy_stage1(
        scenario: str,
        strategy: List[int],
        init_rank_score_common,
        init_rank_score_expert,
        *,
        title: str,
):
    """Stage 1：用静态评估函数"""
    try:
        metrics = _evaluate_stage1_metrics(
            scenario,
            strategy,
            init_rank_score_common,
            init_rank_score_expert,
        )
        if metrics is None:
            raise RuntimeError("evaluation failed")
        rc, re_ = metrics
        print(f"[{title}] share_risk_common={_format_float(rc)} | "
              f"share_risk_expert={_format_float(re_)}")
    except Exception as e:
        print(f"[{title}] 评估失败: {e}")

def evaluate_strategy_stage2(
        scenario: str,
        strategy: List[int],
        ctx: Dict[str, Any],
        init_rank_score_common,
        init_rank_score_expert,
        *,
        title: str,
):
    """Stage 2：用动态评估函数"""
    try:
        metrics = _evaluate_stage2_metrics(
            scenario,
            strategy,
            ctx,
            init_rank_score_common,
            init_rank_score_expert,
        )
        if metrics is None:
            raise RuntimeError("evaluation failed")
        rc, re_ = metrics
        print(f"[{title}] share_risk_common={_format_float(rc)} | "
              f"share_risk_expert={_format_float(re_)}")
    except Exception as e:
        print(f"[{title}] 评估失败: {e}")

def _evaluate_stage1_metrics(
    scenario: str,
    strategy: List[int],
    init_rank_score_common,
    init_rank_score_expert,
) -> Optional[Tuple[float, float]]:
    if not strategy:
        return None
    try:
        res = run_eval_with_honeypots(
            scenario=scenario,
            honeypot_strategy=strategy,
            init_rank_score_common=init_rank_score_common,
            init_rank_score_expert=init_rank_score_expert,
            visualize_pdf=False,
            pdf_path=None,
        )
    except Exception:
        return None
    return _extract_total(res, "common"), _extract_total(res, "expert")

def _evaluate_stage2_metrics(
    scenario: str,
    strategy: List[int],
    ctx: Dict[str, Any],
    init_rank_score_common,
    init_rank_score_expert,
) -> Optional[Tuple[float, float]]:
    if not strategy:
        return None
    nodes = ctx["nodes"]
    edges = ctx["edges"]
    hp_rank_common = ctx["honeypot_rank_common"]
    hp_rank_expert = ctx["honeypot_rank_expert"]
    esc_common = ctx.get("honeypot_escape_common", 0.0)
    esc_expert = ctx.get("honeypot_escape_expert", 0.0)
    try:
        res = run_eval_with_honeypots_updated(
            nodes,
            edges,
            strategy,
            hp_rank_common,
            hp_rank_expert,
            honeypot_escape_common=esc_common,
            honeypot_escape_expert=esc_expert,
        )
    except TypeError:
        try:
            res = run_eval_with_honeypots_updated(
                scenario,
                strategy,
                nodes,
                edges,
                init_rank_score_common,
                init_rank_score_expert,
            )
        except Exception:
            return None
    except Exception:
        return None
    return _extract_total(res, "common"), _extract_total(res, "expert")

# -------------------- 主入口 -------------------- #
def main(scenario: str):
    if not check_scenario_config(scenario):
        sys.exit(1)

    print("\n[Step 1/6] 初始评估")
    init_result = run_initial_analysis(scenario)
    if not init_result.get("success"):
        print("❌ 初始评估失败，退出")
        sys.exit(1)

    init_rank_score_common = init_result["initial_rank_scores_common"]
    init_rank_score_expert = init_result["initial_rank_scores_expert"]

    # Stage-1
    stage1_results = solve_phase1(scenario, init_rank_score_common, init_rank_score_expert)

    name1, best1 = pick_best(stage1_results)
    if best1.get("success"):
        print(f"[Stage 1] 最优算法：{name1} | obj={_format_float(best1.get('objective_value'), 6)}")
        if best1.get("debug_log_path"):
            print(f"[Stage 1] SegMIP 日志: {best1['debug_log_path']}")
        evaluate_strategy_stage1(
            scenario,
            list(best1.get("solution") or []),
            init_rank_score_common, init_rank_score_expert,
            title="Stage 1 最优解评估（静态）",
        )
    else:
        print("[WARN] Stage 1 无可用解（检查约束与候选集）")

    # Stage-2（动态）：每个算法用自己的 Stage-1 解作为 prev_solution
    stage2_results, stage2_ctx = solve_phase2_per_algorithm(
        scenario=scenario,
        init_result=init_result,
        stage1_results=stage1_results,
        init_rank_score_common=init_rank_score_common,
        init_rank_score_expert=init_rank_score_expert,
    )

    name2, best2 = pick_best(stage2_results)
    if best2.get("success"):
        print(f"[Stage 2] 最优算法：{name2} | obj={_format_float(best2.get('objective_value'), 6)}")
        if best2.get("debug_log_path"):
            print(f"[Stage 2] SegMIP 日志: {best2['debug_log_path']}")

        evaluate_strategy_stage2(
            scenario,
            list(best2.get("solution") or []),
            stage2_ctx,
            init_rank_score_common, init_rank_score_expert,
            title="Stage 2 最优解评估（动态）",
        )
    else:
        print("[WARN] Stage 2 无可用解")

    print("\n✅ 全流程完成")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SegMIP two-stage honeypot deployment pipeline")
    parser.add_argument("--scenario", default="S3", help="Scenario name defined in dynrank/config/scenarios.json")
    args = parser.parse_args()

    main(args.scenario)
