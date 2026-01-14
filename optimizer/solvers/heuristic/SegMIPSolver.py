# -*- coding: utf-8 -*-
"""
SegMIP3Solver — 三段式 SegMIP（静态：严格分段预算；动态：K-exchange 约束，按段切配K）

精简版说明：
- 去掉日志与调试相关代码；
- 去掉与核心行为无关的细粒度统计（如分段耗时、日志路径等）；
- 保留核心功能：静态三段式 + 动态 K-exchange，两种模式的行为与原版保持一致。
"""
from __future__ import annotations

import sys
import time
import random
from pathlib import Path
import dataclasses
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

project_root = Path(__file__).parent.parent.parent.parent.resolve()
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

NEG_INF = -1e18
EPS = 1e-12

try:
    from optimizer.core.base_solver import BaseSolver
    from optimizer.core.problem import HoneypotOptimizationProblem
except Exception:  # pragma: no cover
    BaseSolver = object  # type: ignore
    HoneypotOptimizationProblem = object  # type: ignore

# 后端
_HAS_GUROBI = False
_HAS_ORTOOLS = False
_HAS_PULP = False
try:
    import gurobipy as gp  # type: ignore
    from gurobipy import GRB  # type: ignore
    _HAS_GUROBI = True
except Exception:
    pass
try:
    from ortools.linear_solver import pywraplp  # type: ignore
    _HAS_ORTOOLS = True
except Exception:
    pass
try:
    import pulp  # type: ignore
    _HAS_PULP = True
except Exception:
    pass


def _as_int_dict(data: Optional[Dict]) -> Dict[int, float]:
    if not isinstance(data, dict):
        return {}
    out: Dict[int, float] = {}
    for k, v in data.items():
        try:
            out[int(k)] = float(v)
        except Exception:
            continue
    return out


def _sorted_tuple(S: Set[int] | List[int]) -> Tuple[int, ...]:
    return tuple(sorted(int(x) for x in S))


@dataclass
class SolverData:
    candidates: List[int]
    values: Dict[int, float]     # proxy 值（cer*common + (1-cer)*expert）
    costs: Dict[int, int]
    is_host: Dict[int, bool]
    budget: int
    min_host: int
    min_service: int
    cer: float


class SegMIPSolver(BaseSolver):
    """SegMIP3（静态：严格分段预算；动态：K-exchange；按段切配K）"""

    def __init__(
        self,
        problem: HoneypotOptimizationProblem,
        rng_seed: int = 42,
        debug: bool = True,                      # 保留签名兼容，但已不使用
        debug_log_file: Optional[str] = None,    # 仅用于写调试日志（不会影响算法）
        # —— 段预算配置（静态用） —— #
        seg_ratios: Tuple[float, float, float] = (0.25, 0.30, 0.45),
        # —— 求解域与时限 —— #
        topk_cap: Optional[int] = None,     # None=全域；否则按 ratio 取 TopK（静态）
        per_segment_time_s: float = 0.6,    # 单段 MIP 软时限（秒，静态）
        per_segment_time_s_dynamic: float = 10.0,  # 动态阶段单段 MIP 软时限（秒）
        # —— 评估预算/策略 —— #
        eval_budget: int = 1_000_000,       # 真实评估总预算（含 Δ 与段末 evaluate）
        # —— Δ 计算的域裁剪（静态第 2/3 段） —— #
        delta_pool_factor: float = 15.0,    # 评估池大小 ~ factor * B_seg
        delta_pool_min: int = 80,           # Δ 评估池下限
        delta_pool_cap: int = 3000,         # Δ 评估池上限
        # —— MIP 后端 —— #
        backend: str = "auto",              # auto|gurobi|ortools|pulp|none（none=贪心兜底，仅用于静态）
        # —— 动态段域裁剪因子 —— #
        k_pool_multiplier: int = 30,        # 动态：add/drop 池 ≈ multiplier * K_rem
        k_pool_min: int = 50,               # 动态：池大小下限
        k_pool_cap: int = 2000,             # 动态：池大小上限（单侧）
        # —— 动态阶段 K 切分与结转 —— #
        k_seg_ratios: Tuple[float, float, float] = (0.25, 0.30, 0.45),
        k_carry_forward: bool = True,
    ):
        super().__init__(problem)
        self._rng = random.Random(int(rng_seed))

        # 配置
        self.seg_ratios = tuple(float(x) for x in seg_ratios)
        self.topk_cap = int(topk_cap) if topk_cap is not None else None
        self.per_segment_time_s = float(max(0.1, per_segment_time_s))
        self.per_segment_time_s_dynamic = float(max(0.1, per_segment_time_s_dynamic))
        self.eval_budget = int(max(1, eval_budget))
        self.delta_pool_factor = float(max(1.0, delta_pool_factor))
        self.delta_pool_min = int(max(10, delta_pool_min))
        self.delta_pool_cap = int(max(self.delta_pool_min, delta_pool_cap))
        self.backend = str(backend).lower()
        self.k_pool_multiplier = int(max(4, k_pool_multiplier))
        self.k_pool_min = int(max(10, k_pool_min))
        self.k_pool_cap = int(max(50, k_pool_cap))
        self.k_seg_ratios = tuple(float(x) for x in k_seg_ratios)
        self.k_carry_forward = bool(k_carry_forward)

        # 运行态
        self._values: Dict[int, float] = {}
        self._costs: Dict[int, int] = {}
        self._is_host_map: Dict[int, bool] = {}
        self._budget: int = 0
        self._cer: float = 0.5

        # 评估缓存
        self._eval_cache: Dict[Tuple[int, ...], Tuple[float, float]] = {}
        self._eval_used: int = 0

        # 日志（仅记录，不影响求解逻辑）
        self._debug_log_file: Optional[Path] = Path(debug_log_file) if debug_log_file else None

    # ---------- 外部入口 ----------
    def solve(self) -> Dict[str, any]:  # type: ignore[override]
        t0 = time.time()
        try:
            data = self._build_data()
            self._log(f"solve-start | cand={len(data.candidates)}, budget={data.budget}, "
                      f"min_host={data.min_host}, min_service={data.min_service}, cer={data.cer}")
            if not data.candidates or data.budget <= 0:
                return self._fail("no candidates or budget", t0)

            # 统一候选裁剪（防止域爆炸）
            candidates_all = self._maybe_shrink_domain(data.candidates, data)
            self._log(f"domain-after-shrink | cand_all={len(candidates_all)}")

            # 动态模式：有 prev_solution 时走 K-exchange
            if self._is_dynamic_mode():
                data = dataclasses.replace(data, candidates=candidates_all)  # type: ignore
                out = self._solve_dynamic(data)
                out.setdefault("solve_time", time.time() - t0)
                return out

            # ===== 静态路径（严格分段预算；不做换仓） =====
            B1, B2, B3 = self._split_budget3(data)

            domain_all = list(candidates_all)

            S: Set[int] = set()
            best_obj, _ = self._eval_or_cache(S)  # 通常为 0
            seg_budget_list = [B1, B2, B3]

            # 段1：proxy
            S, used1, best_obj = self._run_segment(
                stage=1, S_base=S, domain_all=domain_all, B_seg=seg_budget_list[0],
                data=data, weights_kind="proxy"
            )
            carry1 = max(0, seg_budget_list[0] - used1)
            seg_budget_list[1] += carry1

            # 段2：Δ
            S, used2, best_obj = self._run_segment(
                stage=2, S_base=S, domain_all=domain_all, B_seg=seg_budget_list[1],
                data=data, weights_kind="delta"
            )
            carry2 = max(0, seg_budget_list[1] - used2)
            seg_budget_list[2] += carry2

            # 段3：Δ
            S, used3, best_obj = self._run_segment(
                stage=3, S_base=S, domain_all=domain_all, B_seg=seg_budget_list[2],
                data=data, weights_kind="delta"
            )

            final_obj, final_pct = self._eval_or_cache(S)
            final_cost = self._sum_cost(S)
            self._log(f"solve-end | success=True, cost={final_cost}/{data.budget}, "
                      f"obj={final_obj}, pct={final_pct}, sol_len={len(S)}")

            return {
                "success": True,
                "algorithm": "segmip3_strict_split",
                "solution": sorted(S),
                "objective_value": float(final_obj),
                "final_risk_pct": float(final_pct),
                "solve_time": time.time() - t0,
                "statistics": {
                    "budget_used": final_cost,
                    "budget": data.budget,
                },
            }
        except Exception as e:
            self._log(f"solve-exception: {e}")
            return self._fail(f"solver crash: {e}", t0)

    # ====================== 动态路径（K-exchange；按段切配K） ======================

    def _is_dynamic_mode(self) -> bool:
        """仅在第二阶段（prev_solution 非空）进入动态分支。"""
        prev = getattr(self.problem, "prev_solution", None)
        return isinstance(prev, list) and len(prev) > 0

    def _solve_dynamic(self, data: SolverData) -> Dict[str, any]:
        cons = getattr(self.problem, "constraints", {}) or {}
        max_changes = int(cons.get("max_changes", 0) or 0)
        count_add_only = bool(getattr(self.problem, "count_add_only", False))
        prev_sol = list(getattr(self.problem, "prev_solution", []) or [])
        prev = [int(x) for x in prev_sol if int(x) in set(data.candidates)]
        S: Set[int] = set(prev)

        cost_prev = self._sum_cost(S)
        Krem = max(0, int(max_changes))
        domain_all = list(data.candidates)
        self._log(f"dynamic-begin | Krem={Krem}, prev_cost={cost_prev}, domain={len(domain_all)}")

        # —— 按比例切配 K（仅作为“初始建议”）；若 k_carry_forward=True，则每段都可拿剩余全部 —— #
        K1, K2, K3 = self._split_k3(Krem)
        K_total = Krem

        # ---------------- 段 1（proxy） ----------------
        k_cap1 = min(Krem, K_total if self.k_carry_forward else K1)
        if k_cap1 > 0 and Krem > 0:
            add_pool, drop_pool = self._shrink_domain_for_k(
                S, domain_all, k_cap1, add_only=count_add_only
            )

            add_gain = {j: float(max(0.0, self._values.get(j, 0.0))) for j in add_pool}
            drop_loss = (
                {i: float(max(0.0, self._values.get(i, 0.0))) for i in drop_pool}
                if not count_add_only else {}
            )

            obj0, _ = self._eval_or_cache(S)
            S1, used1_raw, _ = self._solve_segment_kchange_mip(
                S, add_gain, drop_loss, k_cap1, count_add_only, self.per_segment_time_s_dynamic
            )
            obj1, _ = self._eval_or_cache(S1)

            if obj1 > obj0 and used1_raw > 0:
                used1 = min(Krem, used1_raw)
                S = S1
                Krem -= used1
                if self.k_carry_forward:
                    leftover1 = max(0, k_cap1 - used1)
                    K2 += leftover1
            else:
                # 整段未用 K，若允许结转，则给到下一段
                if self.k_carry_forward:
                    K2 += k_cap1

        # ---------------- 段 2（Δ 单点边际） ----------------
        k_cap2 = min(Krem, K_total if self.k_carry_forward else K2)
        if k_cap2 > 0 and Krem > 0:
            add_pool, drop_pool = self._shrink_domain_for_k(
                S, domain_all, k_cap2, add_only=count_add_only
            )
            add_gain, drop_loss = self._stage_coeffs_delta(
                S, add_pool, drop_pool, add_only=count_add_only
            )

            obj1, _ = self._eval_or_cache(S)
            S2, used2_raw, _ = self._solve_segment_kchange_mip(
                S, add_gain, drop_loss, k_cap2, count_add_only, self.per_segment_time_s_dynamic
            )
            obj2, _ = self._eval_or_cache(S2)

            if obj2 > obj1 and used2_raw > 0:
                used2 = min(Krem, used2_raw)
                S = S2
                Krem -= used2
                if self.k_carry_forward:
                    leftover2 = max(0, k_cap2 - used2)
                    K3 += leftover2
            else:
                if self.k_carry_forward:
                    K3 += k_cap2

        # ---------------- 段 3（Δ 单点边际） ----------------
        k_cap3 = min(Krem, K_total if self.k_carry_forward else K3)
        if k_cap3 > 0 and Krem > 0:
            add_pool, drop_pool = self._shrink_domain_for_k(
                S, domain_all, k_cap3, add_only=count_add_only
            )
            add_gain, drop_loss = self._stage_coeffs_delta(
                S, add_pool, drop_pool, add_only=count_add_only
            )

            obj2, _ = self._eval_or_cache(S)
            S3, used3_raw, _ = self._solve_segment_kchange_mip(
                S, add_gain, drop_loss, k_cap3, count_add_only, self.per_segment_time_s_dynamic
            )
            obj3, _ = self._eval_or_cache(S3)

            if obj3 > obj2 and used3_raw > 0:
                used3 = min(Krem, used3_raw)
                S = S3
                Krem -= used3

        # --------- 若仍有剩余改动额度且预算未满，尝试贪心补齐（仅新增，不降目标值） ---------
        if Krem > 0:
            slack = data.budget - self._sum_cost(S)
            if slack > 0:
                add_pool_full = [j for j in domain_all if j not in S]
                add_pool, _ = self._shrink_domain_for_k(
                    S, add_pool_full, Krem, add_only=True
                )
                if add_pool:
                    add_gain = self._compute_full_deltas(S, add_pool)
                    ranked = sorted(
                        [j for j in add_pool if add_gain.get(j, 0.0) > 0.0],
                        key=lambda j: (add_gain.get(j, 0.0) / max(1, self._costs.get(j, 1))),
                        reverse=True,
                    )
                    added: List[int] = []
                    for j in ranked:
                        if len(added) >= Krem:
                            break
                        cj = self._costs.get(j, 0)
                        if cj <= 0 or cj > slack:
                            continue
                        S.add(j)
                        slack -= cj
                        added.append(j)
                        if slack <= 0:
                            break
                    if added:
                        Krem = max(0, Krem - len(added))

        # 终态评估与停止原因
        if Krem <= 0:
            stop_reason = "K_exhausted"
        elif self._eval_used >= self.eval_budget:
            stop_reason = "eval_budget_cap"
        else:
            stop_reason = "segments_done"

        final_obj, final_pct = self._eval_or_cache(S)
        used_changes = int(max_changes) - int(Krem)
        final_cost = self._sum_cost(S)
        self._log(
            f"dynamic-end | obj={final_obj}, pct={final_pct}, sol_len={len(S)}, "
            f"Krem_final={Krem}, used_changes={used_changes}, cost={final_cost}/{self._budget}"
        )

        return {
            "success": True,
            "algorithm": "segmip3_dynamic_kchange",
            "solution": sorted(S),
            "objective_value": float(final_obj),
            "final_risk_pct": float(final_pct),
            "statistics": {
                "used_changes": used_changes,
                "budget_used": final_cost,
                "budget": self._budget,
            },
        }

    # ---------- 动态：池裁剪（由 K 驱动的窄域；add_only 不返回 drop_pool） ----------
    def _shrink_domain_for_k(
        self,
        S_base: Set[int],
        domain_all: List[int],
        K_rem: int,
        add_only: bool = False,
    ) -> Tuple[List[int], List[int]]:
        pool = max(self.k_pool_min, min(self.k_pool_cap, self.k_pool_multiplier * max(1, K_rem)))
        # Less aggressive pruning: keep a larger fraction of the dynamic domain.
        pool = max(pool, int(len(domain_all) * 0.5))
        base = set(S_base)
        add_pool_all = [j for j in domain_all if j not in base]
        add_sorted = sorted(
            add_pool_all,
            key=lambda j: (self._ratio(j), self._values.get(j, 0.0)),
            reverse=True,
        )
        if add_only:
            return add_sorted[:pool], []
        drop_pool_all = list(base)
        drop_sorted = sorted(
            drop_pool_all,
            key=lambda j: (self._ratio(j), self._values.get(j, 0.0)),
        )
        return add_sorted[:pool], drop_sorted[:pool]

    # ---------- 动态：真实单点边际（只算小域；add_only 不需要 drop_loss） ----------
    def _stage_coeffs_delta(
        self,
        S_base: Set[int],
        add_pool: List[int],
        drop_pool: List[int],
        add_only: bool = False,
    ) -> Tuple[Dict[int, float], Dict[int, float]]:
        add_d = self._compute_full_deltas(S_base, add_pool)       # j -> Δ_add
        add_d = {j: float(max(0.0, add_d.get(j, 0.0))) for j in add_pool}
        if add_only:
            return add_d, {}
        drop_d_full = self._compute_drop_deltas(S_base)           # i -> Δ_drop
        drop_d = {i: float(max(0.0, drop_d_full.get(i, 0.0))) for i in drop_pool}
        return add_d, drop_d

    # ---------- 动态：K-exchange 小 MIP ----------
    def _solve_segment_kchange_mip(
        self,
        S_base: Set[int],
        add_gain: Dict[int, float],
        drop_loss: Dict[int, float],
        K_rem: int,
        count_add_only: bool,
        time_limit_s: float,
    ) -> Tuple[Set[int], int, str]:
        add_cands = sorted(set(add_gain.keys()))
        drop_cands = sorted(set(drop_loss.keys()))
        if K_rem <= 0 or (not add_cands and (count_add_only or not drop_cands)):
            return set(S_base), 0, "skip"

        curH = sum(1 for x in S_base if self._is_host_map.get(x, False))
        curS = len(S_base) - curH
        Hmin = int(self.problem.constraints.get("min_host_honeypots", 0))
        Smin = int(self.problem.constraints.get("min_service_honeypots", 0))
        B = int(self.problem.constraints.get("resource_budget", 0))
        cost_prev = self._sum_cost(S_base)

        # ---------- add_only：只增、不删；预算 ≤ B ----------
        if count_add_only:
            # Gurobi
            if self.backend in ("auto", "gurobi") and _HAS_GUROBI:
                try:
                    model = gp.Model(f"seg_kchange_addonly_{K_rem}")
                    model.setParam("OutputFlag", 0)
                    model.setParam("TimeLimit", int(max(0.1, time_limit_s) * 1000))
                    a = {j: model.addVar(vtype=GRB.BINARY, name=f"a_{j}") for j in add_cands}
                    model.setObjective(sum(add_gain[j] * a[j] for j in add_cands), GRB.MAXIMIZE)
                    model.addConstr(sum(a.values()) <= int(K_rem))
                    model.addConstr(cost_prev + sum(self._costs[j] * a[j] for j in add_cands) <= B)
                    isH_add = {j: 1 if self._is_host_map.get(j, False) else 0 for j in add_cands}
                    isS_add = {j: 1 - isH_add[j] for j in add_cands}
                    model.addConstr(curH + sum(isH_add[j] * a[j] for j in add_cands) >= Hmin)
                    model.addConstr(curS + sum(isS_add[j] * a[j] for j in add_cands) >= Smin)
                    model.optimize()
                    if model.Status in (GRB.OPTIMAL, GRB.TIME_LIMIT):
                        A = {j for j in add_cands if a[j].X > 0.5}
                        S_new = set(S_base) | A
                        if self._sum_cost(S_new) > B:
                            model.dispose()
                            return set(S_base), 0, "feasible_but_budget"
                        model.dispose()
                        return S_new, len(A), "mip-gurobi-addonly"
                    model.dispose()
                except Exception:
                    pass
            # OR-Tools
            if self.backend in ("auto", "ortools") and _HAS_ORTOOLS:
                try:
                    solver = pywraplp.Solver.CreateSolver('CBC_MIXED_INTEGER_PROGRAMMING')
                    if solver is not None:
                        a = {j: solver.BoolVar(f"a_{j}") for j in add_cands}
                        solver.Maximize(sum(add_gain[j] * a[j] for j in add_cands))
                        solver.Add(sum(a.values()) <= int(K_rem))
                        solver.Add(cost_prev + sum(self._costs[j] * a[j] for j in add_cands) <= B)
                        isH_add = {j: 1 if self._is_host_map.get(j, False) else 0 for j in add_cands}
                        isS_add = {j: 1 - isH_add[j] for j in add_cands}
                        solver.Add(curH + sum(isH_add[j] * a[j] for j in add_cands) >= Hmin)
                        solver.Add(curS + sum(isS_add[j] * a[j] for j in add_cands) >= Smin)
                        solver.SetTimeLimit(int(max(0.1, time_limit_s) * 1000))
                        st = solver.Solve()
                        if st in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
                            A = {j for j in add_cands if a[j].solution_value() > 0.5}
                            S_new = set(S_base) | A
                            if self._sum_cost(S_new) > B:
                                return set(S_base), 0, "feasible_but_budget"
                            return S_new, len(A), "mip-ortools-addonly"
                except Exception:
                    pass

            # PuLP
            if self.backend in ("auto", "pulp") and _HAS_PULP:
                prob = pulp.LpProblem("seg_kchange_addonly", pulp.LpMaximize)
                a = {j: pulp.LpVariable(f"a_{j}", 0, 1, cat=pulp.LpBinary) for j in add_cands}
                prob += pulp.lpSum(add_gain[j] * a[j] for j in add_cands)
                prob += pulp.lpSum(a.values()) <= int(K_rem)
                prob += cost_prev + pulp.lpSum(self._costs[j] * a[j] for j in add_cands) <= B
                isH_add = {j: 1 if self._is_host_map.get(j, False) else 0 for j in add_cands}
                isS_add = {j: 1 - isH_add[j] for j in add_cands}
                prob += curH + pulp.lpSum(isH_add[j] * a[j] for j in add_cands) >= Hmin
                prob += curS + pulp.lpSum(isS_add[j] * a[j] for j in add_cands) >= Smin
                prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=max(1, int(time_limit_s))))
                A = {j for j in add_cands if (a[j].value() or 0) > 0.5}
                S_new = set(S_base) | A
                if self._sum_cost(S_new) > B:
                    return set(S_base), 0, "feasible_but_budget"
                return S_new, len(A), "mip-pulp-addonly"

            return set(S_base), 0, "skip"

        # ---------- symdiff：删+增；预算≤B（允许补齐缺口）；改动计数按“替换次数” ----------
        # Gurobi
        if self.backend in ("auto", "gurobi") and _HAS_GUROBI:
            try:
                model = gp.Model(f"seg_kchange_sym_{K_rem}")
                model.setParam("OutputFlag", 0)
                model.setParam("TimeLimit", int(max(0.1, time_limit_s) * 1000))
                a = {j: model.addVar(vtype=GRB.BINARY, name=f"a_{j}") for j in add_cands}
                d = {i: model.addVar(vtype=GRB.BINARY, name=f"d_{i}") for i in drop_cands}
                model.setObjective(
                    sum(add_gain[j] * a[j] for j in add_cands) -
                    sum(drop_loss[i] * d[i] for i in drop_cands),
                    GRB.MAXIMIZE
                )
                model.addConstr(sum(a.values()) + sum(d.values()) <= int(K_rem))
                model.addConstr(
                    cost_prev - sum(self._costs[i] * d[i] for i in drop_cands) +
                    sum(self._costs[j] * a[j] for j in add_cands) <= B
                )
                isH_add = {j: 1 if self._is_host_map.get(j, False) else 0 for j in add_cands}
                isH_drop = {i: 1 if self._is_host_map.get(i, False) else 0 for i in drop_cands}
                isS_add = {j: 1 - isH_add[j] for j in add_cands}
                isS_drop = {i: 1 - isH_drop[i] for i in drop_cands}
                model.addConstr(
                    curH - sum(isH_drop[i] * d[i] for i in drop_cands) +
                    sum(isH_add[j] * a[j] for j in add_cands) >= Hmin
                )
                model.addConstr(
                    curS - sum(isS_drop[i] * d[i] for i in drop_cands) +
                    sum(isS_add[j] * a[j] for j in add_cands) >= Smin
                )
                model.optimize()
                if model.Status in (GRB.OPTIMAL, GRB.TIME_LIMIT):
                    A = {j for j in add_cands if a[j].X > 0.5}
                    D = {i for i in drop_cands if d[i].X > 0.5}
                    S_new = (set(S_base) - D) | A
                    if self._sum_cost(S_new) <= B:
                        used = len(A) + len(D)
                        model.dispose()
                        return S_new, used, "mip-gurobi"
                model.dispose()
            except Exception:
                pass
        # OR-Tools
        if self.backend in ("auto", "ortools") and _HAS_ORTOOLS:
            try:
                solver = pywraplp.Solver.CreateSolver('CBC_MIXED_INTEGER_PROGRAMMING')
                if solver is not None:
                    a = {j: solver.BoolVar(f"a_{j}") for j in add_cands}
                    d = {i: solver.BoolVar(f"d_{i}") for i in drop_cands}
                    solver.Maximize(
                        sum(add_gain[j] * a[j] for j in add_cands) -
                        sum(drop_loss[i] * d[i] for i in drop_cands)
                    )
                    # 替换计数：分别限制新增和删除数量，等价于 max(|A|,|D|) ≤ K_rem
                    solver.Add(sum(a.values()) <= int(K_rem))
                    solver.Add(sum(d.values()) <= int(K_rem))
                    solver.Add(
                        cost_prev - sum(self._costs[i] * d[i] for i in drop_cands) +
                        sum(self._costs[j] * a[j] for j in add_cands) <= B
                    )
                    isH_add = {j: 1 if self._is_host_map.get(j, False) else 0 for j in add_cands}
                    isH_drop = {i: 1 if self._is_host_map.get(i, False) else 0 for i in drop_cands}
                    isS_add = {j: 1 - isH_add[j] for j in add_cands}
                    isS_drop = {i: 1 - isH_drop[i] for i in drop_cands}
                    solver.Add(
                        curH - sum(isH_drop[i] * d[i] for i in drop_cands) +
                        sum(isH_add[j] * a[j] for j in add_cands) >= Hmin
                    )
                    solver.Add(
                        curS - sum(isS_drop[i] * d[i] for i in drop_cands) +
                        sum(isS_add[j] * a[j] for j in add_cands) >= Smin
                    )
                    solver.SetTimeLimit(int(max(0.1, time_limit_s) * 1000))
                    st = solver.Solve()
                    if st in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
                        A = {j for j in add_cands if a[j].solution_value() > 0.5}
                        D = {i for i in drop_cands if d[i].solution_value() > 0.5}
                        S_new = (set(S_base) - D) | A
                        if self._sum_cost(S_new) > B:
                            return set(S_base), 0, "feasible_but_budget"
                        used = max(len(A), len(D))
                        return S_new, used, "mip-ortools"
            except Exception:
                pass

        # PuLP
        if self.backend in ("auto", "pulp") and _HAS_PULP:
            prob = pulp.LpProblem("seg_kchange_symdiff", pulp.LpMaximize)
            a = {j: pulp.LpVariable(f"a_{j}", 0, 1, cat=pulp.LpBinary) for j in add_cands}
            d = {i: pulp.LpVariable(f"d_{i}", 0, 1, cat=pulp.LpBinary) for i in drop_cands}
            prob += (pulp.lpSum(add_gain[j] * a[j] for j in add_cands) -
                     pulp.lpSum(drop_loss[i] * d[i] for i in drop_cands))
            # 替换计数：分别限制新增和删除数量
            prob += pulp.lpSum(a.values()) <= int(K_rem)
            prob += pulp.lpSum(d.values()) <= int(K_rem)
            prob += (
                cost_prev - pulp.lpSum(self._costs[i] * d[i] for i in drop_cands) +
                pulp.lpSum(self._costs[j] * a[j] for j in add_cands)
            ) <= B
            isH_add = {j: 1 if self._is_host_map.get(j, False) else 0 for j in add_cands}
            isH_drop = {i: 1 if self._is_host_map.get(i, False) else 0 for i in drop_cands}
            isS_add = {j: 1 - isH_add[j] for j in add_cands}
            isS_drop = {i: 1 - isH_drop[i] for i in drop_cands}
            prob += (curH - pulp.lpSum(isH_drop[i] * d[i] for i in drop_cands) +
                     pulp.lpSum(isH_add[j] * a[j] for j in add_cands)) >= Hmin
            prob += (curS - pulp.lpSum(isS_drop[i] * d[i] for i in drop_cands) +
                     pulp.lpSum(isS_add[j] * a[j] for j in add_cands)) >= Smin
            prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=max(1, int(time_limit_s))))
            A = {j for j in add_cands if (a[j].value() or 0) > 0.5}
            D = {i for i in drop_cands if (d[i].value() or 0) > 0.5}
            S_new = (set(S_base) - D) | A
            if self._sum_cost(S_new) > B:
                return set(S_base), 0, "feasible_but_budget"
            used = max(len(A), len(D))
            return S_new, used, "mip-pulp"

        return set(S_base), 0, "skip"

    # ====================== 静态路径 ======================

    def _run_segment(
        self,
        stage: int,
        S_base: Set[int],
        domain_all: List[int],
        B_seg: int,
        data: SolverData,
        weights_kind: str = "proxy",   # "proxy" | "delta"
    ) -> Tuple[Set[int], int, float]:
        base_cost = self._sum_cost(S_base)
        rem_global = data.budget - base_cost
        B_eff = max(0, min(int(B_seg), rem_global))
        if B_eff == 0:
            best_obj, _ = self._eval_or_cache(S_base)
            return set(S_base), 0, best_obj

        host_need = max(0, data.min_host - sum(1 for x in S_base if data.is_host.get(x, False)))
        svc_need = max(0, data.min_service - sum(1 for x in S_base if not data.is_host.get(x, False)))
        domain = [j for j in domain_all if j not in S_base]
        if weights_kind == "proxy":
            weights = {j: self._values.get(j, 0.0) for j in domain}
        else:  # "delta"
            domain = self._select_delta_pool(S_base, domain, data, B_eff, host_need, svc_need)
            if not domain:
                best_obj, _ = self._eval_or_cache(S_base)
                return set(S_base), 0, best_obj
            weights = self._compute_full_deltas(S_base, domain)
        S_mip, used_local, _ = self._solve_segment_once(
            base_S=S_base,
            domain=domain,
            weights=weights,
            B_local=B_eff,
            data=data,
            stage=stage,
            min_host_need=host_need,
            min_svc_need=svc_need,
        )
        obj_base, _ = self._eval_or_cache(S_base)
        obj_mip, _ = self._eval_or_cache(S_mip)

        if obj_mip > obj_base + EPS:
            S_cur = set(S_mip)
            cur_obj = obj_mip
            cur_used_local = used_local
        else:
            S_cur = set(S_base)
            cur_obj = obj_base
            cur_used_local = 0

        return set(S_cur), int(cur_used_local), float(cur_obj)

    def _select_delta_pool(
        self,
        S_base: Set[int],
        domain: List[int],
        data: SolverData,
        B_local: int,
        host_need: int,
        svc_need: int,
    ) -> List[int]:
        if not domain or B_local <= 0:
            return []
        base = set(S_base)
        remain = [j for j in domain if j not in base]
        if not remain:
            return []

        budget_hint = max(1, B_local)
        cap = int(self.delta_pool_factor * budget_hint)
        cap = max(self.delta_pool_min, min(self.delta_pool_cap, cap))
        cap = min(cap, len(remain))
        ranked = sorted(
            remain,
            key=lambda j: (self._ratio(j), self._values.get(j, 0.0)),
            reverse=True,
        )
        pool_set: Set[int] = set(ranked[:cap])

        # 若仍需满足 host/service 下界，确保各类至少带一点种子进入池
        if host_need > 0:
            host_ranked = [j for j in ranked if data.is_host.get(j, False)]
            pool_set.update(host_ranked[: max(1, host_need)])
        if svc_need > 0:
            svc_ranked = [j for j in ranked if not data.is_host.get(j, False)]
            pool_set.update(svc_ranked[: max(1, svc_need)])

        pool = list(pool_set)
        pool.sort(key=lambda j: (self._ratio(j), self._values.get(j, 0.0)), reverse=True)
        return pool

    def _maybe_shrink_domain(self, domain_all: List[int], data: SolverData) -> List[int]:
        """
        当候选数量剧增且未显式指定 topk_cap 时，自动做一次按比值筛选，避免 MIP 规模爆炸。
        """
        if not domain_all:
            return domain_all
        # 动态阶段：确保上一时刻的解不会被裁掉，否则会导致预算突然减少且无法补齐
        prev_keep: Set[int] = set()
        if self._is_dynamic_mode():
            try:
                prev_keep = {int(x) for x in getattr(self.problem, "prev_solution", []) if int(x) in set(domain_all)}
            except Exception:
                prev_keep = set()
        if self.topk_cap is not None:
            topk = self._select_topk_by_ratio(domain_all, data, cap_override=self.topk_cap)
            if prev_keep:
                top_set = set(topk)
                for p in sorted(prev_keep):
                    if p not in top_set:
                        topk.append(p)
            return topk
        # 自动阈值：候选超过 300 才触发，cap 按候选规模的 80% 截取，至少 80
        if len(domain_all) <= 300:
            if prev_keep:
                merged = list(dict.fromkeys(list(domain_all) + sorted(prev_keep)))
                return merged
            return domain_all
        cap = max(80, int(len(domain_all) * 0.8))
        cap = min(cap, len(domain_all))
        topk = self._select_topk_by_ratio(domain_all, data, cap_override=cap)
        if prev_keep:
            top_set = set(topk)
            for p in sorted(prev_keep):
                if p not in top_set:
                    topk.append(p)
        return topk

    def _solve_segment_once(
        self,
        base_S: Set[int],
        domain: List[int],
        weights: Dict[int, float],
        B_local: int,
        data: SolverData,
        stage: int,
        min_host_need: int,
        min_svc_need: int,
    ) -> Tuple[Set[int], int, str]:
        if B_local == 0 or not domain:
            return set(base_S), 0, "skip"

        if (self.backend == "auto" and (_HAS_GUROBI or _HAS_ORTOOLS or _HAS_PULP)) or self.backend in ("gurobi", "ortools", "pulp"):
            S_new, used, status = self._solve_mip_backend(
                base_S, domain, weights, B_local, data, stage, min_host_need, min_svc_need
            )
            if status != "fail":
                return S_new, used, status

        # 贪心兜底（静态 OK；动态分支不走这里）
        S_new = set(base_S)
        add_budget = 0
        rest = [j for j in domain if j not in S_new]
        rest.sort(key=lambda j: (weights.get(j, 0.0) / max(1, self._costs.get(j, 1))), reverse=True)

        def _pick(seq: List[int], need_cnt: int, pick_host: bool):
            nonlocal add_budget
            for j in seq:
                if (data.is_host.get(j, False) != pick_host) or (need_cnt <= 0):
                    continue
                cj = self._costs.get(j, 0)
                if add_budget + cj <= B_local:
                    S_new.add(j)
                    add_budget += cj
                    need_cnt -= 1
                if need_cnt <= 0:
                    break
            return need_cnt

        if min_host_need > 0:
            need = min_host_need
            need = _pick(rest, need, pick_host=True)
        if min_svc_need > 0:
            need = min_svc_need
            need = _pick(rest, need, pick_host=False)

        for j in rest:
            if j in S_new:
                continue
            cj = self._costs.get(j, 0)
            if add_budget + cj <= B_local:
                S_new.add(j)
                add_budget += cj
            if add_budget >= B_local:
                break

        return S_new, add_budget, "greedy"

    def _solve_mip_backend(
        self,
        base_S: Set[int],
        domain: List[int],
        weights: Dict[int, float],
        B_local: int,
        data: SolverData,
        stage: int,
        min_host_need: int,
        min_svc_need: int,
    ) -> Tuple[Set[int], int, str]:
        n = len(domain)
        w = [max(0.0, float(weights.get(j, 0.0))) for j in domain]
        c = [int(self._costs.get(j, 0)) for j in domain]
        isH = [1 if data.is_host.get(j, False) else 0 for j in domain]
        isS = [1 if not data.is_host.get(j, False) else 0 for j in domain]

        # Gurobi
        if self.backend in ("auto", "gurobi") and _HAS_GUROBI:
            try:
                model = gp.Model(f"seg{stage}_mip_gurobi")
                model.setParam("OutputFlag", 0)
                model.setParam("TimeLimit", int(max(0.1, self.per_segment_time_s) * 1000))
                x = [model.addVar(vtype=GRB.BINARY, name=f"x_{i}") for i in range(n)]
                model.addConstr(sum(c[i] * x[i] for i in range(n)) <= B_local)
                model.addConstr(sum(isH[i] * x[i] for i in range(n)) >= max(0, min_host_need))
                model.addConstr(sum(isS[i] * x[i] for i in range(n)) >= max(0, min_svc_need))
                model.setObjective(sum(w[i] * x[i] for i in range(n)), GRB.MAXIMIZE)
                model.optimize()
                if model.Status in (GRB.OPTIMAL, GRB.TIME_LIMIT):
                    pick = [i for i in range(n) if x[i].X > 0.5]
                    add_set = {domain[i] for i in pick}
                    S_new = set(base_S) | add_set
                    used_local = sum(c[i] for i in pick)
                    model.dispose()
                    return S_new, used_local, "mip"
                model.dispose()
            except Exception:
                pass

        # OR-Tools
        if self.backend in ("auto", "ortools") and _HAS_ORTOOLS:
            solver = pywraplp.Solver.CreateSolver('CBC_MIXED_INTEGER_PROGRAMMING')
            if solver is None:
                return set(base_S), 0, "fail"
            x = [solver.BoolVar(f"x_{i}") for i in range(n)]
            solver.Add(sum(c[i] * x[i] for i in range(n)) <= B_local)
            solver.Add(sum(isH[i] * x[i] for i in range(n)) >= max(0, min_host_need))
            solver.Add(sum(isS[i] * x[i] for i in range(n)) >= max(0, min_svc_need))
            solver.Maximize(sum(w[i] * x[i] for i in range(n)))
            solver.SetTimeLimit(int(max(0.1, self.per_segment_time_s) * 1000))
            status = solver.Solve()
            if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
                return set(base_S), 0, "fail"
            pick = [i for i in range(n) if x[i].solution_value() > 0.5]
            add_set = {domain[i] for i in pick}
            S_new = set(base_S) | add_set
            used_local = sum(c[i] for i in pick)
            return S_new, used_local, "mip"

        # PuLP
        if self.backend in ("auto", "pulp") and _HAS_PULP:
            prob = pulp.LpProblem(f"seg{stage}_mip", pulp.LpMaximize)
            x = [pulp.LpVariable(f"x_{i}", lowBound=0, upBound=1, cat=pulp.LpBinary) for i in range(n)]
            prob += pulp.lpSum(w[i] * x[i] for i in range(n))
            prob += pulp.lpSum(c[i] * x[i] for i in range(n)) <= B_local
            prob += pulp.lpSum(isH[i] * x[i] for i in range(n)) >= max(0, min_host_need)
            prob += pulp.lpSum(isS[i] * x[i] for i in range(n)) >= max(0, min_svc_need)
            prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=max(1, int(self.per_segment_time_s))))
            pick = [i for i in range(n) if (x[i].value() or 0) > 0.5]
            add_set = {domain[i] for i in pick}
            S_new = set(base_S) | add_set
            used_local = sum(c[i] for i in pick)
            return S_new, used_local, "mip"

        return set(base_S), 0, "fail"

    # ---------- Δ（加） ----------
    def _compute_full_deltas(self, S: Set[int], remain: List[int]) -> Dict[int, float]:
        base_obj, _ = self._eval_or_cache(S)
        deltas: Dict[int, float] = {}
        for j in remain:
            if self._eval_used >= self.eval_budget:
                break
            Sj = set(S)
            Sj.add(j)
            obj_j, _ = self._eval_or_cache(Sj)
            deltas[j] = float(max(0.0, obj_j - base_obj))
        return deltas

    # ---------- Δ（删） ----------
    def _compute_drop_deltas(self, S: Set[int]) -> Dict[int, float]:
        base_obj, _ = self._eval_or_cache(S)
        loss: Dict[int, float] = {}
        for i in list(S):
            if self._eval_used >= self.eval_budget:
                break
            Si = set(S)
            Si.remove(i)
            obj_i, _ = self._eval_or_cache(Si)
            loss[i] = float(max(0.0, base_obj - obj_i))
        return loss

    # ---------- 数据构建 ----------
    def _build_data(self) -> SolverData:
        pack = self._load_pack()
        meta = (pack.get("metadata") or {}) if isinstance(pack, dict) else {}
        cands = (
            meta.get("candidate_positions")
            or pack.get("candidate_positions")
            or getattr(self.problem, "candidate_positions", [])
        )
        candidates = sorted({int(j) for j in (cands or [])})

        cons = getattr(self.problem, "constraints", {}) or {}
        cer = float(cons.get("common_expert_ratio", 0.5) or 0.5)
        host_cost = int(cons.get("host_honeypot_cost", 2) or 2)
        svc_cost = int(cons.get("service_honeypot_cost", 1) or 1)
        budget = int(cons.get("resource_budget", 0) or 0)
        min_host = int(cons.get("min_host_honeypots", 0) or 0)
        min_svc = int(cons.get("min_service_honeypots", 0) or 0)

        share_c = _as_int_dict(meta.get("share_risk_common") or pack.get("share_risk_common"))
        share_e = _as_int_dict(meta.get("share_risk_expert") or pack.get("share_risk_expert"))

        values: Dict[int, float] = {}
        costs: Dict[int, int] = {}
        is_host: Dict[int, bool] = {}
        for j in candidates:
            vc = float(share_c.get(j, 0.0))
            ve = float(share_e.get(j, 0.0))
            values[j] = max(0.0, cer * vc + (1.0 - cer) * ve)
            h = self._is_host(j)
            is_host[j] = h
            costs[j] = host_cost if h else svc_cost

        self._values, self._costs, self._is_host_map = values, costs, is_host
        self._budget, self._cer = budget, cer
        try:
            pos_w = sum(1 for v in values.values() if v > 0)
            max_w = max(values.values()) if values else 0.0
            self._log(
                f"build_data | cand={len(candidates)}, pos_w={pos_w}, max_w={max_w}, "
                f"budget={budget}, min_host={min_host}, min_svc={min_svc}"
            )
        except Exception:
            pass

        return SolverData(candidates, values, costs, is_host, budget, min_host, min_svc, cer)

    def _load_pack(self) -> Dict:
        try:
            getter = getattr(self.problem, "get_rips_precomputed", None)
            return getter() if callable(getter) else {}
        except Exception:
            return {}

    # ---------- 预算拆分（静态） ----------
    def _split_budget3(self, data: SolverData) -> Tuple[int, int, int]:
        B = int(data.budget)
        r1, r2, r3 = self.seg_ratios
        B1 = max(0, int(round(B * r1)))
        B2 = max(0, int(round(B * r2)))
        B3 = max(0, B - B1 - B2)
        ones = sum(1 for j in data.candidates if self._costs.get(j, 0) == 1)
        if ones == 0:
            if B1 % 2 == 1:
                B1 ^= 1
            if B2 % 2 == 1:
                B2 ^= 1
            B3 = max(0, B - B1 - B2)
        if B1 + B2 + B3 != B:
            B3 = B - B1 - B2
        return B1, B2, B3

    # ---------- 动态：K 拆分 ----------
    def _split_k3(self, K: int) -> Tuple[int, int, int]:
        K = int(max(0, K))
        r1, r2, r3 = self.k_seg_ratios
        k1 = int(max(0, round(K * r1)))
        k2 = int(max(0, round(K * r2)))
        if k1 + k2 > K:
            overflow = k1 + k2 - K
            if k2 >= overflow:
                k2 -= overflow
            else:
                overflow -= k2
                k2 = 0
                k1 = max(0, k1 - overflow)
        k3 = K - k1 - k2
        if K == 1:
            return 1, 0, 0
        if K == 2:
            return 1, 1, 0
        return k1, k2, k3

    # ---------- 静态：域选择 TopK ----------
    def _select_topk_by_ratio(self, domain_all: List[int], data: SolverData, cap_override: Optional[int] = None) -> List[int]:
        cands = [j for j in domain_all if self._values.get(j, 0.0) > 0.0]
        if not cands:
            # 所有权重为 0 时，直接使用原域（避免被截空导致求解失败）
            cands = list(domain_all)
        N, B = len(cands), max(1, data.budget)
        K_min = max(80, 8 * B)
        K_cap = 30 * B
        if cap_override is not None:
            K_cap = min(K_cap, int(cap_override))
        elif self.topk_cap is not None:
            K_cap = min(K_cap, int(self.topk_cap))
        K = max(K_min, min(K_cap, N))
        ranked = sorted(
            cands,
            key=lambda j: (self._ratio(j), self._values.get(j, 0.0)),
            reverse=True,
        )
        return ranked[:K]

    # ---------- 评估封装 ----------
    def _eval_or_cache(self, S: Set[int]) -> Tuple[float, float]:
        key = _sorted_tuple(S)
        if key in self._eval_cache:
            return self._eval_cache[key]
        out = None
        try:
            if hasattr(self.problem, "evaluate"):
                out = self.problem.evaluate(list(key))
            elif hasattr(self.problem, "evaluate_solution"):
                out = self.problem.evaluate_solution(list(key))
        except Exception:
            out = None
        if not isinstance(out, dict) or not out.get("success", False):
            try:
                obj = float(self.problem.objective_function(list(key)))
            except Exception:
                obj = 0.0
            pct = 0.0
        else:
            obj = float(out.get("objective_value", 0.0))
            pct = float(
                out.get(
                    "final_risk_pct",
                    (out.get("summary") or {}).get("risk_reduction_percentage", 0.0),
                )
            )
        self._eval_cache[key] = (obj, pct)
        self._eval_used += 1
        return obj, pct

    # ---------- 工具 ----------
    def _ratio(self, j: int) -> float:
        c = max(1, self._costs.get(j, 1))
        return float(self._values.get(j, 0.0)) / float(c)

    def _sum_cost(self, S: Set[int]) -> int:
        return int(sum(self._costs.get(j, 0) for j in S))

    def _is_host(self, node_id: int) -> bool:
        if hasattr(self.problem, "_is_host"):
            try:
                return bool(self.problem._is_host(node_id))
            except Exception:
                pass
        node = getattr(self.problem, "nodes", {}).get(str(node_id), {})
        nt = str(node.get("node_type", "")).lower()
        return nt in ("host", "machine", "vm", "server")

    # ---------- 失败封装 ----------
    def _fail(self, msg: str, t0: float) -> Dict[str, any]:
        self._log(f"fail: {msg}")
        return {
            "success": False,
            "algorithm": "segmip3_strict_split",
            "solution": [],
            "objective_value": NEG_INF,
            "final_risk_pct": 0.0,
            "solve_time": time.time() - t0,
            "error": msg,
        }

    # ---------- 简单日志 ----------
    def _log(self, msg: str) -> None:
        if not self._debug_log_file:
            return
        try:
            self._debug_log_file.parent.mkdir(parents=True, exist_ok=True)
            with self._debug_log_file.open("a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {msg}\n")
        except Exception:
            pass
