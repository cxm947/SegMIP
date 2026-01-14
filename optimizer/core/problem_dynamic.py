#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
optimizer/core/problem_dynamic.py
第二阶段（改进图）优化问题定义（中立版）：

设计要点：
- 不主动读取/暴露任何预计算矩阵（alpha/beta/evaluator 等）；
- 仅继承基类的隐藏挂点 attach_rips_precomputed()/get_rips_precomputed()（供 SegMIP 使用）；
- 评估统一适配 dynrank 的 run_eval_with_honeypots_updated / run_eval_with_honeypots_update，
  若两者皆不可用则回退到第一阶段的 calculate_honeypot_risk；
- 新增“相对上一时刻策略变更不超过 max_changes”的约束（支持仅统计新增）；
- 目标为 blended 值：cer * common + (1-cer) * expert；
- 失败/缺字段时 objective 返回 0.0（避免 -1e18 污染结果），evaluate 则带 success 标志；
- 对 nodes/edges 做深拷贝再传入下游，避免原地修改污染；
- 对 candidates 做白名单过滤（只保留确实存在于 nodes 的 ID）。
"""

from __future__ import annotations

from typing import Dict, List, Any, Tuple, Optional, Set
import logging

from dynrank.scripts.precompute import run_eval_with_honeypots_updated  # type: ignore

from .problem import HoneypotOptimizationProblem, NEG_INF, calculate_honeypot_risk

class DynamicHoneypotOptimizationProblem(HoneypotOptimizationProblem):
    """
    第二阶段优化问题：
      • 继承第一阶段的中立问题定义（不读取矩阵，只提供给 RIPS 的隐蔽挂点）；
      • 评估阶段走 *_updated / *_update 适配；
      • 追加相对上一时刻策略的改动上限约束。
    """

    def __init__(
        self,
        scenario: str,
        init_rank_score_common=None,
        init_rank_score_expert=None,
        optimizer_config_path: Optional[str] = None,
        dynrank_config_path: Optional[str] = None,
        filter_nonpositive_candidates: bool = False,
        prev_solution: Optional[List[int]] = None,
        *,
        count_add_only: bool = False,
        # 透传给 *_updated / *_update 的上下文，如 nodes/edges 等
        updated_eval_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            scenario=scenario,
            init_rank_score_common=init_rank_score_common,
            init_rank_score_expert=init_rank_score_expert,
            optimizer_config_path=optimizer_config_path,
            dynrank_config_path=dynrank_config_path,
            filter_nonpositive_candidates=filter_nonpositive_candidates,
        )
        self.logger = logging.getLogger(__name__)
        self.prev_solution: List[int] = sorted(set(prev_solution or []))
        self.count_add_only: bool = bool(count_add_only)
        self.updated_eval_kwargs: Dict[str, Any] = dict(updated_eval_kwargs or {})

    # 允许在构造后追加设置
    def set_previous_solution(self, prev_solution: List[int]) -> None:
        self.prev_solution = sorted(set(prev_solution or []))

    def set_updated_eval_kwargs(self, **kwargs) -> None:
        self.updated_eval_kwargs.update(kwargs or {})

    # 供外部/求解器估算“改动规模”
    def _delta_size(self, solution: List[int]) -> int:
        """
        统一的“改动规模”度量：
          - count_add_only=True  → 仅统计新增：|Cur \\ Prev|
          - 否则                 → 按“替换次数”计数：max(|新增|, |删除|)
            例如 {1,2,3}→{1,2,4} 记为 1 次改动（新增{4}, 删除{3}）
        """
        if not self.prev_solution:
            return 0
        cur, prev = set(solution), set(self.prev_solution)
        adds = len(cur - prev)
        if self.count_add_only:
            return adds
        drops = len(prev - cur)
        return max(adds, drops)

    def change_size(self, solution: List[int]) -> int:
        """对外暴露的改动规模接口"""
        return self._delta_size(solution)

    # ------------ 二阶段可行性检查（追加改动上限；移除单点正收益的硬要求） ------------ #
    def check_constraints(self, solution: List[int]) -> Tuple[bool, str]:
        if not solution:
            return False, "解不能为空"

        # 候选与去重
        cand = set(self.candidate_positions)
        for nid in solution:
            if nid not in cand:
                return False, f"节点 {nid} 不在候选集"
        if len(solution) != len(set(solution)):
            return False, "存在重复位置"

        # 预算
        total_cost = sum(self._cost_of(nid) for nid in solution)
        if total_cost > int(self.constraints["resource_budget"]):
            return False, f"超预算: {total_cost} > {self.constraints['resource_budget']}"

        # 最小主机/服务数（若对应类候选非空）
        min_host = int(self.constraints["min_host_honeypots"])
        min_service = int(self.constraints["min_service_honeypots"])
        host_cnt = sum(1 for nid in solution if self._is_host(nid))
        svc_cnt = len(solution) - host_cnt
        has_host_cand = any(self._is_host(n) for n in self.candidate_positions)
        has_svc_cand = any(not self._is_host(n) for n in self.candidate_positions)
        if has_host_cand and host_cnt < min_host:
            return False, f"主机蜜罐数不足: {host_cnt} < {min_host}"
        if has_svc_cand and svc_cnt < min_service:
            return False, f"服务蜜罐数不足: {svc_cnt} < {min_service}"

        # 二阶段：不强制“单点必须正收益”的硬检查（搜索期更灵活）

        # 相对上一时刻策略的改动上限
        if self.prev_solution:
            try:
                max_changes = int(self.constraints.get("max_changes", 0))
            except Exception:
                max_changes = 0
            if max_changes < 0:
                max_changes = 0

            delta = self._delta_size(solution)
            if delta > max_changes:
                mode = "仅新增" if self.count_add_only else "替换计数(max(add, drop))"
                return False, f"相对上一时刻的改动数 {delta} 超过上限 {max_changes}（{mode}）"

        return True, "OK"

    # ---------------------- 统一的“动态评估”适配器 ---------------------- #
    def _eval_dynamic_adapter(self, solution: List[int]) -> Dict[str, Any]:
        """
        适配顺序：
          1) dynrank.main.run_eval_with_honeypots_updated(nodes, edges, candidates, ...)
          2) dynrank.main.run_eval_with_honeypots_update(nodes, edges, candidates, ...)
          3) 回退：calculate_honeypot_risk(self.scenario, strategy, ...)

        注意：
          - 深拷贝 nodes/edges，避免下游原地修改污染；
          - candidates 白名单过滤：只保留存在于 nodes 的 ID；
          - 统一返回 dict，并保证至少含 'success'。
        """
        # 取上下文
        kwargs = self.updated_eval_kwargs or {}
        nodes_src = kwargs.get("nodes")
        edges_src = kwargs.get("edges")

        # 尝试优先 *_updated / *_update；若缺 nodes/edges 就直接回退到 calculate_honeypot_risk
        def _has_updated_ctx() -> bool:
            return nodes_src is not None and edges_src is not None

        if _has_updated_ctx():
            # 深拷贝保护
            import copy
            try:
                nodes = copy.deepcopy(nodes_src)
                edges = copy.deepcopy(edges_src)
            except Exception:
                nodes = dict(nodes_src)
                edges = list(edges_src) if not isinstance(edges_src, list) else edges_src[:]

            # 候选白名单过滤
            valid_ids = set(str(k) for k in getattr(nodes, "keys", lambda: [])())
            candidates = [int(x) for x in solution if str(x) in valid_ids]

            # 1) *_updated
            try:
                esc_common = float(self.updated_eval_kwargs.get("honeypot_escape_common", 0.0) or 0.0)
            except Exception:
                esc_common = 0.0
            try:
                esc_expert = float(self.updated_eval_kwargs.get("honeypot_escape_expert", 0.0) or 0.0)
            except Exception:
                esc_expert = 0.0

            try:
                out = run_eval_with_honeypots_updated(
                    nodes,
                    edges,
                    candidates,
                    self.init_rank_score_common,
                    self.init_rank_score_expert,
                    honeypot_escape_common=esc_common,
                    honeypot_escape_expert=esc_expert,
                )
                if isinstance(out, dict):
                    out.setdefault("success", True)
                    return out
            except Exception:
                pass

        # 3) 回退：第一阶段总评估
        try:
            s = [int(x) for x in solution]
            out = calculate_honeypot_risk(
                self.scenario,
                s,
                self.init_rank_score_common,
                self.init_rank_score_expert,
            )
            if isinstance(out, dict):
                out.setdefault("success", True)
                return out
        except Exception as _:
            pass

        return {"success": False, "error": "no dynamic evaluator available"}

    @staticmethod
    def _extract_pair(res: Dict[str, Any]) -> Tuple[float, float]:
        """
        提取 (common, expert) 两个分量，兼容不同返回结构：
          - *_updated: 可能返回 'share_risk_common' / 'share_risk_expert'
          - *_update : 可能返回 'total_risk_reduction_common' / 'total_risk_reduction_expert'
          - 回退     : 仍然是 'total_risk_reduction_*'
        """
        if not isinstance(res, dict):
            return 0.0, 0.0
        rc = res.get("share_risk_common", res.get("total_risk_reduction_common", 0.0))
        re = res.get("share_risk_expert", res.get("total_risk_reduction_expert", 0.0))
        try:
            return float(rc), float(re)
        except Exception:
            return 0.0, 0.0

    # ---------------------- 目标函数（数值） ---------------------- #
    def objective_function(self, solution: List[int]) -> float:
        """
        二阶段数值目标：blended = cer * common + (1-cer) * expert
        - 失败/缺字段时返回 0.0（避免 -1e18 影响搜索）
        """
        if not getattr(self, "_data_loaded", False):
            raise ValueError("数据未加载，请先调用 load_data()")
        if not solution:
            return 0.0  # 空解保护

        res = self._eval_dynamic_adapter(solution)
        rc, re = self._extract_pair(res)
        cer = float(self.constraints.get("common_expert_ratio", 0.5))
        return float(cer * rc + (1.0 - cer) * re)

    # ---------------------- 带惩罚的目标（搜索期可用） ---------------------- #
    def objective_function_penalized(
        self,
        solution: List[int],
        lambda_same_host: float = 0.1,
        lambda_dist: float = 0.1,
        dp_decay: float = 0.5,
        dp_max_hops: int = 2,
        same_zone_only: bool = True,
    ) -> float:
        base = self.objective_function(solution)
        penalty = 0.0
        # 同主机惩罚
        if lambda_same_host > 0.0:
            host_cnt: Dict[str, int] = {}
            for nid in solution:
                h = str(self.nodes.get(str(nid), {}).get("host_name", "")).lower()
                if not h:
                    continue
                host_cnt[h] = host_cnt.get(h, 0) + 1
            for c in host_cnt.values():
                if c > 1:
                    penalty += lambda_same_host * (c - 1)
        # 近邻距离惩罚
        if lambda_dist > 0.0 and dp_max_hops >= 1:
            S = set(solution)
            pairs = self.get_candidate_neighbor_pairs(
                max_hops=dp_max_hops, topk=None, same_zone_only=same_zone_only
            )
            for a, b, d in pairs:
                if a in S and b in S:
                    penalty += lambda_dist * (dp_decay ** max(0, d - 1))
        return float(base - penalty)

    # ---------------------- 展示评估 ---------------------- #
    def evaluate(self, solution: List[int]) -> Dict[str, Any]:
        """
        展示接口：返回 {'success', 'objective_value', 'final_risk_pct', 'raw'}
        - 百分比字段兼容 'risk_reduction_percentage' / 'share_risk_pct'；
        - 失败时 objective_value=NEG_INF（让调用方能区分失败场景），但不会抛异常。
        """
        if not getattr(self, "_data_loaded", False):
            raise ValueError("数据未加载，请先调用 load_data()")

        res = self._eval_dynamic_adapter(solution)
        if not res or not res.get("success", False):
            return {"success": False, "objective_value": NEG_INF, "final_risk_pct": 0.0, "raw": res}

        rc, re = self._extract_pair(res)
        cer = float(self.constraints.get("common_expert_ratio", 0.5))
        obj = float(cer * rc + (1.0 - cer) * re)

        pct = 0.0
        if isinstance(res, dict):
            if "risk_reduction_percentage" in res:
                try:
                    pct = float(res["risk_reduction_percentage"])
                except Exception:
                    pct = 0.0
            elif "share_risk_pct" in res:
                try:
                    pct = float(res["share_risk_pct"])
                except Exception:
                    pct = 0.0

        return {"success": True, "objective_value": obj, "final_risk_pct": pct, "raw": res}

    # ---------------------- 扩展信息 ---------------------- #
    def get_problem_info(self) -> Dict[str, Any]:
        base = super().get_problem_info()
        base.update({
            "phase": "dynamic",
            "prev_solution": list(self.prev_solution),
            "max_changes": int(self.constraints.get("max_changes", 0)),
            "change_mode": "add_only" if self.count_add_only else "symdiff",
            "updated_eval_ctx": {k: ("<provided>" if k in self.updated_eval_kwargs else "<missing>")
                                 for k in ("nodes", "edges")},
        })
        return base
