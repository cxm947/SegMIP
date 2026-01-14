#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility wrappers bridging legacy dynrank.main API to current implementation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dynrank.step.initial_analysis import run_initial_analysis
from dynrank.step.precompute import (
    precompute_matrix_init_honey,
    precompute_matrix_updated_honey,
)
from dynrank.step.incremental_evaluation import run_incremental_nodes_eval
from dynrank.scripts.precompute import (
    run_eval_with_honeypots as _run_eval_with_honeypots,
    run_eval_with_honeypots_updated as _run_eval_with_honeypots_updated,
)
from dynrank.dyn_main import load_config

STAGE_INITIAL = "initial"
STAGE_UPDATED = "updated"

_precomputed_data: Dict[str, Dict[str, Any]] = {}


def _store_prepack(scenario: str, which: str, pack: Dict[str, Any]) -> None:
    _precomputed_data.setdefault(scenario, {})[which] = pack


def precompute_honeypot_matrix(
    scenario: str,
    init_rank_score_common,
    init_rank_score_expert,
) -> Dict[str, Any]:
    pack = precompute_matrix_init_honey(scenario, init_rank_score_common, init_rank_score_expert)
    if pack.get("success"):
        _store_prepack(scenario, STAGE_INITIAL, pack)
    return pack


def precompute_honeypot_matrix_added(
    scenario: str,
    nodes,
    edges,
    honeypot_rank_common,
    honeypot_rank_expert,
) -> Dict[str, Any]:
    pack = precompute_matrix_updated_honey(
        scenario,
        nodes,
        edges,
        honeypot_rank_common,
        honeypot_rank_expert,
    )
    if pack.get("success"):
        _store_prepack(scenario, STAGE_UPDATED, pack)
    return pack


def get_precomputed_for_scenario(scenario: str, which: str = STAGE_INITIAL) -> Optional[Dict[str, Any]]:
    return (_precomputed_data.get(scenario) or {}).get(which)


def attach_precomputed_to_problem(
    problem,
    scenario: str,
    *,
    which: str = STAGE_INITIAL,
    expose_both: bool = False,
    prepack: Optional[Dict[str, Any]] = None,
) -> None:
    pack = prepack or get_precomputed_for_scenario(scenario, which=which)
    if not pack:
        return

    if hasattr(problem, "attach_rips_precomputed"):
        problem.attach_rips_precomputed(pack)

    try:
        meta = pack.get("metadata") or {}
        cands = list(map(int, meta.get("candidate_positions") or pack.get("candidate_positions") or []))
        if cands:
            problem.candidate_positions = cands
    except Exception:
        pass

    if expose_both and which == STAGE_INITIAL:
        other = get_precomputed_for_scenario(scenario, STAGE_UPDATED)
        if other and hasattr(problem, "attach_rips_precomputed"):
            problem.attach_rips_precomputed(other)


def get_config(scenario: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    return load_config(scenario)


def get_candidate_positions(scenario: str) -> List[int]:
    pack = get_precomputed_for_scenario(scenario, STAGE_INITIAL)
    if pack:
        meta = pack.get("metadata") or {}
        cands = meta.get("candidate_positions") or pack.get("candidate_positions")
        if cands:
            try:
                return [int(x) for x in cands]
            except Exception:
                pass

    _, scen_cfg = load_config(scenario)
    topo = scen_cfg.get("and_topology_file")
    if not topo:
        return []
    topo_path = Path(topo)
    if not topo_path.is_absolute():
        topo_path = (Path(__file__).parent / topo).resolve()
    try:
        with open(topo_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []
    out: List[int] = []
    for nid, info in (data.get("nodes") or {}).items():
        try:
            node_id = int(nid)
        except Exception:
            continue
        if node_id > 100000:
            continue
        node_type = str(info.get("node_type", "")).upper()
        desc = str(info.get("description", "") or "").lower()
        if node_type == "AND" and "midian" not in desc:
            out.append(node_id)
    return out


def run_eval_with_honeypots(
    scenario: str,
    honeypot_strategy,
    init_rank_score_common,
    init_rank_score_expert,
    *,
    visualize_pdf: bool = False,
    pdf_path: Optional[str] = None,
):
    return _run_eval_with_honeypots(
        scenario=scenario,
        honeypot_strategy=honeypot_strategy,
        init_rank_score_common=init_rank_score_common,
        init_rank_score_expert=init_rank_score_expert,
        visualize_pdf=visualize_pdf,
        pdf_path=pdf_path,
    )


def run_eval_with_honeypots_updated(*args, **kwargs):
    """
    兼容两种调用方式：
    1) 旧接口：run_eval_with_honeypots_updated(scenario, strategy, nodes, edges, init_common, init_expert, ...)
       - 若未显式传入 honeypot_escape_*，则自动从场景配置的 global.honeypot_escape 读取；
    2) 新接口：直接把 nodes/edges 等按 scripts.precompute 的签名传入，则完全透传给底层实现。
    """
    # 入口 1：第一个参数是场景名（str），并且参数个数满足旧签名
    if args and isinstance(args[0], str) and len(args) >= 6:
        scenario, strategy, nodes, edges, init_common, init_expert = args[:6]

        if ("honeypot_escape_common" in kwargs) or ("honeypot_escape_expert" in kwargs):
            esc_common = float(kwargs.get("honeypot_escape_common", 0.0) or 0.0)
            esc_expert = float(kwargs.get("honeypot_escape_expert", 0.0) or 0.0)
        else:
            # 默认从配置文件读取全局 honeypot_escape
            try:
                global_cfg, _ = load_config(scenario)
                esc_cfg = global_cfg.get("honeypot_escape", {}) or {}
                esc_common = float(esc_cfg.get("common", 0.0) or 0.0)
                esc_expert = float(esc_cfg.get("expert", 0.0) or 0.0)
            except Exception:
                esc_common = esc_expert = 0.0

        return _run_eval_with_honeypots_updated(
            nodes,
            edges,
            strategy,
            init_common,
            init_expert,
            honeypot_escape_common=esc_common,
            honeypot_escape_expert=esc_expert,
        )

    # 入口 2：直接透传给 scripts.precompute 版本（已由调用方决定 escape）
    return _run_eval_with_honeypots_updated(*args, **kwargs)


def calculate_honeypot_risk(
    scenario: str,
    strategy: List[int] | List[str],
    init_rank_score_common,
    init_rank_score_expert,
) -> Dict[str, Any]:
    res = run_eval_with_honeypots(
        scenario,
        [int(x) for x in strategy],
        init_rank_score_common,
        init_rank_score_expert,
        visualize_pdf=False,
        pdf_path=None,
    )
    rc = res.get("total_risk_reduction_common", res.get("share_risk_common", 0.0))
    re = res.get("total_risk_reduction_expert", res.get("share_risk_expert", 0.0))
    try:
        rc = float(rc)
    except Exception:
        rc = 0.0
    try:
        re = float(re)
    except Exception:
        re = 0.0
    res = dict(res or {})
    res.setdefault("success", True)
    res["total_risk_reduction_common"] = rc
    res["total_risk_reduction_expert"] = re
    res.setdefault("share_risk_common", rc)
    res.setdefault("share_risk_expert", re)
    return res


__all__ = [
    "run_initial_analysis",
    "precompute_honeypot_matrix",
    "run_incremental_nodes_eval",
    "precompute_honeypot_matrix_added",
    "get_precomputed_for_scenario",
    "run_eval_with_honeypots",
    "run_eval_with_honeypots_updated",
    "get_config",
    "attach_precomputed_to_problem",
    "calculate_honeypot_risk",
    "get_candidate_positions",
    "STAGE_INITIAL",
    "STAGE_UPDATED",
    "_precomputed_data",
]
