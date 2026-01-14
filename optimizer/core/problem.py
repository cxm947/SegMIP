#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
optimizer/core/problem.py
Stage-1 蜜罐部署优化问题定义（“中立版”）

设计目标：
- 不主动读取/暴露 dynrank 的预计算矩阵（alpha/beta/evaluator 等），
  这样对比方法（IP/贪心/博弈等）完全感知不到矩阵存在；
- 仅保留一个“隐蔽挂点”：attach_rips_precomputed()/get_rips_precomputed()，
供 SegMIP 主动读取注入的预计算包；
- 候选集合仍通过 dynrank 的 get_candidate_positions(scenario) 获取（共享无妨）；
- objective_function() 增加空解保护，避免极端情况下评估崩溃；
- 其它接口尽量保持不变。
"""

from __future__ import annotations

import json
import sys
import math
import logging
from pathlib import Path
from functools import lru_cache
from typing import Dict, List, Any, Tuple, Optional
from collections import deque

# —— 项目根 —— #
project_root = Path(__file__).parent.parent.parent.resolve()
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from dynrank.scripts.precompute import run_eval_with_honeypots  # noqa: E402

NEG_INF = -1e18


def _resolve_dynrank_path(rel_path: str | Path) -> Path:
    p = Path(rel_path)
    if p.is_absolute():
        return p
    return (project_root / "dynrank" / p).resolve()


def get_candidate_positions(scenario: str, config_path: Optional[Path] = None) -> List[int]:
    """从拓扑文件中提取可选蜜罐位置（AND 且非既有蜜罐）。"""
    cfg_path = Path(config_path) if config_path else (project_root / "dynrank" / "config" / "scenarios.json")
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception:
        return []

    scen_cfg = (cfg.get("scenarios") or {}).get(scenario, {})
    topo = scen_cfg.get("and_topology_file")
    if not topo:
        return []

    topo_path = _resolve_dynrank_path(topo)
    try:
        with open(topo_path, "r", encoding="utf-8") as f:
            topo_data = json.load(f)
    except Exception:
        return []

    nodes = topo_data.get("nodes", {}) or {}
    candidates: List[int] = []
    for node_id, node_info in nodes.items():
        try:
            nid = int(node_id)
        except Exception:
            continue
        if nid > 100000:
            continue
        node_type = str(node_info.get("node_type", "")).upper()
        desc = str(node_info.get("description", "") or "").lower()
        if node_type == "AND" and "midian" not in desc:
            candidates.append(nid)
    return candidates


def calculate_honeypot_risk(
    scenario: str,
    strategy: List[int] | List[str],
    init_rank_score_common,
    init_rank_score_expert,
) -> Dict[str, Any]:
    """调用 Stage-1 评估并兼容旧字段命名。"""
    hp_strategy = [int(x) for x in strategy]
    common_scores = init_rank_score_common or []
    expert_scores = init_rank_score_expert or []
    try:
        res = run_eval_with_honeypots(
            scenario=scenario,
            honeypot_strategy=hp_strategy,
            init_rank_score_common=common_scores,
            init_rank_score_expert=expert_scores,
            visualize_pdf=False,
            pdf_path=None,
        )
    except Exception:
        res = {"success": False}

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

    out = dict(res or {})
    out.setdefault("success", True)
    out["total_risk_reduction_common"] = rc
    out["total_risk_reduction_expert"] = re
    out.setdefault("share_risk_common", rc)
    out.setdefault("share_risk_expert", re)
    return out


class HoneypotOptimizationProblem:
    """Stage-1 优化问题（矩阵“只给 SegMIP”，本类保持中立）"""

    def __init__(
        self,
        scenario: str,
        init_rank_score_common=None,
        init_rank_score_expert=None,
        optimizer_config_path: Optional[str] = None,
        dynrank_config_path: Optional[str] = None,
        filter_nonpositive_candidates: bool = False,
    ):
        self.scenario = scenario
        self.init_rank_score_common = init_rank_score_common
        self.init_rank_score_expert = init_rank_score_expert

        self.optimizer_config_path = Path(optimizer_config_path) if optimizer_config_path \
            else project_root / "optimizer" / "config" / "optimization.json"
        self.dynrank_config_path = Path(dynrank_config_path) if dynrank_config_path \
            else project_root / "dynrank" / "config" / "scenarios.json"

        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)

        # —— 运行数据 —— #
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.edges: List[Dict[str, Any]] = []

        # 风险（common / expert / blended）
        self.initial_risks_common: Dict[int, float] = {}
        self.initial_risks_expert: Dict[int, float] = {}
        self.initial_risks: Dict[int, float] = {}  # 指向 blended

        # 候选与约束
        self.candidate_positions: List[int] = []
        self.constraints: Dict[str, Any] = {}
        self.scenario_config: Dict[str, Any] = {}
        self._dynrank_root: Path = (project_root / "dynrank").resolve()
        self._external_candidate_positions: Optional[List[int]] = None

        # —— 图结构缓存 —— #
        self._adj: Dict[int, List[int]] = {}
        self._cand_neighbors: Dict[int, List[Tuple[int, int]]] = {}
        self._neighbor_pair_dist: Dict[Tuple[int, int], int] = {}

        # —— 类型/主机分组 —— #
        self._candidate_types: Dict[int, str] = {}   # {node_id: 'host'|'service'}
        self._node2host: Dict[int, str] = {}
        self._candidate_host: Dict[int, str] = {}
        self._host2candidates: Dict[str, List[int]] = {}

        # —— 开关 —— #
        self._data_loaded = False
        self._filter_nonpositive = bool(filter_nonpositive_candidates)

        # —— “仅供 SegMIP”读取的挂点（本类不使用它） —— #
        self._rips_precomputed: Optional[Dict[str, Any]] = None

    # ================= 公共：仅给 SegMIP 用的挂点 ================= #
    def attach_rips_precomputed(self, pack: Dict[str, Any]) -> None:
        """
        由外部（或 SegMIP 之前的调用方）注入预计算包。
        本类不读取、不依赖；SegMIP 可通过 get_rips_precomputed() 获取。
        """
        if isinstance(pack, dict):
            self._rips_precomputed = pack

    def get_rips_precomputed(self) -> Optional[Dict[str, Any]]:
        """SegMIP 可调用此方法获取注入的预计算包，其他求解器不要用它。"""
        return self._rips_precomputed

    # ================= 对外主入口 ================= #
    def load_data(self) -> None:
        """加载配置/拓扑/候选，融合风险，构建邻接和主机分组。"""
        if self._data_loaded:
            return

        self._load_config()
        self._load_topology_data()

        # 候选集合（可由外部预注入，否则从拓扑推断）
        if self._external_candidate_positions is not None:
            raw_candidates = self._external_candidate_positions
        else:
            raw_candidates = get_candidate_positions(self.scenario)
        self.candidate_positions = [int(x) for x in (raw_candidates or [])]
        self._external_candidate_positions = None

        # 融合风险（blended）
        self._blend_initial_risks_to_active()

        # 可选：过滤单点不降风险的候选（调用黑盒一次一点评估）
        if self._filter_nonpositive and self.candidate_positions:
            def _single_gain(nid: int) -> float:
                try:
                    res = calculate_honeypot_risk(
                        self.scenario,
                        [nid],
                        self.init_rank_score_common,
                        self.init_rank_score_expert,
                    )
                    if not res or not res.get("success", False):
                        return 0.0
                    rc = float(res.get("total_risk_reduction_common", 0.0))
                    re = float(res.get("total_risk_reduction_expert", 0.0))
                    cer = float(self.constraints.get("common_expert_ratio", 0.5))
                    return float(cer * rc + (1.0 - cer) * re)
                except Exception:
                    return 0.0

            filtered = []
            for nid in self.candidate_positions:
                if _single_gain(int(nid)) >= 0.0:
                    filtered.append(nid)
            self.candidate_positions = filtered

        # 图邻接 / 候选近邻 / 主机分组
        try:
            self._build_adj_undirected()
            self._precompute_candidate_neighbors(max_hops=3)
            self._neighbor_pair_dist.clear()
            for p, lst in self._cand_neighbors.items():
                for q, d in lst:
                    a, b = (p, q) if p < q else (q, p)
                    self._neighbor_pair_dist[(a, b)] = min(self._neighbor_pair_dist.get((a, b), 1_000_000), int(d))
        except Exception as e:
            self.logger.warning(f"[{self.scenario}] 候选近邻构建失败：{e}")

        try:
            self._build_host_mappings()
        except Exception as e:
            self.logger.warning(f"[{self.scenario}] host_name 映射失败：{e}")

        self._data_loaded = True
        self.logger.info(
            f"[{self.scenario}] 数据就绪：节点={len(self.nodes)}, 候选={len(self.candidate_positions)}, "
            f"预算={self.constraints.get('resource_budget')}"
        )

    # ================= 配置加载 ================= #
    def _load_config(self) -> None:
        # 优化器约束
        if not self.optimizer_config_path.exists():
            self.constraints = {
                "resource_budget": 10,
                "host_honeypot_cost": 2,
                "service_honeypot_cost": 1,
                "common_expert_ratio": 0.7,
                "min_host_honeypots": 1,
                "min_service_honeypots": 1,
                "max_changes": 5,
            }
        else:
            with open(self.optimizer_config_path, "r", encoding="utf-8") as f:
                optimizer_config = json.load(f)
            c_all = optimizer_config.get("constraints", {})
            c_scene = c_all.get(self.scenario, {})
            c_global = c_all.get("global", {})
            self.constraints = {
                "resource_budget": c_scene.get("resource_budget", c_global.get("resource_budget", 10)),
                "host_honeypot_cost": c_scene.get("host_honeypot_cost", c_global.get("host_honeypot_cost", 2)),
                "service_honeypot_cost": c_scene.get("service_honeypot_cost", c_global.get("service_honeypot_cost", 1)),
                "common_expert_ratio": c_scene.get("common_expert_ratio", c_global.get("common_expert_ratio", 0.5)),
                "min_host_honeypots": c_scene.get("min_host_honeypots", c_global.get("min_host_honeypots", 1)),
                "min_service_honeypots": c_scene.get("min_service_honeypots", c_global.get("min_service_honeypots", 1)),
                "max_changes": c_scene.get("max_changes", c_global.get("max_changes", 5)),
            }

        # dynrank 场景配置
        with open(self.dynrank_config_path, "r", encoding="utf-8") as f:
            dynrank_config = json.load(f)
        self.scenario_config = dynrank_config.get("scenarios", {}).get(self.scenario, {}) or {}

        # 可选：候选类型（host/service），影响成本计算
        meta = self.scenario_config.get("honeypot_metadata", {})
        cand_types = meta.get("candidate_types") or meta.get("node_types") or {}
        if cand_types:
            self._candidate_types = {int(k): str(v) for k, v in cand_types.items()}

        if int(self.constraints.get("resource_budget", 0)) <= 0:
            raise ValueError("resource_budget 未配置或无效，请在 optimizer/config/optimization.json 设置。")

    def _resolve_path(self, raw: str | Path) -> Path:
        p = Path(raw)
        if p.is_absolute():
            return p
        cand1 = (self._dynrank_root / p).resolve()
        if cand1.exists():
            return cand1
        return (project_root / p).resolve()

    def _load_topology_data(self) -> None:
        raw_path = self.scenario_config.get("and_topology_file")
        if not raw_path:
            raise ValueError(f"场景 {self.scenario} 缺少 and_topology_file")

        topology_path = self._resolve_path(raw_path)
        if not topology_path.exists():
            raise FileNotFoundError(f"未找到拓扑文件: {topology_path}")

        with open(topology_path, "r", encoding="utf-8") as f:
            topology = json.load(f)

        self.nodes = topology.get("nodes", {}) or {}

        raw_edges = topology.get("edges", []) or []
        if isinstance(raw_edges, dict):
            raw_edges = list(raw_edges.values())
        self.edges = []
        for e in raw_edges:
            try:
                u = int(e.get("source"))
                v = int(e.get("destination"))
                self.edges.append({"source": u, "destination": v, **{k: e[k] for k in e if k not in ("source", "destination")}})
            except Exception:
                continue

        # 初始风险（从拓扑字段 + 构造器传入字典）
        self.initial_risks_common.clear()
        self.initial_risks_expert.clear()
        for sid, data in self.nodes.items():
            try:
                nid = int(sid)
            except Exception:
                continue
            v_common = data.get("init_rank_common", data.get("init_rank", 0.0))
            v_expert = data.get("init_rank_expert", data.get("init_rank", 0.0))
            self.initial_risks_common[nid] = _safe_float(v_common)
            self.initial_risks_expert[nid] = _safe_float(v_expert)

        if isinstance(self.init_rank_score_common, dict) and self.init_rank_score_common:
            self.initial_risks_common.update({int(k): _safe_float(v) for k, v in self.init_rank_score_common.items() if _is_int_like(k)})
        if isinstance(self.init_rank_score_expert, dict) and self.init_rank_score_expert:
            self.initial_risks_expert.update({int(k): _safe_float(v) for k, v in self.init_rank_score_expert.items() if _is_int_like(k)})

    # ================= 风险融合 ================= #
    def _blend_initial_risks_to_active(self) -> None:
        cer = float(self.constraints.get("common_expert_ratio", 0.5))
        cer = min(1.0, max(0.0, cer))
        keys = set(self.initial_risks_common.keys()) | set(self.initial_risks_expert.keys())
        blended: Dict[int, float] = {}
        for nid in keys:
            rc = float(self.initial_risks_common.get(nid, 0.0))
            re = float(self.initial_risks_expert.get(nid, 0.0))
            val = cer * rc + (1.0 - cer) * re
            blended[nid] = max(0.0, _safe_float(val))
        self.initial_risks = blended

    # ================= 图与近邻 ================= #
    def _build_adj_undirected(self) -> None:
        adj: Dict[int, List[int]] = {}
        def add(a: int, b: int):
            if a not in adj:
                adj[a] = []
            adj[a].append(b)
        for e in self.edges:
            u, v = e["source"], e["destination"]
            add(u, v); add(v, u)
        self._adj = adj

    def _bfs_hops(self, src: int, max_hops: int) -> Dict[int, int]:
        dist = {src: 0}
        dq = deque([src])
        while dq:
            x = dq.popleft()
            d = dist[x]
            if d >= max_hops:
                continue
            for y in self._adj.get(x, []):
                if y not in dist:
                    dist[y] = d + 1
                    dq.append(y)
        return dist

    def _precompute_candidate_neighbors(self, max_hops: int = 3) -> None:
        cand_set = set(self.candidate_positions)
        out: Dict[int, List[Tuple[int, int]]] = {}
        for c in self.candidate_positions:
            dmap = self._bfs_hops(c, max_hops=max_hops) if self._adj else {c: 0}
            pairs = []
            for t, d in dmap.items():
                if t == c:
                    continue
                if t in cand_set and 1 <= d <= max_hops:
                    pairs.append((t, d))
            pairs.sort(key=lambda x: (x[1], x[0]))
            out[c] = pairs
        self._cand_neighbors = out

    def get_candidate_neighbor_pairs(self, max_hops: int = 2, topk: Optional[int] = 10, same_zone_only: bool = True) -> List[Tuple[int, int, int]]:
        if not self._cand_neighbors:
            return []
        def zone(nid: int) -> str:
            return str(self.nodes.get(str(nid), {}).get("network_zone", "internal")).lower()
        seen = set(); out: List[Tuple[int, int, int]] = []
        for p, lst in self._cand_neighbors.items():
            cnt = 0
            for q, d in lst:
                if d > max_hops:
                    continue
                if same_zone_only and zone(p) != zone(q):
                    continue
                a, b = (p, q) if p < q else (q, p)
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                out.append((a, b, d))
                cnt += 1
                if topk is not None and cnt >= max(1, int(topk)):
                    break
        return out

    # ================= 主机分组 / 成本 ================= #
    def _build_host_mappings(self) -> None:
        self._node2host.clear(); self._candidate_host.clear(); self._host2candidates.clear()
        for k, data in self.nodes.items():
            try:
                nid = int(k)
            except Exception:
                continue
            h = str(data.get("host_name", "") or "").strip()
            if not h:
                h = f"__host_missing__:{nid}"
            self._node2host[nid] = h
        for cid in self.candidate_positions:
            h = self._node2host.get(cid, f"__host_missing__:{cid}")
            self._candidate_host[cid] = h
            self._host2candidates.setdefault(h, []).append(cid)

    def _is_host(self, node_id: int) -> bool:
        if self._candidate_types:
            return self._candidate_types.get(node_id, "service") == "host"
        zone = self.nodes.get(str(node_id), {}).get("network_zone", "internal")
        return str(zone).lower() == "internal"

    def _cost_of(self, node_id: int) -> int:
        return int(self.constraints["host_honeypot_cost"]) if self._is_host(node_id) else int(self.constraints["service_honeypot_cost"])

    def _calculate_deployment_cost(self, solution: List[int]) -> int:
        return sum(self._cost_of(nid) for nid in solution)

    def _count_honeypot_types(self, solution: List[int]) -> Tuple[int, int]:
        host_cnt = sum(1 for nid in solution if self._is_host(nid))
        return host_cnt, len(solution) - host_cnt

    # ================= 评估接口 ================= #
    @lru_cache(maxsize=200_000)
    def _eval_tuple(self, tup: Tuple[int, ...]) -> float:
        s = [str(x) for x in tup]
        res = calculate_honeypot_risk(self.scenario, s, self.init_rank_score_common, self.init_rank_score_expert)
        if not res.get("success", False):
            return NEG_INF
        rc = float(res.get("total_risk_reduction_common", 0.0))
        re = float(res.get("total_risk_reduction_expert", 0.0))
        cer = float(self.constraints.get("common_expert_ratio", 0.5))
        # print(self.constraints.get("common_expert_ratio"))
        return float(cer * rc + (1.0 - cer) * re)

    def objective_function(self, solution: List[int]) -> float:
        if not self._data_loaded:
            raise ValueError("数据未加载，请先调用 load_data()")
        # 空解保护：避免外部评估偶发除零
        if not solution:
            return NEG_INF
        return self._eval_tuple(tuple(sorted(solution)))

    def objective_function_penalized(
        self,
        solution: List[int],
        lambda_same_host: float = 0.0,
        lambda_dist: float = 0.0,
        dp_decay: float = 0.5,
        dp_max_hops: int = 2,
        same_zone_only: bool = True
    ) -> float:
        base = self.objective_function(solution)
        if base <= NEG_INF / 2:
            return base

        penalty = 0.0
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

        if lambda_dist > 0.0 and dp_max_hops >= 1:
            S = set(solution)
            for a, b, d in self.get_candidate_neighbor_pairs(max_hops=dp_max_hops, topk=None, same_zone_only=same_zone_only):
                if a in S and b in S:
                    penalty += lambda_dist * (dp_decay ** max(0, d - 1))

        return float(base - penalty)

    def evaluate(self, solution: List[int]) -> Dict[str, Any]:
        if not self._data_loaded:
            raise ValueError("数据未加载，请先调用 load_data()")
        s = [str(x) for x in solution]
        res = calculate_honeypot_risk(self.scenario, s, self.init_rank_score_common, self.init_rank_score_expert)
        if not res.get("success", False):
            return {"success": False, "objective_value": NEG_INF, "final_risk_pct": 0.0, "raw": res}
        obj_c = float(res.get("total_risk_reduction_common", 0.0))
        obj_e = float(res.get("total_risk_reduction_expert", 0.0))
        cer = float(self.constraints.get("common_expert_ratio", 0.5))
        obj = float(cer * obj_c + (1.0 - cer) * obj_e)
        pct = float(res.get("summary", {}).get("risk_reduction_percentage", res.get("risk_reduction_percentage", 0.0)))
        return {"success": True, "objective_value": obj, "final_risk_pct": pct, "raw": res}

    # ================= 约束检查 ================= #
    def check_constraints(self, solution: List[int]) -> Tuple[bool, str]:
        if not solution:
            return False, "解不能为空"

        cand = set(self.candidate_positions)
        for nid in solution:
            if nid not in cand:
                return False, f"节点 {nid} 不在候选集"

        if len(solution) != len(set(solution)):
            return False, "存在重复位置"

        total_cost = self._calculate_deployment_cost(solution)
        if total_cost > int(self.constraints["resource_budget"]):
            return False, f"超预算: {total_cost} > {self.constraints['resource_budget']}"

        min_host = int(self.constraints["min_host_honeypots"])
        min_service = int(self.constraints["min_service_honeypots"])
        host_cnt, svc_cnt = self._count_honeypot_types(solution)
        has_host_cand = any(self._is_host(n) for n in self.candidate_positions)
        has_svc_cand = any(not self._is_host(n) for n in self.candidate_positions)
        if has_host_cand and host_cnt < min_host:
            return False, f"主机蜜罐数不足: {host_cnt} < {min_host}"
        if has_svc_cand and svc_cnt < min_service:
            return False, f"服务蜜罐数不足: {svc_cnt} < {min_service}"

        if not self._filter_nonpositive:
            for nid in solution:
                if self.objective_function([nid]) < 0:
                    return False, f"节点 {nid} 单点不降风险"

        return True, "OK"

    # ================= 信息与能力边界 ================= #
    def is_valid_solution_size(self, size: int) -> bool:
        if not self._data_loaded:
            return False
        min_host = int(self.constraints["min_host_honeypots"])
        min_service = int(self.constraints["min_service_honeypots"])
        budget = int(self.constraints["resource_budget"])
        c_host = int(self.constraints["host_honeypot_cost"])
        c_svc = int(self.constraints["service_honeypot_cost"])

        host_candidates = [n for n in self.candidate_positions if self._is_host(n)]
        svc_candidates = [n for n in self.candidate_positions if not self._is_host(n)]
        if len(host_candidates) < min_host or len(svc_candidates) < min_service:
            return False
        if size < (min_host + min_service):
            return False
        if size > len(self.candidate_positions):
            return False

        min_cost = min_host * c_host + max(0, size - min_host) * c_svc
        if min_cost > budget:
            return False
        return True

    def get_problem_info(self) -> Dict[str, Any]:
        if not self._data_loaded:
            self.load_data()
        host_candidates = [n for n in self.candidate_positions if self._is_host(n)]
        svc_candidates = [n for n in self.candidate_positions if not self._is_host(n)]
        return {
            "scenario": self.scenario,
            "total_nodes": len(self.nodes),
            "candidate_positions": self.candidate_positions,
            "host_candidates": host_candidates,
            "service_candidates": svc_candidates,
            "constraints": self.constraints,
            "total_initial_risk": float(sum(self.initial_risks.values())),
            "total_initial_risk_common": float(sum(self.initial_risks_common.values())),
            "total_initial_risk_expert": float(sum(self.initial_risks_expert.values())),
        }

    def get_constraint_analysis(self) -> Dict[str, Any]:
        if not self._data_loaded:
            self.load_data()

        host_candidates = [n for n in self.candidate_positions if self._is_host(n)]
        svc_candidates = [n for n in self.candidate_positions if not self._is_host(n)]

        min_host = int(self.constraints["min_host_honeypots"])
        min_service = int(self.constraints["min_service_honeypots"])
        budget = int(self.constraints["resource_budget"])
        c_host = int(self.constraints["host_honeypot_cost"])
        c_svc = int(self.constraints["service_honeypot_cost"])

        min_cost = min_host * c_host + min_service * c_svc
        max_with_budget_service_only = budget // max(c_svc, 1)
        max_with_budget_host_only = budget // max(c_host, 1)

        return {
            "total_candidates": len(self.candidate_positions),
            "host_candidates": len(host_candidates),
            "service_candidates": len(svc_candidates),
            "host_candidate_ids": host_candidates,
            "service_candidate_ids": svc_candidates,
            "constraints": self.constraints,
            "cost_analysis": {
                "min_deployment_cost": min_cost,
                "budget": budget,
                "budget_sufficient": min_cost <= budget,
                "max_service_only": max_with_budget_service_only,
                "max_host_only": max_with_budget_host_only,
            },
            "feasibility": {
                "has_enough_hosts": len(host_candidates) >= min_host,
                "has_enough_services": len(svc_candidates) >= min_service,
                "budget_allows_minimum": min_cost <= budget,
            },
        }

    def max_items_affordable(self) -> int:
        budget = int(self.constraints["resource_budget"])
        c_host = int(self.constraints["host_honeypot_cost"])
        c_svc = int(self.constraints["service_honeypot_cost"])
        if budget < c_host:
            return 0
        return 1 + (budget - c_host) // max(c_svc, 1)


# ================= 小工具 ================= #
def _is_int_like(x) -> bool:
    try:
        s = str(x).strip()
        return s.lstrip("-").isdigit()
    except Exception:
        return False


def _safe_float(v) -> float:
    try:
        x = float(v)
        if not math.isfinite(x):
            return 0.0
        return x
    except Exception:
        return 0.0
