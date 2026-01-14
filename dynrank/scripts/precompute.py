import networkx as nx
from scipy.sparse import load_npz
from pathlib import Path
import json
import time
import numpy as np
import sys
import logging
from collections import deque
from typing import Dict, List, Set, Any
from dynrank.scripts.read_file import read_json_file
from dynrank.models.rank_initializer import get_honeypot_subgraph_pagerank, get_honeypot_subgraph_pagerank_updated
from dynrank.scripts.handle_graph import read_strategy
from dynrank.models.push_based_pagerank import incremental_pagerank_update

# =========================
# 路径与导入
# =========================
PROJECT_ROOT = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))


def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
    """Safely fetch attribute or key from dict/Node objects."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _lookup_node(nodes: Any, node_id: int) -> Any:
    """Return node object for a numeric id, tolerating str/int keys."""
    if not isinstance(nodes, dict):
        return None
    if node_id in nodes:
        return nodes[node_id]
    return nodes.get(str(node_id))


def _infer_zone(nodes: Any, nid: int) -> str:
    """Infer external/internal zone for a node, following legacy heuristics."""
    node = _lookup_node(nodes, nid)
    zone_raw = str(_get_attr(node, "network_zone", "") or "").lower()
    if zone_raw:
        return zone_raw
    host_nm = str(_get_attr(node, "host_name", "") or "").lower()
    if host_nm == "internet":
        return "external"
    for pa in _get_attr(node, "parents", []) or []:
        try:
            pa_i = int(pa)
        except Exception:
            continue
        parent_node = _lookup_node(nodes, pa_i)
        parent_host = str(_get_attr(parent_node, "host_name", "") or "").lower()
        if parent_host == "internet":
            return "external"
    return "internal"


def compute_and_reachability(nodes: Any) -> Dict[str, Any]:
    """Precompute AND-node reachability matrix between external and internal zones."""
    candidate_ids: List[int] = []
    node_zone: Dict[int, str] = {}

    for key, node in (nodes or {}).items():
        try:
            nid = int(key)
        except Exception:
            continue
        if nid > 100000:
            continue
        ntype = str(_get_attr(node, "node_type", "") or "").upper()
        desc = str(_get_attr(node, "description", "") or "")
        if ntype == "AND" and "midian" not in desc.lower():
            candidate_ids.append(nid)
            node_zone[nid] = _infer_zone(nodes, nid)

    candidate_ids.sort()
    cand_set = set(candidate_ids)
    adjacency: Dict[int, Set[int]] = {nid: set() for nid in candidate_ids}

    for key, node in (nodes or {}).items():
        try:
            nid = int(key)
        except Exception:
            continue
        if nid not in cand_set:
            continue
        for pa in _get_attr(node, "parents", []) or []:
            try:
                pa_i = int(pa)
            except Exception:
                continue
            if pa_i in cand_set:
                adjacency[pa_i].add(nid)
        for ch in _get_attr(node, "children", []) or []:
            try:
                ch_i = int(ch)
            except Exception:
                continue
            if ch_i in cand_set:
                adjacency[nid].add(ch_i)

    from collections import deque as _dq

    def _reach_map(src: int) -> Set[int]:
        seen: Set[int] = set()
        q = _dq([src])
        while q:
            u = q.popleft()
            for v in adjacency.get(u, ()):
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        return seen

    def _dist_map(src: int) -> Dict[int, int]:
        dist: Dict[int, int] = {}
        q = _dq([(src, 0)])
        seen: Set[int] = {src}
        while q:
            u, d = q.popleft()
            for v in adjacency.get(u, ()):
                if v in seen:
                    continue
                seen.add(v)
                nd = d + 1
                dist[v] = nd
                q.append((v, nd))
        return dist

    dist_maps = {src: _dist_map(src) for src in candidate_ids}

    def _weight_from_dist(distance: int) -> float:
        # distance >= 1
        return (0.5) ** (max(1, distance) - 1)

    matrix: List[List[float]] = []
    for src in candidate_ids:
        row: List[float] = []
        for dst in candidate_ids:
            weight = -1.0
            src_zone = node_zone.get(src, "internal")
            dst_zone = node_zone.get(dst, "internal")

            if src_zone == "external" and dst_zone == "internal":
                dist = dist_maps.get(src, {}).get(dst)
                if dist is not None and dist >= 1:
                    weight = max(weight, _weight_from_dist(dist))
            if dst_zone == "external" and src_zone == "internal":
                dist_rev = dist_maps.get(dst, {}).get(src)
                if dist_rev is not None and dist_rev >= 1:
                    weight = max(weight, _weight_from_dist(dist_rev))

            row.append(weight)
        matrix.append(row)

    return {
        "and_nodes": candidate_ids,
        "matrix": matrix,
    }


class HoneypotAttractionPrecomputer:
    """蜜罐吸引力矩阵预计算器"""

    def __init__(self, scenario: str, config_path: str = None):
        self.scenario = scenario
        self.config_path = config_path or Path(__file__).parent.parent / "config" / "scenarios.json"

        # 加载配置
        self.global_config, self.scenario_config = self._load_config()
        self.precompute_config = self.global_config.get('honeypot_precompute', {})

        # 预计算参数
        self.decay_factor = self.precompute_config.get('decay_factor', 0.8)
        self.max_path_length = self.precompute_config.get('max_path_length', 3)
        self.min_attraction_threshold = self.precompute_config.get('min_attraction_threshold', 1e-6)

        # 缓存配置
        cache_dir = Path(self.precompute_config.get('cache_dir', 'cache/honeypot_matrices'))
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir = cache_dir

    def _load_config(self):
        """加载配置文件"""
        with open(self.config_path, 'r', encoding='utf-8') as f:
            config_data = json.load(f)

        global_config = config_data.get('global', {})
        scenario_config = config_data.get('scenarios', {}).get(self.scenario, {})

        return global_config, scenario_config

    def node_to_dict(self, node):
        """把自定义 Node 对象安全转换为可 JSON 序列化 dict"""
        # 如果已经是基础类型或 None
        if isinstance(node, (int, float, str)) or node is None:
            return node

        # 如果是 list
        if isinstance(node, list):
            return [self.node_to_dict(x) for x in node]

        # 如果是 dict
        if isinstance(node, dict):
            return {str(k): self.node_to_dict(v) for k, v in node.items()}

        # 否则当作自定义对象：用 dir + getattr 拿属性
        d = {}
        for attr in dir(node):
            if attr.startswith("_"):  # 跳过 __class__ 等内部属性
                continue
            try:
                val = getattr(node, attr)
            except Exception:
                continue
            # 只保留可序列化字段
            if isinstance(val, (int, float, str)) or val is None:
                d[attr] = val
            elif isinstance(val, (list, dict)):
                d[attr] = self.node_to_dict(val)
            else:
                # 递归处理子 Node
                d[attr] = self.node_to_dict(val)
        return d

    def graph_nodes_to_dict(self, nodes):
        """把 dict[str, Node] 转成 dict[str, dict]"""
        return {str(k): self.node_to_dict(v) for k, v in nodes.items()}

    def _build_graph(self, topology_data):
        """构建NetworkX图用于路径计算"""
        old_nodes = topology_data['nodes']
        edges = topology_data['edges']
        nodes = self.graph_nodes_to_dict(old_nodes)
        # 创建有向图
        G = nx.DiGraph()

        # 添加节点
        node_mapping = {}
        reverse_mapping = {}
        candidate_positions = []

        for i, (node_id, node_data) in enumerate(nodes.items()):
            node_id_int = int(node_id)
            if node_id_int > 100000:
                continue

            node_mapping[node_id_int] = i
            reverse_mapping[i] = node_id_int

            # 添加节点属性
            G.add_node(i, **node_data)
            # 确定候选蜜罐位置
            if (node_data.get('node_type') == 'AND' and 'midian' not in node_data.get('description', '')):
                candidate_positions.append(i)

        # 添加边
        for edge in edges:
            if edge.get('type') in ['and_to_and', 'attacker_to_and', 'and_to_leaf_or']:
                src = node_mapping.get(edge['source'])
                dst = node_mapping.get(edge['destination'])
                if src is not None and dst is not None:
                    G.add_edge(src, dst, **edge)
                    G.add_edge(dst, src, **edge)

        return G, reverse_mapping, candidate_positions

    def _build_graph_updated(self, topology_data):
        """构建NetworkX图用于路径计算"""
        old_nodes = topology_data['nodes']
        edges = topology_data['edges']
        nodes = self.graph_nodes_to_dict(old_nodes)

        # 添加节点
        node_mapping = {}
        update_nodes, update_edges = {}, []
        reverse_mapping = {}
        candidate_positions = []

        for i, (node_id, node_data) in enumerate(nodes.items()):
            node_id_int = int(node_id)
            if node_id_int > 100000:
                continue

            node_mapping[node_id_int] = i
            reverse_mapping[i] = node_id_int
            update_nodes[node_id] = old_nodes[node_id]
            update_nodes[node_id].parents = [
                p for p in update_nodes[node_id].parents if int(p) <= 100000
            ]
            update_nodes[node_id].children = [
                p for p in update_nodes[node_id].children if int(p) <= 100000
            ]
            # 确定候选蜜罐位置
            if (node_data.get('node_type') == 'AND' and 'midian' not in node_data.get('description', '')):
                candidate_positions.append(i)

        # 添加边
        for edge in edges:
            src = node_mapping.get(edge[0])
            dst = node_mapping.get(edge[1])
            if src is not None and dst is not None and edge[0] < 100000 and edge[1] < 100000:
                update_edges.append((src, dst))

        return update_nodes, update_edges, reverse_mapping, candidate_positions

    def _calculate_attraction_matrix(self, reverse_mapping,
                                     candidate_positions, init_rank_score_common,
                                     init_rank_score_expert, and_reachability=None):

        n_nodes = len(reverse_mapping)
        attraction_matrix_common = np.zeros((n_nodes, n_nodes))
        attraction_matrix_expert = np.zeros((n_nodes, n_nodes))
        mapping = {v: k for k, v in reverse_mapping.items()}

        share_common = {}
        share_expert = {}
        reachability_info = and_reachability

        for j in candidate_positions:
            hp_node_id = reverse_mapping[j]
            honeypot_strategy = [hp_node_id]
            result = run_eval_with_honeypots(
                self.scenario,
                honeypot_strategy,
                init_rank_score_common,
                init_rank_score_expert,
                and_reachability=and_reachability,
            )

            if reachability_info is None:
                reachability_info = result.get("and_reachability")

            share_common[int(hp_node_id)] = float(result.get("share_risk_common", 0.0))
            share_expert[int(hp_node_id)] = float(result.get("share_risk_expert", 0.0))

            attract_common = result.get("attract_common", {})
            for i, down in attract_common.items():
                row_idx = mapping.get(i)
                if row_idx is not None:
                    attraction_matrix_common[row_idx, j] = down

            attract_expert = result.get("attract_expert", {})
            for i, down in attract_expert.items():
                row_idx = mapping.get(i)
                if row_idx is not None:
                    attraction_matrix_expert[row_idx, j] = down

        return attraction_matrix_common, attraction_matrix_expert, share_common, share_expert, reachability_info

    def _calculate_attraction_matrix_updated(self, nodes, edges, reverse_mapping,
                                             candidate_positions, init_rank_score_common,
                                             init_rank_score_expert,
                                             honeypot_escape_common: float = 0.0,
                                             honeypot_escape_expert: float = 0.0,
                                             and_reachability=None):
        """计算吸引力矩阵 A[i,j] = 节点 j 作为蜜罐对节点 i 的吸引力。"""
        n_nodes = len(reverse_mapping)
        attraction_matrix_common = np.zeros((n_nodes, n_nodes))
        attraction_matrix_expert = np.zeros((n_nodes, n_nodes))

        # reverse_mapping: column_index -> node_id
        index_mapping = {}
        for col_idx, node_id in reverse_mapping.items():
            try:
                index_mapping[int(node_id)] = col_idx
            except Exception:
                continue

        share_common = {}
        share_expert = {}
        reachability_info = and_reachability

        for j in candidate_positions:
            honeypot_node_id = reverse_mapping[j]
            honeypot_strategy = [honeypot_node_id]
            result = run_eval_with_honeypots_updated(
                nodes,
                edges,
                honeypot_strategy,
                init_rank_score_common,
                init_rank_score_expert,
                honeypot_escape_common=honeypot_escape_common,
                honeypot_escape_expert=honeypot_escape_expert,
                and_reachability=and_reachability,
            )

            if reachability_info is None:
                reachability_info = result.get("and_reachability")

            try:
                share_common[int(honeypot_node_id)] = result["share_risk_common"]
                share_expert[int(honeypot_node_id)] = result["share_risk_expert"]
            except Exception:
                share_common[honeypot_node_id] = result["share_risk_common"]
                share_expert[honeypot_node_id] = result["share_risk_expert"]

            attract_common = result.get("attract_common", {})
            for node_id, down in attract_common.items():
                try:
                    row_idx = index_mapping[int(node_id)]
                except Exception:
                    continue
                attraction_matrix_common[row_idx, j] = down

            attract_expert = result.get("attract_expert", {})
            for node_id, down in attract_expert.items():
                try:
                    row_idx = index_mapping[int(node_id)]
                except Exception:
                    continue
                attraction_matrix_expert[row_idx, j] = down

        return attraction_matrix_common, attraction_matrix_expert, share_common, share_expert, reachability_info

    def compute_attraction_matrix(self, topology_file: str, init_rank_score_common, init_rank_score_expert,
                                  force_recompute: bool = False):
        start_time = time.time()

        # 加载拓扑数据
        with open(topology_file, 'r', encoding='utf-8') as f:
            topology_data = json.load(f)
        # 构建图
        G, reverse_mapping, candidate_positions = self._build_graph(topology_data)

        and_reachability_info = compute_and_reachability(topology_data.get('nodes', {}))

        # 计算吸引力矩阵
        calc_result = self._calculate_attraction_matrix(
            reverse_mapping,
            candidate_positions,
            init_rank_score_common,
            init_rank_score_expert,
            and_reachability=and_reachability_info,
        )
        (attraction_matrix_common,
         attraction_matrix_expert,
         share_common,
         share_expert,
         reachability_info) = calc_result

        if reachability_info is None:
            reachability_info = and_reachability_info

        metadata = {
            'scenario': self.scenario,
            'topology_file': str(topology_file),
            'config': self.precompute_config,
            'node_mapping': reverse_mapping,
            'candidate_positions': [reverse_mapping[i] for i in candidate_positions],
            'matrix_shape': attraction_matrix_common.shape,
            'non_zero_elements': int(np.count_nonzero(attraction_matrix_common)),
            'share_risk_common': share_common,
            'share_risk_expert': share_expert,
            'computation_time': time.time() - start_time,
            'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'and_reachability': reachability_info,
        }
        return attraction_matrix_common, attraction_matrix_expert, metadata

    def compute_attraction_matrix_update(self, nodes, edges, honeypot_rank_common, honeypot_rank_expert,
                                         force_recompute: bool = False):
        # 重新计算
        start_time = time.time()
        # 构建图
        update_nodes, update_edges, reverse_mapping, candidate_positions = self._build_graph_updated(
            {'nodes': nodes, 'edges': edges})

        and_reachability_info = compute_and_reachability(update_nodes)

        # 计算吸引力矩阵
        filtered_edges = [edge for edge in edges if all(x <= 100000 for x in edge)]
        escape_cfg = (self.global_config or {}).get("honeypot_escape", {})
        esc_common = float(escape_cfg.get("common", 0.0) or 0.0)
        esc_expert = float(escape_cfg.get("expert", 0.0) or 0.0)
        calc_result = self._calculate_attraction_matrix_updated(
            update_nodes,
            filtered_edges,
            reverse_mapping,
            candidate_positions,
            honeypot_rank_common,
            honeypot_rank_expert,
            honeypot_escape_common=esc_common,
            honeypot_escape_expert=esc_expert,
            and_reachability=and_reachability_info,
        )

        if isinstance(calc_result, tuple) and len(calc_result) == 5:
            attraction_common, attraction_expert, share_common, share_expert, reachability_info = calc_result
        else:
            attraction_common, attraction_expert, share_common, share_expert = calc_result  # type: ignore
            reachability_info = None

        if reachability_info is None:
            reachability_info = and_reachability_info

        metadata = {
            'scenario': self.scenario,
            'config': self.precompute_config,
            'node_mapping': reverse_mapping,
            'candidate_positions': [reverse_mapping[i] for i in candidate_positions],
            'matrix_shape': attraction_common.shape,
            'non_zero_elements': int(np.count_nonzero(attraction_common)),
            'share_risk_common': share_common,
            'share_risk_expert': share_expert,
            'computation_time': time.time() - start_time,
            'created_at': time.strftime('%Y-%m-%d %H:%M:%S')
        }
        metadata['and_reachability'] = reachability_info
        return attraction_common, attraction_expert, metadata


def run_eval_with_honeypots(
        scenario: str,
        honeypot_strategy,
        init_rank_score_common,
        init_rank_score_expert,
        visualize_pdf: bool = False,
        pdf_path=None,
        and_reachability=None,
):
    config_path = PROJECT_ROOT / "config" / "scenarios.json"
    with open(config_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        scen_cfg = data["scenarios"][scenario]
        global_cfg = data["global"]

    escape_cfg = global_cfg.get("honeypot_escape", {})
    escape_common = escape_cfg.get("common")
    escape_expert = escape_cfg.get("expert")

    # 读取原始图（get_subgraph_pagerank 需要 nodes/edges）
    nodes, edges = read_json_file(scen_cfg["and_topology_file"])
    reachability_info = and_reachability if isinstance(and_reachability, dict) else None
    candidate_ids = reachability_info.get("and_nodes", []) if reachability_info else []
    and_reach_matrix = reachability_info.get("matrix", []) if reachability_info else []
    new_nodes, new_edges = read_strategy(nodes, honeypot_strategy, org_edges=edges)

    # 1) 子图精算并回写 total_nodes（你已有）
    total_nodes, total_edges = get_honeypot_subgraph_pagerank(
        nodes,
        edges,
        new_nodes,
        init_rank_score_common,
        init_rank_score_expert,
        honeypot_escape_common=escape_common,
        honeypot_escape_expert=escape_expert,
    )

    # 3) push 扩散
    total_nodes = incremental_pagerank_update(
        total_nodes,
        src_attr="init_rank_common",
        sub_attr="subgraph_pagerank_common",
        out_attr="init_honey_common",
        alpha=0.96,
        trap_retain=0.6,
        normal_retain=0.30,
        honeypot_push_scale=0.35,
        anchor_mode="blend",
        anchor_blend=0.7,
        honeypot_escape=escape_common
    )
    total_nodes = incremental_pagerank_update(
        total_nodes,
        src_attr="init_rank_expert",
        sub_attr="subgraph_pagerank_expert",
        out_attr="init_honey_expert",
        alpha=0.96,
        trap_retain=0.6,
        normal_retain=0.30,
        honeypot_push_scale=0.35,
        anchor_mode="blend",
        anchor_blend=0.7,
        honeypot_escape=escape_expert
    )

    # 4) 计算蜜罐分担风险量和各蜜罐风险
    share_risk_common, share_risk_expert = 0, 0
    honeypot_nodes_common, honeypot_nodes_expert = {}, {}
    attract_org_graph_nodes_common, attract_org_graph_nodes_expert = {}, {}
    for nid, node in total_nodes.items():
        if 'midian' in node.description:
            share_risk_common += node.init_honey_common
            share_risk_expert += node.init_honey_expert
            honeypot_nodes_common[node.node_id] = node.init_honey_common
            honeypot_nodes_expert[node.node_id] = node.init_honey_expert
        else:
            attract_org_graph_nodes_common[node.node_id] = node.init_rank_common - node.init_honey_common
            attract_org_graph_nodes_expert[node.node_id] = node.init_rank_expert - node.init_honey_expert
    if visualize_pdf:
        _render_honeypot_graph(
            scenario=scenario,
            total_nodes=total_nodes,
            total_edges=total_edges,
            pdf_path=pdf_path,
        )

    return {
        "success": True,
        "scenario": scenario,
        "result": total_nodes,
        "share_risk_common": share_risk_common,
        "share_risk_expert": share_risk_expert,
        "honeypot_nodes_common": honeypot_nodes_common,
        "honeypot_nodes_expert": honeypot_nodes_expert,
        "attract_common": attract_org_graph_nodes_common,
        "attract_expert": attract_org_graph_nodes_expert,
        "and_reachability": reachability_info,
    }


def run_eval_with_honeypots_updated(nodes, edges, honeypot_strategy, init_rank_score_common,
                                    init_rank_score_expert,
                                    honeypot_escape_common: float = 0.0,
                                    honeypot_escape_expert: float = 0.0,
                                    and_reachability=None):
    reachability_info = and_reachability if isinstance(and_reachability, dict) else None
    candidate_ids: List[int] = list(reachability_info.get("and_nodes", [])) if reachability_info else []
    and_reach_matrix: List[List[int]] = reachability_info.get("matrix", []) if reachability_info else []

    new_nodes, new_edges = read_strategy(nodes, honeypot_strategy, org_edges=edges)
    filtered_score_common = [pair for pair in init_rank_score_common if pair[0] <= 100000]
    filtered_score_expert = [pair for pair in init_rank_score_expert if pair[0] <= 100000]

    # 1) 子图精算并回写 total_nodes（你已有）
    total_nodes, total_edges = get_honeypot_subgraph_pagerank_updated(
        nodes,
        edges,
        new_nodes,
        filtered_score_common,
        filtered_score_expert,
        honeypot_escape_common=honeypot_escape_common,
        honeypot_escape_expert=honeypot_escape_expert,
    )

    # 3) push 扩散
    total_nodes = incremental_pagerank_update(
        total_nodes,
        src_attr="dyn_rank_common",
        sub_attr="dyn_subgraph_update_common",
        out_attr="final_rank_common",
        alpha=0.96,
        trap_retain=0.55,
        normal_retain=0.30,
        honeypot_push_scale=0.35,
        anchor_mode="blend",
        anchor_blend=0.50,
        honeypot_escape=honeypot_escape_common if honeypot_escape_common is not None else 0.10
    )
    total_nodes = incremental_pagerank_update(
        total_nodes,
        src_attr="dyn_rank_expert",
        sub_attr="dyn_subgraph_update_expert",
        out_attr="final_rank_expert",
        alpha=0.96,
        trap_retain=0.55,
        normal_retain=0.30,
        honeypot_push_scale=0.35,
        anchor_mode="blend",
        anchor_blend=0.50,
        honeypot_escape=honeypot_escape_expert if honeypot_escape_expert is not None else 0.10
    )

    # 4) 计算蜜罐分担风险量和各蜜罐风险
    share_risk_common, share_risk_expert = 0, 0
    honeypot_nodes_common, honeypot_nodes_expert = {}, {}
    attract_org_graph_nodes_common, attract_org_graph_nodes_expert = {}, {}
    for nid, node in total_nodes.items():
        if 'midian' in node.description:
            share_risk_common += node.final_rank_common
            share_risk_expert += node.final_rank_expert
            honeypot_nodes_common[node.node_id] = node.final_rank_common
            honeypot_nodes_expert[node.node_id] = node.final_rank_expert
        else:
            attract_org_graph_nodes_common[node.node_id] = node.dyn_rank_common - node.final_rank_common
            attract_org_graph_nodes_expert[node.node_id] = node.dyn_rank_expert - node.final_rank_expert
    return {
        "success": True,
        "result": total_nodes,
        "share_risk_common": share_risk_common,
        "share_risk_expert": share_risk_expert,
        "honeypot_nodes_common": honeypot_nodes_common,
        "honeypot_nodes_expert": honeypot_nodes_expert,
        "attract_common": attract_org_graph_nodes_common,
        "attract_expert": attract_org_graph_nodes_expert,
        "and_reachability": reachability_info,
    }


def _render_honeypot_graph(
        scenario: str,
        total_nodes,
        total_edges,
        pdf_path=None,
        logger=None,
) -> None:
    logger = logger or logging.getLogger(__name__)
    try:
        from graphviz import Digraph  # type: ignore
    except Exception:
        logger.warning("Graphviz 未安装，跳过蜜罐连接图导出")
        return

    def _get(node_obj, attr, default=None):
        if isinstance(node_obj, dict):
            return node_obj.get(attr, default)
        return getattr(node_obj, attr, default)

    def _is_honeypot(node_obj) -> bool:
        desc = _get(node_obj, "description", "") or ""
        return isinstance(desc, str) and ("midian" in desc.lower())

    def _resolve_style(node_obj):
        desc = (_get(node_obj, "description", "") or "")
        node_type = str(_get(node_obj, "node_type", "") or "").upper()

        if _is_honeypot(node_obj):
            return "ellipse", "#FFE066"

        if node_type == "AND":
            return "ellipse", "#A8E6A3"

        if node_type in {"LEAF", "OR"}:
            desc_lower = desc.lower()
            if "attackerlocated" in desc_lower:
                return "box", "#FF5F56"
            return "diamond", "#8EC7FF"

        return "ellipse", "#D3D3D3"

    allowed_nodes = {}
    graph = Digraph("honeypot_topology", format="pdf")
    graph.attr(rankdir="TB", nodesep="0.6", ranksep="0.8", splines="true")

    for key, node_obj in total_nodes.items():
        try:
            node_id = int(_get(node_obj, "node_id", key))
        except Exception:
            continue
        node_type = str(_get(node_obj, "node_type", "") or "").upper()
        if node_type not in {"AND", "LEAF", "OR"} and not _is_honeypot(node_obj):
            continue

        desc = _get(node_obj, "description", "") or ""
        label_lines = [str(node_id)]
        if desc:
            label_lines.append(desc)
        label = "\n".join(label_lines)

        shape, fill = _resolve_style(node_obj)
        graph.node(
            str(node_id),
            label=label,
            shape=shape,
            style="filled",
            fillcolor=fill,
            fontsize="12",
            fontname="Arial",
        )
        allowed_nodes[node_id] = node_obj

    if not allowed_nodes:
        logger.info("未检索到 AND/蜜罐节点，跳过图输出")
        return

    adjacency = {nid: [] for nid in allowed_nodes}
    indegree = {nid: 0 for nid in allowed_nodes}

    for edge in total_edges or []:
        if isinstance(edge, dict):
            src = edge.get("source")
            dst = edge.get("destination")
        else:
            try:
                src, dst = edge
            except Exception:
                continue
        try:
            src_i = int(src)
            dst_i = int(dst)
        except Exception:
            continue
        if src_i in allowed_nodes and dst_i in allowed_nodes:
            graph.edge(str(src_i), str(dst_i))
            adjacency[src_i].append(dst_i)
            indegree[dst_i] += 1

    def _is_attacker(node_obj) -> bool:
        desc = (_get(node_obj, "description", "") or "").lower()
        return "attackerlocated" in desc

    levels = {nid: None for nid in allowed_nodes}
    q = deque()
    for nid, node_obj in allowed_nodes.items():
        if _is_attacker(node_obj):
            levels[nid] = 0
            q.append(nid)

    if not q:
        for nid in allowed_nodes:
            if indegree.get(nid, 0) == 0:
                levels[nid] = 0
                q.append(nid)

    while q:
        nid = q.popleft()
        current_level = levels.get(nid, 0) or 0
        for nb in adjacency.get(nid, []):
            next_level = current_level + 1
            if levels[nb] is None or next_level > (levels[nb] or 0):
                levels[nb] = next_level
            indegree[nb] = max(indegree.get(nb, 0) - 1, 0)
            if indegree[nb] == 0:
                q.append(nb)

    rank_groups = {}
    for nid in allowed_nodes:
        level = levels.get(nid)
        if level is None:
            level = 0
        rank_groups.setdefault(level, []).append(str(nid))

    for depth in sorted(rank_groups.keys()):
        with graph.subgraph() as same_rank:
            same_rank.attr(rank="same")
            for node_name in rank_groups[depth]:
                same_rank.node(node_name)

    with graph.subgraph(name="cluster_legend") as legend:
        legend.attr(label="Legend", fontsize="12", style="dashed")
        legend.node("legend_and", "AND Node", shape="ellipse", style="filled", fillcolor="#A8E6A3")
        legend.node("legend_leaf", "Leaf / OR Node", shape="diamond", style="filled", fillcolor="#8EC7FF")
        legend.node("legend_attacker", "Attacker Located", shape="box", style="filled", fillcolor="#FF5F56")
        legend.node("legend_honeypot", "Honeypot", shape="ellipse", style="filled", fillcolor="#FFE066")
        legend.attr(rank="same")

    if pdf_path:
        out_path = Path(pdf_path)
        if out_path.suffix.lower() == ".pdf":
            directory = out_path.parent if out_path.parent.name else Path(".")
            filename = out_path.stem or f"{scenario}_and_honeypots"
        elif out_path.is_dir():
            directory = out_path
            filename = f"{scenario}_and_honeypots"
        else:
            directory = out_path.parent
            filename = out_path.name or f"{scenario}_and_honeypots"
    else:
        directory = PROJECT_ROOT / "output"
        filename = f"{scenario}_and_honeypots"

    directory.mkdir(parents=True, exist_ok=True)
    graph.render(filename=filename, directory=str(directory), cleanup=True)
    logger.info("蜜罐连接图已导出: %s", (directory / f"{filename}.pdf"))
