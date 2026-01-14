from collections import defaultdict, deque

import numpy as np
import copy
from dynrank.dataloader.data_loader import read_and_instantiate_nodes
# from scripts.read_attack_graph import draw_graph2
from dynrank.scripts.calculate_graph import Risk
from dynrank.utils.formula import Formula
from collections import defaultdict, deque
import re
from pathlib import Path
import json


def get_neighborhood(nodes, edges, new_node_ids, depth=2):
    """
    构造以 new_node_ids 为中心的 depth 阶邻域子图（节点+边），并按 parents 信息调整有向边方向。

    参数:
      nodes:         原图节点字典，key 可为 str(node_id) 或 int(node_id)，value 为 Node 或 dict
      edges:         原图边列表，元素为 dict({"source","destination"}) 或 (u, v)
      new_node_ids:  中心节点 id 列表（可为 str/int 混合）
      depth:         BFS 邻域深度

    返回:
      neighborhood_nodes: dict[str(node_id)] -> node_obj
      neighborhood_edges: List[{"source": int, "destination": int}]
    """

    # --- 工具：把边统一成 (str(u), str(v)) ---
    def _edge_to_uv_str(e):
        if isinstance(e, dict):
            u = e.get("source")
            v = e.get("destination")
        else:  # tuple/list
            u, v = e[0], e[1]
        return str(u), str(v)

    # --- 工具：输出边统一成 {"source": int, "destination": int} ---
    def _edge_to_dict_int(u, v):
        return {"source": int(u), "destination": int(v)}

    # --- 工具：判断 store 中 src 的 parents 是否包含 dst ---
    def _has_parent(src, dst, store):
        """检查在 store[str(src) 或 int(src)] 内，是否存在 parents 且包含 dst（统一转 int 比较）。"""
        # 兼容 nodes 的 key 既可能是 str 又可能是 int
        nd = store.get(str(src))
        if nd is None and isinstance(src, str) and src.isdigit():
            nd = store.get(int(src))
        if nd is None:
            return False

        parents = None
        if hasattr(nd, "parents"):
            parents = getattr(nd, "parents")
        elif isinstance(nd, dict):
            parents = nd.get("parents")

        if parents is None:
            return False

        try:
            dst_i = int(dst)
            if isinstance(parents, (set, list, tuple)):
                return dst_i in {int(x) for x in parents}
            return dst_i in parents
        except Exception:
            return False

    # Step 1: 初始种子
    initial_nodes = set(str(nid) for nid in (new_node_ids or []))

    # Step 2: 建无向邻接（用于 BFS 扩张）
    adj_list = defaultdict(set)
    for e in edges or []:
        u, v = _edge_to_uv_str(e)
        if u is None or v is None:
            continue
        adj_list[u].add(v)
        adj_list[v].add(u)

    neighborhood_edges = []

    # Step 3: BFS 扩张 depth 阶邻域
    visited = set(initial_nodes)
    queue = deque(initial_nodes)
    level = 0

    while queue and level < depth:
        next_level = set()
        while queue:
            node = queue.popleft()
            for nei in adj_list.get(node, ()):
                if nei not in visited or node not in visited:
                    visited.add(nei)
                    next_level.add(nei)
                # 先按 BFS 无向遍历记录一条边（后面再按 parents 调向）
                neighborhood_edges.append(_edge_to_dict_int(node, nei))
        queue = deque(next_level)
        level += 1

    # Step 4: 收集节点对象（只从原图 nodes 取）
    neighborhood_nodes = {}
    for node_id in visited:
        obj = nodes.get(node_id)
        if obj is None and node_id.isdigit():
            obj = nodes.get(int(node_id))
        if obj is not None:
            neighborhood_nodes[node_id] = obj

    # Step 5: 依据 parents 纠正有向边方向（健壮化：字段缺失时跳过）
    fixed_edges = []
    for e in neighborhood_edges:
        s = e["source"]
        d = e["destination"]
        # 如果原图中 s 的 parents 包含 d，说明真正方向应为 d->s
        if _has_parent(s, d, nodes):
            fixed_edges.append({"source": int(d), "destination": int(s)})
        else:
            fixed_edges.append({"source": int(s), "destination": int(d)})

    # Step 6: 去重（只保留落在 visited 集合中的边）
    unique = {}
    visited_str = visited  # 都是 str
    for e in fixed_edges:
        su, sv = str(e["source"]), str(e["destination"])
        if su in visited_str and sv in visited_str:
            unique[(e["source"], e["destination"])] = e
    neighborhood_edges = list(unique.values())

    return neighborhood_nodes, neighborhood_edges


def get_neighborhood_graph(nodes, edges, new_nodes):
    # 读取新增节点和边
    print("读取新增节点和边")
    # add_nodes, add_edges = read_and_instantiate_nodes(remove_data_path)

    merged_nodes = nodes.copy()
    merged_edges = edges.copy()

    for node_id, node in new_nodes.items():
        merged_nodes[node_id] = node
        for child in node.children:
            merged_edges.append((int(node_id), child))
        for father in node.parents:
            merged_edges.append((father, int(node_id)))

    # 计算新增节点的hostname
    for node_id, node in new_nodes.items():
        merged_nodes[node_id].host_name = merged_nodes[str(merged_nodes[node_id].parents[0])].host_name
        merged_nodes[node_id].depth = merged_nodes[str(merged_nodes[node_id].parents[0])].depth

        pattern = re.compile(r'(T\d{4})')
        tech_id = pattern.search(node.description).group(1)
        if not tech_id:
            calculated_risk = 0.5
        else:
            tech_data = tech_risk_data(tech_id)
            # 创建风险对象
            risk = Risk()
            risk.id = tech_id
            risk.pte = tech_data.get("PTE", 1.0)
            risk.pr = tech_data.get("PR", "")
            risk.ui = tech_data.get("UI", "")
            risk.confidentiality = tech_data.get("confidentiality", "")
            risk.integrity = tech_data.get("integrity", "")
            risk.availability = tech_data.get("availability", "")
            calculated_risk = Formula.calculate_tec_risk_score(risk)
            merged_nodes[node_id].riskValue2 = calculated_risk
            # print(calculated_risk)

    node_type_count = np.zeros(3)
    for node_id, node in new_nodes.items():
        if node.node_type == "AND":
            node_type_count[0] += 1
        elif node.node_type == "LEAF":
            node_type_count[1] += 1
        else:
            node_type_count[2] += 1
    # 获取新增节点及其3阶邻域的节点和边
    # print("获取新增节点及其3阶邻域的节点和边", edges)
    neighborhood_nodes, neighborhood_edges = get_neighborhood(merged_nodes, merged_edges, new_nodes, depth=3)
    # draw_graph2(neighborhood_nodes, neighborhood_edges, 'neighborhood_graph')
    for node_id, node in neighborhood_nodes.items():
        node.metric = node.riskValue2 if node.riskValue2 else node.riskValue
    for node_id, node in merged_nodes.items():
        node.metric = node.riskValue2 if node.riskValue2 else node.riskValue
    return neighborhood_nodes, neighborhood_edges, node_type_count, merged_nodes, merged_edges

import copy
import numpy as np

def get_neighborhood_honeypot_graph(nodes, edges, new_nodes):
    """
    合并新增蜜罐到原图，并构造 2 跳邻域子图（仅做基本功能）：
      - 合并节点
      - 互补父子关系（父补子 / 子补父）
      - 按父子关系落边（包括可能存在的自环），然后去重
      - 取邻域、填 metric、排序
    返回：
      neighborhood_nodes, neighborhood_edges, node_type_count, merged_nodes, merged_edges
    """
    # 1) 深拷贝
    merged_nodes = copy.deepcopy(nodes) if nodes is not None else {}
    merged_edges = list(edges)[:] if edges is not None else []

    # 2) 合并新增节点（key 统一成 str）
    for node_id, node in new_nodes.items():
        merged_nodes[str(int(node_id))] = copy.deepcopy(node)

    # 小工具
    def _append_unique(seq, value):
        if seq is None:
            return [int(value)]
        target = int(value)
        for existing in seq:
            try:
                if int(existing) == target:
                    return seq
            except Exception:
                continue
        seq.append(target)
        return seq

    # 3) 同步父子关系（仅互补，不做删改）
    for node_id, _ in new_nodes.items():
        nid  = int(node_id)
        nkey = str(nid)
        node = merged_nodes[nkey]

        # 父补子：对每个 parent，把该新节点补进 parent.children
        for parent in getattr(node, "parents", []) or []:
            pkey = str(int(parent))
            pnode = merged_nodes.get(pkey)
            if pnode is not None:
                pnode.children = _append_unique(getattr(pnode, "children", []), nid)

        # 子补父：对每个 child，把该新节点补进 child.parents
        for child in getattr(node, "children", []) or []:
            ckey = str(int(child))
            cnode = merged_nodes.get(ckey)
            if cnode is not None:
                cnode.parents = _append_unique(getattr(cnode, "parents", []), nid)

        # 4) 按父子关系落边（不做任何过滤；若有自环则如实落 (u,u)）
        for child in getattr(node, "children", []) or []:
            merged_edges.append((nid, int(child)))
        for father in getattr(node, "parents", []) or []:
            merged_edges.append((int(father), nid))

    # 5) 去重为 (int,int)
    merged_edges = list({(int(u), int(v)) for (u, v) in merged_edges})

    # 6) 统计新增节点类型
    node_type_count = np.zeros(3)
    for _, n in new_nodes.items():
        t = getattr(n, "node_type", None)
        if t == "AND":
            node_type_count[0] += 1
        elif t == "LEAF":
            node_type_count[1] += 1
        else:
            node_type_count[2] += 1

    # 7) 取 2 跳邻域（如需严格 2 跳可把 depth=2）
    neighborhood_nodes, neighborhood_edges = get_neighborhood(
        merged_nodes, merged_edges, new_nodes, depth=3
    )

    # 8) 填充 metric
    for _, n in neighborhood_nodes.items():
        n.metric = getattr(n, "riskValue2", None) if getattr(n, "riskValue2", None) not in (None, 0) else getattr(n, "riskValue", None)
    for _, n in merged_nodes.items():
        n.metric = getattr(n, "riskValue2", None) if getattr(n, "riskValue2", None) not in (None, 0) else getattr(n, "riskValue", None)

    # 9) key 按 int 排序
    neighborhood_nodes = dict(sorted(neighborhood_nodes.items(), key=lambda kv: int(kv[0])))
    merged_nodes       = dict(sorted(merged_nodes.items(),       key=lambda kv: int(kv[0])))

    return neighborhood_nodes, neighborhood_edges, node_type_count, merged_nodes, merged_edges




def tech_risk_data(tech_id):
    file_path = Path('data') / 'TechRisk.json'
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    tech_data = data.get(tech_id)
    return tech_data
