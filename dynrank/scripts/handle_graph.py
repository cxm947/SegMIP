import json
import logging
from collections import defaultdict, deque
from typing import Dict, List, Set, Tuple
import copy

class Node:
    def __init__(self, node_id, description, node_type):
        self.node_id = node_id
        self.description = description
        self.node_type = node_type
        self.children = []
        self.parents = []
        self.host_name = None
        self.description1 = None
        self.depth = None
        self.riskValue = None
        self.riskValue2 = None
        self.init_rank = None
        self.network_zone = None


def extract_and_topology(graph_file: str, output_file: str = None) -> Dict:
    """
    提取AND节点拓扑结构，去除中间OR节点但保留连接关系

    Args:
        graph_file: 输入的图文件路径
        output_file: 输出文件路径（可选）

    Returns:
        Dict: 包含简化后拓扑的字典
    """
    logger = logging.getLogger(__name__)

    # 读取图数据
    with open(graph_file, 'r', encoding='utf-8') as f:
        graph_data = json.load(f)

    # 检查数据格式
    if isinstance(graph_data, dict) and 'nodes' in graph_data:
        nodes_data = graph_data['nodes']
        edges_data = graph_data.get('edges', [])
    else:
        nodes_data = graph_data
        edges_data = []

    logger.info(f"开始提取AND拓扑，原始图包含 {len(nodes_data)} 个节点")

    # 1. 分类所有节点
    and_nodes = []
    or_nodes = []
    leaf_nodes = []
    attacker_located_nodes = []

    for node_id, node_info in nodes_data.items():
        if not isinstance(node_info, dict):
            logger.error(f"节点 {node_id} 不是字典格式: {type(node_info)}")
            continue

        node_type = node_info.get('node_type', '')
        description = node_info.get('description', '')

        # 根据节点类型分类
        if node_type == 'AND':
            and_nodes.append(node_info)
        elif node_type == 'OR':
            or_nodes.append(node_info)
        elif node_type == 'LEAF':
            leaf_nodes.append(node_info)

        # 检查是否包含attackerLocated(internet)
        if 'attackerLocated(internet)' in description:
            attacker_located_nodes.append(node_info)

    # 2. 找出所有没有子节点的OR节点（叶子OR节点）
    leaf_or_nodes = []
    for node_info in or_nodes:
        children = node_info.get('children', [])
        if not children:
            leaf_or_nodes.append(node_info)

    logger.info(
        f"节点分类: {len(and_nodes)} AND, {len(or_nodes)} OR, {len(leaf_nodes)} LEAF, {len(attacker_located_nodes)} attacker, {len(leaf_or_nodes)} 叶子OR")

    # 3. 构建AND节点之间的直接连接关系
    and_to_and_edges = []
    and_node_ids = {node_info['node_id'] for node_info in and_nodes}
    or_node_ids = {node_info['node_id'] for node_info in or_nodes}

    for and_node in and_nodes:
        and_node_id = and_node['node_id']
        children = and_node.get('children', [])

        for child_id in children:
            if child_id in or_node_ids:
                or_node = None
                for or_node_candidate in or_nodes:
                    if or_node_candidate['node_id'] == child_id:
                        or_node = or_node_candidate
                        break

                if or_node:
                    or_children = or_node.get('children', [])
                    for final_target_id in or_children:
                        if final_target_id in and_node_ids:
                            new_edge = {
                                'source': and_node_id,
                                'destination': final_target_id,
                                'type': 'and_to_and',
                                'original_path': f"{and_node_id} -> {child_id} -> {final_target_id}"
                            }
                            and_to_and_edges.append(new_edge)

    # 4. 处理attackerLocated(internet)节点与AND节点的连接
    attacker_to_and_edges = []

    for attacker_node in attacker_located_nodes:
        attacker_node_id = attacker_node['node_id']
        children = attacker_node.get('children', [])

        for child_id in children:
            if child_id in and_node_ids:
                new_edge = {
                    'source': attacker_node_id,
                    'destination': child_id,
                    'type': 'attacker_to_and'
                }
                attacker_to_and_edges.append(new_edge)
            elif child_id in or_node_ids:
                or_node = None
                for or_node_candidate in or_nodes:
                    if or_node_candidate['node_id'] == child_id:
                        or_node = or_node_candidate
                        break

                if or_node:
                    or_children = or_node.get('children', [])
                    for final_target_id in or_children:
                        if final_target_id in and_node_ids:
                            new_edge = {
                                'source': attacker_node_id,
                                'destination': final_target_id,
                                'type': 'attacker_to_and',
                                'original_path': f"{attacker_node_id} -> {child_id} -> {final_target_id}"
                            }
                            attacker_to_and_edges.append(new_edge)

    # 5. 处理AND节点与叶子OR节点的连接
    and_to_leaf_edges = []
    leaf_or_node_ids = {node_info['node_id'] for node_info in leaf_or_nodes}

    for and_node in and_nodes:
        and_node_id = and_node['node_id']
        children = and_node.get('children', [])

        for child_id in children:
            if child_id in leaf_or_node_ids:
                new_edge = {
                    'source': and_node_id,
                    'destination': child_id,
                    'type': 'and_to_leaf_or'
                }
                and_to_leaf_edges.append(new_edge)

    # 6. 合并所有需要保留的节点和边
    preserved_nodes = and_nodes + attacker_located_nodes + leaf_or_nodes
    preserved_edges = and_to_and_edges + attacker_to_and_edges + and_to_leaf_edges

    # 7. ===== 关键修复：根据新的边结构更新每个节点的parents和children =====
    # 创建节点ID到节点的映射
    node_id_to_node = {}
    for node in preserved_nodes:
        node_id = node['node_id']
        # 深拷贝节点以避免修改原始数据
        updated_node = node.copy()
        updated_node['children'] = []  # 重置children
        updated_node['parents'] = []  # 重置parents
        node_id_to_node[node_id] = updated_node

    # 根据新的边更新parents和children
    for edge in preserved_edges:
        source_id = edge['source']
        dest_id = edge['destination']

        # 更新source节点的children
        if source_id in node_id_to_node:
            if dest_id not in node_id_to_node[source_id]['children']:
                node_id_to_node[source_id]['children'].append(dest_id)

        # 更新destination节点的parents
        if dest_id in node_id_to_node:
            if source_id not in node_id_to_node[dest_id]['parents']:
                node_id_to_node[dest_id]['parents'].append(source_id)

    # 8. 将节点列表转换为与原始格式一致的字典格式
    preserved_nodes_dict = {}
    for node_id, node in node_id_to_node.items():
        preserved_nodes_dict[str(node_id)] = node

    # 9. 构建结果
    result = {
        'nodes': preserved_nodes_dict,
        'edges': preserved_edges,
        'statistics': {
            'original_nodes': len(nodes_data),
            'original_edges': len(edges_data),
            'preserved_nodes': len(preserved_nodes),
            'preserved_edges': len(preserved_edges),
            'and_nodes': len(and_nodes),
            'attacker_located_nodes': len(attacker_located_nodes),
            'leaf_or_nodes': len(leaf_or_nodes),
            'and_to_and_edges': len(and_to_and_edges),
            'attacker_to_and_edges': len(attacker_to_and_edges),
            'and_to_leaf_edges': len(and_to_leaf_edges)
        }
    }

    logger.info(f"拓扑提取完成: {len(preserved_nodes)} 个节点, {len(preserved_edges)} 条边")
    logger.info("已根据新的边结构更新所有节点的parents和children字段")

    # 10. 保存到文件
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=4, ensure_ascii=False)
        logger.info(f"拓扑已保存到: {output_file}")

    return result

def classify_network_zones(and_topology_file, graph_file):
    """
    区分内网外网节点（基于host级别的拓扑）

    Args:
        and_topology_file: AND拓扑文件路径
        graph_file: 原始图文件路径
    """
    logger = logging.getLogger(__name__)

    try:
        # 1. 读取AND拓扑文件
        with open(and_topology_file, 'r', encoding='utf-8') as f:
            topology_data = json.load(f)

        topology_nodes = topology_data.get('nodes', {})
        logger.info(f"开始分析 {len(topology_nodes)} 个拓扑节点的内外网属性")

        # 2. 提取所有unique的host_name
        all_hosts = set()
        for node_data in topology_nodes.values():
            host_name = node_data.get('host_name', '')
            if host_name:
                all_hosts.add(host_name)

        logger.info(f"发现 {len(all_hosts)} 个不同的主机: {sorted(all_hosts)}")

        # 3. 构建host级别的连接关系
        topology_edges = topology_data.get('edges', [])
        host_connections = defaultdict(set)  # host -> {connected_hosts}

        for edge in topology_edges:
            source = str(edge['source'])
            target = str(edge.get('target') or edge.get('destination'))

            if target == 'None' or source not in topology_nodes or target not in topology_nodes:
                continue

            source_host = topology_nodes[source].get('host_name', '')
            target_host = topology_nodes[target].get('host_name', '')

            if source_host and target_host and source_host != target_host:
                host_connections[source_host].add(target_host)

        logger.info(f"构建了 {len(host_connections)} 个主机间的连接关系")

        # 4. 找到外网起点host
        external_start_hosts = set()
        for node_data in topology_nodes.values():
            if 'attackerLocated(internet)' in node_data.get('description', ''):
                host_name = node_data.get('host_name', '')
                if host_name:
                    external_start_hosts.add(host_name)

        logger.info(f"找到 {len(external_start_hosts)} 个外网起点主机: {external_start_hosts}")

        # 5. BFS分类主机的内外网属性
        host_zones = {}  # host_name -> 'external' or 'internal'

        if not external_start_hosts:
            logger.warning("未找到攻击起点主机，所有主机默认为内网")
            for host in all_hosts:
                host_zones[host] = 'internal'
        else:
            queue = deque()

            # 起点主机标记为外网
            for start_host in external_start_hosts:
                host_zones[start_host] = 'external'
                queue.append((start_host, 'external'))

            # BFS遍历主机连接
            while queue:
                current_host, current_zone = queue.popleft()

                # 处理当前主机连接的所有主机
                connected_hosts = host_connections.get(current_host, set())
                for target_host in connected_hosts:
                    if target_host in host_zones:
                        continue  # 已经处理过

                    # 应用外网的3个条件（host级别）
                    target_zone = 'internal'  # 默认内网

                    # 条件1: host_name是internet
                    if target_host == 'internet':
                        target_zone = 'external'

                    # 条件2: 父主机的host_name是internet
                    elif current_host == 'internet':
                        target_zone = 'external'

                    # 条件3: 父主机是外网 且 目标主机和父主机的host_name相同 且 都不是internet
                    elif (current_zone == 'external' and
                          target_host == current_host and
                          target_host != 'internet' and
                          current_host != 'internet'):
                        target_zone = 'external'

                    # 标记目标主机并加入队列
                    host_zones[target_host] = target_zone
                    queue.append((target_host, target_zone))

            # 处理未访问到的主机（默认为内网）
            for host in all_hosts:
                if host not in host_zones:
                    host_zones[host] = 'internal'

        # 6. 根据host分类确定节点的内外网属性
        external_count = 0
        internal_count = 0

        for node_id, node_data in topology_nodes.items():
            host_name = node_data.get('host_name', '')
            if host_name in host_zones:
                zone = host_zones[host_name]
            else:
                zone = 'internal'  # 默认内网

            topology_nodes[node_id]['network_zone'] = zone
            if zone == 'external':
                external_count += 1
            else:
                internal_count += 1

        # 打印主机级别的分类结果
        external_hosts = [host for host, zone in host_zones.items() if zone == 'external']
        internal_hosts = [host for host, zone in host_zones.items() if zone == 'internal']

        logger.info(f"主机分类 - 外网主机: {external_hosts}")
        logger.info(f"主机分类 - 内网主机: {internal_hosts}")
        logger.info(f"节点分类完成: {external_count} 个外网节点, {internal_count} 个内网节点")

        # 7. 保存更新后的拓扑文件
        with open(and_topology_file, 'w', encoding='utf-8') as f:
            json.dump(topology_data, f, indent=4, ensure_ascii=False)

        logger.info(f"拓扑文件已更新")

        # 8. 扩展到原始图文件
        logger.info("扩展内外网属性到原始图文件...")
        extend_zones_to_graph(topology_nodes, graph_file)

        return True

    except Exception as e:
        logger.error(f"分类内外网节点时发生错误: {e}")
        return False


def parse_attack_graph_to_json(graph, filepath):
    output = {"nodes": {}, "edges": []}

    for node in sorted(graph.nodes, key=lambda n: n.node_id):
        node_data = {
            "node_id": node.node_id,
            "description": node.description,
            "node_type": node.node_type,
            "host_name": node.host_name,
            "depth": node.depth,
            "riskValue": node.risk_value,
            "riskValue2": node.risk_value2,
            "children": node.children,
            "parents": node.parents,
            "description1": node.description1,
        }
        output["nodes"][str(node.node_id)] = node_data

    for edge in graph.edges:
        edge_data = {
            "source": edge.source,
            "destination": edge.destination,
        }
        output["edges"].append(edge_data)

    try:
        with open(filepath, 'w') as f:
            json.dump(output, f, indent=4)
        # print(f"JSON file saved successfully to {filepath}!")
    except Exception as e:
        print(f"Error writing JSON file to {filepath}: {e}")

def extend_zones_to_graph(topology_nodes, graph_file):
    """
    将内外网属性扩展到原始图文件

    Args:
        topology_nodes: 已分类的拓扑节点字典
        graph_file: 原始图文件路径
    """
    logger = logging.getLogger(__name__)

    try:
        # 读取原始图文件
        with open(graph_file, 'r', encoding='utf-8') as f:
            graph_data = json.load(f)

        # 检查数据格式
        if isinstance(graph_data, dict) and 'nodes' in graph_data:
            graph_nodes = graph_data['nodes']
        else:
            graph_nodes = graph_data

        # 构建host到zone的映射（从拓扑数据中提取）
        host_to_zone = {}
        for node_data in topology_nodes.values():
            host_name = node_data.get('host_name', '')
            zone = node_data.get('network_zone', 'internal')
            if host_name:
                host_to_zone[host_name] = zone

        logger.info(f"提取了 {len(host_to_zone)} 个主机的内外网映射")

        # 为原始图中的所有节点设置内外网属性
        updated_count = 0
        for node_id, node_data in graph_nodes.items():
            host_name = node_data.get('host_name', '')

            if host_name in host_to_zone:
                # 根据主机的内外网属性设置节点属性
                node_data['network_zone'] = host_to_zone[host_name]
            else:
                # 如果主机不在映射中，默认为内网
                node_data['network_zone'] = 'internal'

            updated_count += 1

        logger.info(f"原始图更新完成: {updated_count} 个节点")

        # 保存更新后的图文件
        with open(graph_file, 'w', encoding='utf-8') as f:
            json.dump(graph_data, f, indent=4, ensure_ascii=False)

        return True

    except Exception as e:
        logger.error(f"扩展内外网属性到图文件时发生错误: {e}")
        return False

def read_strategy(org_nodes,
                  strategy: List[int],
                  org_edges=None,
                  start_id: int = 110001,
                  external_self_loop: bool = True,
                  link_external_to_internal: bool = True):
    """
    规则（本版关键改变）：
      - 内网蜜罐：始终自环（无论策略里有几个蜜点）；
      - 外网蜜罐：
          * external_self_loop=True  → 始终自环
          * external_self_loop=False → 不自环（默认）
      - 若 link_external_to_internal 为 True 且能在原图（有向 parent→child）上找到
        “外网候选 → 内网候选”的可达路径，则为该外网蜜罐加一条边：
        ext_nid → nearest_internal_nid（最近且 pid 最小优先）。

    参数：
      - link_external_to_internal: 是否启用“外→最近内”自动连边逻辑。

    返回：新增后的 nodes, edges（edges 为 List[Tuple[int,int]]）
    """

    # ---------- 工具 ----------
    def _key_maker(sample_keys):
        sample_keys = list(sample_keys or [])
        use_str = any(isinstance(k, str) for k in sample_keys)
        return (lambda x: str(int(x))) if use_str else (lambda x: int(x))
    _K = _key_maker(getattr(org_nodes, "keys", lambda: [])())

    def _get(nid):
        # 兼容 int / str key
        return (org_nodes.get(nid)
                or org_nodes.get(str(nid))
                or (org_nodes.get(int(nid)) if str(nid).isdigit() else None))

    def _parents(node):
        p = getattr(node, "parents", None)
        if p is None:
            p = getattr(node, "fathers", None)  # 兼容旧字段
        return [int(x) for x in (p or [])]

    def _host_from_parents(base_node):
        """仅用于给新蜜罐赋 host_name；与内外判定解耦。"""
        pids = _parents(base_node)
        if not pids:
            return getattr(base_node, "host_name", None)
        parent_nodes = [_get(pid) for pid in pids]
        parent_hosts = [(getattr(p, "host_name", None) if p is not None else None) for p in parent_nodes]
        lowers = [str(h or "").lower() for h in parent_hosts]
        if any(h == "internet" for h in lowers):
            return "internet"
        return parent_hosts[0] if parent_hosts else getattr(base_node, "host_name", None)

    def _zone_str(node):
        """安全获取并规范化 network_zone；默认 internal。"""
        return str(getattr(node, "network_zone", "internal") or "internal").lower()

    def _is_external_by_zone(base_node):
        return _zone_str(base_node) == "external"

    def _ensure(lst, v):
        if lst is None:
            lst = []
        v = int(v)
        for x in lst:
            try:
                if int(x) == v:
                    return lst
            except Exception:
                pass
        lst.append(v)
        return lst

    def _add_edge_unique(edges_list, seen, s, t):
        e = (int(s), int(t))
        if e not in seen:
            edges_list.append(e)
            seen.add(e)

    # --- 有向邻接（parent→child） ---
    from collections import deque
    import copy
    from typing import Dict, List, Tuple

    def _build_adj_directed(nodes_map, edges_list):
        """
        方向：parent -> child
        来源：1) 显式 edges（若提供）；2) 每个节点的 parents/children
        """
        adj: Dict[int, set] = {}
        # (a) 显式边（若提供）
        for e in (edges_list or []):
            if isinstance(e, dict):
                u, v = int(e.get("source")), int(e.get("destination"))
            else:
                u, v = int(e[0]), int(e[1])
            if u == v:  # 自环对“到达性”无帮助，可忽略
                continue
            adj.setdefault(u, set()).add(v)

        # (b) 用 nodes 的父子属性补全
        for k, node in (nodes_map or {}).items():
            try:
                u = int(k)
            except Exception:
                try:
                    u = int(getattr(node, "node_id", -1))
                except Exception:
                    continue
            # parents: parent -> u
            for p in getattr(node, "parents", []) or []:
                pu = int(p)
                if pu != u:
                    adj.setdefault(pu, set()).add(u)
            # children: u -> child
            for c in getattr(node, "children", []) or []:
                vc = int(c)
                if vc != u:
                    adj.setdefault(u, set()).add(vc)
        return adj

    def _nearest_external_to_internal_directed(externals, internals, adj):
        """
        返回 {ext_pid: nearest_internal_pid}，在有向图上（parent→child）做 BFS。
        多解：距离最短，其次 pid 最小。找不到则不出现在结果中。
        """
        res = {}
        if not externals or not internals:
            return res
        targets = set(int(x) for x in internals)
        for ext in externals:
            ext = int(ext)
            if ext not in adj:
                continue
            visited = {ext}
            q = deque([(ext, 0)])
            best = None  # (dist, pid)
            while q:
                u, d = q.popleft()
                for v in adj.get(u, ()):
                    if v in visited:
                        continue
                    visited.add(v)
                    if v in targets:
                        cand = (d + 1, v)
                        if (best is None) or (cand < best):
                            best = cand
                    q.append((v, d + 1))
            if best is not None:
                res[ext] = best[1]
        return res

    # ---------- 深拷贝原图 ----------
    nodes = copy.deepcopy(org_nodes) or {}
    edges_raw = org_edges if org_edges is not None else []
    # 统一把 edges 变成 List[Tuple[int,int]]
    edges: List[Tuple[int, int]] = []
    edge_seen = set()
    for e in (edges_raw or []):
        if isinstance(e, dict):
            u, v = int(e.get("source")), int(e.get("destination"))
        else:
            u, v = int(e[0]), int(e[1])
        _add_edge_unique(edges, edge_seen, u, v)

    # ---------- 策略去重 ----------
    seen, pids = set(), []
    for x in strategy:
        try:
            k = int(x)
        except Exception:
            continue
        if k not in seen:
            seen.add(k)
            pids.append(k)

    # ---------- 分内/外（按 network_zone ） ----------
    internal_pids, external_pids = [], []
    for pid in pids:
        base = _get(pid)
        if base is None:
            raise ValueError(f"候选节点 {pid} 不存在")
        (external_pids if _is_external_by_zone(base) else internal_pids).append(pid)

    has_both = bool(internal_pids and external_pids)
    # 新增：只有在“有内有外”且开关为 True 时才做最近邻连边
    need_link = has_both and link_external_to_internal

    # 若需要“最近内网”，按有向图构邻接并求 ext→nearest internal 映射
    nearest_map = {}
    if need_link:
        base_adj = _build_adj_directed(org_nodes, edges)  # 注意：用规范化后的 edges
        nearest_map = _nearest_external_to_internal_directed(external_pids, internal_pids, base_adj)

    # ---------- 生成蜜罐 ----------
    id_map = {}             # 原候选 pid -> 新蜜罐 nid
    internal_new_ids = []   # 新的内网蜜罐 nid 列表
    cur = int(start_id)

    # 1) 内网蜜罐 —— 内网始终自环
    for pid in internal_pids:
        base = _get(pid)
        parent_ids = _parents(base)
        father = _get(parent_ids[0]) if parent_ids else None
        host_nm = _host_from_parents(base)

        nid = cur
        cur += 1
        n = Node(node_id=nid, description="midian", node_type="AND")
        n.host_name = host_nm
        n.description1 = None
        n.depth = getattr(base, "depth", None)
        n.riskValue = 1
        n.riskValue2 = 0.6
        n.init_rank = 1
        n.network_zone = "internal"

        # ——始终自环——
        n.parents = list(parent_ids)
        n.children = []
        n.parents = _ensure(n.parents, nid)
        n.children = _ensure(n.children, nid)

        nodes[_K(nid)] = n
        id_map[pid] = nid
        internal_new_ids.append(nid)

        if father:
            _add_edge_unique(edges, edge_seen, int(father.node_id), nid)
        _add_edge_unique(edges, edge_seen, nid, nid)

    # 2) 外网蜜罐 —— 由 external_self_loop 决定是否自环
    for pid in external_pids:
        base = _get(pid)
        parent_ids = _parents(base)
        father = _get(parent_ids[0]) if parent_ids else None
        host_nm = _host_from_parents(base)

        nid = cur
        cur += 1
        n = Node(node_id=nid, description="midian", node_type="AND")
        n.host_name = host_nm
        n.description1 = None
        n.depth = getattr(base, "depth", None)
        n.riskValue = 1
        n.riskValue2 = 0.6
        n.init_rank = 0
        n.network_zone = "external"

        # 先按“不自环”的基础状态初始化
        n.parents = list(parent_ids)
        n.children = []

        # ——开关：若需要外网自环，则补上自环及 (nid, nid)——
        if external_self_loop:
            n.parents = _ensure(n.parents, nid)
            n.children = _ensure(n.children, nid)
            _add_edge_unique(edges, edge_seen, nid, nid)

        nodes[_K(nid)] = n
        id_map[pid] = nid  # 虽然当前仅需内网映射，但保留一致性

        if father:
            _add_edge_unique(edges, edge_seen, int(father.node_id), nid)

        # —— 有向最短路：外→最近内（若可达则连边）——
        if need_link:
            target_pid = nearest_map.get(int(pid))  # 内网“候选 pid”
            if target_pid is not None:
                target_new = id_map.get(int(target_pid))
                if target_new is not None and int(target_new) != int(nid):
                    n.children = _ensure(n.children, target_new)
                    tgt = nodes[_K(target_new)]
                    tgt.parents = _ensure(getattr(tgt, "parents", []), nid)
                    _add_edge_unique(edges, edge_seen, nid, target_new)

    return nodes, edges



