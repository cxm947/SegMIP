import numpy as np


def score_node_description(node_type, description):
    if node_type == 'OR':
        if 'execCode' not in description:
            return 0
        if 'admin' in description or 'root' in description:
            return 2
        if 'system' in description:
            return 3
        return 1
    elif node_type == 'LEAF':
        if 'ttpExists' in description or 'weakAccount' in description or 'leakAccount' in description:
            return 3
        return 0  # 默认分数
    elif node_type == 'AND':
        # 添加 LEAF 节点的打分标准
        # 例如：
        if 'T1' in description:
            return 1
        if 'midian' in description:
            return 2
        return 0
    else:
        return 0  # 默认分数


def find_node_scores(nodes):
    node_scores = {}
    for node_id, node in nodes.items():
        score = score_node_description(node.node_type, node.description)
        node_scores[node_id] = score
    return node_scores


def create_score_vectors(node_scores, index_maps):
    num_nodes = len(index_maps)
    score_vector = np.zeros(num_nodes)

    for node_id, score in node_scores.items():
        score_vector[index_maps[int(node_id)]] = score
    # 归一化向量
    score_vector /= np.sum(score_vector) if np.sum(score_vector) != 0 else 1
    return score_vector


def find_tuple_by_node_id(node_id, data):
    for item in data:
        if item[0] == node_id:
            return item
    return None


def find_node_scores_subgraph(nodes, init_rank_score):
    or_node_scores = {}
    and_node_scores = {}
    leaf_node_scores = {}
    old_node_scores = {}

    for node_id, node in nodes.items():
        node_type = node.node_type
        if find_tuple_by_node_id(node_id, init_rank_score[node_type]):
            score = init_rank_score[node_type][node_id]
        else:
            score = score_node_description(node.node_type, node.description)
        # 先看在不在init_rank_score里，在就拿出来，不在就看描述评分，然后根据新旧节点数量，做归一化

        score = score_node_description(node.node_type, node.description)
        if node.node_type == 'OR':
            or_node_scores[node_id] = score
        elif node.node_type == 'AND':
            and_node_scores[node_id] = score
        elif node.node_type == 'LEAF':
            leaf_node_scores[node_id] = score

    return or_node_scores, and_node_scores, leaf_node_scores


def normalized_node(total_nodes, init_rank_score_common, sorted_importance_by_type):
    # 都用 str 作为键，跟 total_nodes.keys() 对齐，避免 "123" vs 123
    base_map = {int(k): float(v) for k, v in init_rank_score_common}
    sub_map = {int(k): float(v) for k, v in sorted_importance_by_type}

    missing_nodes = set(int(k) for k in total_nodes) - set(sub_map)  # 子图外
    missing_total_rank = sum(base_map.get(k, 0.0) for k in missing_nodes)  # 外部基线总量

    sum_sub = sum(sub_map.values())
    scale = (1.0 - missing_total_rank) / sum_sub if sum_sub else 0.0  # 子图目标总量

    # importance_scores_by_type = {k: v * scale for k, v in sub_map.items()}  # 子图内
    importance_scores_by_type = {k: v for k, v in sub_map.items()}  # 子图内
    importance_scores_by_type.update({k: base_map.get(k, 0.0) for k in missing_nodes})  # 子图外=基线
    return importance_scores_by_type

def normalized_node_added(total_nodes, init_rank_score_common, sorted_importance_by_type):
    # 都用 str 作为键，跟 total_nodes.keys() 对齐，避免 "123" vs 123
    base_map = {int(k): float(v) for k, v in init_rank_score_common}
    sub_map  = {int(k): float(v) for k, v in sorted_importance_by_type}

    missing_nodes = set(int(k) for k in total_nodes) - set(sub_map)                 # 子图外
    missing_total_rank = sum(base_map.get(k, 0.0) for k in missing_nodes)  # 外部基线总量

    sum_sub = sum(sub_map.values())
    scale = (1.0 - missing_total_rank) / sum_sub if sum_sub else 0.0       # 子图目标总量

    importance_scores_by_type = {k: v * scale for k, v in sub_map.items()}  # 子图内
    importance_scores_by_type.update({k: base_map.get(k, 0.0) for k in missing_nodes})  # 子图外=基线
    return importance_scores_by_type

def normalized_node_updated(total_nodes, new_node_ids, sorted_importance_by_type, old_sum, attr_name):
    importance_scores_by_type = {}
    for node_id, node in total_nodes.items():
        node_id_int = int(node_id)
        # 判断 node_id_int 是否在 sorted_importance_by_type 的任意元组的第一个位置
        match = next((c for (b, c) in sorted_importance_by_type if b == node_id_int), None)

        if match is None:
            # 没有匹配
            importance_scores_by_type[node_id_int] = node.attr_name
        else:
            # 有匹配，match 就是对应的第二个值
            importance_scores_by_type[node_id_int] = match * old_sum
    return importance_scores_by_type


def group_and_sort_nodes(total_nodes):
    result = {}
    # 遍历所有节点，按照 node_type 分组
    for node in total_nodes.values():
        # 如果节点没有 node_type 属性，则可以使用 None 或其他默认值
        node_type = getattr(node, 'node_type', None)
        if node_type not in result:
            result[node_type] = []
        # 假设 node.node_id 和 node.init_pagerank 存在
        result[node_type].append((node.node_id, node.init_pagerank))

    # 对每个类型中的列表按照 init_pagerank 从大到小排序
    for node_type in result:
        result[node_type].sort(key=lambda tup: tup[1], reverse=True)

    return result
