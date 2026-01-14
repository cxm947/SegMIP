import numpy as np

from dynrank.dataloader.data_loader import read_and_instantiate_nodes
from dynrank.models.pagerank import proposed_pagerank
from dynrank.models.transition_matrix import build_transition_matrix_unified, build_transition_matrix_attackers
from dynrank.models.neighborhood import get_neighborhood_graph, get_neighborhood_honeypot_graph
from dynrank.models.scoring import find_node_scores, create_score_vectors, normalized_node, normalized_node_updated, \
    normalized_node_added
from dynrank.models.pagerank import proposed_dyn_pagerank, proposed_dyn_pagerank_attackers
from dynrank.utils.node_utils import sort_node_importance, get_incremental_graph, get_incremental_graph_added, \
    get_incremental_graph_update


def init_rank(file_name):
    # 读取节点和边
    nodes, edges = read_and_instantiate_nodes(file_name)
    # node_types_dict = get_all_node_types(nodes)
    # 计算不同类型节点个性化分数
    node_scores = find_node_scores(nodes)
    # 计算转移矩阵
    M_common, M_T_common, M_expert, M_T_expert, index_maps = build_transition_matrix_attackers(nodes, edges)
    # 计算个性化向量
    per_vector = create_score_vectors(node_scores, index_maps)
    # print(123)
    # 计算 PageRank
    rank_vector_common, rank_vector_expert = proposed_pagerank(M_common, M_T_common, M_expert, M_T_expert, per_vector,
                                                               index_maps)
    # 获取节点重要性排名
    node_importance_common = sort_node_importance(rank_vector_common, index_maps)
    node_importance_expert = sort_node_importance(rank_vector_expert, index_maps)
    return nodes, edges, node_importance_common, node_importance_expert


def get_subgraph_pagerank(nodes, edges, new_nodes, init_rank_score):
    subgraph_nodes, subgraph_edges, node_type_count_add, total_nodes, total_edges = get_neighborhood_graph(nodes, edges,
                                                                                                           new_nodes)

    # 计算不同类型节点个性化分数
    node_scores = find_node_scores(subgraph_nodes)

    M, M_T, index_maps = build_transition_matrix_unified(subgraph_nodes, subgraph_edges)
    # 计算个性化向量
    per_vector = create_score_vectors(node_scores, index_maps)
    rank_vector, old_sum = proposed_dyn_pagerank(subgraph_nodes, subgraph_edges, M, M_T, per_vector, index_maps,
                                                 init_rank_score)
    # 获取节点重要性排名
    sorted_importance_by_type = sort_node_importance(rank_vector, index_maps)
    importance_scores_normalized = normalized_node(total_nodes, new_nodes, sorted_importance_by_type, old_sum)
    total_nodes = get_incremental_graph(total_nodes, init_rank_score, importance_scores_normalized)
    return total_nodes


def get_honeypot_subgraph_pagerank(nodes, edges, new_nodes, init_rank_score_common,
                                   init_rank_score_expert,
                                   honeypot_escape_common: float = 0.0,
                                   honeypot_escape_expert: float = 0.0):
    subgraph_nodes, subgraph_edges, node_type_count_add, total_nodes, total_edges = get_neighborhood_honeypot_graph(
        nodes, edges, new_nodes)

    # 计算不同类型节点个性化分数
    node_scores = find_node_scores(subgraph_nodes)

    M_common, M_T_common, M_expert, M_T_expert, index_maps = build_transition_matrix_attackers(
        subgraph_nodes, subgraph_edges
    )
    # 计算个性化向量
    per_vector = create_score_vectors(node_scores, index_maps)

    # 构造蜜罐掩码：description 含 "midian" 的节点视为蜜罐
    num_nodes = len(index_maps)
    hp_mask = np.zeros(num_nodes, dtype=bool)
    for key, node in subgraph_nodes.items():
        try:
            nid = int(key)
        except Exception:
            try:
                nid = int(getattr(node, "node_id", -1))
            except Exception:
                continue
        desc = str(getattr(node, "description", "") or "").lower()
        if "midian" not in desc:
            continue
        idx = index_maps.get(nid)
        if idx is not None and 0 <= idx < num_nodes:
            hp_mask[idx] = True

    # 常规节点阻尼设为 0.99，蜜罐节点根据 escape 调整：d_hp = 1 - escape
    d_base = 0.85
    d_hp_common = 1.0 - float(honeypot_escape_common or 0.0)
    d_hp_expert = 1.0 - float(honeypot_escape_expert or 0.0)
    d_hp_common = max(0.0, min(d_hp_common, 0.999999))
    d_hp_expert = max(0.0, min(d_hp_expert, 0.999999))

    rank_vector_common, rank_vector_expert, old_sum_common, old_sum_expert = proposed_dyn_pagerank_attackers(
        subgraph_nodes,
        subgraph_edges,
        M_common,
        M_T_common,
        M_expert,
        M_T_expert,
        per_vector,
        index_maps,
        init_rank_score_common,
        init_rank_score_expert,
        d=d_base,
        hp_mask=hp_mask,
        d_hp_common=d_hp_common,
        d_hp_expert=d_hp_expert,
    )
    # 获取节点重要性排名
    sorted_importance_common = sort_node_importance(rank_vector_common, index_maps)
    sorted_importance_expert = sort_node_importance(rank_vector_expert, index_maps)
    scores_normalized_common = normalized_node(total_nodes, init_rank_score_common, sorted_importance_common)
    scores_normalized_expert = normalized_node(total_nodes, init_rank_score_expert, sorted_importance_expert)

    total_nodes = get_incremental_graph(total_nodes, init_rank_score_common,
                                        init_rank_score_expert, scores_normalized_common, scores_normalized_expert)
    return total_nodes, total_edges


def get_node_subgraph_pagerank_added(nodes, edges, new_nodes, init_rank_score_common,
                                     init_rank_score_expert,
                                     honeypot_escape_common: float = 0.0,
                                     honeypot_escape_expert: float = 0.0):
    subgraph_nodes, subgraph_edges, node_type_count_add, total_nodes, total_edges = get_neighborhood_honeypot_graph(
        nodes, edges, new_nodes)

    # 计算不同类型节点个性化分数
    node_scores = find_node_scores(subgraph_nodes)

    M_common, M_T_common, M_expert, M_T_expert, index_maps = build_transition_matrix_attackers(
        subgraph_nodes, subgraph_edges
    )
    # 计算个性化向量
    per_vector = create_score_vectors(node_scores, index_maps)

    num_nodes = len(index_maps)
    hp_mask = np.zeros(num_nodes, dtype=bool)
    for key, node in subgraph_nodes.items():
        try:
            nid = int(key)
        except Exception:
            try:
                nid = int(getattr(node, "node_id", -1))
            except Exception:
                continue
        desc = str(getattr(node, "description", "") or "").lower()
        if "midian" not in desc:
            continue
        idx = index_maps.get(nid)
        if idx is not None and 0 <= idx < num_nodes:
            hp_mask[idx] = True

    d_base = 0.85
    d_hp_common = 1.0 - float(honeypot_escape_common or 0.0)
    d_hp_expert = 1.0 - float(honeypot_escape_expert or 0.0)
    d_hp_common = max(0.0, min(d_hp_common, 0.999999))
    d_hp_expert = max(0.0, min(d_hp_expert, 0.999999))

    rank_vector_common, rank_vector_expert, old_sum_common, old_sum_expert = proposed_dyn_pagerank_attackers(
        subgraph_nodes,
        subgraph_edges,
        M_common,
        M_T_common,
        M_expert,
        M_T_expert,
        per_vector,
        index_maps,
        init_rank_score_common,
        init_rank_score_expert,
        d=d_base,
        hp_mask=hp_mask,
        d_hp_common=d_hp_common,
        d_hp_expert=d_hp_expert,
    )
    # 获取节点重要性排名
    sorted_importance_common = sort_node_importance(rank_vector_common, index_maps)
    sorted_importance_expert = sort_node_importance(rank_vector_expert, index_maps)
    scores_normalized_common = normalized_node_added(total_nodes, init_rank_score_common, sorted_importance_common)
    scores_normalized_expert = normalized_node_added(total_nodes, init_rank_score_expert, sorted_importance_expert)

    total_nodes = get_incremental_graph_added(total_nodes, init_rank_score_common,
                                              init_rank_score_expert, scores_normalized_common,
                                              scores_normalized_expert)
    return total_nodes, total_edges


def get_honeypot_subgraph_pagerank_updated(nodes, edges, new_nodes, init_rank_score_common,
                                           init_rank_score_expert,
                                           honeypot_escape_common: float = 0.0,
                                           honeypot_escape_expert: float = 0.0):
    subgraph_nodes, subgraph_edges, node_type_count_add, total_nodes, total_edges = get_neighborhood_honeypot_graph(
        nodes, edges, new_nodes)

    # 计算不同类型节点个性化分数
    node_scores = find_node_scores(subgraph_nodes)

    M_common, M_T_common, M_expert, M_T_expert, index_maps = build_transition_matrix_attackers(
        subgraph_nodes, subgraph_edges
    )
    # 计算个性化向量
    per_vector = create_score_vectors(node_scores, index_maps)

    num_nodes = len(index_maps)
    hp_mask = np.zeros(num_nodes, dtype=bool)
    for key, node in subgraph_nodes.items():
        try:
            nid = int(key)
        except Exception:
            try:
                nid = int(getattr(node, "node_id", -1))
            except Exception:
                continue
        desc = str(getattr(node, "description", "") or "").lower()
        if "midian" not in desc:
            continue
        idx = index_maps.get(nid)
        if idx is not None and 0 <= idx < num_nodes:
            hp_mask[idx] = True

    d_base = 0.85
    d_hp_common = 1.0 - float(honeypot_escape_common or 0.0)
    d_hp_expert = 1.0 - float(honeypot_escape_expert or 0.0)
    d_hp_common = max(0.0, min(d_hp_common, 0.999999))
    d_hp_expert = max(0.0, min(d_hp_expert, 0.999999))

    rank_vector_common, rank_vector_expert, old_sum_common, old_sum_expert = proposed_dyn_pagerank_attackers(
        subgraph_nodes,
        subgraph_edges,
        M_common,
        M_T_common,
        M_expert,
        M_T_expert,
        per_vector,
        index_maps,
        init_rank_score_common,
        init_rank_score_expert,
        d=d_base,
        hp_mask=hp_mask,
        d_hp_common=d_hp_common,
        d_hp_expert=d_hp_expert,
    )
    # 获取节点重要性排名
    sorted_importance_common = sort_node_importance(rank_vector_common, index_maps)
    sorted_importance_expert = sort_node_importance(rank_vector_expert, index_maps)
    scores_normalized_common = normalized_node(total_nodes, init_rank_score_common, sorted_importance_common)
    scores_normalized_expert = normalized_node(total_nodes, init_rank_score_expert, sorted_importance_expert)

    total_nodes = get_incremental_graph_update(total_nodes, init_rank_score_common,
                                               init_rank_score_expert, scores_normalized_common,
                                               scores_normalized_expert)
    return total_nodes, total_edges
