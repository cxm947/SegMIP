def get_all_node_types(nodes):
    all_node_types = {}

    for node_id, node in nodes.items():
        node_type = node.node_type
        if node_type not in all_node_types:
            all_node_types[node_type] = set()
        all_node_types[node_type].add(int(node_id))

    return all_node_types

def sort_node_importance(rank_vector, index_maps):
    # 提取所有节点的重要性
    node_importance = [(node_id, rank_vector[idx]) for node_id, idx in index_maps.items()]

    # 按重要性排序（从高到低）
    node_importance.sort(key=lambda x: x[1], reverse=True)

    return node_importance

def get_incremental_graph(total_nodes, init_rank_score_common, init_rank_score_expert,
                          scores_normalized_common, scores_normalized_expert):
    for (node_id, init_rank_value) in init_rank_score_common:
        total_nodes[str(node_id)].init_rank_common = init_rank_value
    for node_id, subgraph_pagerank in scores_normalized_common.items():
        total_nodes[str(node_id)].subgraph_pagerank_common = subgraph_pagerank

    for (node_id, init_rank_value) in init_rank_score_expert:
        total_nodes[str(node_id)].init_rank_expert = init_rank_value
    for node_id, subgraph_pagerank in scores_normalized_expert.items():
        total_nodes[str(node_id)].subgraph_pagerank_expert = subgraph_pagerank
    return total_nodes

def get_incremental_graph_added(total_nodes, init_rank_score_common, init_rank_score_expert,
                          scores_normalized_common, scores_normalized_expert):
    for (node_id, init_rank_value) in init_rank_score_common:
        total_nodes[str(node_id)].init_rank_common = init_rank_value
    for node_id, subgraph_pagerank in scores_normalized_common.items():
        total_nodes[str(node_id)].added_subgraph_pagerank_common = subgraph_pagerank

    for (node_id, init_rank_value) in init_rank_score_expert:
        total_nodes[str(node_id)].init_rank_expert = init_rank_value
    for node_id, subgraph_pagerank in scores_normalized_expert.items():
        total_nodes[str(node_id)].added_subgraph_pagerank_expert = subgraph_pagerank
    return total_nodes

def get_incremental_graph_update(total_nodes, init_rank_score_common, init_rank_score_expert,
                          scores_normalized_common, scores_normalized_expert):
    for (node_id, init_rank_value) in init_rank_score_common:
        total_nodes[str(node_id)].dyn_rank_common = init_rank_value
    for node_id, subgraph_pagerank in scores_normalized_common.items():
        total_nodes[str(node_id)].dyn_subgraph_update_common = subgraph_pagerank

    for (node_id, init_rank_value) in init_rank_score_expert:
        total_nodes[str(node_id)].dyn_rank_expert = init_rank_value
    for node_id, subgraph_pagerank in scores_normalized_expert.items():
        total_nodes[str(node_id)].dyn_subgraph_update_expert = subgraph_pagerank
    return total_nodes