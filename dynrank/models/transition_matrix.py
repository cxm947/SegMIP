import numpy as np


def build_transition_matrix_unified(nodes, edges):
    # 获取所有节点，不再分类
    all_nodes = [node.node_id for node in nodes.values()]

    # 初始化一个转移矩阵
    transition_matrix = np.zeros((len(all_nodes), len(all_nodes)))

    # 创建索引映射
    node_index_map = {node_id: idx for idx, node_id in enumerate(all_nodes)}

    # 构建转移矩阵
    for edge in edges:
        source = edge['source']
        destination = edge['destination']
        source_metric = nodes[str(source)].metric
        # source_metric_en = nodes[str(destination)].metric

        if source in all_nodes and destination in all_nodes:
            if source == destination:
                tmp = 2
            else:
                tmp = 1
            transition_matrix[node_index_map[source]][node_index_map[destination]] = source_metric * tmp
            # transition_matrix[node_index_map[destination]][node_index_map[source]] = source_metric_en

    # 对每一列进行归一化
    def normalize_matrix_columns(matrix):
        column_sums = matrix.sum(axis=0)
        column_sums[column_sums == 0] = 1  # 避免除以零
        return matrix / column_sums

    # 对每一行进行归一化
    def normalize_matrix_rows(matrix):
        row_sums = matrix.sum(axis=1)
        row_sums[row_sums == 0] = 1  # 避免除以零
        return matrix / row_sums[:, np.newaxis]

    # 计算两个转移矩阵
    column_normalized_matrix = normalize_matrix_columns(transition_matrix)
    row_normalized_matrix = normalize_matrix_rows(transition_matrix)

    return column_normalized_matrix, row_normalized_matrix, node_index_map


def build_transition_matrix_attackers(nodes, edges):
    # 获取所有节点，不再分类
    all_nodes = [node.node_id for node in nodes.values()]

    # 初始化一个转移矩阵
    transition_matrix_common = np.zeros((len(all_nodes), len(all_nodes)))
    transition_matrix_expert = np.zeros((len(all_nodes), len(all_nodes)))

    # 创建索引映射
    node_index_map = {node_id: idx for idx, node_id in enumerate(all_nodes)}

    # 构建转移矩阵
    for edge in edges:
        source = edge['source']
        destination = edge['destination']
        source_metric_common = nodes[str(source)].riskValue
        source_metric_expert = nodes[str(source)].riskValue2
        # source_metric_en = nodes[str(destination)].metric

        if source in all_nodes and destination in all_nodes:
            if source == destination:
                tmp = 3
            else:
                tmp = 1
            transition_matrix_common[node_index_map[source]][node_index_map[destination]] = source_metric_common * tmp
            transition_matrix_expert[node_index_map[source]][node_index_map[destination]] = source_metric_expert * tmp
            # transition_matrix[node_index_map[destination]][node_index_map[source]] = source_metric_en

    # 对每一列进行归一化
    def normalize_matrix_columns(matrix):
        column_sums = matrix.sum(axis=0)
        column_sums[column_sums == 0] = 1  # 避免除以零
        return matrix / column_sums

    # 对每一行进行归一化
    def normalize_matrix_rows(matrix):
        row_sums = matrix.sum(axis=1)
        row_sums[row_sums == 0] = 1  # 避免除以零
        return matrix / row_sums[:, np.newaxis]

    # 计算两个转移矩阵
    column_normalized_matrix_common = normalize_matrix_columns(transition_matrix_common)
    row_normalized_matrix_common = normalize_matrix_rows(transition_matrix_common)

    column_normalized_matrix_expert = normalize_matrix_columns(transition_matrix_expert)
    row_normalized_matrix_expert = normalize_matrix_rows(transition_matrix_expert)

    return column_normalized_matrix_common, row_normalized_matrix_common, column_normalized_matrix_expert, row_normalized_matrix_expert, node_index_map
