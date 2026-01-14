import random

import numpy as np


def pagerank(and_to_or_matrix, leaf_to_and_matrix, or_to_and_matrix,
             per_vector_or, per_vector_and, per_vector_leaf,
             node_types_dict,
             num_iterations=1000, d=0.85, alpha=0.7, tolerance=1e-4):
    # 获取节点类型和数量
    and_nodes = node_types_dict['and_node_index_map']
    or_nodes = node_types_dict['or_node_index_map']
    leaf_nodes = node_types_dict['leaf_node_index_map']

    num_and_nodes = len(and_nodes)
    num_or_nodes = len(or_nodes)
    num_leaf_nodes = len(leaf_nodes)
    # 初始化权重向量
    and_rank_vector = np.random.rand(num_and_nodes)
    and_rank_vector /= np.sum(and_rank_vector)

    # 迭代更新权重向量
    for i in range(num_iterations):
        new_and_rank_vector = (
                (alpha * ((1 - d) * (1 / num_and_nodes) + d * np.dot(and_to_or_matrix.T, or_rank_vector))) +
                ((1 - alpha) * per_vector_and))

        new_leaf_rank_vector = (
                (alpha * ((1 - d) * (1 / num_leaf_nodes) + d * np.dot(leaf_to_and_matrix.T, and_rank_vector))) +
                ((1 - alpha) * per_vector_leaf))

        new_or_rank_vector = (
                (alpha * ((1 - d) * (1 / num_or_nodes) + d * np.dot(or_to_and_matrix.T, and_rank_vector))) +
                ((1 - alpha) * per_vector_or))

        # L1 规范化
        new_and_rank_vector = new_and_rank_vector / np.sum(new_and_rank_vector)
        new_leaf_rank_vector = new_leaf_rank_vector / np.sum(new_leaf_rank_vector)
        new_or_rank_vector = new_or_rank_vector / np.sum(new_or_rank_vector)

        # 检查是否满足收敛条件
        l1_norm_and = np.linalg.norm(new_and_rank_vector - and_rank_vector, ord=1)
        l1_norm_leaf = np.linalg.norm(new_leaf_rank_vector - leaf_rank_vector, ord=1)
        l1_norm_or = np.linalg.norm(new_or_rank_vector - or_rank_vector, ord=1)
        max_l1_norm = max(l1_norm_and, l1_norm_leaf, l1_norm_or)

        if max_l1_norm < tolerance:
            break

        and_rank_vector = new_and_rank_vector
        leaf_rank_vector = new_leaf_rank_vector
        or_rank_vector = new_or_rank_vector

    return and_rank_vector, leaf_rank_vector, or_rank_vector


def proposed_pagerank(M_common, M_T_common, M_expert, M_T_expert, per_vector, index_maps, num_iterations=1000, d=0.85,
                      alpha=0.6, tolerance=1e-6):
    num_nodes = len(index_maps)

    # 初始化权重向量
    rank_vector = np.random.rand(num_nodes)
    rank_vector /= np.sum(rank_vector)

    rank_vector_common = rank_vector
    rank_vector_expert = rank_vector

    # 迭代更新权重向量
    for i in range(num_iterations):
        # 计算正向和反向传播
        out_arc_vector_common = np.dot(M_common, rank_vector_common)  # 正向
        in_arc_vector_common = np.dot(M_T_common.T, rank_vector_common)  # 反向
        # 阻尼项
        damping_vector = (1 - d) * (1 / num_nodes)
        # 传播项（这里可以调整权重比例）
        new_transfers_common = d * ((1 / 2) * out_arc_vector_common + (1 / 2) * in_arc_vector_common)
        # 新的PageRank值
        new_rank_vector_common = alpha * (damping_vector + new_transfers_common) + (1 - alpha) * per_vector
        # L1 规范化
        new_rank_vector_common = new_rank_vector_common / np.sum(new_rank_vector_common)
        # 检查是否满足收敛条件
        l1_norm_common = np.linalg.norm(new_rank_vector_common - rank_vector_common, ord=1)
        if l1_norm_common < tolerance:
            break
        rank_vector_common = new_rank_vector_common

    # 迭代更新权重向量
    for i in range(num_iterations):
        # 计算正向和反向传播
        out_arc_vector_expert = np.dot(M_expert, rank_vector_expert)  # 正向
        in_arc_vector_expert = np.dot(M_T_expert.T, rank_vector_expert)  # 反向
        # 阻尼项
        damping_vector = (1 - d) * (1 / num_nodes)
        # 传播项（这里可以调整权重比例）
        new_transfers_expert = d * ((1 / 2) * out_arc_vector_expert + (1 / 2) * in_arc_vector_expert)
        # 新的PageRank值
        new_rank_vector_expert = alpha * (damping_vector + new_transfers_expert) + (1 - alpha) * per_vector
        # L1 规范化
        new_rank_vector_expert = new_rank_vector_expert / np.sum(new_rank_vector_expert)
        # 检查是否满足收敛条件
        l1_norm_expert = np.linalg.norm(new_rank_vector_expert - rank_vector_expert, ord=1)
        if l1_norm_expert < tolerance:
            break
        rank_vector_expert = new_rank_vector_expert

    return rank_vector_common, rank_vector_expert


def scale_scores_to_sum(score_list, target_sum):
    current_sum = sum(score_list)
    if current_sum == 0:
        # 如果当前总和为0，无法进行缩放，可以选择返回一个均匀分布的列表
        return [target_sum / len(score_list)] * len(score_list)

    scale_factor = target_sum / current_sum
    scaled_score_list = [score * scale_factor for score in score_list]
    return scaled_score_list


def initialize_rank_vector(and_nodes, init_rank_score_type, num_and_nodes, index_maps):
    node_id = list(and_nodes.keys())
    id_list = [item[0] for item in init_rank_score_type if str(item[0]) in node_id]
    score_list = [item[1] for item in init_rank_score_type if str(item[0]) in node_id]

    # 计算 old_node_and_count
    old_node_list = [nid for nid in node_id if int(nid) in set(id_list)]
    old_node_count = len(old_node_list)
    tmp_old_score_list = np.array(score_list, dtype=float) / sum(score_list)
    # 生成 new_score_list
    new_node_list = [nid for nid in node_id if int(nid) not in set(id_list)]
    update_node_count = len(new_node_list)
    now_score_list = []
    for nid in new_node_list:
        score = and_nodes[str(nid)].init_rank if and_nodes[str(nid)].init_rank else np.random.rand()
        now_score_list.append(score)
    now_score_list = (np.array(now_score_list, dtype=float) / update_node_count) * update_node_count / old_node_count
    normal_list = list(tmp_old_score_list) + list(now_score_list)
    normal_list = [n / sum(normal_list) for n in normal_list]
    normal_list_index = id_list + [int(n) for n in new_node_list]

    rank_vector = np.zeros(num_and_nodes)
    for node_id, idx in index_maps.items():
        if int(node_id) in normal_list_index:
            rank_vector[idx] = normal_list[normal_list_index.index(int(node_id))]
    return rank_vector, np.sum(score_list)

    #
    # and_rank_vector = np.zeros(num_and_nodes)
    # and_node_id = list(and_nodes.keys())
    # # 提取 id_list 和 score_list
    # id_list = [item[0] for item in init_rank_score_type if str(item[0]) in and_node_id]
    # score_list = [item[1] for item in init_rank_score_type if str(item[0]) in and_node_id]
    # # 计算 old_node_and_count
    # old_score_sum = np.sum(score_list)
    # old_node_and_count = len(id_list)
    # # 缩放 old_score_list_normal
    # old_score_list_normal = scale_scores_to_sum(score_list, old_node_and_count / num_and_nodes)
    # # 生成 new_score_list
    # new_score_list = np.random.rand(num_and_nodes - old_node_and_count)
    # new_score_list /= np.sum(new_score_list)
    # new_score_list_normal = new_score_list * (1 - old_node_and_count / num_and_nodes)
    # # 找到剩余的 id_list_new
    # id_list_new = [int(node) for node in and_node_id if int(node) not in id_list]
    # # 按照 id_list 的顺序填充 old_score_list_normal
    # for node_id, score in zip(id_list, old_score_list_normal):
    #     and_rank_vector[and_node_id.index(str(node_id))] = score
    # # 按照 id_list_new 的顺序填充 new_score_list_normal
    # for node_id, score in zip(id_list_new, new_score_list_normal):
    #     and_rank_vector[and_node_id.index(str(node_id))] = score
    # return and_rank_vector, old_score_sum


def proposed_dyn_pagerank(subgraph_nodes, subgraph_edges, M, M_T, per_vector, index_maps, init_rank_score,
                          num_iterations=1000, d=0.85, alpha=0.6,
                          tolerance=1e-6):
    num_nodes = len(index_maps)

    # 初始化权重向量
    rank_vector, old_sum = initialize_rank_vector(subgraph_nodes, init_rank_score, num_nodes, index_maps)

    # 迭代更新权重向量
    for i in range(num_iterations):
        new_rank_vector = proposed_and_pagerank(M, M_T, rank_vector, per_vector, index_maps)
        # L1 规范化
        new_rank_vector_new = new_rank_vector / np.sum(new_rank_vector)
        # 检查是否满足收敛条件
        l1_norm = np.linalg.norm(new_rank_vector_new - rank_vector, ord=1)
        if l1_norm < tolerance:
            break

        rank_vector = new_rank_vector_new
    # print('迭代第', (i + 1), '次')
    return rank_vector, old_sum


def proposed_dyn_pagerank_attackers(subgraph_nodes, subgraph_edges, M_common, M_T_common, M_expert, M_T_expert,
                                    per_vector, index_maps, init_rank_score_common, init_rank_score_expert,
                                    num_iterations=1000, d=0.85, alpha=0.6,
                                    tolerance=1e-8,
                                    hp_mask=None,
                                    d_hp_common=None,
                                    d_hp_expert=None):
    num_nodes = len(index_maps)

    # 初始化权重向量（common）
    rank_vector_common, old_sum_common = initialize_rank_vector(
        subgraph_nodes, init_rank_score_common, num_nodes, index_maps
    )
    # 迭代更新权重向量（common）
    for i in range(num_iterations):
        new_rank_vector_common = proposed_and_pagerank_with_mask(
            M_common,
            M_T_common,
            rank_vector_common,
            per_vector,
            index_maps,
            d=d,
            alpha=alpha,
            hp_mask=hp_mask,
            d_hp=d_hp_common,
        )
        new_rank_vector_new_common = new_rank_vector_common / np.sum(new_rank_vector_common)
        l1_norm_common = np.linalg.norm(new_rank_vector_new_common - rank_vector_common, ord=1)
        if l1_norm_common < tolerance:
            break
        rank_vector_common = new_rank_vector_new_common

    # 初始化权重向量（expert）
    rank_vector_expert, old_sum_expert = initialize_rank_vector(
        subgraph_nodes, init_rank_score_expert, num_nodes, index_maps
    )
    # 迭代更新权重向量（expert 应使用自身的 rank_vector_expert 演化）
    for i in range(num_iterations):
        new_rank_vector_expert = proposed_and_pagerank_with_mask(
            M_expert,
            M_T_expert,
            rank_vector_expert,
            per_vector,
            index_maps,
            d=d,
            alpha=alpha,
            hp_mask=hp_mask,
            d_hp=d_hp_expert,
        )
        new_rank_vector_new_expert = new_rank_vector_expert / np.sum(new_rank_vector_expert)
        l1_norm_expert = np.linalg.norm(new_rank_vector_new_expert - rank_vector_expert, ord=1)
        if l1_norm_expert < tolerance:
            break
        rank_vector_expert = new_rank_vector_new_expert

    # print('迭代第', (i + 1), '次')
    return new_rank_vector_new_common, new_rank_vector_new_expert, old_sum_common, old_sum_expert


def proposed_and_pagerank(M, M_T, rank_vector, per_vector, index_maps, d=0.85, alpha=0.75):
    n = len(index_maps)
    # --- 构造传送向量 v = alpha * 均匀 + (1-alpha) * 个性化 ---
    u = np.full(n, 1.0 / n)
    pv = np.asarray(per_vector, dtype=float).reshape(-1)
    s = pv.sum()
    pv = (pv / s) if s > 0 else u
    v = alpha * u + (1.0 - alpha) * pv  # ← 个性化就在传送项里
    out_arc_vector = M @ rank_vector
    in_arc_vector = (M_T.T) @ rank_vector
    walk = 0.5 * out_arc_vector + (1.0 - 0.5) * in_arc_vector
    r_new = d * walk + (1.0 - d) * v
    return r_new
    # num_nodes = len(index_maps)
    # out_arc_vector = np.dot(M, rank_vector)  # 正向
    # in_arc_vector = np.dot(M_T.T, rank_vector)
    # damping_vector = (1 - d) * (1 / num_nodes)
    # new_and_transfers = d * ((1 / 2) * out_arc_vector + (1 / 2) * in_arc_vector)
    # new_and_vector = alpha * (damping_vector + new_and_transfers) + (1 - alpha) * per_vector
    # return new_and_vector


def proposed_and_pagerank_with_mask(M, M_T, rank_vector, per_vector, index_maps,
                                    d=0.85, alpha=0.75,
                                    hp_mask=None, d_hp=None):
    """
    在 proposed_and_pagerank 的基础上，支持对部分节点使用不同的阻尼系数（例如蜜罐节点）。
    - d: 常规节点的阻尼系数
    - hp_mask: 长度为 |V| 的布尔数组，True 表示对应节点为蜜罐
    - d_hp: 蜜罐节点使用的阻尼系数
    """
    n = len(index_maps)
    u = np.full(n, 1.0 / n)
    pv = np.asarray(per_vector, dtype=float).reshape(-1)
    s = pv.sum()
    pv = (pv / s) if s > 0 else u
    v = alpha * u + (1.0 - alpha) * pv

    out_arc_vector = M @ rank_vector
    in_arc_vector = (M_T.T) @ rank_vector
    walk = 0.5 * out_arc_vector + 0.5 * in_arc_vector

    if hp_mask is not None and d_hp is not None:
        try:
            d_vec = np.full(n, float(d), dtype=float)
            mask = np.asarray(hp_mask, dtype=bool)
            if mask.shape[0] == n and mask.any():
                d_hp_val = float(d_hp)
                d_hp_val = max(0.0, min(d_hp_val, 0.999999))
                d_vec[mask] = d_hp_val
            r_new = d_vec * walk + (1.0 - d_vec) * v
        except Exception:
            r_new = d * walk + (1.0 - d) * v
    else:
        r_new = d * walk + (1.0 - d) * v
    return r_new


def proposed_or_pagerank(num_or_nodes, per_vector_or,
                         and_to_or_matrix_T, or_to_and_matrix,
                         and_rank_vector,
                         d=0.99, alpha=0.75):
    out_arc_vector = np.dot(or_to_and_matrix, and_rank_vector)  # 正向
    in_arc_vector = np.dot(and_to_or_matrix_T.T, and_rank_vector)
    damping_vector = (1 - d) * (1 / num_or_nodes)
    new_or_transfers = d * ((3 / 4) * out_arc_vector + (1 / 4) * in_arc_vector)
    new_or_vector = alpha * (damping_vector + new_or_transfers) + (1 - alpha) * per_vector_or
    return new_or_vector


def proposed_leaf_pagerank(num_leaf_nodes, per_vector_leaf,
                           leaf_to_and_matrix,
                           and_rank_vector,
                           d=0.99, alpha=0.75):
    out_arc_vector = np.dot(leaf_to_and_matrix, and_rank_vector)
    damping_vector = (1 - d) * (1 / num_leaf_nodes)
    new_leaf_transfers = d * out_arc_vector
    new_leaf_vector = alpha * (damping_vector + new_leaf_transfers) + (1 - alpha) * per_vector_leaf
    return new_leaf_vector
