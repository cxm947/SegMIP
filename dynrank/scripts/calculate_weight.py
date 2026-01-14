#!/usr/bin/env python3

import json
import logging
from dynrank.scripts.read_file import parse_attack_graph_from_text
from dynrank.scripts.calculate_graph import CalculateGraph
from dynrank.scripts.handle_graph import parse_attack_graph_to_json

def calculate_weight(filepath):
    # 设置日志
    logger = logging.getLogger(__name__)
    if not logger.handlers:
        logging.basicConfig(level=logging.INFO)

    logger.info(f"开始计算权重: {filepath}")

    try:
        attack_graph = parse_attack_graph_from_text(filepath)
        logger.info("攻击图解析成功")
    except Exception as e:
        logger.error(f"Error while parsing attack graph: {e}")
        return False

    if attack_graph:

        # 创建 CalculateGraph 的实例
        graph_calculator = CalculateGraph()
        logger.info("CalculateGraph 实例创建成功")

        # 调用实例方法
        calculated_graph = graph_calculator.calculate_node_probability(attack_graph)
        logger.info("节点概率计算完成")

        # 继续处理，例如保存结果
        parse_attack_graph_to_json(calculated_graph, filepath)
        logger.info("结果保存成功")

        return True


    else:
        logger.error("攻击图为空，无法进行计算")
        return False

def calculate_weight_and_topology(original_graph_file, and_topology, and_topology_file):
    calculate_weight(original_graph_file)
    and_nodes = and_topology.get('nodes', {})
    and_edges = and_topology.get('edges', {})

    # 2. 读取计算权重后的原始图数据
    with open(original_graph_file, 'r', encoding='utf-8') as f:
        original_data = json.load(f)
    original_nodes = original_data.get('nodes', {})

    topology_node_ids = set(and_nodes.keys())
    # 5. 将原始图中计算出的权重复制到拓扑节点中
    updated_count = 0
    fields_updated = 0

    for node_id in topology_node_ids:
        if node_id in original_nodes:
            original_node = original_nodes[node_id]
            topology_node = and_nodes[node_id]

            # 复制原始节点的所有字段到拓扑节点
            for field, value in original_node.items():
                if field not in topology_node:
                    # 新增字段
                    topology_node[field] = value
                    fields_updated += 1
                else:
                    # 更新特定字段
                    old_value = topology_node[field]
                    if field in ['riskValue', 'riskValue2', 'weight', 'risk_score']:
                        # 权重字段总是使用原始计算结果
                        topology_node[field] = value
                        fields_updated += 1
                    elif field in ['host_name', 'description1'] and old_value is None:
                        # 如果拓扑节点中的值为None，使用原始值
                        topology_node[field] = value
                        fields_updated += 1

            updated_count += 1
    # 6. 保存更新后的拓扑数据
    topology_data = {
        'nodes': and_nodes,
        'edges': and_edges
    }
    with open(and_topology_file, 'w', encoding='utf-8') as f:
        json.dump(topology_data, f, indent=4, ensure_ascii=False)

