import json
import logging


def add_pagerank_to_topology_nodes(rank_results, topology_file, rank_field_name="init_rank"):
    """
    将PageRank结果添加到拓扑文件的节点属性中

    Args:
        rank_results: PageRank结果列表，格式为 [(node_id, rank_value), ...]
        topology_file: 拓扑文件路径
        rank_field_name: 要添加的字段名，默认为"init_rank"
    """
    logger = logging.getLogger(__name__)

    try:
        # 1. 读取拓扑文件
        with open(topology_file, 'r', encoding='utf-8') as f:
            topology_data = json.load(f)

        nodes = topology_data.get('nodes', {})

        # 2. 将rank_results转换为字典以便查找
        rank_dict = {str(node_id): rank_value for node_id, rank_value in rank_results}

        logger.info(f"准备更新 {len(rank_dict)} 个节点的 {rank_field_name} 属性")

        # 3. 为每个节点添加PageRank属性
        updated_count = 0
        for node_id, node_data in nodes.items():
            if node_id in rank_dict:
                # 添加PageRank值到节点属性
                old_value = node_data.get(rank_field_name, '未设置')
                new_value = rank_dict[node_id]
                node_data[rank_field_name] = new_value

                logger.debug(f"节点 {node_id} 的 {rank_field_name}: {old_value} -> {new_value}")
                updated_count += 1
            else:
                logger.warning(f"节点 {node_id} 没有对应的PageRank值")

        logger.info(f"成功更新了 {updated_count} 个节点的 {rank_field_name} 属性")

        # 4. 保存更新后的拓扑文件
        with open(topology_file, 'w', encoding='utf-8') as f:
            json.dump(topology_data, f, indent=4, ensure_ascii=False)

        logger.info(f"{rank_field_name} 属性已添加到拓扑文件: {topology_file}")

        return True

    except Exception as e:
        logger.error(f"添加PageRank属性时发生错误: {e}")
        return False

