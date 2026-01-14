#!/usr/bin/env python3
"""
攻击图风险计算模块
支持拓扑排序和风险值计算
"""

import json
import math
import re
import os
import logging
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

# 尝试导入依赖，如果失败则创建占位符
try:
    from dynrank.nodes.entity import Risk
except ImportError:
    print("Warning: Could not import Risk from nodes.entity, using placeholder")


    # 创建占位符类
    class Risk:
        def __init__(self):
            self.id = ""
            self.pte = 1.0
            self.pr = ""
            self.ui = ""
            self.confidentiality = ""
            self.integrity = ""
            self.availability = ""

try:
    from dynrank.utils.formula import Formula
except ImportError:
    print("Warning: Could not import Formula from utils.formula, using placeholder")


    # 创建占位符类
    class Formula:
        @staticmethod
        def calculate_tec_risk_score(risk):
            return 1.0


class CalculateGraph:
    """攻击图风险计算器"""

    def __init__(self, scenario_config: Dict[str, Any] = None, tech_risk_file: str = None):
        """
        初始化计算器

        Args:
            scenario_config: 场景配置字典
            tech_risk_file: 技术风险数据文件路径
        """
        self.logger = logging.getLogger(__name__)
        self.node_id_map: Dict[str, Any] = {}
        self.start_nodes: List[Any] = []

        # 加载配置
        self.scenario_config = scenario_config or self._load_default_config()

        # 加载技术风险数据
        self.tech_risk_data = self._load_tech_risk_data(tech_risk_file)

        # 加载影响到技术ID的映射
        self.impact_to_techid = self._load_impact_mapping()

        self.logger.info("风险计算器初始化完成")

    def _load_default_config(self) -> Dict[str, Any]:
        """加载默认配置（向后兼容）"""
        try:
            config_path = Path(__file__).resolve().parent.parent / "config" / "scenarios.json"
            with open(config_path, 'r', encoding='utf-8') as config_file:
                total_config = json.load(config_file)

            scenarios = total_config.get('scenarios', {})
            if 'S1' in scenarios:
                return scenarios['S1']
            else:
                first_scenario = next(iter(scenarios.values()))
                return first_scenario

        except FileNotFoundError:
            self.logger.error(f"配置文件未找到: {config_path}")
            raise
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            self.logger.error(f"配置文件读取错误: {e}")
            raise

    def _load_tech_risk_data(self, tech_risk_file: str = None) -> Dict[str, Any]:
        """加载技术风险数据"""
        if tech_risk_file:
            file_path = Path(tech_risk_file)
        else:
            tech_data_path = self.scenario_config.get("TECH_DATA")
            if tech_data_path:
                file_path = Path(tech_data_path)
            else:
                file_path = Path(__file__).resolve().parent.parent / "data" / "TechRisk.json"

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.logger.info(f"加载技术风险数据: {len(data)} 条")
            return data

        except FileNotFoundError:
            self.logger.error(f"技术风险数据文件未找到: {file_path}")
            return {}
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            self.logger.error(f"技术风险数据读取错误: {e}")
            return {}

    def _load_impact_mapping(self) -> Dict[str, Any]:
        """加载影响到技术ID的映射"""
        impact_tech_path = Path(__file__).resolve().parent.parent / "data" / "impact_to_techid.json"

        try:
            with open(impact_tech_path, 'r', encoding='utf-8') as impact_file:
                data = json.load(impact_file)
            self.logger.info(f"加载影响映射数据: {len(data)} 条")
            return data

        except FileNotFoundError:
            self.logger.warning(f"影响映射文件未找到: {impact_tech_path}")
            return {}
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            self.logger.error(f"影响映射文件读取错误: {e}")
            return {}

    def calculate_node_probability(self, bag) -> Any:
        """计算节点概率"""
        self.logger.info("开始计算节点风险值")

        try:
            # 重置状态
            self.node_id_map.clear()
            self.start_nodes.clear()

            # 初始化统计信息
            self.risk_stats = {
                'total_nodes': 0,
                'leaf_nodes': 0,
                'nodes_with_valid_risk': 0,
                'nodes_with_default_risk': 0
            }

            # 拓扑排序
            sorted_nodes = self.topological_sort(bag)
            if not sorted_nodes:
                self.logger.warning("拓扑排序结果为空")
                return bag

            self.risk_stats['total_nodes'] = len(sorted_nodes)

            # 深度计算
            self._calculate_node_depths()

            # 风险值计算
            self._calculate_risk_values(sorted_nodes)

            bag.set_nodes(sorted_nodes)

            # 输出简化统计信息
            self._print_simple_statistics()

            self.logger.info(f"风险值计算完成，处理了 {len(sorted_nodes)} 个节点")
            return bag

        except Exception as e:
            self.logger.error(f"计算节点概率时发生错误: {e}")
            raise

    def _calculate_node_depths(self):
        """计算节点深度"""
        for start_node in self.start_nodes:
            if (start_node.node_type == "LEAF" and
                    hasattr(start_node, 'host_name') and
                    start_node.host_name == "internet"):
                self.dfs_calculate_and_node_depth(start_node, 0, start_node.host_name)

    def _calculate_risk_values(self, sorted_nodes: List[Any]):
        """计算风险值"""
        for node in sorted_nodes:
            if node.node_type == "LEAF":
                node.risk_value = 0.5
                node.risk_value2 = 0.5
            elif node.node_type == "AND":
                risk_values = self.calculate_and_node(node)
                node.risk_value = risk_values[0]
                node.risk_value2 = risk_values[1]
            elif node.node_type == "OR":
                node.risk_value = self.calculate_or_node(node)
                node.risk_value2 = self.calculate_or_node(node)

    def topological_sort(self, bag) -> List[Any]:
        """拓扑排序"""
        # 初始化入度表
        in_degree = {node.node_id: 0 for node in bag.nodes}
        sorted_nodes = []
        queue = deque()

        # 构建节点映射
        for node in bag.nodes:
            self.node_id_map[node.node_id] = node

        # 计算入度
        for node in bag.nodes:
            for child_id in node.children:
                if str(child_id) in self.node_id_map:
                    in_degree[str(child_id)] += 1

        # 找到入度为0的节点（起始节点）
        zero_in_degree_nodes = [node for node in bag.nodes if in_degree[node.node_id] == 0]
        for node in zero_in_degree_nodes:
            queue.append(node)
            self.start_nodes.append(node)

        # 执行拓扑排序
        while queue:
            current_node = queue.popleft()
            sorted_nodes.append(current_node)

            for child_id in current_node.children:
                if str(child_id) in self.node_id_map:
                    in_degree[str(child_id)] -= 1
                    if in_degree[str(child_id)] == 0:
                        queue.append(self.node_id_map[str(child_id)])

        return sorted_nodes

    def calculate_leaf_node(self, node) -> float:
        """计算叶子节点风险值"""
        if not self.tech_risk_data:
            return 1.0

        description = getattr(node, 'description', '') or ''
        if not description:
            return 1.0

        match = re.search(r"^(ttpExists|weakAccount|leakAccount|inCompetent)\(([^)]*)\)", description)
        if not match:
            return 1.0

        function_name = match.group(1)
        parameters = match.group(2).split(',')
        parameters = [param.strip().strip("'\"") for param in parameters]

        try:
            if function_name in ["weakAccount", "leakAccount", "inCompetent"]:
                return 0.5
            elif function_name == "ttpExists":
                return self._calculate_ttp_risk(parameters)
        except Exception as e:
            node_id = getattr(node, 'node_id', 'unknown')
            self.logger.error(f"节点 {node_id}: 计算风险值时发生错误: {e}")

        return 1.0

    def _calculate_ttp_risk(self, parameters: List[str]) -> float:
        """计算TTP风险值"""
        if len(parameters) < 2:
            return 1.0

        ttp_impact = parameters[-2]
        tech_id = self.impact_to_techid.get(ttp_impact)

        if not tech_id:
            return 1.0

        tech_data = self.tech_risk_data.get(tech_id)
        if not tech_data:
            return 1.0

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
        print(calculated_risk)
        return calculated_risk

    def _print_simple_statistics(self):
        """打印简化的统计信息"""
        if not hasattr(self, 'risk_stats'):
            return

        stats = self.risk_stats
        self.logger.info(f"风险计算统计: 总节点 {stats['total_nodes']}, 叶子节点 {stats['leaf_nodes']}")

        if stats['leaf_nodes'] > 0:
            valid_percentage = (stats['nodes_with_valid_risk'] / stats['leaf_nodes']) * 100
            self.logger.info(
                f"风险数据覆盖率: {valid_percentage:.1f}% ({stats['nodes_with_valid_risk']}/{stats['leaf_nodes']})")

            if stats['nodes_with_default_risk'] > 0:
                self.logger.warning(f"{stats['nodes_with_default_risk']} 个节点使用默认风险值")

    def calculate_and_node(self, node) -> Tuple[float, float]:
        """计算AND节点风险值"""
        try:
            # 计算深度分数
            depth = getattr(node, 'depth', 1)
            node.and_depth_score = math.exp(-0.3 * (depth - 1))
            print(node.node_id)
            risk_value_and1 = node.and_depth_score
            risk_value_and2 = node.and_depth_score

            pattern = re.compile(r'(T\d{4})')
            tech_id = pattern.search(node.description).group(1)

            if not tech_id:
                calculated_risk = 0.5
            else:
                tech_data = self.tech_risk_data.get(tech_id)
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
                # print(calculated_risk)

            # 计算基于父节点的风险值
            # for parent_id in node.parents:
            #     parent_node = self.node_id_map.get(parent_id)
            #     if parent_node and hasattr(parent_node, 'risk_value'):
            #         risk_value_and1 *= parent_node.risk_value

            risk_value_and1 *= calculated_risk
            risk_value_and2 *= calculated_risk

            return risk_value_and1, risk_value_and2

        except Exception as e:
            self.logger.error(f"计算AND节点 {node.node_id} 风险值时发生错误: {e}")
            return 1.0, 1.0

    def calculate_or_node(self, node) -> float:
        """计算OR节点风险值"""
        try:
            max_risk_value = 0.0

            for parent_id in node.parents:
                parent_node = self.node_id_map.get(str(parent_id))
                if (parent_node and
                        parent_node.node_type == "AND" and
                        hasattr(parent_node, 'risk_value2')):
                    max_risk_value = max(max_risk_value, parent_node.risk_value2)

            return max_risk_value

        except Exception as e:
            self.logger.error(f"计算OR节点 {node.node_id} 风险值时发生错误: {e}")
            return 1.0

    def dfs_calculate_and_node_depth(self, current_node, current_depth: int, last_and_host_name: str):
        """DFS计算AND节点深度"""

        # 初始化节点深度
        if not hasattr(current_node, 'depth') or current_node.depth == 0:
            current_node.depth = current_depth
            current_node.and_depth_score = 0.0

        # 检查主机名变化
        host_name = getattr(current_node, 'host_name', '')
        if host_name != last_and_host_name and last_and_host_name != "internet":
            current_depth += 1

        # 更新深度
        current_node.depth = max(getattr(current_node, 'depth', 0), current_depth)
        last_and_host_name = host_name

        # 递归处理子节点
        for child_id in current_node.children:
            child_node = self.node_id_map.get(str(child_id))
            if child_node:
                if host_name == "internet":
                    self.dfs_calculate_and_node_depth(child_node, 1, last_and_host_name)
                else:
                    self.dfs_calculate_and_node_depth(child_node, current_depth, last_and_host_name)


    def get_statistics(self) -> Dict[str, Any]:
        """获取计算统计信息"""
        base_stats = {
            "total_nodes": len(self.node_id_map),
            "start_nodes": len(self.start_nodes),
            "tech_risk_entries": len(self.tech_risk_data),
            "impact_mappings": len(self.impact_to_techid)
        }

        if hasattr(self, 'risk_stats'):
            base_stats.update(self.risk_stats)

        return base_stats


# 工厂函数，用于创建计算器实例
def create_calculator(scenario_config: Dict[str, Any] = None,
                      tech_risk_file: str = None) -> CalculateGraph:
    """创建计算器实例"""
    return CalculateGraph(scenario_config, tech_risk_file)


# 向后兼容的全局实例创建函数
def get_default_calculator() -> CalculateGraph:
    """获取默认计算器实例（向后兼容）"""
    import warnings
    warnings.warn(
        "get_default_calculator() 已弃用，请使用 create_calculator() 并传入配置参数",
        DeprecationWarning,
        stacklevel=2
    )
    return CalculateGraph()
