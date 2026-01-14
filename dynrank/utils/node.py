


class Node:
    def __init__(self, node_id, description, node_type):
        self.node_id = node_id
        self.description = description
        self.node_type = node_type
        self.children = []
        self.parents = []
        self.host_name = None
        self.description1 = None
        self.depth = 0
        self.riskValue = None
        self.riskValue2 = None
        self.init_rank = None
        self.network_zone = None
        self.init_rank_common = None
        self.init_rank_expert = None


    def add_child(self, child_node):
        self.children.append(child_node)

    def add_parent(self, parent_node):
        self.parents.append(parent_node)

    def __repr__(self):
        return f"Node({self.node_id}, {self.description}, {self.node_type}, description1={self.description1})"

    def to_dict(self):
        return {
            'node_id': self.node_id,
            'description': self.description,
            'node_type': self.node_type,
            'children': [child.node_id for child in self.children],
            'parents': [parent.node_id for parent in self.parents],
            'host_name': self.host_name,
            'description1': self.description1,
            'network_zone': self.network_zone
        }


class Edge:
    def __init__(self):
        self.source = None
        self.destination = None
class BayesianAttackGraph:
    """
    表示攻击图，包含节点和边的信息
    """
    def __init__(self):
        self.nodes = []  # 节点列表
        self.edges = []  # 边列表

    def set_nodes(self, nodes):
        self.nodes = nodes
