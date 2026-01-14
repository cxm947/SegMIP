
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


class Node:
    """
    表示攻击图中的单个节点
    """
    def __init__(self):
        self.node_id = None  # 节点ID
        self.description = None  # 节点描述
        self.node_type = None  # 节点类型（AND、OR、LEAF等）
        self.children = []  # 子节点列表
        self.parents = []  # 父节点列表
        self.host_name = None  # 节点所属主机名
        self.depth = 0  # 节点深度
        self.risk_value = 0.0  # 风险值
        self.risk_value2 = 0.0  # 额外风险值
        self.and_depth_score = 0.0  # AND 节点的深度得分


class Risk:
    """
    表示风险数据
    """
    def __init__(self, pte=0.0, pr=None, ui=None, confidentiality=None, integrity=None, availability=None):
        self.pte = pte  # 节点发生概率
        self.pr = pr  # 所需权限
        self.ui = ui  # 用户交互
        self.confidentiality = confidentiality  # 机密性
        self.integrity = integrity  # 完整性
        self.availability = availability  # 可用性