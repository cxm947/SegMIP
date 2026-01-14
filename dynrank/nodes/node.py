class Node:
    def __init__(self, node_id, description, node_type, children, parents, host_name, depth, description1, riskValue, riskValue2):
        self.node_id = node_id
        self.description = description
        self.node_type = node_type
        self.depth = depth
        self.children = children
        self.parents = parents
        self.host_name = host_name
        self.riskValue = riskValue  # 添加 metric 参数并初始化为 None
        self.riskValue2 = riskValue2
        self.init_rank = 0
        self.subgraph_pagerank = None