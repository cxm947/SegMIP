import json
from dynrank.utils.node import Node

def read_and_instantiate_nodes(json_file_path):
    # Explicit UTF-8 to avoid locale-dependent decode errors on Windows
    with open(json_file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)

    nodes = data['nodes']
    edges = data['edges']
    instantiated_nodes = {}

    for node_id, node_data in nodes.items():
        # if node_data['node_type'] == 'AND':
        #     riskValue2 = node_data['riskValue2']
        #     # metric = node_data['riskValue']
        # else:
        #     riskValue = node_data['riskValue']

        instantiated_node = Node(
            node_id=int(node_id),
            description=node_data['description'],
            node_type=node_data['node_type'])
        instantiated_node.depth = node_data['depth']
        instantiated_node.children = node_data['children']
        instantiated_node.parents = node_data['parents']
        instantiated_node.host_name = node_data['host_name']
        instantiated_node.description1 = node_data['description1']
        instantiated_node.riskValue = node_data['riskValue']
        instantiated_node.riskValue2 = node_data['riskValue2']
        instantiated_node.network_zone = node_data['network_zone']
        instantiated_nodes[node_id] = instantiated_node

    return instantiated_nodes, edges
