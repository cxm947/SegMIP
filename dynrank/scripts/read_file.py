import csv
from dynrank.utils.node import Node, BayesianAttackGraph, Edge
import json

def read_txt_file(filename):
    nodes = {}
    edges = []

    with open(filename, 'r') as file:
        reader = csv.reader(file, quotechar='"', skipinitialspace=True)
        for parts in reader:
            if len(parts) == 4:  # Node line
                node_id = int(parts[0])
                description = parts[1]
                node_type = parts[2]
                nodes[node_id] = Node(node_id, description, node_type)
            elif len(parts) == 3:  # Edge line
                destination_id = int(parts[0])
                source_id = int(parts[1])
                edges.append((source_id, destination_id))

    # Establish relationships using edges
    for source_id, destination_id in edges:
        if source_id in nodes and destination_id in nodes:
            nodes[source_id].add_child(nodes[destination_id])
            nodes[destination_id].add_parent(nodes[source_id])

    return nodes, edges

def read_json_file(filename):
    with open(filename, "r", encoding="utf-8") as f:
        data = json.load(f)
    # 解析节点
    nodes = {}
    for node_id, node_info in data["nodes"].items():
        node = Node(node_id=node_info["node_id"],
                    description=node_info["description"],
                    node_type=node_info["node_type"])
        node.children = node_info.get("children", [])
        node.parents = node_info.get("parents", [])
        node.host_name = node_info.get("host_name")
        node.description1 = node_info.get("description1")
        node.depth = node_info.get("depth")
        node.riskValue = node_info.get("riskValue")
        node.riskValue2 = node_info.get("riskValue2")
        node.init_rank_common = node_info.get("init_rank_common")
        node.init_rank_expert = node_info.get("init_rank_expert")
        node.network_zone = node_info.get("network_zone", "internal")
        nodes[node_id] = node

    # 解析边
    edges = []
    for edge in data.get("edges", []):
        edges.append((edge["source"], edge["destination"]))
    # 按 int(node_id) 排序
    nodes = dict(sorted(nodes.items(), key=lambda item: int(item[0])))

    return nodes, edges


def export_nodes_and_edges_to_json(nodes, edges, output_filename):
    nodes_dict = {node_id: node.to_dict() for node_id, node in nodes.items()}
    edges_list = [{'source': source_id, 'destination': destination_id} for source_id, destination_id in edges]

    data = {
        'nodes': nodes_dict,
        'edges': edges_list
    }

    with open(output_filename, 'w') as json_file:
        json.dump(data, json_file, indent=4)


def parse_attack_graph_from_text(file_path):
    graph = BayesianAttackGraph()

    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error reading JSON file: {e}")
        return None

    nodes = data.get("nodes", {})
    for node_id, node_details in nodes.items():
        node = Node(node_id, node_details.get("description"), node_details.get("node_type"))
        node.children = node_details.get("children", [])
        node.parents = node_details.get("parents", [])
        node.description1 = node_details.get("description1")
        # 计算 host_name 值
        host_name = None
        if node.node_type.upper() == "AND":
            child_descriptions = "; ".join(
                nodes.get(str(child_id), {}).get("description", "")
                for child_id in node.children
            )
            if child_descriptions and "(" in child_descriptions:
                parameters = child_descriptions.split("(")[1].split(")")[0]
                host_name = parameters.split(",")[0].strip()

        elif node.node_type.upper() == "OR":
            if node.description:
                parameters = node.description.split("(")[1].split(")")[0]
                host_name = parameters.split(",")[0].strip()

        elif node.node_type.upper() == "LEAF":
            if node.description and ("inCompetent(" in node.description or "leakAccount(" in node.description):
                try:
                    parameters = node.description.split("(")[1].split(")")[0]
                    host_name = parameters.split(",")[1].strip()
                except (IndexError, AttributeError):
                    pass
            elif node.description and "(" in node.description:
                # 对于其他LEAF节点，保持原有处理方式
                parameters = node.description.split("(")[1].split(")")[0]
                host_name = parameters.split(",")[0].strip()

        node.host_name = "webServer_2" if host_name == "docker_1" else host_name
        graph.nodes.append(node)

    edges = data.get("edges", [])
    for edge_details in edges:
        edge = Edge()
        edge.source = edge_details["source"]
        edge.destination = edge_details["destination"]
        graph.edges.append(edge)

    return graph
