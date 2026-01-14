from pathlib import Path
import json
from dynrank.scripts.read_file import read_json_file
from dynrank.models.rank_initializer import get_honeypot_subgraph_pagerank, get_node_subgraph_pagerank_added
from dynrank.models.push_based_pagerank import incremental_pagerank_update, incremental_pagerank_update_added

config_path = Path(__file__).resolve().parent.parent / "config" / "scenarios.json"


def load_config(scenario):
    # config_path = r"G:\pythonproject\pythonProject\攻击图展示\dyn_optimize2\dynrank\config\scenarios.json"
    with open(config_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["global"], data["scenarios"][scenario]


def run_incremental_nodes_eval(scenario: str, results):
    global_cfg, scen_cfg = load_config(scenario)
    escape_cfg = global_cfg.get("honeypot_escape", {})

    # 限制 ID（示例保留）
    nodes = {k: v for k, v in results["nodes"].items() if int(k) <= 100000}
    for _, node in nodes.items():
        node.parents = [p for p in node.parents if int(p) <= 100000]
        node.children = [c for c in node.children if int(c) <= 100000]

    input_edges = results["edges"]
    edges = [(d["source"], d["destination"]) for d in input_edges]

    initial_rank_scores_common = results["initial_rank_scores_common"]
    initial_rank_scores_expert = results["initial_rank_scores_expert"]
    new_nodes, new_edges = read_json_file(scen_cfg.get("update_nodes_file", []))

    total_nodes, total_edges = run_eval_with_node_added(nodes, edges, new_nodes, initial_rank_scores_common,
                                                          initial_rank_scores_expert, escape_cfg["common"],
                                                          escape_cfg["expert"])

    honeypot_rank_common = []       # List[Tuple[int, float]]
    honeypot_rank_expert = []       # List[Tuple[int, float]]
    for _, node in total_nodes.items():
        honeypot_rank_common.append((node.node_id, node.dyn_rank_common))
        honeypot_rank_expert.append((node.node_id, node.dyn_rank_expert))

    return {
        "success": True,
        "result": total_nodes,
        "edges": total_edges,
        "honeypot_rank_common": honeypot_rank_common,
        "honeypot_rank_expert": honeypot_rank_expert
    }


def run_eval_with_node_added(nodes, edges, new_nodes, init_rank_score_common,
                               init_rank_score_expert,
                               honeypot_escape_common,
                               honeypot_escape_expert):
    filtered_score_common = [pair for pair in init_rank_score_common if pair[0] <= 100000]
    filtered_score_expert = [pair for pair in init_rank_score_expert if pair[0] <= 100000]

    # 1) 子图精算并回写 total_nodes（你已有）
    total_nodes, total_edges = get_node_subgraph_pagerank_added(
        nodes, edges,
        new_nodes,
        filtered_score_common, filtered_score_expert,
        honeypot_escape_common=honeypot_escape_common,
        honeypot_escape_expert=honeypot_escape_expert,
    )

    # 3) push 扩散
    total_nodes = incremental_pagerank_update(
        total_nodes,
        src_attr="init_rank_common",
        sub_attr="added_subgraph_pagerank_common",
        out_attr="dyn_rank_common",
        alpha=0.95,
        trap_retain=0.60,
        honeypot_push_scale=0.1,
        anchor_mode="blend",
        honeypot_escape=honeypot_escape_common
    )
    total_nodes = incremental_pagerank_update(
        total_nodes,
        src_attr="init_rank_expert",
        sub_attr="added_subgraph_pagerank_expert",
        out_attr="dyn_rank_expert",
        alpha=0.95,
        trap_retain=0.60,
        honeypot_push_scale=0.1,
        anchor_mode="blend",
        honeypot_escape=honeypot_escape_expert
    )
    return total_nodes, total_edges
