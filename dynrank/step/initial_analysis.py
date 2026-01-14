import time
from pathlib import Path
import json
from dynrank.scripts.read_file import read_txt_file, export_nodes_and_edges_to_json
from dynrank.scripts.handle_graph import extract_and_topology, classify_network_zones
from dynrank.scripts.calculate_weight import calculate_weight_and_topology
from dynrank.models.rank_initializer import init_rank
from dynrank.scripts.add_pagerank_to_topology import add_pagerank_to_topology_nodes
PROJECT_ROOT = Path(__file__).resolve().parent.parent  # dynrank 根目录


def run_initial_analysis(scenario: str):
    analyzer = InitialRiskAnalyzer(scenario)
    result = analyzer.calculate_initial_risk()
    if result.get("success"):
        print(
            f"✅ 场景 {scenario} 初始评估完成。节点数={result['statistics'].get('total_nodes', 0)}，"
            f"耗时={result['statistics'].get('processing_time', 0):.2f}s"
        )
    else:
        print(f"❌ 场景 {scenario} 初始评估失败: {result.get('error')}")
    return result


class InitialRiskAnalyzer:
    def __init__(self, scenario):
        self.scenario = scenario
        self.config_path = PROJECT_ROOT / "config" / "scenarios.json"
        self.output_dir = PROJECT_ROOT / "output"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.config = self._load_config()
        self.scenario_config = self._get_scenario_config()

    def _load_config(self):
        with open(self.config_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save_results_to_json(self, rank_results, filename: str) -> None:
        out_path = self.output_dir / filename
        data = {str(n): float(v) for n, v in rank_results}
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

    def _add_pagerank_to_topology(self, rank_results, rank_field_name: str = "init_rank") -> bool:
        topology_file = self.scenario_config["and_topology_file"]
        success = add_pagerank_to_topology_nodes(rank_results, topology_file, rank_field_name)
        return success

    def _get_scenario_config(self):
        scenarios = self.config.get("scenarios", {})
        if self.scenario not in scenarios:
            raise ValueError(f"场景 '{self.scenario}' 不存在。可用场景: {list(scenarios.keys())}")

        global_config = self.config.get("global", {})
        scenario_config = scenarios[self.scenario].copy()

        for key, value in scenario_config.items():
            if key.endswith("_file") and isinstance(value, str):
                scenario_config[key] = str(PROJECT_ROOT / value)

        return {**global_config, **scenario_config}

    def add_nodes_rank(self, _nodes, init_rank_score_common, init_rank_score_expert):
        for (node_id, rank1) in init_rank_score_common:
            node = _nodes.get(str(node_id))
            node.init_rank_common = rank1
        for (node_id, rank2) in init_rank_score_expert:
            node = _nodes.get(str(node_id))
            node.init_rank_expert = rank2
        return _nodes


    def calculate_initial_risk(self):
        t0 = time.time()
        nodes, edges = read_txt_file(self.scenario_config["input_file"])
        graph_file = self.scenario_config["graph_file"]
        export_nodes_and_edges_to_json(nodes, edges, graph_file)
        and_topology_file = self.scenario_config.get("and_topology_file")
        and_topology = extract_and_topology(graph_file, and_topology_file)
        calculate_weight_and_topology(graph_file, and_topology, and_topology_file)
        classify_network_zones(and_topology_file, graph_file)
        # print(123)
        _nodes, _edges, init_rank_score_common, init_rank_score_expert = init_rank(and_topology_file)
        _nodes = self.add_nodes_rank(_nodes, init_rank_score_common, init_rank_score_expert)
        self._save_results_to_json(init_rank_score_common, f"{self.scenario}_init_rank_common.json")
        self._add_pagerank_to_topology(init_rank_score_common, "init_rank_common")

        self._save_results_to_json(init_rank_score_expert, f"{self.scenario}_init_rank_expert.json")
        self._add_pagerank_to_topology(init_rank_score_expert, "init_rank_expert")

        return {
            "success": True,
            "scenario": self.scenario,
            "nodes": _nodes,
            "edges": _edges,
            "initial_rank_scores_common": init_rank_score_common,
            "initial_rank_scores_expert": init_rank_score_expert,
            "files": {"graph_file": graph_file, "and_topology_file": and_topology_file},
            "statistics": {
                "total_nodes": len(init_rank_score_expert),
                "processing_time": time.time() - t0,
                "topology_stats": and_topology.get("statistics", {}),
            }
        }

if __name__ == '__main__':
    PROJECT_ROOT = Path(__file__).parent.absolute()
    print(PROJECT_ROOT)
