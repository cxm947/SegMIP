from pathlib import Path
import json
import time
from dynrank.scripts.precompute import HoneypotAttractionPrecomputer

config_path = Path(__file__).resolve().parent.parent / "config" / "scenarios.json"


def load_config(scenario):
    # config_path = r"G:\pythonproject\pythonProject\攻击图展示\dyn_optimize2\dynrank\config\scenarios.json"
    with open(config_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["global"], data["scenarios"][scenario]


def precompute_matrix_init_honey(scenario, init_rank_score_common, init_rank_score_expert):
    global_config, scen_cfg = load_config(scenario)
    topology_file = scen_cfg.get("and_topology_file")
    precomputer = HoneypotAttractionPrecomputer(scenario, config_path)
    t0 = time.time()
    A_common, A_expert, metadata = precomputer.compute_attraction_matrix(topology_file, init_rank_score_common,
                                                                         init_rank_score_expert)
    return {
        "success": True,
        "scenario": scenario,
        "A_common": A_common,
        "A_expert": A_expert,
        "candidate_positions": (metadata or {}).get("candidate_positions", []),
        "matrix_shape": (metadata or {}).get("matrix_shape"),
        "non_zero_elements": (metadata or {}).get("non_zero_elements"),
        "metadata": metadata or {},
        "and_reachability": (metadata or {}).get("and_reachability"),
        "computation_time": time.time() - t0,
    }


def precompute_matrix_updated_honey(scenario, nodes, edges, honeypot_rank_common, honeypot_rank_expert):
    """阶段2预计算（动态/增量）。纯函数：只 return 数值；可选持久化。"""
    global_config, scen_cfg = load_config(scenario)
    topology_file = scen_cfg.get("and_topology_file")
    precomputer = HoneypotAttractionPrecomputer(scenario, config_path)
    t0 = time.time()
    A_common, A_expert, metadata = precomputer.compute_attraction_matrix_update(
        nodes,
        edges,
        honeypot_rank_common,
        honeypot_rank_expert,
        force_recompute=False,
    )
    return {
        "success": True,
        "scenario": scenario,
        "A_common": A_common,
        "A_expert": A_expert,
        "candidate_positions": (metadata or {}).get("candidate_positions", []),
        "matrix_shape": (metadata or {}).get("matrix_shape"),
        "non_zero_elements": (metadata or {}).get("non_zero_elements"),
        "metadata": metadata or {},
        "and_reachability": (metadata or {}).get("and_reachability"),
        "computation_time": time.time() - t0,
    }
