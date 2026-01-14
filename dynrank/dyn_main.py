from pathlib import Path
import argparse
import json
import time
import itertools
import random
from statistics import mean
from typing import Dict, List, Tuple, Any, Optional
from dynrank.step.initial_analysis import run_initial_analysis
from dynrank.step.precompute import precompute_matrix_init_honey, precompute_matrix_updated_honey
from dynrank.step.incremental_evaluation import run_incremental_nodes_eval
from dynrank.scripts.precompute import HoneypotAttractionPrecomputer, run_eval_with_honeypots, \
    run_eval_with_honeypots_updated

config_path = Path(__file__).resolve().parent / "config" / "scenarios.json"


def load_config(scenario):
    # config_path = r"G:\pythonproject\pythonProject\攻击图展示\dyn_optimize2\dynrank\config\scenarios.json"
    with open(config_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["global"], data["scenarios"][scenario]


def _parse_candidates(raw: Optional[str]) -> Optional[List[int]]:
    if not raw:
        return None
    out: List[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(int(part))
        except ValueError:
            continue
    return out or None


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynrank demo pipeline")
    parser.add_argument("--scenario", default="S1", help="Scenario name in dynrank/config/scenarios.json")
    parser.add_argument("--candidates1", help="Stage-1 candidates (comma-separated). Default: top-4 from pre1.")
    parser.add_argument("--candidates2", help="Stage-2 candidates (comma-separated). Default: top-4 from pre2.")
    args = parser.parse_args()

    scenario = args.scenario

    print("🚀 动态风险评估与优化 - 管线启动")

    # 1) 初始评估
    print("\n📊 [Step 1/5] 初始评估")
    init_result = run_initial_analysis(scenario)
    init_rank_score_common = init_result["initial_rank_scores_common"]
    init_rank_score_expert = init_result["initial_rank_scores_expert"]

    # 2) 预计算（初始）吸引力矩阵
    print("\n🧮 [Step 2/5] 预计算蜜罐吸引力矩阵（Stage-1）")
    pre1 = precompute_matrix_init_honey(scenario, init_rank_score_common, init_rank_score_expert)

    # 3) 策略案例评估
    candidates = _parse_candidates(args.candidates1) or pre1['candidate_positions'][:4]

    res1 = run_eval_with_honeypots(
        scenario, candidates, init_rank_score_common, init_rank_score_expert, visualize_pdf=True,
        pdf_path=f"output/{scenario}_and_graph_honeypot.pdf"
    )

    # 4) 增量节点评估
    print("\n🔄 [Step 4/5] 增量节点评估（新增节点）")
    inc = run_incremental_nodes_eval(scenario, init_result)

    # 5) 预计算（增量）—— 纯函数 + 可选落盘
    print("\n🧮 [Step 5/5] 重新预计算（Stage-2 / updated）")
    pre2 = precompute_matrix_updated_honey(
        scenario,
        inc["result"],  # nodes
        inc["edges"],  # edges
        inc["honeypot_rank_common"],  # common dyn_rank
        inc["honeypot_rank_expert"],  # expert dyn_rank
    )
    candidates = _parse_candidates(args.candidates2) or pre2['candidate_positions'][:4]
    res2 = run_eval_with_honeypots_updated(inc["result"], inc["edges"], candidates, inc["honeypot_rank_common"],
                                           inc["honeypot_rank_expert"], honeypot_escape_common=0.1,
                                           honeypot_escape_expert=0.8)

    print(res2)

# ==================== 诊断工具：加性/线性化体检 ==================== #

def verify_selected_strategy(
    scenario: str,
    selected: List[int],
    init_rank_score_common,
    init_rank_score_expert,
    *,
    cer: float = 0.5,
) -> None:
    """
    对“当前策略 candidates”做子集可加性体检：
      - 打印每个成对 (i,j) 的单点、相加基线、真实 pair、Δ2、ratio
      - 根据 ratio/Δ2 打标签：协同/拥挤/近似可加
      - 只有当 pair 样本数>=2 且真实值方差>0 时，才计算 R²(pairs)，否则显示 N/A
    """
    sel = [int(x) for x in (selected or [])]
    print("\n🔍 [Verify] 策略案例可加性验证")
    if not sel:
        print("[Verify] 空策略，跳过。"); return

    # —— 单点评估 —— #
    single_rc, single_re, single_cb = {}, {}, {}
    for nid in sel:
        res = run_eval_with_honeypots(scenario, [nid], init_rank_score_common, init_rank_score_expert)
        rc, re, cb = _combine_obj(res, cer=cer)
        single_rc[nid], single_re[nid], single_cb[nid] = rc, re, cb

    if len(sel) == 1:
        nid = sel[0]
        print(f"  单点 {nid}: combo={single_cb[nid]:.6f} | common={single_rc[nid]:.6f} | expert={single_re[nid]:.6f}")
        return

    import itertools, math

    # 打标签的阈值：既考虑绝对 Δ2，也考虑相对 ratio
    REL_COOP = 1.25   # ratio >= 1.25 视为协同
    REL_COMP = 0.85   # ratio <= 0.85 视为拥挤
    ABS_EPS  = 1e-12  # 防零
    ABS_COOP = 0.02   # 绝对 Δ2 阈值（可按你单点均值调）
    ABS_COMP = -0.02

    pair_x_cb, pair_y_cb = [], []
    pair_x_rc, pair_y_rc = [], []
    pair_x_re, pair_y_re = [], []

    tag_counts = {"协同": 0, "拥挤": 0, "近似可加": 0}

    def _classify(delta2: float, s_base: float, pair_val: float) -> str:
        if s_base <= ABS_EPS:
            # 基线近零时用绝对 Δ2 判断
            if delta2 >= ABS_COOP: return "协同"
            if delta2 <= ABS_COMP: return "拥挤"
            return "近似可加"
        ratio = pair_val / s_base
        if ratio >= REL_COOP and delta2 >= ABS_COOP:
            return "协同"
        if ratio <= REL_COMP and delta2 <= ABS_COMP:
            return "拥挤"
        return "近似可加"

    for i, j in itertools.combinations(sel, 2):
        res = run_eval_with_honeypots(scenario, [i, j], init_rank_score_common, init_rank_score_expert)
        rc, re, cb = _combine_obj(res, cer=cer)

        s_cb = single_cb[i] + single_cb[j]
        s_rc = single_rc[i] + single_rc[j]
        s_re = single_re[i] + single_re[j]

        d2_cb = cb - s_cb
        d2_rc = rc - s_rc
        d2_re = re - s_re

        # 标签用 combo 这一列来定（你也可以改成用 common/expert 的任一）
        tag = _classify(d2_cb, s_cb, cb)
        tag_counts[tag] += 1

        def _safe_ratio(pair_val: float, s_base: float) -> float:
            return (pair_val / s_base) if s_base > ABS_EPS else float("nan")

        print(f"\n  Pair ({i}, {j})  ← {tag}")
        print(f"    combo : A={single_cb[i]:.6f}, B={single_cb[j]:.6f}, A+B={s_cb:.6f}, pair={cb:.6f}, Δ2={d2_cb:+.6f}, ratio={_safe_ratio(cb,s_cb):.3f}")
        print(f"    common: A={single_rc[i]:.6f}, B={single_rc[j]:.6f}, A+B={s_rc:.6f}, pair={rc:.6f}, Δ2={d2_rc:+.6f}, ratio={_safe_ratio(rc,s_rc):.3f}")
        print(f"    expert: A={single_re[i]:.6f}, B={single_re[j]:.6f}, A+B={s_re:.6f}, pair={re:.6f}, Δ2={d2_re:+.6f}, ratio={_safe_ratio(re,s_re):.3f}")

        pair_x_cb.append(s_cb); pair_y_cb.append(cb)
        pair_x_rc.append(s_rc); pair_y_rc.append(rc)
        pair_x_re.append(s_re); pair_y_re.append(re)

    # —— 子集 R²：只有样本>=2 且 y 方差>0 时才打印 —— #
    def _r2_guarded(x: List[float], y: List[float]) -> Optional[float]:
        if len(x) < 2 or len(y) < 2:
            return None
        ybar = mean(y)
        ss_tot = sum((v - ybar) ** 2 for v in y)
        if ss_tot <= 1e-15:
            return None
        # 用你现成的 _r2_identity 以保持口径一致
        return _r2_identity(x, y)

    r2_cb = _r2_guarded(pair_x_cb, pair_y_cb)
    r2_rc = _r2_guarded(pair_x_rc, pair_y_rc)
    r2_re = _r2_guarded(pair_x_re, pair_y_re)

    print("\n  [Verify] 子集上的 R²(pairs)")
    if r2_cb is None and r2_rc is None and r2_re is None:
        print("    R²不可用：成对样本不足或真实值方差为 0（不要被 1.000000 的退化值误导）。")
    else:
        def _fmt(v): return "N/A" if v is None else f"{v:.6f}"
        print(f"    R2(combo) = {_fmt(r2_cb)}")
        print(f"    R2(common)= {_fmt(r2_rc)}")
        print(f"    R2(expert)= {_fmt(r2_re)}")

    # —— 小结：标签分布 —— #
    total_pairs = len(pair_x_cb)
    if total_pairs > 0:
        c_coop = tag_counts["协同"]; c_comp = tag_counts["拥挤"]; c_add = tag_counts["近似可加"]
        print(f"\n  [Verify] 标签分布：协同={c_coop}/{total_pairs}, 拥挤={c_comp}/{total_pairs}, 近似可加={c_add}/{total_pairs}")



def _combine_obj(res: Dict[str, Any], cer: float = 0.5) -> Tuple[float, float, float]:
    """返回 (rc, re, combo)。res 为 run_eval_* 返回值。"""
    try:
        rc = float(res.get("total_risk_reduction_common", res.get("share_risk_common", 0.0)) or 0.0)
    except Exception:
        rc = 0.0
    try:
        re = float(res.get("total_risk_reduction_expert", res.get("share_risk_expert", 0.0)) or 0.0)
    except Exception:
        re = 0.0
    cer = max(0.0, min(1.0, float(cer)))
    return rc, re, cer * rc + (1.0 - cer) * re


def _r2_identity(xs: List[float], ys: List[float]) -> float:
    """R² under identity fit (y ≈ x). 1 表示完美可加。
    空/常数方差时返回 1.0（退化但视作拟合完全解释）。"""
    if not xs or not ys or len(xs) != len(ys):
        return float('nan')
    ybar = mean(ys)
    ss_tot = sum((y - ybar) ** 2 for y in ys)
    ss_res = sum((y - x) ** 2 for x, y in zip(xs, ys))
    if ss_tot <= 1e-15:
        return 1.0
    return max(0.0, 1.0 - ss_res / ss_tot)


def _ols_fit(xs: List[float], ys: List[float]) -> Tuple[float, float, float, float]:
    """Ordinary least squares for y ≈ a*x + b.
    Returns (a, b, r2, corr). Degenerate cases return zeros where appropriate."""
    n = len(xs)
    if n == 0 or n != len(ys):
        return 0.0, 0.0, float('nan'), float('nan')
    xbar = mean(xs)
    ybar = mean(ys)
    sxx = sum((x - xbar) ** 2 for x in xs)
    syy = sum((y - ybar) ** 2 for y in ys)
    sxy = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys))
    if sxx <= 1e-15:
        a = 0.0
    else:
        a = sxy / sxx
    b = ybar - a * xbar
    # R^2
    if syy <= 1e-15:
        r2 = 1.0
    else:
        # Using explained variance / total variance
        r2 = max(0.0, min(1.0, (a * sxy) / syy)) if syy > 0 else 1.0
    # Pearson corr
    if sxx <= 1e-15 or syy <= 1e-15:
        corr = float('nan')
    else:
        corr = sxy / ((sxx * syy) ** 0.5)
    return a, b, r2, corr


def _describe_ratio(numer: List[float], denom: List[float]) -> Dict[str, Any]:
    rs: List[float] = []
    for y, x in zip(numer, denom):
        try:
            if abs(float(x)) > 1e-12:
                rs.append(float(y) / float(x))
        except Exception:
            continue
    if not rs:
        return {"count": 0}
    rs_sorted = sorted(rs)
    m = mean(rs)
    v = mean([(r - m) ** 2 for r in rs])
    def pct(p: float) -> float:
        if not rs_sorted:
            return float('nan')
        k = max(0, min(len(rs_sorted) - 1, int(round(p * (len(rs_sorted) - 1)))))
        return rs_sorted[k]
    return {
        "count": len(rs),
        "mean": m,
        "std": v ** 0.5,
        "min": rs_sorted[0],
        "max": rs_sorted[-1],
        "p05": pct(0.05),
        "p50": pct(0.50),
        "p95": pct(0.95),
    }


def _diagnose_additivity_initial(
    scenario: str,
    candidates: List[int],
    init_rank_score_common,
    init_rank_score_expert,
    *,
    K: int = 8,
    cer: float = 0.5,
    max_triples: int = 24,
    seed: int = 42,
) -> None:
    cands = [int(x) for x in (candidates or [])][:max(1, int(K))]
    if len(cands) < 2:
        print("[Diag] 候选不足，跳过体检。")
        return

    # 单点评估
    single_rc: Dict[int, float] = {}
    single_re: Dict[int, float] = {}
    single_cb: Dict[int, float] = {}
    for nid in cands:
        res = run_eval_with_honeypots(scenario, [nid], init_rank_score_common, init_rank_score_expert)
        rc, re, cb = _combine_obj(res, cer=cer)
        single_rc[nid] = rc
        single_re[nid] = re
        single_cb[nid] = cb

    # 成对（全部）
    pair_x_cb, pair_y_cb = [], []
    pair_x_rc, pair_y_rc = [], []
    pair_x_re, pair_y_re = [], []
    d2_cb, d2_rc, d2_re = [], [], []  # 二阶协同项
    for i, j in itertools.combinations(cands, 2):
        res = run_eval_with_honeypots(scenario, [i, j], init_rank_score_common, init_rank_score_expert)
        rc, re, cb = _combine_obj(res, cer=cer)
        pair_x_cb.append(single_cb[i] + single_cb[j])
        pair_y_cb.append(cb)
        pair_x_rc.append(single_rc[i] + single_rc[j])
        pair_y_rc.append(rc)
        pair_x_re.append(single_re[i] + single_re[j])
        pair_y_re.append(re)
        d2_cb.append(cb - single_cb[i] - single_cb[j])
        d2_rc.append(rc - single_rc[i] - single_rc[j])
        d2_re.append(re - single_re[i] - single_re[j])

    # 三元（抽样）
    triple_list = list(itertools.combinations(cands, 3))
    random.Random(int(seed)).shuffle(triple_list)
    triple_list = triple_list[:max(0, int(max_triples))]
    tri_x_cb, tri_y_cb = [], []
    tri_x_rc, tri_y_rc = [], []
    tri_x_re, tri_y_re = [], []
    for (i, j, k) in triple_list:
        res = run_eval_with_honeypots(scenario, [i, j, k], init_rank_score_common, init_rank_score_expert)
        rc, re, cb = _combine_obj(res, cer=cer)
        tri_x_cb.append(single_cb[i] + single_cb[j] + single_cb[k])
        tri_y_cb.append(cb)
        tri_x_rc.append(single_rc[i] + single_rc[j] + single_rc[k])
        tri_y_rc.append(rc)
        tri_x_re.append(single_re[i] + single_re[j] + single_re[k])
        tri_y_re.append(re)

    def _summ(xs: List[float]) -> Tuple[float, float, float]:
        if not xs:
            return 0.0, 0.0, 0.0
        m = mean(xs)
        mn = min(xs)
        mx = max(xs)
        return m, mn, mx

    # 输出汇总
    print("[Diag] ——— 单点基线（均值/最小/最大） ———")
    m_cb, mn_cb, mx_cb = _summ(list(single_cb.values()))
    m_rc, mn_rc, mx_rc = _summ(list(single_rc.values()))
    m_re, mn_re, mx_re = _summ(list(single_re.values()))
    print(f"combo(single): mean={m_cb:.6f}, min={mn_cb:.6f}, max={mx_cb:.6f}")
    print(f"common(single): mean={m_rc:.6f}, min={mn_rc:.6f}, max={mx_rc:.6f}")
    print(f"expert(single): mean={m_re:.6f}, min={mn_re:.6f}, max={mx_re:.6f}")

    print("[Diag] ——— 成对可加性（R², Δ2 统计） ———")
    print(f"R2(combo, pairs):  {_r2_identity(pair_x_cb, pair_y_cb):.6f}")
    print(f"R2(common,pairs): {_r2_identity(pair_x_rc, pair_y_rc):.6f}")
    print(f"R2(expert,pairs): {_r2_identity(pair_x_re, pair_y_re):.6f}")
    if d2_cb:
        print(f"Δ2(combo):  mean={mean(d2_cb):.6e}, min={min(d2_cb):.6e}, max={max(d2_cb):.6e}")
    if d2_rc:
        print(f"Δ2(common): mean={mean(d2_rc):.6e}, min={min(d2_rc):.6e}, max={max(d2_rc):.6e}")
    if d2_re:
        print(f"Δ2(expert): mean={mean(d2_re):.6e}, min={min(d2_re):.6e}, max={max(d2_re):.6e}")

    # 线性拟合（y ≈ a x + b）与比例分布
    if pair_x_cb:
        a,b,r2,c = _ols_fit(pair_x_cb, pair_y_cb)
        print(f"[Linear Fit|pairs|combo] a={a:.4f}, b={b:.4f}, R2={r2:.4f}, corr={c if c==c else float('nan'):.4f}")
        ratio_stats = _describe_ratio(pair_y_cb, pair_x_cb)
        if ratio_stats.get("count", 0) > 0:
            print("[Ratio y/x|pairs|combo]",
                  f"n={ratio_stats['count']}, mean={ratio_stats['mean']:.4f}, std={ratio_stats['std']:.4f},",
                  f"min={ratio_stats['min']:.4f}, p05={ratio_stats['p05']:.4f}, med={ratio_stats['p50']:.4f},",
                  f"p95={ratio_stats['p95']:.4f}, max={ratio_stats['max']:.4f}")
    if pair_x_rc:
        a,b,r2,c = _ols_fit(pair_x_rc, pair_y_rc)
        print(f"[Linear Fit|pairs|common] a={a:.4f}, b={b:.4f}, R2={r2:.4f}, corr={c if c==c else float('nan'):.4f}")
    if pair_x_re:
        a,b,r2,c = _ols_fit(pair_x_re, pair_y_re)
        print(f"[Linear Fit|pairs|expert] a={a:.4f}, b={b:.4f}, R2={r2:.4f}, corr={c if c==c else float('nan'):.4f}")

    if tri_x_cb:
        print("[Diag] ——— 三元可加性（R²） ———")
        print(f"R2(combo, triples):  {_r2_identity(tri_x_cb, tri_y_cb):.6f}")
        print(f"R2(common,triples): {_r2_identity(tri_x_rc, tri_y_rc):.6f}")
        print(f"R2(expert,triples): {_r2_identity(tri_x_re, tri_y_re):.6f}")
        a,b,r2,c = _ols_fit(tri_x_cb, tri_y_cb)
        print(f"[Linear Fit|triples|combo] a={a:.4f}, b={b:.4f}, R2={r2:.4f}, corr={c if c==c else float('nan'):.4f}")

    # 简单判定：是否“接近可加/线性”
    verdict = "nonlinear"
    # 用 pairs 的拟合作为主判据
    a_cb, b_cb, r2_cb, _ = _ols_fit(pair_x_cb, pair_y_cb) if pair_x_cb else (0.0,0.0,0.0,0.0)
    if pair_x_cb:
        ratio_stats = _describe_ratio(pair_y_cb, pair_x_cb)
        d2_mean = mean(d2_cb) if d2_cb else 0.0
        ratio_std = ratio_stats.get("std", 0.0) or 0.0
        # 线性阈值：高R²、斜率≈1、截距≈0、Δ2均值≈0、比例方差小
        if (r2_cb >= 0.90) and (abs(a_cb - 1.0) <= 0.10) and (abs(b_cb) <= 0.02) and (abs(d2_mean) <= 0.01) and (ratio_std <= 0.10):
            verdict = "additive/linear-like"
    print(f"[Verdict] pairs-based classification: {verdict}")


def _test_prefix_accumulation(
    scenario: str,
    candidates: List[int],
    init_rank_score_common,
    init_rank_score_expert,
    *,
    K: Optional[int] = None,
    cer: float = 0.5,
) -> None:
    cands = [int(x) for x in (candidates or [])]
    if not cands:
        print("[Diag] 前缀体检：候选为空，跳过。")
        return

    if K is None:
        K = len(cands)
    K = max(1, min(len(cands), int(K)))
    subset = cands[:K]

    print("\n[Diag] ——— 前缀叠加检查（依次加入前 K 个候选） ———")
    singles_combo: List[float] = []
    for nid in subset:
        res = run_eval_with_honeypots(scenario, [nid], init_rank_score_common, init_rank_score_expert)
        _, _, combo = _combine_obj(res, cer=cer)
        singles_combo.append(combo)

    total_single = 0.0
    prev_combo = 0.0
    header = f"{'k':>3} | {'combo':>10} | {'Σ single':>10} | {'ratio':>7} | {'Δ combo':>9}"
    print(header)
    print("-" * len(header))
    for idx, nid in enumerate(subset, start=1):
        prefix = subset[:idx]
        res = run_eval_with_honeypots(scenario, prefix, init_rank_score_common, init_rank_score_expert)
        _, _, combo = _combine_obj(res, cer=cer)
        total_single += singles_combo[idx - 1]
        delta = combo - prev_combo if idx > 1 else combo
        ratio_str = "   nan"
        if total_single > 1e-12:
            ratio_str = f"{combo / total_single:7.3f}"
        print(
            f"{idx:3d} | {combo:10.6f} | {total_single:10.6f} | {ratio_str} | {delta:9.6f}"
        )
        prev_combo = combo


if __name__ == "__main__":
    main()
