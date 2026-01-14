from collections import deque

# ---------- 工具，兼容 dict / 对象 ----------
def _get(node, name, default=None):
    if isinstance(node, dict):
        return node.get(name, default)
    return getattr(node, name, default)

def _set(node, name, value):
    if isinstance(node, dict):
        node[name] = value
    else:
        setattr(node, name, value)

def _as_list(x):
    if x is None:
        return []
    if isinstance(x, (list, tuple, set)):
        return list(x)
    return [x]

def _to_int_maybe(x):
    try:
        return int(x)
    except Exception:
        return None

def _neighbor_ids(node):
    ps = _as_list(_get(node, "parents", []))
    cs = _as_list(_get(node, "children", []))
    out = []
    for v in ps + cs:
        vi = _to_int_maybe(v)
        if vi is not None:
            out.append(vi)
    return out

def _get_by_id(total_nodes, nid_int):
    if nid_int in total_nodes:
        return total_nodes[nid_int]
    s = str(nid_int)
    if s in total_nodes:
        return total_nodes[s]
    return None

def _auto_collect_honeypots_by_description(total_nodes):
    """凡 description（或别名）包含 'midian' 的节点视作蜜罐"""
    hp = set()
    for nid, node in total_nodes.items():
        nid_int = _to_int_maybe(nid)
        if nid_int is None:
            continue
        desc = None
        if isinstance(node, dict):
            desc = node.get("description") or node.get("desc") or node.get("label") or node.get("name")
        else:
            desc = getattr(node, "description", None) or getattr(node, "desc", None) \
                   or getattr(node, "label", None) or getattr(node, "name", None)
        if isinstance(desc, str) and ("midian" in desc.lower()):
            hp.add(nid_int)
    return hp


def incremental_pagerank_update(
    total_nodes,
    alpha=0.85,
    epsilon=1e-6,
    src_attr="init_rank",            # 原始全图稳态（基线）
    sub_attr="subgraph_pagerank",    # 子图PR（如果未显式覆盖，就用这个字段）
    out_attr="updated_rank",         # 输出字段
    honeypot_ids=None,               # 蜜罐节点ID集合（int）
    trap_retain=0.90,                # 蜜罐每次保留残差比例
    normal_retain=0.9,              # 非蜜罐每次保留比例
    honeypot_push_scale=0.3,         # 蜜罐对外推送比例（<1 减少外泄）
    anchor_mode="off",               # 归一策略: "off" | "min" | "blend"
    anchor_blend=0.7,                # anchor_mode="blend" 的权重
    subgraph_overrides=None,         # <<< 新增：子图PR覆盖映射 {int node_id: float pr}
    debug=False,                     # 调试打印
    honeypot_escape=0.0,             # 蜜罐逃逸强度（0-1，越大越易跳出）
):
    """
    push-based 残差传播（含“蜜罐陷阱 + 锚定归一”），并支持显式子图PR覆盖。
    """
    # 0) 蜜罐识别
    if honeypot_ids is None:
        honeypot_ids = _auto_collect_honeypots_by_description(total_nodes)
    else:
        honeypot_ids = set(int(x) for x in honeypot_ids)

    # 1) 残差初始化：sub 优先用 subgraph_overrides，其次 sub_attr，默认回退 base
    hp_dbg = []  # 调试：记录蜜罐的 (id, base, sub, delta)
    for nid, node in total_nodes.items():
        nid_int = _to_int_maybe(nid)
        base = float(_get(node, src_attr, 0.0) or 0.0)

        sub = None
        if subgraph_overrides and nid_int is not None and nid_int in subgraph_overrides:
            sub = float(subgraph_overrides[nid_int])
        else:
            s = _get(node, sub_attr, None)
            sub = float(s if s is not None else base)

        _set(node, out_attr, base)
        _set(node, "r", float(sub - base))

        if debug and nid_int is not None and nid_int in honeypot_ids:
            hp_dbg.append((nid_int, base, sub, sub - base))

    if debug and hp_dbg:
        changed = sum(1 for _, b, s, d in hp_dbg if abs(d) >= epsilon)
        print(f"[DEBUG] 蜜罐节点数: {len(hp_dbg)}, 其中残差非零: {changed}")
        # 如需更多细节，可打开下面这行：
        # for rec in hp_dbg: print("  HP init:", rec)

    # 2) 队列：残差超过阈值
    queue = deque([n for n in total_nodes.values() if abs(float(_get(n, "r", 0.0))) >= epsilon])

    escape_ratio = max(0.0, min(float(honeypot_escape or 0.0), 1.0))

    # 3) 残差推送（带陷阱）
    while queue:
        node = queue.popleft()
        res = float(_get(node, "r", 0.0))
        _set(node, "r", 0.0)

        # 判定是否蜜罐
        nid_int = _to_int_maybe(_get(node, "id", None))
        is_hp = False
        if nid_int is not None and (nid_int in honeypot_ids):
            is_hp = True
        else:
            desc = None
            if isinstance(node, dict):
                desc = node.get("description") or node.get("desc") or node.get("label") or node.get("name")
            else:
                desc = getattr(node, "description", None) or getattr(node, "desc", None) \
                       or getattr(node, "label", None) or getattr(node, "name", None)
            if isinstance(desc, str) and ("midian" in desc.lower()):
                is_hp = True

        if is_hp:
            hp_escape = escape_ratio
            retain_ratio = float(trap_retain) * (1.0 - hp_escape)
            retain_ratio = max(0.0, min(retain_ratio, 1.0))
        else:
            hp_escape = 0.0
            retain_ratio = float(normal_retain)
        push_ratio   = max(0.0, 1.0 - retain_ratio)

        # 留存进 out_attr
        cur_out = float(_get(node, out_attr, 0.0))
        _set(node, out_attr, cur_out + retain_ratio * res)

        # 邻居扩散
        neighbors = _neighbor_ids(node)
        if neighbors:
            effective_push = push_ratio * alpha
            if is_hp:
                base_scale = float(honeypot_push_scale)
                scaled = base_scale + (1.0 - base_scale) * hp_escape
                effective_push *= max(0.0, min(scaled, 1.0))
            effective_push = min(effective_push, 1.0)
            share = (effective_push * res) / len(neighbors) if len(neighbors) > 0 else 0.0

            for nb_id in neighbors:
                nb = _get_by_id(total_nodes, nb_id)
                if nb is None:
                    continue
                old_r = float(_get(nb, "r", 0.0))
                new_r = old_r + share
                _set(nb, "r", new_r)
                if abs(old_r) < epsilon and abs(new_r) >= epsilon:
                    queue.append(nb)

    # 4) 归一化 + 锚定
    if anchor_mode not in {"off", "min", "blend"}:
        anchor_mode = "min"

    s = sum(float(_get(n, out_attr, 0.0)) for n in total_nodes.values())
    if s <= 0:
        for n in total_nodes.values():
            _set(n, out_attr, 0.0)
        return total_nodes

    # 先全局归一
    for n in total_nodes.values():
        _set(n, out_attr, float(_get(n, out_attr)) / s)

    if anchor_mode != "off" and honeypot_ids:
        # 准备子图参考
        sub_map = {}
        for nid, node in total_nodes.items():
            nid_int = _to_int_maybe(nid)
            if nid_int is None:
                continue
            if subgraph_overrides and nid_int in subgraph_overrides:
                val = subgraph_overrides[nid_int]
            else:
                val = _get(node, sub_attr, None)
            if val is None:
                val = _get(node, out_attr, 0.0)
            try:
                sub_map[nid_int] = float(val)
            except Exception:
                sub_map[nid_int] = 0.0

        # 先调整蜜罐值并累计
        Hsum_target = 0.0
        for nid, node in total_nodes.items():
            nid_int = _to_int_maybe(nid)
            if nid_int is None or nid_int not in honeypot_ids:
                continue
            cur = float(_get(node, out_attr, 0.0))
            sub = float(sub_map.get(nid_int, cur))
            if anchor_mode == "min":
                adj = max(cur, sub)  # 不低于子图值
            else:
                adj = (1 - float(anchor_blend)) * cur + float(anchor_blend) * sub
            _set(node, out_attr, adj)
            Hsum_target += adj

        # 非蜜罐按比例缩放回总和=1
        nonH_sum = 0.0
        for nid, node in total_nodes.items():
            nid_int = _to_int_maybe(nid)
            if nid_int is None or (nid_int in honeypot_ids):
                continue
            nonH_sum += float(_get(node, out_attr, 0.0))

        remain = max(1.0 - Hsum_target, 0.0)
        scale = (remain / nonH_sum) if nonH_sum > 0 else 0.0
        for nid, node in total_nodes.items():
            nid_int = _to_int_maybe(nid)
            if nid_int is None or (nid_int in honeypot_ids):
                continue
            _set(node, out_attr, float(_get(node, out_attr, 0.0)) * scale)

        # 再微归一一次
        s2 = sum(float(_get(n, out_attr, 0.0)) for n in total_nodes.values())
        if s2 > 0:
            for n in total_nodes.values():
                _set(n, out_attr, float(_get(n, out_attr, 0.0)) / s2)

    else:
        # 常规再归一一次（数值稳健）
        s2 = sum(float(_get(n, out_attr, 0.0)) for n in total_nodes.values())
        if s2 > 0:
            for n in total_nodes.values():
                _set(n, out_attr, float(_get(n, out_attr, 0.0)) / s2)

    if debug:
        # 打印蜜罐最终值，确认“明显变大”
        vals = []
        for nid in honeypot_ids:
            node = _get_by_id(total_nodes, nid)
            if node is not None:
                vals.append((nid, float(_get(node, out_attr, 0.0))))
        vals.sort(key=lambda x: -x[1])
        print("[DEBUG] 蜜罐最终 updated_rank（Top 10）:")
        for nid, v in vals[:10]:
            print(f"  HP {nid}: {v:.6e}")

    return total_nodes


from collections import deque

def incremental_pagerank_update_added(
    total_nodes,
    # —— 基础 PR 传播参数 ——
    alpha=0.85,
    epsilon=1e-6,
    src_attr="updated_rank_common",          # 基线(上一轮全图稳态)，也可用 init_rank_* 等
    sub_attr="subgraph_pagerank_added_common",  # 新增节点子图PR所在字段（找不到会回退到 base）
    out_attr="updated_rank_common_post_add", # 输出字段
    # —— 新增节点识别 ——
    new_id_min=20000,
    new_id_max=100000,
    # —— 新增节点专属“陷阱/外泄/增益/锚定”——
    newnode_retain=0.85,          # 新增节点每次保留残差比例（越大，自己涨得越明显）
    newnode_push_scale=0.7,       # 新增节点对外推送比例缩放（<1 减少外泄）
    gain_boost=1.2,               # 在计算残差前对子图值放大系数（>=1 可确保“更大”）
    anchor_new_mode="min",        # "off" | "min" | "blend"；针对“新增节点”的锚定方式
    anchor_new_blend=0.5,         # blend 权重
    # —— 其他节点（非新增/非蜜罐）传播参数（可沿用你原函数的默认）——
    normal_retain=0.50,
    honeypot_ids=None,
    trap_retain=0.90,
    honeypot_push_scale=0.3,
    # —— 调试 ——
    debug=False,
    honeypot_escape=0.0,
):
    """
    只让“新增节点([new_id_min, new_id_max])”起火并向外 push 的增量更新。
    - 对新增节点提供独立的 retain/push_scale/anchor/gain_boost 控制；
    - 非新增节点不直接起火（残差=0），只承接传播；
    - 与蜜罐逻辑兼容（如果图中同时存在蜜罐）。
    """
    if honeypot_ids is None:
        try:
            hp = _auto_collect_honeypots_by_description(total_nodes)
        except Exception:
            hp = set()
        honeypot_ids = hp
    else:
        honeypot_ids = set(int(x) for x in honeypot_ids)

    def _nid_int(nid):
        try:
            return int(nid)
        except Exception:
            return None

    def _is_new(nid_int):
        return nid_int is not None and new_id_min <= nid_int <= new_id_max

    # ========== 1) 初始化：仅“新增节点”注入残差 ==========
    new_ids = []
    for nid, node in total_nodes.items():
        nid_int = _nid_int(nid)
        base = float(_get(node, src_attr, 0.0) or 0.0)

        # 只对新增节点设置 sub；非新增节点 sub=base → r=0
        if _is_new(nid_int):
            raw_sub = _get(node, sub_attr, base)
            sub = float(raw_sub if raw_sub is not None else base)
            # 放大：保证“新增节点最终更大”的最简单有效手段
            sub = base + gain_boost * (sub - base)
            _set(node, "r", float(sub - base))
            new_ids.append(nid_int)
        else:
            _set(node, "r", 0.0)

        _set(node, out_attr, base)

    if debug:
        print(f"[NEW-PUSH] 新增节点数={len(new_ids)} | gain_boost={gain_boost} | "
              f"retain(new)={newnode_retain}, push_scale(new)={newnode_push_scale}")

    # ========== 2) 残差队列：只把新增节点入队 ==========
    q = deque()
    for nid in new_ids:
        node = _get_by_id(total_nodes, nid)
        if node is not None and abs(float(_get(node, "r", 0.0))) >= epsilon:
            q.append(node)

    escape_ratio = max(0.0, min(float(honeypot_escape or 0.0), 1.0))

    # ========== 3) 传播环节：对“新增节点”使用独立留存/外泄策略 ==========
    while q:
        node = q.popleft()
        res = float(_get(node, "r", 0.0))
        _set(node, "r", 0.0)

        nid_int = _nid_int(_get(node, "id", None))
        # 三类：新增节点 / 蜜罐 / 普通
        if _is_new(nid_int):
            retain_ratio = float(newnode_retain)
            push_scale   = float(newnode_push_scale)
        else:
            # 判定是否蜜罐（沿用你原有的两种识别方式）
            is_hp = False
            if nid_int is not None and (nid_int in honeypot_ids):
                is_hp = True
            else:
                desc = None
                if isinstance(node, dict):
                    desc = node.get("description") or node.get("desc") or node.get("label") or node.get("name")
                else:
                    desc = getattr(node, "description", None) or getattr(node, "desc", None) \
                           or getattr(node, "label", None) or getattr(node, "name", None)
                if isinstance(desc, str) and ("midian" in desc.lower()):
                    is_hp = True

            if is_hp:
                retain_ratio = float(trap_retain) * (1.0 - escape_ratio)
                retain_ratio = max(0.0, min(retain_ratio, 1.0))
                base_scale = float(honeypot_push_scale)
                push_scale = base_scale + (1.0 - base_scale) * escape_ratio
                push_scale = max(0.0, min(push_scale, 1.0))
            else:
                retain_ratio = float(normal_retain)
                push_scale = 1.0

        push_ratio = 1.0 - retain_ratio

        # 留存
        cur_out = float(_get(node, out_attr, 0.0))
        _set(node, out_attr, cur_out + retain_ratio * res)

        # 向邻居扩散
        nbs = _neighbor_ids(node)
        if nbs:
            eff_push = push_ratio * alpha * push_scale
            share = (eff_push * res) / len(nbs) if len(nbs) > 0 else 0.0
            for nb_id in nbs:
                nb = _get_by_id(total_nodes, nb_id)
                if nb is None:
                    continue
                old_r = float(_get(nb, "r", 0.0))
                new_r = old_r + share
                _set(nb, "r", new_r)
                if abs(old_r) < epsilon and abs(new_r) >= epsilon:
                    q.append(nb)

    # ========== 4) 归一化 ==========
    s = sum(float(_get(n, out_attr, 0.0)) for n in total_nodes.values())
    if s <= 0:
        for n in total_nodes.values():
            _set(n, out_attr, 0.0)
        return total_nodes
    for n in total_nodes.values():
        _set(n, out_attr, float(_get(n, out_attr, 0.0)) / s)

    # ========== 5) 针对“新增节点”的锚定（可选） ==========
    if anchor_new_mode not in {"off", "min", "blend"}:
        anchor_new_mode = "min"

    if anchor_new_mode != "off":
        # 准备新增节点的子图参考（已含 gain_boost 的 sub）
        sub_map = {}
        for nid, node in total_nodes.items():
            nid_int = _nid_int(nid)
            if not _is_new(nid_int):
                continue
            base = float(_get(node, src_attr, 0.0) or 0.0)
            raw_sub = _get(node, sub_attr, base)
            sub = float(raw_sub if raw_sub is not None else base)
            sub = base + gain_boost * (sub - base)
            sub_map[nid_int] = sub

        # 先把新增节点按锚定策略抬到目标值
        new_sum_target = 0.0
        for nid in list(sub_map.keys()):
            node = _get_by_id(total_nodes, nid)
            if node is None:
                continue
            cur = float(_get(node, out_attr, 0.0))
            sub = float(sub_map[nid])
            if anchor_new_mode == "min":
                adj = max(cur, sub)          # 至少不低于子图参考
            else:
                adj = (1 - float(anchor_new_blend)) * cur + float(anchor_new_blend) * sub
            _set(node, out_attr, adj)
            new_sum_target += adj

        # 非新增节点按比例缩回以保持总和=1
        non_new_sum = 0.0
        for nid, node in total_nodes.items():
            nid_int = _nid_int(nid)
            if _is_new(nid_int):
                continue
            non_new_sum += float(_get(node, out_attr, 0.0))

        remain = max(1.0 - new_sum_target, 0.0)
        scale = (remain / non_new_sum) if non_new_sum > 0 else 0.0
        for nid, node in total_nodes.items():
            nid_int = _nid_int(nid)
            if _is_new(nid_int):
                continue
            _set(node, out_attr, float(_get(node, out_attr, 0.0)) * scale)

        # 再归一一次
        s2 = sum(float(_get(n, out_attr, 0.0)) for n in total_nodes.values())
        if s2 > 0:
            for n in total_nodes.values():
                _set(n, out_attr, float(_get(n, out_attr, 0.0)) / s2)

    if debug and new_ids:
        vals = []
        for nid in new_ids:
            node = _get_by_id(total_nodes, nid)
            if node is not None:
                vals.append((nid, float(_get(node, out_attr, 0.0))))
        vals.sort(key=lambda x: -x[1])
        print("[NEW-PUSH] 新增节点最终值（Top 10）:")
        for nid, v in vals[:10]:
            print(f"  NEW {nid}: {v:.6e}")

    return total_nodes
