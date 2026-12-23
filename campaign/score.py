#!/usr/bin/env python3
"""score.py — 打分层：物理量在 liu，fitness 在本地。

模型只给**物理量 + 结构描述符**（HOMO / 偶极 / SA / MW / f_sym / sim_max），
所有**策略数字**（靶心、sigma、偶极带、novelty 阈值、标定）都在 `goal.json`。
所以改靶心不用重算物理量 —— 这是 agent 能跑 `RECONFIGURE` 的前提。

偶极有两条管线，**不可混用**：

| 管线 | 几何 | 来源 | MAE vs DFT | 用途 |
|---|---|---|---|---|
| `etkdg` | ETKDG+MMFF | liu（0.6 s/个） | 1.59 D | **只能粗筛**，窗宽才 1.0 D |
| `xtb` | GFN2-xTB | 本地（~7 s/个） | **0.44 D** | 决策用的唯一口径 |

同一批分子两条管线实测差 0.55–1.86 D（`smoke/probe_dipole.py`）。

    python score.py --in cand.csv --out scored_cheap.csv            # 便宜层
    python score.py --in cand.csv --xtb-dipole --top 30 --tag r3    # 给 top30 补 xTB 偶极
    python score.py --rescore scored.csv --goal goal_r3.json        # 只改 fitness，不重算

输出列：smiles, HOMO_eV, dipole_raw_D, dipole_xtb_D, dipole_D, SA, MW, f_sym, sim_max,
        f_homo, f_dip, f_sa, f_mw, f_novelty, fitness, weakest, error
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FACTORS = ("f_homo", "f_dip", "f_logp", "f_sa", "f_novelty")
NUM_COLS = ("HOMO_eV", "dipole_xtb_D", "axial_cos", "dipole_axial_D", "dipole_D",
            "SA", "MW", "logP", "sim_max", "f_homo", "f_dip", "f_logp", "f_sa",
            "f_novelty", "fitness")
CACHE = HERE / "cache" / "xtb_dipole.json"

DEFAULTS = {
    "perovskite_vbm": -5.65,        # 唯一能级入口（ADR-0001）；紧对齐窗 [VBM+0.01, VBM+0.10]
    "homo_plateau": [0.01, 0.10],
    "homo_sigma_deep": 0.08,        # 深于 VBM+0.01 存在提取势垒 -> 陡降重罚
    "homo_sigma_shallow": 0.12,     # 浅于 VBM+0.10 -> 紧凑衰减
    "homo_frame": "FT_821",
    "homo_cal_mode": "off",         # off（821 新头）| family（旧 188 头分族校准）| global
    "dipole_source": "xtb",         # 唯一几何与偶极口径（ADR-0011：GFN2-xTB + MACE-MDP 矢量偶极模长；旧 ft821 可回退）
    "dipole_window": [2.0, 4.0],    # 标量分子偶极默认窗（ADR-0009）
    "dipole_mode": "gate",          # gate: 带外 ×0.3 | hard: 带外 0 | off: 不看偶极
    "dipole_out_factor": 0.3,
    "dipole_cal": {"xtb": [1.0, 0.0]},
    "logp_window": [2.0, 4.5],      # 双边浸润性窗口（ADR-0003）
    "logp_margin": 2.0,
    "sa_easy": 2.5,
    "sa_hard": 5.0,
    "novelty_ref": 0.85,
    "novelty_floor": 0.75,
    "screen": {"min_confidence": 0.65, "keep_codes": ["OK"]},
}


# ---------------------------------------------------------------- goal

def load_goal(path=None) -> dict:
    goal = dict(DEFAULTS)
    if path and Path(path).is_file():
        with open(path, encoding="utf-8") as fh:
            goal.update({k: v for k, v in json.load(fh).items() if not k.startswith("_")})
    return goal


def save_goal(goal: dict, path) -> None:
    """agent 改完配置回落盘：diff 一眼就能看见。"""
    body = {k: v for k, v in goal.items() if not k.startswith("_")}
    Path(path).write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- factors

def _num(v, default=float("nan")):
    try:
        out = float(v)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def resolve_vbm(goal: dict) -> float:
    """统一解析钙钛矿 VBM；兼容旧配置仅含 target_homo 的情况（反推 VBM = target_homo - 0.10）。"""
    v = _num(goal.get("perovskite_vbm"))
    if math.isfinite(v):
        return v
    th = _num(goal.get("target_homo"))
    if math.isfinite(th):
        return round(th - 0.10, 4)
    return float(DEFAULTS["perovskite_vbm"])


def _asym_homo(homo: float, vbm: float, lo_off: float = 0.01, hi_off: float = 0.10,
               sig_deep: float = 0.08, sig_shallow: float = 0.12) -> float:
    """非对称能级对齐评分（ADR-0001）：[VBM+0.01, VBM+0.10] 为紧满分平台；
    深于下沿（存在空穴提取势垒）陡降重罚，浅于上沿紧凑衰减。
    """
    if not (math.isfinite(homo) and math.isfinite(vbm)):
        return 0.0
    lo = vbm + lo_off
    hi = vbm + hi_off
    if lo <= homo <= hi:
        return 1.0
    if homo < lo:
        return float(math.exp(-0.5 * ((lo - homo) / max(sig_deep, 1e-6)) ** 2))
    return float(math.exp(-0.5 * ((homo - hi) / max(sig_shallow, 1e-6)) ** 2))


def _window_ramp(x: float, lo: float, hi: float, margin: float = 2.0) -> float:
    """双边平台衰减：[lo, hi] -> 1.0，超出 margin 后归零（ADR-0003）。"""
    if not math.isfinite(x):
        return 1.0
    if lo <= x <= hi:
        return 1.0
    if margin <= 0:
        return 0.0
    dist = (lo - x) if x < lo else (x - hi)
    return max(0.0, 1.0 - dist / margin)


def _ramp(x, easy, hard):
    """x <= easy -> 1.0 ；x >= hard -> 0.0 ；中间线性。"""
    if not math.isfinite(x):
        return 0.0
    if x <= easy:
        return 1.0
    if x >= hard:
        return 0.0
    return (hard - x) / (hard - easy)


def _novelty(sim, goal):
    ref, floor = goal["novelty_ref"], goal["novelty_floor"]
    if not math.isfinite(sim) or sim <= ref:
        return 1.0
    t = (sim - ref) / (1.0 - ref)
    return floor + (1.0 - floor) * (1.0 - min(t, 1.0))


def dipole_value(row: dict, goal: dict, source: str | None = None):
    """GFN2-xTB 唯一口径：MACE-MDP 矢量偶极模长（ADR-0011，不在气相柔性链上做轴向投影）。"""
    raw = _num(row.get("dipole_xtb_D"))
    if not math.isfinite(raw):
        return float("nan")
    a, b = (goal.get("dipole_cal") or {}).get("xtb", [1.0, 0.0])
    return round(max(0.0, a * raw + b), 4)


def evaluate_status(row: dict, goal: dict) -> dict:
    """面向前端物理指标视图的透明达标状态（ADR-0008/0009：替代黑盒 fitness 小数）。"""
    vbm = resolve_vbm(goal)
    lo_off, hi_off = goal.get("homo_plateau", [0.01, 0.10])
    homo = _num(row.get("HOMO_eV"))
    if not math.isfinite(homo):
        h_st = "missing"
    elif vbm + lo_off <= homo <= vbm + hi_off:
        h_st = "pass"
    elif homo < vbm + lo_off:
        h_st = "barrier_risk"
    else:
        h_st = "too_shallow"

    dip = _num(row.get("dipole_D"))
    if not math.isfinite(dip):
        dip = _num(row.get("dipole_xtb_D"))
    d_lo, d_hi = goal.get("dipole_window", [2.0, 4.0])
    if not math.isfinite(dip):
        d_st = "missing"
    elif d_lo <= dip <= d_hi:
        d_st = "pass"
    else:
        d_st = "out_of_window"

    lp = _num(row.get("logP"))
    lp_lo, lp_hi = goal.get("logp_window", [2.0, 4.5])
    if not math.isfinite(lp):
        lp_st = "missing"
    elif lp_lo <= lp <= lp_hi:
        lp_st = "pass"
    elif lp > lp_hi:
        lp_st = "too_hydrophobic"
    else:
        lp_st = "too_hydrophilic"

    sa_v = _num(row.get("SA"))
    sa_easy = float(goal.get("sa_easy", 2.5))
    if not math.isfinite(sa_v):
        sa_st = "missing"
    elif sa_v <= sa_easy:
        sa_st = "pass"
    else:
        sa_st = "hard"

    return {
        "homo": h_st,
        "dipole": d_st,
        "logP": lp_st,
        "sa": sa_st,
        "ood": bool(row.get("homo_ood")),
        "all_pass": (h_st == "pass" and d_st == "pass" and lp_st == "pass" and sa_st == "pass"),
    }


def factors(row: dict, goal: dict, source: str | None = None,
            cal_table: dict | None = None) -> dict:
    """纯物理指标内部排序评分（ADR-0001/0002/0003/0008），已裁撤主观经验结构扣分。"""
    import homo_cal

    is_dft = str(row.get("metric_source") or "").startswith("dft_")
    homo_raw = _num(row.get("HOMO_eV")) if is_dft else _num(row.get("HOMO_raw_eV"))
    if not math.isfinite(homo_raw):
        homo_raw = _num(row.get("HOMO_eV"))
    if is_dft:
        cal_info = {"offset_eV": 0.0, "ood": False, "ood_reason": ""}
    else:
        cal_mode = goal.get("homo_cal_mode", "off")
        cal_info = homo_cal.lookup(row.get("site"), row.get("subs_named"),
                                   table=cal_table, mode=cal_mode)
    homo = homo_raw + cal_info["offset_eV"] if math.isfinite(homo_raw) else float("nan")
    if is_dft and math.isfinite(_num(row.get("dipole_D"))):
        dip = round(max(0.0, _num(row.get("dipole_D"))), 4)
    elif is_dft and math.isfinite(_num(row.get("dipole_xtb_D"))):
        dip = round(max(0.0, _num(row.get("dipole_xtb_D"))), 4)
    else:
        dip = dipole_value(row, goal)

    vbm = resolve_vbm(goal)
    lo_off, hi_off = goal.get("homo_plateau", [0.01, 0.10])
    f_homo = _asym_homo(
        homo, vbm,
        lo_off=float(lo_off), hi_off=float(hi_off),
        sig_deep=float(goal.get("homo_sigma_deep", 0.08)),
        sig_shallow=float(goal.get("homo_sigma_shallow", 0.12)),
    )

    lo, hi = goal.get("dipole_window", [2.0, 4.0])
    mode = goal.get("dipole_mode", "gate")
    if mode == "off":
        f_dip = 1.0
    elif math.isfinite(dip) and lo <= dip <= hi:
        f_dip = 1.0
    else:
        f_dip = 0.0 if mode == "hard" else float(goal.get("dipole_out_factor", 0.3))

    lp = _num(row.get("logP"))
    if not math.isfinite(lp) and row.get("smiles"):
        try:
            p = str(HERE.parent / "skills" / "mol-logp")
            if p not in sys.path:
                sys.path.insert(0, p)
            from mol_logp import logp as _calc_lp
            lp_v, _ = _calc_lp(row["smiles"])
            if lp_v is not None:
                lp = float(lp_v)
        except Exception:                             # noqa: BLE001
            pass
    lp_lo, lp_hi = goal.get("logp_window", [2.0, 4.5])
    f_logp = _window_ramp(lp, float(lp_lo), float(lp_hi), float(goal.get("logp_margin", 2.0)))

    f_sa = _ramp(_num(row.get("SA")), goal["sa_easy"], goal["sa_hard"])
    f_nov = _novelty(_num(row.get("sim_max")), goal)

    f = {"f_homo": f_homo, "f_dip": f_dip, "f_logp": f_logp, "f_sa": f_sa, "f_novelty": f_nov}
    # HOMO 先中再谈其他（分层排序）：
    #   Tier 1: HOMO 命中 [VBM+0.01, VBM+0.10] (f_homo == 1.0) -> fitness ∈ [0.50, 1.00]，按其余指标排序
    #   Tier 2: HOMO 未命中 -> fitness ∈ [0.00, 0.49)，严格排在所有命中分子之后，优先按接近 HOMO 排序
    # 防止单项归零（如 logP 略超窗）将整个 Tier 1 连乘塌缩成 0.50 并列：保留加权梯度 + 软底乘性惩罚
    sub_avg = 0.30 * f_dip + 0.30 * f_logp + 0.30 * f_sa + 0.10 * f_nov
    sub_prod = (0.25 + 0.75 * f_dip) * (0.25 + 0.75 * f_logp) * (0.25 + 0.75 * f_sa) * (0.50 + 0.50 * f_nov)
    secondary = 0.50 * sub_avg + 0.50 * sub_prod
    if mode == "hard" and f_dip == 0.0:
        fitness = 0.0
    elif f_homo >= 1.0 - 1e-9:
        fitness = 0.50 + 0.50 * secondary
    else:
        fitness = 0.49 * (f_homo ** 1.5) * (0.25 + 0.75 * secondary)
    if not math.isfinite(dip):
        weakest = "dipole_missing"
    else:
        weakest = min(f, key=lambda k: f[k])

    out = {"dipole_D": dip, **f, "fitness": fitness, "weakest": weakest,
           "homo_ood": cal_info["ood"], "homo_ood_reason": cal_info["ood_reason"],
           "homo_offset_eV": cal_info["offset_eV"]}
    if math.isfinite(lp):
        out["logP"] = round(lp, 3)
    if math.isfinite(homo_raw):
        out["HOMO_raw_eV"] = homo_raw
        if cal_info["offset_eV"] != 0.0:
            out["HOMO_eV"] = round(homo, 4)
    tmp_row = {**row, **out}
    out["metric_status"] = evaluate_status(tmp_row, goal)
    return out


def compose(rows: list, goal: dict, source: str | None = None) -> list:
    """就地补 dipole_D / 五个因子 / fitness / weakest。error 行 fitness = -1。"""
    import homo_cal

    cal_tab = homo_cal.load_table()
    for r in rows:
        if r.get("error"):
            r["fitness"] = -1.0
            r["weakest"] = "error"
            continue
        r.update(factors(r, goal, source, cal_table=cal_tab))
    return rows


# ---------------------------------------------------------------- xTB 偶极

def _skills():
    for mod in ("conformer3d", "dipole"):
        p = str(HERE.parent / "skills" / mod)
        if p not in sys.path:
            sys.path.insert(0, p)


def xtb_dipole(smiles: str, seed: int = 42):
    """SMILES -> (D, reason)。xTB 几何 + 当前 dipole skill 模型（默认 MACE-MDP s2，旧 ft821 可回退），**不标定**（标定属于 ETKDG 管线）。"""
    _skills()
    from conformer3d import xtb_conformer
    from dipole import dipole
    import numpy as np

    mol, why = xtb_conformer(smiles, seed=seed)
    if mol is None:
        return None, why
    geom = ([a.GetSymbol() for a in mol.GetAtoms()],
            np.asarray(mol.GetConformer().GetPositions()))
    return dipole(smiles, geom=geom)


def _load_cache() -> dict:
    if CACHE.is_file():
        try:
            return json.loads(CACHE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def add_xtb_dipole(rows: list, top: int = 0, seed: int = 42) -> dict:
    """给行补 dipole_xtb_D。top>0 时只补当前 fitness 最高的 top 个。带磁盘缓存。"""
    cache = _load_cache()
    pool = [r for r in rows if not r.get("error") and r.get("smiles")]
    if top:
        pool = sorted(pool, key=lambda r: -_num(r.get("fitness"), -1))[:top]
    todo = [r for r in pool if not r.get("dipole_xtb_D") and r["smiles"] not in cache]
    hits = 0
    for i, r in enumerate(todo, 1):
        d, why = xtb_dipole(r["smiles"], seed=seed)
        cache[r["smiles"]] = d if d is not None else {"error": why}
        if d is not None:
            hits += 1
        print(f"  [xtb {i}/{len(todo)}] {'%.3f D' % d if d else why}  {r['smiles'][:52]}",
              file=sys.stderr, flush=True)
    if todo:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf-8")
    filled = 0
    for r in pool:
        v = cache.get(r.get("smiles"))
        if isinstance(v, (int, float)):
            r["dipole_xtb_D"] = v
            filled += 1
    return {"computed": len(todo), "ok": hits, "filled": filled}


# ---------------------------------------------------------------- health / IO

def health(rows: list, goal: dict | None = None, source: str | None = None) -> dict:
    """agent 的视野：分位数 + 归零原因。没有这张表就看不懂 fitness=0。"""
    goal = goal or DEFAULTS
    source = source or goal["dipole_source"]
    lo, hi = goal["dipole_window"]
    ok = [r for r in rows if not r.get("error")]
    out = {"n": len(rows), "n_ok": len(ok), "n_error": len(rows) - len(ok),
           "dipole_source_used": source}

    def pcts(key):
        vals = sorted(v for v in (_num(r.get(key)) for r in ok) if math.isfinite(v))
        if not vals:
            return None
        q = lambda p: vals[min(len(vals) - 1, int(round(p * (len(vals) - 1))))]
        return [round(q(0.1), 3), round(q(0.5), 3), round(q(0.9), 3)]

    out["homo_p10_p50_p90"] = pcts("HOMO_eV")
    out["dipole_p10_p50_p90"] = pcts("dipole_D")
    out["sa_p10_p50_p90"] = pcts("SA")
    out["fitness_p10_p50_p90"] = pcts("fitness")

    zero = [r for r in ok if _num(r.get("fitness"), 0.0) < 1e-9]
    reasons = {}
    for r in zero:
        reasons[r["weakest"]] = reasons.get(r["weakest"], 0) + 1
    out["fitness_zero_n"] = len(zero)
    out["fitness_zero_reasons"] = reasons

    dips = [_num(r.get("dipole_D")) for r in ok]
    out["dipole_missing_n"] = sum(1 for d in dips if not math.isfinite(d))
    out["dipole_in_band_n"] = sum(1 for d in dips if math.isfinite(d) and lo <= d <= hi)
    out["homo_ood_n"] = sum(1 for r in ok if r.get("homo_ood"))

    best = sorted(ok, key=lambda r: -_num(r.get("fitness"), -1))[:5]
    out["top5"] = [{"smiles": r.get("smiles"), "fitness": round(_num(r.get("fitness")), 4),
                    "HOMO_eV": _num(r.get("HOMO_eV")),
                    "dipole_D": round(_num(r.get("dipole_D")), 3),
                    "SA": _num(r.get("SA")), "weakest": r.get("weakest")} for r in best]
    return out


def score(smiles_list, goal: dict | None = None, tag: str = "r", what=None,
          backend: str = "local") -> list:
    """调预测器（scorer.py）拿物理量，本地算 fitness。`backend` 见 scorer.BACKENDS。"""
    import scorer

    goal = goal or dict(DEFAULTS)
    rows = scorer.score_smiles(smiles_list, backend=backend, tag=tag)
    return compose(rows, goal)


def write_csv(rows: list, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    flds = []
    for r in rows:
        for k in r:
            if k not in flds:
                flds.append(k)
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=flds)
        w.writeheader()
        w.writerows(rows)


def read_csv(path) -> list:
    rows = list(csv.DictReader(Path(path).open(newline="", encoding="utf-8-sig")))
    for r in rows:
        r.pop(None, None)          # DictWriter 的 restkey 残渣
    return rows


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="物理量在 liu，fitness 在本地")
    ap.add_argument("--in", dest="inp", type=Path, help="输入 CSV（需 smiles 列）")
    ap.add_argument("--rescore", type=Path, help="已有打分行，只重算 fitness")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--goal", type=Path, default=HERE / "goal_start.json")
    ap.add_argument("--tag", default="score")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--xtb-dipole", action="store_true", help="本地补 xTB 几何偶极（~7 s/个）")
    ap.add_argument("--top", type=int, default=0, help="配合 --xtb-dipole：只补前 N 个")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json", action="store_true", help="只打 JSON，不写 CSV")
    a = ap.parse_args()

    goal = load_goal(a.goal)
    warn = []

    if a.rescore:
        rows = read_csv(a.rescore)
        out = a.out or Path(a.rescore).with_name(Path(a.rescore).stem + "_rescored.csv")
    else:
        if not a.inp:
            ap.error("要么给 --in，要么给 --rescore")
        rows = read_csv(a.inp)
        if a.limit:
            rows = rows[: a.limit]
        smiles = [(r.get("smiles") or "").strip() for r in rows]
        by_smi = {r["smiles"]: r for r in score(smiles, goal=goal, tag=a.tag)}
        rows = [by_smi.get(s, {"smiles": s, "error": "MISSING"}) for s in smiles]
        out = a.out or Path(a.inp).with_name(f"scored_{a.tag}.csv")

    compose(rows, goal)
    if a.xtb_dipole:
        info = add_xtb_dipole(rows, top=a.top, seed=a.seed)
        warn.append(f"xTB 偶极: 新算 {info['computed']}（成功 {info['ok']}），行内可用 {info['filled']}")

    have = sum(1 for r in rows if math.isfinite(_num(r.get("dipole_xtb_D"))))
    if have == 0:
        raise SystemExit("唯一偶极口径为 GFN2-xTB，但没有任何行含 dipole_xtb_D，请加 --xtb-dipole")
    compose(rows, goal, "xtb")

    h = health(rows, goal, "xtb")
    h["goal"] = goal
    h["warnings"] = warn
    if not a.json:
        write_csv(rows, out)
        h["out"] = str(out)
    print(json.dumps(h, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
