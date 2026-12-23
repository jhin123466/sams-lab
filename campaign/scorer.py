"""scorer.py — 预测器插件层。**换模型只改这里，不动流水线。**

约定输出列（下游 `score.py` 只认这些 + error）：

    smiles, HOMO_eV, SA, MW, f_sym, sim_max, error
    + 偶极二选一：dipole_raw_D（ETKDG 几何）或 dipole_xtb_D（xTB 几何）

**两种偶极不能混用**：`score.py` 按 `goal["dipole_source"]` 选列，并在各自管线里做标定
（xtb: ×1.0；etkdg: ×0.54+2.01）。同一套化学，两条管线差 0.5–1.9 D（实测）。

后端：

| backend | 在哪跑 | 偶极几何 | 组成 | 速度 |
|---|---|---|---|---|
| `ft`     | liu 4090 | ETKDG | FT-TM + MACE + SA（现状，默认） | 0.6 s/个 + 往返 |
| `local`  | **本机 GPU** | **xTB** | tm-homo(FT head) + MACE-MDP s2(cuda, 旧 ft821 可回退) + sa-score | ~3.6 s/个 |
| `auto`   | 先 local，失败退回 ft | — | — | — |

`local` 与 `ft` 权重相同、只差 rdkit/torch 版本，HOMO 差约 0.002 eV（历史实测）。
**fitness 与 11 个因子都不在这里算**——那是 `score.py` 的事，换模型不影响。

加新模型（比如高精度版）：写一个 `_backend_<name>(smiles_list)` 返回上面的列即可，
然后在 `BACKENDS` 里注册，`campaign.py --scorer <name>` 就能用。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKILLS = HERE.parent / "skills"

# 本机有可用 CUDA 就让 MACE 走 GPU（dipole skill 在 import 时读这个变量）
try:
    import torch

    if torch.cuda.is_available():
        os.environ.setdefault("PEROV_MACE_DEVICE", "cuda")
except Exception:                                     # noqa: BLE001
    pass

COLS = ("smiles", "HOMO_eV", "dipole_xtb_D", "dipole_vec_D", "axial_cos", "SA", "MW", "logP",
        "sim_max", "error")


def _model_tag() -> str:
    """读取当前 dipole skill 的模型短标签（如 mdp821 / ft821），用于缓存分桶。"""
    try:
        _use("dipole")
        from dipole import model_tag
        return model_tag()
    except Exception:                                 # noqa: BLE001
        return "ft821"


def _use(mod: str) -> None:
    p = str(SKILLS / mod)
    if p not in sys.path:
        sys.path.insert(0, p)


def _blank(smi: str, err: str = "") -> dict:
    return {"smiles": smi, "HOMO_eV": "", "dipole_xtb_D": "", "dipole_vec_D": "", "axial_cos": "",
            "SA": "", "MW": "", "logP": "", "sim_max": "", "error": err}


# ------------------------------------------------------------------ 后端

def _backend_ft(smiles_list, tag: str = "job", ft_head: str | None = None, **kw) -> list:
    """可选远端打分后端（需自行配置远端执行器；单机/开源部署默认使用 local）。"""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    try:
        from liu_exec import ALL_WHAT, DEFAULT_FT_HEAD, score as liu_score
    except ImportError as exc:
        raise RuntimeError("未配置远端打分后端（liu_exec 不存在），请使用 backend='local'。") from exc

    head = DEFAULT_FT_HEAD if ft_head is None else ft_head
    rows = liu_score(list(smiles_list), what=ALL_WHAT, tag=tag, ft_head=head)
    for r in rows:
        for k in ("HOMO_eV", "dipole_raw_D", "SA", "MW", "f_sym", "sim_max"):
            r.setdefault(k, "")
        r.setdefault("error", "")
    return rows


def _local_fsym(smi: str):
    """咔唑 3,6 对称：两个同样的环取代基 -> 1.02，否则 1.0。"""
    _use("split-core")
    from split_core import split

    parts, _ = split(smi)
    if not parts or parts.get("core") != "carbazole":
        return 1.0
    raw = parts.get("ring_subs") or {}
    if isinstance(raw, dict):
        raw = [raw]
    markers = []
    for block in raw:
        if isinstance(block, dict):
            for mk in block.values():
                markers += mk if isinstance(mk, list) else [mk]
        else:
            markers.append(block)
    if not markers:                                   # 裸杼唑：对称
        return 1.02
    if len(markers) == 2 and markers[0] == markers[1]:
        return 1.02
    return 1.0


def _backend_local(smiles_list, seed: int = 42, geo=None, xtb_workers: int = 6, **kw) -> list:
    """本机：GFN2-xTB 唯一几何（6 线程并行）-> tm-homo + MACE-MDP 矢量头（批量 GPU/CPU）+ sa + logP + 269 相似度。"""
    from concurrent.futures import ThreadPoolExecutor

    _use("conformer3d")
    _use("dipole")
    _use("mol-logp")
    _use("sa-score")
    _use("tm-homo")
    import xtb_cache
    from conformer3d import compute_axial_cos
    from dipole import dipole_batch
    from mol_logp import logp as calc_logp
    from sa_score import sa
    from tm_homo import homo
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    import numpy as np

    geo_map: dict = {}
    dip_map: dict = {}
    geo_err: dict = {}
    if isinstance(geo, dict):
        geo_map.update(geo)
    need_geo = [s for s in smiles_list if s not in geo_map]
    if need_geo:
        nw = max(1, min(int(xtb_workers), len(need_geo)))
        if nw == 1:
            for s in need_geo:
                m, dinfo, w = xtb_cache.geom_and_dipole(s, seed=seed, need_dipole=False)
                if m is not None:
                    geo_map[s] = m
                    if dinfo is not None:
                        dip_map[s] = dinfo
                else:
                    geo_err[s] = w
        else:
            def _one_geo(s: str):
                return s, xtb_cache.geom_and_dipole(s, seed=seed, need_dipole=False)

            with ThreadPoolExecutor(max_workers=nw) as ex:
                for s, (m, dinfo, w) in ex.map(_one_geo, need_geo):
                    if m is not None:
                        geo_map[s] = m
                        if dinfo is not None:
                            dip_map[s] = dinfo
                    else:
                        geo_err[s] = w

    # 批量计算全部有效构象的 3D 偶极矢量（单次前向，GPU 下显著提速）
    dip_pred_map: dict = {}
    batch_smis = [s for s in smiles_list if s in geo_map]
    if batch_smis:
        batch_items = [
            (s, ([a.GetSymbol() for a in geo_map[s].GetAtoms()],
                 np.asarray(geo_map[s].GetConformer().GetPositions())))
            for s in batch_smis
        ]
        for s, (dres, dwhy) in zip(batch_smis, dipole_batch(batch_items, seed=seed)):
            dip_pred_map[s] = (dres, dwhy)

    out = []
    for smi in smiles_list:
        rec = _blank(smi)
        try:
            h, why = homo(smi)
            if h is None:
                rec["error"] = f"TM: {why}"
                out.append(rec)
                continue
            rec["HOMO_eV"] = round(float(h), 4)

            mol = geo_map.get(smi)
            if mol is None:
                rec["error"] = f"GEOM: {geo_err.get(smi) or 'NO_CONFORMER'}"
                out.append(rec)
                continue
            dres, why = dip_pred_map.get(smi, (None, "INFERENCE_FAILED"))
            if dres is not None:
                rec["dipole_xtb_D"] = round(float(dres["dipole_D"]), 4)
                if dres.get("vec_D") is not None:
                    rec["dipole_vec_D"] = dres["vec_D"]
            else:
                rec["error"] = f"DIPOLE: {why}"
            dinfo = dip_map.get(smi)
            if dinfo and dinfo.get("axial_cos") is not None:
                rec["axial_cos"] = round(float(dinfo["axial_cos"]), 4)
            elif dres is not None and dres.get("vec_D") is not None:
                try:
                    acos = compute_axial_cos(mol, dres["vec_D"])
                    if acos is not None:
                        rec["axial_cos"] = round(float(acos), 4)
                except Exception:                     # noqa: BLE001
                    pass

            heavy = Chem.RemoveHs(mol)
            sa_v, sa_why = sa(smi)
            rec["SA"] = round(float(sa_v), 3) if sa_v is not None else ""
            if sa_v is None:
                rec["error"] = (rec["error"] + f";SA: {sa_why}").strip(";")
            rec["MW"] = round(float(Descriptors.MolWt(heavy)), 2)
            lp, _ = calc_logp(smi)
            rec["logP"] = lp if lp is not None else ""
            try:
                import ref_kb
                nk = ref_kb.nearest(smi)
                rec["sim_max"] = nk["sim_max"] if nk.get("sim_max") is not None else ""
                rec["nearest_known"] = nk.get("nearest_known", "")
            except Exception:                         # noqa: BLE001
                rec["sim_max"] = ""
                rec["nearest_known"] = ""
        except Exception as exc:                     # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:100]}"
        out.append(rec)
    return out


def _backend_auto(smiles_list, **kw):
    try:
        rows = _backend_local(smiles_list, **kw)
        if any(r.get("HOMO_eV") for r in rows):
            return rows
    except Exception as exc:                         # noqa: BLE001
        print(f"[scorer] local 失败，退回 ft: {exc}", file=sys.stderr)
    return _backend_ft(smiles_list, **kw)


BACKENDS = {"ft": _backend_ft, "local": _backend_local, "auto": _backend_auto}


def score_smiles(smiles_list, backend: str = "local", use_cache: bool = True,
                 model_version: str | None = None, **kw) -> list:
    """统一入口。返回 list[dict]，失败项在 `error` 里说明原因，绝不静默丢行。"""
    import score_cache

    fn = BACKENDS.get(backend)
    if fn is None:
        raise ValueError(f"未知 backend {backend!r}，可选 {sorted(BACKENDS)}")
    if model_version is None:
        model_version = _model_tag() if backend in ("local", "auto") else "ft821"
    smis = list(dict.fromkeys(s.strip() for s in smiles_list if s and s.strip()))
    if not smis:
        return []

    hits, misses = ({}, smis) if not use_cache else score_cache.get_many(smis, backend, model_version)
    computed = fn(misses, **kw) if misses else []
    if use_cache and computed:
        score_cache.put_many(computed, backend, model_version)
    by_smi = {**hits, **{r["smiles"]: r for r in computed if r.get("smiles")}}
    rows = [by_smi.get(s, _blank(s, "MISSING")) for s in smis]
    if backend == "local":
        try:
            import ref_kb
            _use("mol-logp")
            from mol_logp import logp as _calc_lp
            backfilled = []
            for r in rows:
                if r.get("error"):
                    continue
                changed = False
                if r.get("logP") in (None, ""):
                    lp, _ = _calc_lp(r["smiles"])
                    if lp is not None:
                        r["logP"] = lp
                        changed = True
                if r.get("sim_max") in (None, ""):
                    nk = ref_kb.nearest(r["smiles"])
                    if nk.get("sim_max") is not None:
                        r["sim_max"] = nk["sim_max"]
                        r["nearest_known"] = nk.get("nearest_known", "")
                        changed = True
                if changed:
                    backfilled.append(r)
            if use_cache and backfilled:
                score_cache.put_many(backfilled, backend, model_version)
        except Exception:                             # noqa: BLE001
            pass
    for r in rows:
        for c in COLS:
            r.setdefault(c, "")
        r["backend"] = backend
    return rows


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cases = ["O=P(O)(O)CCn1c2ccccc2c2ccccc21", "O=P(O)(O)CCCCn1c2ccccc2c2ccccc21"]
    import time
    for be in ("local", "ft"):
        t0 = time.time()
        try:
            rows = score_smiles(cases, backend=be, tag="selftest")
        except Exception as exc:                     # noqa: BLE001
            print(f"{be:<6} FAIL {type(exc).__name__}: {str(exc)[:120]}")
            continue
        print(f"\n{be:<6} {time.time() - t0:.1f}s")
        for r in rows:
            print(f"  HOMO {r['HOMO_eV']!s:>9}  dipETKDG {r['dipole_raw_D']!s:>8}  "
                  f"dipXTB {r['dipole_xtb_D']!s:>8}  SA {r['SA']!s:>6}  "
                  f"f_sym {r['f_sym']!s:>5}  {r['smiles'][:34]}  {r['error']}")
