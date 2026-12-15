#!/usr/bin/env python3
"""fragments.py — 片段名与结构的唯一对应表。

原则（硬规矩）：
1. **结构由 RDKit 决定，名字只是贴在结构上的标签。** 表里 `smiles` 是权威，
   `name` 可以随时改，改了不影响任何计算。
2. **LLM 永远不碰 SMILES。** 它只看到 `name`，也只能回 `name`；
   `resolve(name)` 在本地把名字翻回结构，翻不到就报错，不做模糊匹配。
3. 每条都能 RDKit round-trip：`canonical(smiles) == smiles`，否则标 `needs_name`。

    python fragments.py --build          # 从学习源学出 33 取代基 + 14 链，写 fragments.json
    python fragments.py --check          # 逐条 round-trip + 名字唯一性
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
SKILLS = HERE.parent / "skills"
TABLE = HERE / "fragments.json"

# 常见基团的人话缩写（只用于生成初稿，人随时可以改 name）
GROUP_CODES = {
    "F": "F", "Cl": "Cl", "Br": "Br", "I": "I",
    "C": "Me", "CC": "Et", "C(C)(C)C": "tBu", "C(F)(F)F": "CF3",
    "O": "OH", "OC": "OMe", "OCC": "OEt", "OC(F)(F)F": "OCF3",
    "C#N": "CN", "SC": "SMe", "N(C)C": "NMe2", "[N+](=O)[O-]": "NO2",
    "C(=O)O": "COOH", "S(C)(=O)=O": "SO2Me",
}
RING_CODES = {
    "c1ccccc1": "Ph", "c1cccs1": "Th", "c1ccsc1": "Th", "c1ccoc1": "Fu",
    "c1ccncc1": "Py", "c1ccnc1": "Py",
}


# 人工命名（key = canonical SMILES 的 sha1 前 8 位，见 fragments.json 的 id）。
# 只写名字不写结构：结构永远以 RDKit 从片段算出来的那个为准。
CURATED = {
    "78b06dad": "Ph(4-PO3H2)",             # 4-膦酸苯基
    "9fd66a68": "Ph(3-PO3H2)",             # 3-膦酸苯基
    "1da6298e": "Ph(4-C2-PO3H2)",          # 4-(2-膦酸乙基)苯基
    "17d8d6bb": "Ph(4-CH(PO3H2)2)",        # 双膦酸
    "8fe239d9": "Ph(3-Cz(3,6-Me2),5-PO3H2)",
    "c7e92385": "Ph(4-CN-vinyl-acid)",     # 氰基丙烯酸，无立体标记
    "32ff6125": "Ph(4-NPh2)",              # 4-二苯氨基苯基
    "7484ff54": "Cz(3-yl,9-Ph)",           # N-苯基咔唑-3-基
    "97a2ea32": "N(Tol-p)2",               # 二(4-甲苯基)氨基
    "e563244c": "Cz(3-yl,9-C4P)",          # 9-(4-膦酸丁基)咔唑-3-基
    "5e342fc4": "Cz(3-yl,6-Br,9-C4P)",
    "61efc13f": "Ph(4-Cz(9-C4P))",
    "37da1ccc": "Th(2)-5-Cz(9-C4P)",
    "641898df": "Th(2)-5-Me",              # 5-甲基噲吩-2-基
    "d178a324": "O-C2-OMe",                # 2-甲氧基乙氧基
    "d81b54be": "O-Allyl",                 # 烯丙氧基
}


def _canon(smiles: str) -> str | None:
    m = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(m, canonical=True) if m else None


def _dummy(frag: str) -> str:
    """生成器的 marker 形态（[13CH3]...）-> 标准 attachment-point 形态（*...）。"""
    for tag in ("[13CH3]", "[13CH2]", "[13CH]"):
        frag = frag.replace(tag, "*")
    return frag


def _attach_idx(mol):
    """贴点 = 唯一的 dummy 原子的邻居（不是一个 dummy 原子本身）。"""
    d = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(d) != 1 or d[0].GetDegree() != 1:
        return None
    return d[0].GetNeighbors()[0].GetIdx()


def _has(mol, smarts: str) -> bool:
    """本机 RDKit 2026.03 上 `HasSubstructMatch` 对带 dummy 的分子会返回 False，
    而 `GetSubstructMatch` 能正常匹配（实测）。统一走后者。"""
    q = Chem.MolFromSmarts(smarts)
    return bool(q is not None and mol.GetSubstructMatch(q))


def _ring_positions(mol, ring: list, attach: int) -> dict:
    """环上原子 -> 位置号（贴点位 = 1，沿环走最短步数）。"""
    nb = {}
    for i in ring:
        nb[i] = [n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors()
                 if n.GetIdx() in ring]
    pos = {attach: 1}
    frontier = [attach]
    k = 1
    while frontier:
        k += 1
        nxt = []
        for i in frontier:
            for j in nb[i]:
                if j not in pos:
                    pos[j] = k
                    nxt.append(j)
        frontier = nxt
    # 环的两侧本来同号（2 与 6 等价）；不在这里折叠，否则
    # 3,5-二甲氧就变成 3,3-，所以只返回单向编号，方向在 label 里选
    return pos


def _group_code(mol, atom_idx: int, ring: set) -> str:
    a = mol.GetAtomWithIdx(atom_idx)
    outer = [n for n in a.GetNeighbors()
             if n.GetIdx() not in ring and n.GetAtomicNum() != 0]   # dummy 不能进局部 SMILES
    if not outer:
        return GROUP_CODES.get(a.GetSymbol(), a.GetSymbol())
    keep = [atom_idx] + [n.GetIdx() for n in outer]
    try:
        sub = Chem.MolFragmentToSmiles(mol, atomsToUse=keep, rootedAtAtom=atom_idx,
                                       canonical=True)
    except Exception:                                       # noqa: BLE001
        return a.GetSymbol() + "*"
    return GROUP_CODES.get(sub, sub)


def _ring_order(mol, ring: list, attach: int) -> list:
    """沿环走一圈，返回以贴点开头的原子序列。**位置号必须来自沿环走，
    不能用 BFS 距离**——否则 3 位和 5 位会被压成同一个号（3,5-二甲氧变 3,3-）。"""
    rs = set(ring)
    nb = {i: [n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() in rs]
          for i in ring}
    order, prev, cur = [attach], None, attach
    nxt = next((j for j in nb[attach] if j != attach), None)
    if nxt is None:
        return order
    prev, cur = attach, nxt
    while cur != attach and len(order) < len(ring) + 1:
        order.append(cur)
        step = [j for j in nb[cur] if j != prev]
        if not step:
            break
        prev, cur = cur, step[0]
    return order


def _hetero_pos(mol, ring: list, attach: int, hetero: int) -> int:
    """杂环上「贴在杂原子第几位」：如噻吩 2-位 / 3-位。"""
    order = _ring_order(mol, ring, attach)
    if hetero not in order:
        return 1
    k = order.index(hetero) + 1
    return min(k, len(order) + 2 - k)


def label(frag: str) -> dict:
    """给一个 *-片段起一个**从结构推出来**的名字。规则没覆盖到就标 needs_name。"""
    mol = Chem.MolFromSmiles(frag)
    if mol is None:
        return {"name": None, "family": "?", "needs_name": True}
    attach = _attach_idx(mol)
    if attach is None:
        return {"name": None, "family": "?", "needs_name": True}
    heavy = mol.GetNumHeavyAtoms()          # dummy 不算 heavy，不用减 1
    formula = CalcMolFormula(mol).replace("*", "")

    # —— 锚定链：末端带膦酸 / 羧酸 / 氰基丙烯酸
    if _has(mol, "[PX4](=O)([OX2H])[OX2H]"):
        carbons = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6)
        if mol.GetRingInfo().NumRings() == 0:
            return {"name": f"P-C{carbons}", "family": "anchor", "needs_name": False}
        return {"name": f"Ar-linker-C{carbons}", "family": "anchor", "needs_name": True}
    if _has(mol, "[CX3](=O)[OX2H]"):
        carbons = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6)
        if _has(mol, "C=C(C#N)"):
            return {"name": "CN-vinyl-acid", "family": "anchor", "needs_name": False}
        if mol.GetRingInfo().NumRings() == 0:
            return {"name": f"C{carbons}-COOH", "family": "anchor", "needs_name": False}

    # —— N 贴点：二芳胺之类
    if mol.GetAtomWithIdx(attach).GetSymbol() == "N":
        return {"name": f"N-Ar{heavy}", "family": "amine", "needs_name": True}

    # —— 环贴点
    rings = [list(r) for r in mol.GetRingInfo().AtomRings()]
    ring = next((r for r in rings if attach in r), None)
    # —— 非环贴点：单个基团（F / Cl / Me / OMe / SMe / tBu）
    if ring is None:
        keep = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 0]
        code = Chem.MolFragmentToSmiles(mol, atomsToUse=keep, rootedAtAtom=attach,
                                        canonical=True)
        code = GROUP_CODES.get(code, code)
        return {"name": code, "family": "atom" if heavy == 1 else "group",
                "needs_name": code not in GROUP_CODES.values() and len(code) > 4}

    ring_smi = Chem.MolFragmentToSmiles(mol, atomsToUse=ring, canonical=True)
    base = RING_CODES.get(ring_smi)
    fused = len(rings) >= 2 and base is None
    if base is None:
        base = f"Ar{mol.GetRingInfo().NumRings()}" if fused else "Ring"
    order = _ring_order(mol, ring, attach)
    n_ring = len(order)
    numbered = {}
    for k, atom in enumerate(order, start=1):
        for n in mol.GetAtomWithIdx(atom).GetNeighbors():
            if n.GetIdx() in ring or n.GetAtomicNum() in (0, 1):   # 贴点自己 / 氢 不算取代
                continue
            numbered[k] = _group_code(mol, n.GetIdx(), set(ring))
    fwd = sorted(numbered)
    rev = sorted(n_ring + 2 - k for k in numbered)
    if rev < fwd:                       # 反向编号更小 -> 用它（如 3,5 而不是 3,3）
        numbered = {n_ring + 2 - k: c for k, c in numbered.items()}
    tail = ",".join(f"{k}-{c}" for k, c in sorted(numbered.items()))

    # 苯环各位置等价，裸环就叫 Ph；杂环/稠环必须记下「贴在第几位」
    het = [i for i in ring if mol.GetAtomWithIdx(i).GetSymbol() != "C"]
    if not tail and het:
        base = f"{base}({_hetero_pos(mol, ring, attach, het[0])})"
    name = f"{base}({tail})" if tail else base
    suspicious = any(len(c) > 4 or "*" in c for _, c in numbered.items())
    ring_code = base.split("(")[0]
    # 杂环 + 另有取代基时，位置号会歧义（相对贴点还是相对杂原子），交给人
    return {"name": name, "family": "ring",
            "needs_name": (ring_code not in RING_CODES.values()) or suspicious
                          or bool(het and tail)}


def build(learn_source=None, extra=None) -> dict:
    p = str(SKILLS / "janus-generate")
    if p not in sys.path:
        sys.path.insert(0, p)
    import janus_generate as JG

    if learn_source is None:
        learn_source = str(JG.DEFAULT_SEEDS[0])
        extra = str(JG.DEFAULT_EXTRA)
    wl, why = JG.whitelist(learn_source, extra)
    if wl is None:
        raise SystemExit(f"白名单失败: {why}")

    table = {}
    for kind, frags in (("sub", wl["substituents"]), ("chain", wl["chains"])):
        for f in frags:
            std = _canon(_dummy(f))
            if std is None:
                continue
            hid = hashlib.sha1(std.encode()).hexdigest()[:8]
            info = label(std)
            mol = Chem.MolFromSmiles(std)
            table[hid] = {"id": hid, "kind": kind, "smiles": std,
                          "formula": CalcMolFormula(mol).replace("*", ""),
                          "n_heavy": mol.GetNumHeavyAtoms(),
                          "family": info["family"],
                          "name": info["name"] or f"frag-{hid}",
                          "needs_name": info["needs_name"],
                          "marker_forms": sorted({f})}
    for hid, entry in table.items():
        if hid in CURATED:
            entry["name"] = CURATED[hid]
            entry["needs_name"] = False
            entry["named_by"] = "human"
    return table


_LOAD_MTIME: float = -1.0
_LOAD_CACHE: dict = {}
_BY_SMILES: dict[str, str] = {}
_BY_NAME: dict[str, str] = {}


def load() -> dict:
    global _LOAD_MTIME, _LOAD_CACHE, _BY_SMILES, _BY_NAME
    if not TABLE.is_file():
        return {}
    mt = TABLE.stat().st_mtime
    if mt == _LOAD_MTIME and _LOAD_CACHE:
        return _LOAD_CACHE
    data = json.loads(TABLE.read_text(encoding="utf-8"))
    _LOAD_CACHE = data
    _BY_SMILES = {e["smiles"]: e["name"] for e in data.values() if e.get("smiles") and e.get("name")}
    _BY_NAME = {e["name"]: e["smiles"] for e in data.values() if e.get("name") and e.get("smiles")}
    _LOAD_MTIME = mt
    return _LOAD_CACHE


def save(table: dict) -> None:
    global _LOAD_MTIME
    uniq = {}
    for e in table.values():
        if e["name"] in uniq:
            e["name"] = f"{e['name']}#{e['id'][:4]}"
            e["needs_name"] = True
        uniq[e["name"]] = e
    TABLE.write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")
    _LOAD_MTIME = -1.0


def name_of(frag_smiles: str) -> str | None:
    """marker 或 *-片段 -> 名字。查不到返回 None（调用方自己决定怎么兜底）。"""
    std = _canon(_dummy(frag_smiles))
    if std is None:
        return None
    load()
    return _BY_SMILES.get(std)


def resolve(name: str) -> str | None:
    """名字 -> 结构。只认精确匹配，不做模糊。"""
    load()
    return _BY_NAME.get(name)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if "--build" in sys.argv:
        t = build()
        save(t)
        subs = [e for e in t.values() if e["kind"] == "sub"]
        chs = [e for e in t.values() if e["kind"] == "chain"]
        print(f"写入 {TABLE.name}: {len(subs)} 取代基 / {len(chs)} 链")
        print(f"{'kind':<6} {'name':<22} {'family':<8} {'nH':>3}  结构")
        for e in sorted(t.values(), key=lambda x: (x["kind"], x["name"])):
            flag = " *" if e["needs_name"] else ""
            print(f"{e['kind']:<6} {e['name']:<22} {e['family']:<8} {e['n_heavy']:>3}  "
                  f"{e['smiles'][:44]}{flag}")
        n = sum(1 for e in t.values() if e["needs_name"])
        print(f"\n需要人工命名: {n}/{len(t)}（带 * 的行）")

    if "--check" in sys.argv:
        t = load()
        bad = [e for e in t.values() if _canon(e["smiles"]) != e["smiles"]]
        names = [e["name"] for e in t.values() if t]
        dup = len(names) - len(set(names))
        rt = sum(1 for e in t.values() if resolve(e["name"]) == e["smiles"])
        print(f"共 {len(t)} 条；round-trip 失败 {len(bad)}；重名 {dup}；名字→结构 可回 {rt}")
        for e in bad:
            print(f"  BAD {e['name']} {e['smiles']}")
