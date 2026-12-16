"""core_registry.py — 运行时动态扩展固定核（Core）与种子空间。

为什么之前加 seeds 不生效：
  `janusfc` 的核同时硬编码在两处：
    1. `janusfc.filter.CORE_REGISTRY / CORE_ORDER / _CORE_PATTERNS`
    2. `janusfc.fixedcore.CORE_TEMPLATES`
  只加种子 SMILES 而不注册核，会被 `identify_core()` 直接忽略。

本模块支持在运行时从 `EXTRA_CORES`（或自定义配置）向 `janusfc` 注入新核，
并提供对应新核的合法磷酸锚定种子，使 `janus-generate` / `split-core` / `stage_filter`
无需改动第三方包源码即可直接使用新核。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

HERE = Path(__file__).resolve().parent
SKILLS = HERE.parent / "skills"

# 预置可扩展新核（均带 N 位磷酸锚定支链位点，兼容 filter._analyze 与 _labels_generic）
EXTRA_CORES = {
    "phenothiazine": {
        "template": "[13C]N1c2ccccc2Sc2ccccc12",
        "smarts": "[#7X3]1c2ccccc2[#16]c2ccccc12",
        "n_rings": 3,
        "sites": {"*"},
        "banned": set(),
        "heavy_cap": 48,
        "seed": "O=P(O)(O)CCN1c2ccccc2Sc2ccccc12",
    },
    "phenoxazine": {
        "template": "[13C]N1c2ccccc2Oc2ccccc12",
        "smarts": "[#7X3]1c2ccccc2[#8]c2ccccc12",
        "n_rings": 3,
        "sites": {"*"},
        "banned": set(),
        "heavy_cap": 48,
        "seed": "O=P(O)(O)CCN1c2ccccc2Oc2ccccc12",
    },
    "dimethylacridine": {
        "template": "[13C]N1c2ccccc2C(C)(C)c2ccccc12",
        "smarts": "[#7X3]1c2ccccc2C(C)(C)c2ccccc12",
        "n_rings": 3,
        "sites": {"*"},
        "banned": set(),
        "heavy_cap": 50,
        "seed": "CC1(C)c2ccccc2N(CCP(=O)(O)O)c2ccccc21",
    },
    "benzothienocarbazole": {
        "template": "[13C]n1c2ccccc2c2cc3sc4ccccc4c3cc21",
        "smarts": "[#6]1:[#6]:[#6]:[#6]2:[#6](:[#6]:1):[#7]:[#6]1:[#6]:[#6]3:[#6](:[#6]:[#6]:2:1):[#16]:[#6]1:[#6]:[#6]:[#6]:[#6]:[#6]:3:1",
        "n_rings": 5,
        "sites": {"*"},
        "banned": set(),
        "heavy_cap": 55,
        "seed": "O=P(O)(O)CCn1c2ccccc2c2cc3sc4ccccc4c3cc21",
    },
    "benzocarbazole": {
        "template": "[13C]n1c2ccccc2c2ccc3ccccc3c21",
        "smarts": "[#7X3]1:[#6]2:[#6]:[#6]:[#6]:[#6]:[#6]:2:[#6]2:[#6]:[#6]:[#6]3:[#6]:[#6]:[#6]:[#6]:[#6]:3:[#6]:1:2",
        "n_rings": 4,
        "sites": {"*"},
        "banned": set(),
        "heavy_cap": 52,
        "seed": "O=P(O)(O)CCn1c2ccccc2c2ccc3ccccc3c21",
    },
    "dibenzocarbazole": {
        "template": "[13C]n1c2c(ccc3ccccc32)c2ccc3ccccc3c21",
        "smarts": "[#7X3]1:[#6]2:[#6](:[#6]:[#6]:[#6]3:[#6]:[#6]:[#6]:[#6]:[#6]:3:2):[#6]2:[#6]:[#6]:[#6]3:[#6]:[#6]:[#6]:[#6]:[#6]:3:[#6]:1:2",
        "n_rings": 5,
        "sites": {"*"},
        "banned": set(),
        "heavy_cap": 56,
        "seed": "O=P(O)(O)CCn1c2c(ccc3ccccc32)c2ccc3ccccc3c21",
    },
    "dithienopyrrole": {
        "template": "[13C]n1c2ccsc2c2sccc21",
        "smarts": "[#7X3]1:[#6]2:[#6]:[#6]:[#16]:[#6]:2:[#6]2:[#16]:[#6]:[#6]:[#6]:1:2",
        "n_rings": 3,
        "sites": {"*"},
        "banned": set(),
        "heavy_cap": 45,
        "seed": "O=P(O)(O)CCn1c2ccsc2c2sccc21",
    },
    "indolocarbazole": {
        "template": "[13C]n1c2ccccc2c2cc3[nH]c4ccccc4c3cc21",
        "smarts": "[#6]1:[#6]:[#6]:[#6]2:[#6](:[#6]:1):[#7]:[#6]1:[#6]:[#6]3:[#6](:[#6]:[#6]:2:1):[#7H]:[#6]1:[#6]:[#6]:[#6]:[#6]:[#6]:3:1",
        "n_rings": 5,
        "sites": {"*"},
        "banned": set(),
        "heavy_cap": 55,
        "seed": "O=P(O)(O)CCn1c2ccccc2c2cc3[nH]c4ccccc4c3cc21",
    },
    # ADR-0006: 新增 3 个非平面 / 非对称并环母核（抗聚集 & 推拉调控）
    "asym_dibenzocarbazole": {
        "template": "[13C]n1c2ccc3ccccc3c2c2ccc3ccccc3c21",
        "smarts": "[#7X3]1:[#6]2:[#6]:[#6]:[#6]3:[#6]:[#6]:[#6]:[#6]:[#6]:3:[#6]:2:[#6]2:[#6]:[#6]:[#6]3:[#6]:[#6]:[#6]:[#6]:[#6]:3:[#6]:1:2",
        "n_rings": 5,
        "sites": {"*"},
        "banned": set(),
        "heavy_cap": 56,
        "seed": "O=P(O)(O)CCn1c2ccc3ccccc3c2c2ccc3ccccc3c21",
    },
    "spiro_acridine": {
        "template": "[13C]N1c2ccccc2C2(c3ccccc3-c3ccccc32)c2ccccc12",
        "smarts": "[#7X3]1c2ccccc2[#6X4]2(c3ccccc3-c3ccccc32)c2ccccc12",
        "n_rings": 6,
        "sites": {"*"},
        "banned": set(),
        "heavy_cap": 60,
        "seed": "O=P(O)(O)CCN1c2ccccc2C2(c3ccccc3-c3ccccc32)c2ccccc12",
    },
    "iminodibenzyl": {
        "template": "[13C]N1c2ccccc2CCc2ccccc12",
        "smarts": "[#7X3]1c2ccccc2[#6X4][#6X4]c2ccccc12",
        "n_rings": 3,
        "sites": {"*"},
        "banned": set(),
        "heavy_cap": 48,
        "seed": "O=P(O)(O)CCN1c2ccccc2CCc2ccccc12",
    },
    # 折角异构体 5H-苯并呋喃并[3,2-c]咔唑（区别于线性 [3,2-b] 异构体 benzofurocarbazole）
    "benzofuro_32c_carbazole": {
        "template": "[13C]n1c2ccccc2c2c3oc4ccccc4c3ccc21",
        "smarts": "[#7X3]1:[#6]2:[#6]:[#6]:[#6]:[#6]:[#6]:2:[#6]2:[#6]3:[#8]:[#6]4:[#6]:[#6]:[#6]:[#6]:[#6]:4:[#6]:3:[#6]:[#6]:[#6]:1:2",
        "n_rings": 5,
        "sites": {"*"},
        "banned": set(),
        "heavy_cap": 55,
        "seed": "O=P(O)(O)CCCCn1c2ccccc2c2c3oc4ccccc4c3ccc21",
    },
    # 真正的 4PADCB 母核：7H-二苯并[c,g]咔唑（双苯环在远离 N 的内湾 [c,g]）
    "dibenzocarbazole_cg": {
        "template": "[13C]n1c2ccc3ccccc3c2c2c3ccccc3ccc21",
        "smarts": "[#7X3]1:[#6]2:[#6]:[#6]:[#6]3:[#6]:[#6]:[#6]:[#6]:[#6]:3:[#6]:2:[#6]2:[#6]3:[#6]:[#6]:[#6]:[#6]:[#6]:3:[#6]:[#6]:[#6]:1:2",
        "n_rings": 5,
        "sites": {"*"},
        "banned": set(),
        "heavy_cap": 56,
        "seed": "O=P(O)(O)CCCCn1c2ccc3ccccc3c2c2c3ccccc3ccc21",
    },
    # 真正的 A-4PADCB 母核：13H-二苯并[a,c]咔唑（单侧菲并咔唑）
    "dibenzocarbazole_ac": {
        "template": "[13C]n1c2ccccc2c2c3ccccc3c3ccccc3c21",
        "smarts": "[#7X3]1:[#6]2:[#6]:[#6]:[#6]:[#6]:[#6]:2:[#6]2:[#6]3:[#6]:[#6]:[#6]:[#6]:[#6]:3:[#6]3:[#6]:[#6]:[#6]:[#6]:[#6]:3:[#6]:1:2",
        "n_rings": 5,
        "sites": {"*"},
        "banned": set(),
        "heavy_cap": 56,
        "seed": "O=P(O)(O)CCCCn1c2ccccc2c2c3ccccc3c3ccccc3c21",
    },
    # 7H-苯并[c]咔唑（远离 N 侧并环，半 4PADCB 核）
    "benzocarbazole_c": {
        "template": "[13C]n1c2ccccc2c2c3ccccc3ccc21",
        "smarts": "[#7X3]1:[#6]2:[#6]:[#6]:[#6]:[#6]:[#6]:2:[#6]2:[#6]3:[#6]:[#6]:[#6]:[#6]:[#6]:3:[#6]:[#6]:[#6]:1:2",
        "n_rings": 4,
        "sites": {"*"},
        "banned": set(),
        "heavy_cap": 52,
        "seed": "O=P(O)(O)CCCCn1c2ccccc2c2c3ccccc3ccc21",
    },
    # 5H-苯并噻吩并[3,2-c]咔唑（折角 S-内湾，区别于线性 [3,2-b]）
    "benzothieno_32c_carbazole": {
        "template": "[13C]n1c2ccccc2c2c3sc4ccccc4c3ccc21",
        "smarts": "[#7X3]1:[#6]2:[#6]:[#6]:[#6]:[#6]:[#6]:2:[#6]2:[#6]3:[#16]:[#6]4:[#6]:[#6]:[#6]:[#6]:[#6]:4:[#6]:3:[#6]:[#6]:[#6]:1:2",
        "n_rings": 5,
        "sites": {"*"},
        "banned": set(),
        "heavy_cap": 55,
        "seed": "O=P(O)(O)CCCCn1c2ccccc2c2c3sc4ccccc4c3ccc21",
    },
    # 5,12-二氢吲哚并[3,2-c]咔唑（折角非对称，打破线性吲哚咔唑 0.00 D 零偶极）
    "indolo_32c_carbazole": {
        "template": "[13C]n1c2ccccc2c2c3[nH]c4ccccc4c3ccc21",
        "smarts": "[#7X3]1:[#6]2:[#6]:[#6]:[#6]:[#6]:[#6]:2:[#6]2:[#6]3:[#7H]:[#6]4:[#6]:[#6]:[#6]:[#6]:[#6]:4:[#6]:3:[#6]:[#6]:[#6]:1:2",
        "n_rings": 5,
        "sites": {"*"},
        "banned": set(),
        "heavy_cap": 55,
        "seed": "O=P(O)(O)CCCCn1c2ccccc2c2c3[nH]c4ccccc4c3ccc21",
    },
}


def register_cores(names: Iterable[str] | None = None,
                   custom: dict | None = None) -> list[str]:
    """向 janusfc.filter 与 janusfc.fixedcore 动态注册核。返回已注册核名列表。"""
    p = str(SKILLS / "janus-generate")
    if p not in sys.path:
        sys.path.insert(0, p)
    import janus_generate as JG
    JG._ensure_janusfc()

    from rdkit import Chem
    import janusfc.filter as F
    import janusfc.fixedcore as FC

    specs = dict(EXTRA_CORES)
    if custom:
        specs.update(custom)

    target_names = list(specs.keys()) if names is None else [n for n in names if n in specs]
    registered = []
    for name in target_names:
        spec = specs[name]
        pat = Chem.MolFromSmarts(spec["smarts"])
        if pat is None:
            raise ValueError(f"核 {name} 的 SMARTS 无效: {spec['smarts']}")
        F.CORE_REGISTRY[name] = {
            "smarts": spec["smarts"],
            "n_rings": int(spec.get("n_rings", 3)),
            "sites": set(spec.get("sites", {"*"})),
            "banned": set(spec.get("banned", set())),
            "heavy_cap": int(spec.get("heavy_cap", 50)),
        }
        F._CORE_PATTERNS[name] = pat
        FC.CORE_TEMPLATES[name] = spec["template"]
        registered.append(name)

    F.CORE_ORDER[:] = sorted(F.CORE_REGISTRY, key=lambda k: -F.CORE_REGISTRY[k]["n_rings"])
    # 暂解除所有母核的位点硬约束，保留探索自由度
    for cname in ("carbazole", "benzofurocarbazole"):
        if cname in F.CORE_REGISTRY:
            F.CORE_REGISTRY[cname]["sites"] = {"*"}
            F.CORE_REGISTRY[cname]["banned"] = set()
    # 同步刷新 fixedcore 内部导入的引用（CORE_ORDER / _CORE_PATTERNS 是可变容器，但保险起见也同步）
    FC.CORE_ORDER[:] = F.CORE_ORDER

    sp = str(SKILLS / "split-core")
    if sp not in sys.path:
        sys.path.insert(0, sp)
    import split_core
    if hasattr(split_core, "set_extra_seeds"):
        split_core.set_extra_seeds(extra_seed_smiles(registered, custom=custom))

    # 修复长核枚举优先相邻位点的问题：按「同位点标签对称优先 + 两点间拓扑距离降序」重排 slot_pairs
    if not getattr(FC.FixedCoreSpace, "_distal_patched", False):
        _orig_slot_pairs = FC.FixedCoreSpace.slot_pairs

        def _distal_slot_pairs(self, core: str):
            pairs = list(_orig_slot_pairs(self, core))
            info = self.templates.get(core)
            if not pairs or info is None:
                return tuple(pairs)
            dmat = Chem.GetDistanceMatrix(info.mol)
            labels = info.slot_label or {}
            n_idx = next((i for i in info.core_match if info.mol.GetAtomWithIdx(i).GetSymbol() == "N"), None)

            def _score(pair):
                s1, s2 = pair
                i1, i2 = int(s1[1:]), int(s2[1:])
                same_lab = 1 if labels.get(s1) == labels.get(s2) else 0
                dist = float(dmat[i1][i2])
                n_dist = (float(dmat[i1][n_idx]) + float(dmat[i2][n_idx])) if n_idx is not None else 0.0
                return (-same_lab, -dist, -n_dist)

            pairs.sort(key=_score)
            return tuple(pairs)

        FC.FixedCoreSpace.slot_pairs = _distal_slot_pairs
        FC.FixedCoreSpace._distal_patched = True

    # 修复 enumerate_pairs 默认把羧酸链 *CCC(=O)O 排第一导致每核配额被过滤清零的问题：
    # 优先将经典直链膦酸（4C/2C/3C/6C）排在 space.chains 最前，羧酸排后
    if not getattr(FC.FixedCoreSpace, "_chains_patched", False):
        _orig_from_seeds = FC.FixedCoreSpace.from_seeds

        @classmethod
        def _prioritized_from_seeds(cls, seeds, *args, **kwargs):
            sp = _orig_from_seeds(seeds, *args, **kwargs)
            def _chain_rank(ch: str):
                has_p = "P(=O)(O)O" in ch or "O=P(O)(O)" in ch
                norm = ch.replace("[13CH3]", "*").replace("[13C]", "*")
                is_aliph = has_p and ("c" not in norm.split("P(")[0])
                pref_order = ("*CCCCP(=O)(O)O", "*CCP(=O)(O)O", "*CCCP(=O)(O)O", "*CCCCCCP(=O)(O)O")
                pref_idx = pref_order.index(norm) if norm in pref_order else 99
                return (0 if is_aliph else (1 if has_p else 2), pref_idx, ch)
            sp.chains = tuple(sorted(sp.chains, key=_chain_rank))
            return sp

        FC.FixedCoreSpace.from_seeds = _prioritized_from_seeds
        FC.FixedCoreSpace._chains_patched = True

    # 清除注册新核前可能缓存在 board._SPLIT_CACHE 中的 "?" 过期记录
    b_mod = sys.modules.get("board")
    if b_mod is not None and hasattr(b_mod, "clear_core_cache"):
        b_mod.clear_core_cache()

    return registered


def extra_seed_smiles(names: Iterable[str] | None = None,
                      custom: dict | None = None) -> list[str]:
    """返回对应新核的合法种子 SMILES，供 FixedCoreSpace.from_seeds 激活新核。"""
    specs = dict(EXTRA_CORES)
    if custom:
        specs.update(custom)
    target_names = list(specs.keys()) if names is None else [n for n in names if n in specs]
    return [specs[n]["seed"] for n in target_names if specs[n].get("seed")]


def write_seed_file(path: Path, names: Iterable[str] | None = None,
                    custom: dict | None = None) -> Path:
    """把指定新核的种子写到文件（供 janus_generate.pool 的 seeds= 读取）。"""
    seeds = extra_seed_smiles(names, custom=custom)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(seeds) + ("\n" if seeds else ""), encoding="utf-8")
    return path


_ALKENE_SMARTS = None


def has_nonaromatic_alkene(smiles: str) -> bool:
    """检测分子或片段是否含非芳香碳碳双键 C=C（如乙烯基、烯丙氧基、反式苯乙烯基）；
    不误杀任何芳香环（苯/咔唑/萘/噻吩/呋喃）共轭键。
    """
    global _ALKENE_SMARTS
    from rdkit import Chem

    if _ALKENE_SMARTS is None:
        _ALKENE_SMARTS = Chem.MolFromSmarts("[C]=[C]")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or _ALKENE_SMARTS is None:
        return False
    return bool(mol.HasSubstructMatch(_ALKENE_SMARTS))


def enumerate_mode(space, core: str, chains: list[str], mode: str = "symmetric",
                   limit: int = 4000):
    """按三档取代模式（ADR-0006）生成候选 Candidate 迭代器：
    - symmetric: 远端对称双取代（默认）
    - mono: 远端优先单取代
    - asymmetric: 远端非对称双取代（两不同基团交替组合）
    自动过滤含非芳香碳碳双键 C=C 的光/卤素不稳定片段。
    """
    from rdkit import Chem
    from janusfc.fixedcore import Candidate, N_SLOT

    info = space.templates.get(core)
    if info is None or not chains:
        return
    mode = (mode or "symmetric").strip().lower()

    # 按化学类别交错排取代基，避免同一类别连续垄断前排，并自动剔除非芳香 C=C 片段
    tiers = space.fragment_tiers()
    ordered: list[str] = []
    if tiers:
        depth = max(len(v) for v in tiers.values())
        for i in range(depth):
            for vals in tiers.values():
                if i < len(vals) and not has_nonaromatic_alkene(vals[i]):
                    ordered.append(vals[i])
    else:
        ordered = [f for f in space.substituents if not has_nonaromatic_alkene(f)]

    dmat = Chem.GetDistanceMatrix(info.mol)
    n_idx = next((i for i in info.core_match if info.mol.GetAtomWithIdx(i).GetSymbol() == "N"), None)

    if mode == "symmetric":
        pairs = list(space.slot_pairs(core))
        if not pairs:
            return
        # 外层按远端位点优先级轮转、内层遍历跨类取代基，确保未指定 preferred_subs 时前 10 个具备化学多样性
        n = 0
        for a, b in pairs:
            for frag in ordered:
                for ch in chains:
                    yield Candidate(core, tuple(sorted({N_SLOT: ch, a: frag, b: frag}.items())))
                    n += 1
                    if n >= limit:
                        return
        return

    if mode == "mono":
        ring_slots = list(info.ring_slots)
        if n_idx is not None:
            ring_slots.sort(key=lambda s: -float(dmat[int(s[1:])][n_idx]))
        n = 0
        for slot in ring_slots:
            for frag in ordered:
                for ch in chains:
                    yield Candidate(core, tuple(sorted({N_SLOT: ch, slot: frag}.items())))
                    n += 1
                    if n >= limit:
                        return
        return

    if mode == "asymmetric":
        pairs = list(space.slot_pairs(core))
        if not pairs or len(ordered) < 2:
            return
        n = 0
        # 优先跨类/异基组合：i < j 遍历 ordered
        for gap in range(1, min(len(ordered), 18)):
            for i in range(len(ordered) - gap):
                f1, f2 = ordered[i], ordered[i + gap]
                if f1 == f2:
                    continue
                for a, b in pairs[:4]:
                    for ch in chains:
                        yield Candidate(core, tuple(sorted({N_SLOT: ch, a: f1, b: f2}.items())))
                        n += 1
                        if n >= limit:
                            return
        return

    raise ValueError(f"未知取代模式 {mode!r}，可选: symmetric / mono / asymmetric")


def _select_balanced_chains(chains: list[str], anchor: str = "phosphonic") -> list[str]:
    """按锚定类型选出均衡的 2C/3C/4C（备选 6C）烷基链，彻底避免 6C 链垄断导致全员过疏水。"""
    anc = (anchor or "any").strip().lower()
    by_len: dict[int, str] = {}
    fallback: list[str] = []
    for ch in chains:
        if anc in ("phosphonic", "pa") and "P(=O)(O)O" not in ch:
            continue
        if anc in ("carboxylic", "ca") and ("C(=O)O" not in ch or "P(=O)(O)O" in ch):
            continue
        c_only = ch.replace("*", "").replace("[13CH3]", "")
        prefix = c_only.split("P(")[0] if "P(" in c_only else (c_only.split("C(")[0] if "C(" in c_only else "")
        if prefix and "c" not in prefix and all(x == "C" for x in prefix):
            n_c = len(prefix)
            if n_c not in by_len:
                by_len[n_c] = ch
        else:
            fallback.append(ch)
    picked = [by_len[n] for n in (2, 3, 4) if n in by_len]
    if not picked and 6 in by_len:
        picked = [by_len[6]]
    return picked or fallback[:3] or list(chains[:3])


def generate_balanced_pool(
    cores: list[str],
    seed_lines: list[str],
    *,
    anchor: str = "phosphonic",
    per_core: int = 240,
) -> list[str]:
    """路线 2 专用均衡枚举器：2C/3C/4C 链长均衡 × 裸核 + 卤素/EWG/EDG/芳基跨类交错（对称 + 单取代）。"""
    from rdkit import Chem
    from janusfc.fixedcore import Candidate, FixedCoreSpace, N_SLOT

    register_cores()
    space = FixedCoreSpace.from_seeds(seed_lines)
    chains = _select_balanced_chains(list(space.chains), anchor=anchor)
    if not chains:
        return []

    out: list[str] = []
    seen: set[str] = set()

    def _add(smi: str) -> bool:
        if not smi or has_nonaromatic_alkene(smi):
            return False
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return False
        can = Chem.MolToSmiles(m, canonical=True)
        if can in seen:
            return False
        seen.add(can)
        out.append(can)
        return True

    for cname in cores:
        if cname not in space.templates:
            continue
        added = 0
        # 1) 裸核（无环取代基，2C/3C/4C，如 2PACz / 4PACz / 4PADCB / BFPCz-C4）
        for ch in chains:
            try:
                if _add(space.render(Candidate(cname, ((N_SLOT, ch),)))):
                    added += 1
            except (ValueError, RuntimeError):
                pass
        # 2) 跨类交错对称双取代：常用高价值 SAM 取代基（F/Cl/Me/OMe/CF3/Ph/CN）优先排前，避免 Br/I/tBu 挤占前排；
        #    每片段取远端前 2 组位点 × 2C/3C/4C，确保全部取代基均进池
        sym_cap = int(per_core * 0.65)
        pairs = list(space.slot_pairs(cname))[:2]
        tiers = space.fragment_tiers()
        ordered: list[str] = []
        if tiers:
            depth = max(len(v) for v in tiers.values())
            for i in range(depth):
                for vals in tiers.values():
                    if i < len(vals) and not has_nonaromatic_alkene(vals[i]):
                        ordered.append(vals[i])
        else:
            ordered = [f for f in space.substituents if not has_nonaromatic_alkene(f)]

        # 常用高效取代基优先置顶（F, Cl, Me, OMe, CF3, Ph, CN, SMe）
        _PRIORITY_FRAGS = (
            "[13CH3]F",
            "[13CH3]Cl",
            "C[13CH3]",
            "CO[13CH3]",
            "[13CH3]C(F)(F)F",
            "[13CH3]c1ccccc1",
            "[13CH3]C#N",
            "CS[13CH3]",
        )
        _prio_rank = {f: idx for idx, f in enumerate(_PRIORITY_FRAGS)}
        ordered.sort(key=lambda f: _prio_rank.get(f, 999))

        for frag in ordered:
            for a, b in pairs:
                for ch in chains:
                    try:
                        if _add(space.render(Candidate(cname, tuple(sorted({N_SLOT: ch, a: frag, b: frag}.items()))))):
                            added += 1
                    except (ValueError, RuntimeError):
                        continue
            if added >= sym_cap:
                break

        # 3) 跨类交错单取代（每片段取远端前 2 个位点 × 2C/3C/4C，细调 HOMO 且 logP 更易达标）
        info = space.templates[cname]
        dmat = Chem.GetDistanceMatrix(info.mol)
        n_idx = next((i for i in info.core_match if info.mol.GetAtomWithIdx(i).GetSymbol() == "N"), None)
        ring_slots = list(info.ring_slots)
        if n_idx is not None:
            ring_slots.sort(key=lambda s: -float(dmat[int(s[1:])][n_idx]))
        for frag in ordered:
            for slot in ring_slots[:2]:
                for ch in chains:
                    try:
                        if _add(space.render(Candidate(cname, tuple(sorted({N_SLOT: ch, slot: frag}.items()))))):
                            added += 1
                    except (ValueError, RuntimeError):
                        continue
            if added >= per_core:
                break
    return out


NONPLANAR_OR_ANGULAR_HINTS = ("非平面", "折角", "螺环", "蝶形", "螺旋", "非对称", "微弯", "位阻")


def select_cores_for_vbm(perovskite_vbm: float, max_cores: int = 6,
                         deep_margin: float = 0.35, shallow_margin: float = 0.50) -> dict:
    """路线2第1段漏斗：按 19 核真 DFT 基准预选能级可达母核（毫秒级），避免 19 核均摊稀释算力。

    物理依据：常规环取代基（-F/-Cl/-OMe/-Me/-Ph 等）相对裸核 HOMO 的有效调制窗约 [-0.45, +0.35] eV。
    若目标 HOMO 中心为 `target = vbm + 0.055`，则裸核 HOMO 落在 `[target - deep_margin, target + shallow_margin]`
    范围内具备高命中概率；且保底包含至少 1 个非平面/折角抗聚集母核。
    """
    import json

    target_homo = round(float(perovskite_vbm) + 0.055, 3)
    bench_p = HERE / "data" / "core_dft_benchmarks.json"
    if not bench_p.is_file():
        fallback = ["carbazole", "benzofurocarbazole", "dibenzocarbazole_cg", "benzocarbazole", "spiro_acridine"]
        return {
            "target_homo_eV": target_homo,
            "total_pool": len(EXTRA_CORES) + 2,
            "selected_cores": fallback[:max_cores],
            "skipped_count": 0,
            "skipped_sample": [],
            "reason": "未找到基准表，回退至默认 5 核",
        }

    data = json.loads(bench_p.read_text(encoding="utf-8"))
    cores = data.get("cores") or []
    lo, hi = target_homo - deep_margin, target_homo + shallow_margin

    in_range = []
    out_range = []
    for c in cores:
        h = c.get("dft_homo_eV")
        if h is None:
            continue
        diff = float(h) - target_homo
        gcls = c.get("geometry_class") or ""
        is_anti_agg = any(k in gcls for k in NONPLANAR_OR_ANGULAR_HINTS)
        rec = {
            "core": c["core"],
            "name_cn": c.get("name_cn") or c["core"],
            "dft_homo_eV": float(h),
            "diff_eV": round(diff, 3),
            "geometry_class": gcls,
            "anti_agg": is_anti_agg,
        }
        if lo <= float(h) <= hi:
            in_range.append(rec)
        else:
            out_range.append(rec)

    in_range.sort(key=lambda x: abs(x["diff_eV"]))
    out_range.sort(key=lambda x: abs(x["diff_eV"]))

    picked = list(in_range[:max_cores])
    if len(picked) < min(4, max_cores):
        for r in out_range:
            if len(picked) >= min(4, max_cores):
                break
            picked.append(r)

    # 保证至少包含 1 个非平面/折角抗聚集母核
    if picked and not any(x["anti_agg"] for x in picked):
        cand_anti = next((x for x in in_range[max_cores:] + out_range if x["anti_agg"]), None)
        if cand_anti is not None:
            picked[-1] = cand_anti

    picked_names = [x["core"] for x in picked]
    picked_set = set(picked_names)
    skipped = [x for x in (in_range + out_range) if x["core"] not in picked_set]
    skipped.sort(key=lambda x: -abs(x["diff_eV"]))

    return {
        "target_homo_eV": target_homo,
        "reachable_bare_window_eV": [round(lo, 2), round(hi, 2)],
        "total_pool": len(cores),
        "selected_cores": picked_names,
        "selected_details": [
            {"core": x["core"], "bare_homo_eV": x["dft_homo_eV"], "geometry": x["geometry_class"]}
            for x in picked
        ],
        "skipped_count": len(skipped),
        "skipped_sample": [
            f"{x['core']}({x['dft_homo_eV']:+.2f} eV, 偏离 {x['diff_eV']:+.2f} eV)"
            for x in skipped[:4]
        ],
    }


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.path.insert(0, str(SKILLS / "split-core"))
    sys.path.insert(0, str(SKILLS / "janus-generate"))
    import janus_generate as JG
    reg = register_cores()
    from janusfc.fixedcore import FixedCoreSpace
    from split_core import join, split

    seeds = extra_seed_smiles()
    print("已注册新核:", reg)

    base = [ln.strip() for ln in JG.DEFAULT_SEEDS[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
    space = FixedCoreSpace.from_seeds(base + seeds)
    print("激活的 templates:", sorted(space.templates.keys()))

    from rdkit import Chem
    for name, smi in zip(reg, seeds):
        parts, why = split(smi)
        rebuilt, rwhy = join(parts) if parts else (None, why)
        ok = rebuilt is not None and Chem.CanonSmiles(rebuilt) == Chem.CanonSmiles(smi)
        print(f"  {name:<22} split={parts['core'] if parts else why}  "
              f"roundtrip={'OK' if ok else f'DIFF({rwhy})'}")
