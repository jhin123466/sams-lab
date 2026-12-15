"""fixed_core_v3.py — 固定核家族 filter（2026-11-28 扩展：加入苯并呋喃并咔唑 BFPCz）

相对 fixed_core.py 的四处改动：
1. 核注册表 CORE_REGISTRY：咔唑 / 苯并呋喃并咔唑。**最具体优先**（环数降序匹配），
   解决"稠环分子被咔唑子图误判为咔唑"的问题——这正是目标分子被拒的根因。
2. **核外并环/桥环/spiro 扩展一律拒绝**：只有【单点连接】的环外片段才算取代基；
   任何绕回核的环外路径都是未注册核空间，不能靠"稠合点跳过位点检查"蒙混过关。
3. 位点判据按核分派；BFPCz 的可用位点由几何/合成可达性定义（见 POSITION_SITES）。

用法：
    filt, SUBS, CHAINS = make_core_family_filter("fc_seeds68.txt", extra_smiles_file="enum_r1_smiles.txt")
    filt(smi) -> bool
"""
import math
from collections import deque
from rdkit import Chem, RDLogger
from rdkit.Chem import RWMol
RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------- 核注册表
# sites: 该核允许被取代的位点名（"*" = 全部非稠合、非桥头的可用环碳）
CORE_REGISTRY = {
    "carbazole": {
        "smarts": "[nX3,nH]1c2ccccc2c2ccccc12",
        "n_rings": 3,
        "sites": {"3/6", "2/7"},
        "banned": {"1/8", "4/5"},
        "heavy_cap": 45,
    },
    "benzofurocarbazole": {
        # 苯并呋喃并咔唑 C18H11NO, 6-5-6-5-6 五环
        "smiles": "c1ccc2c(c1)[nH]c1cc3c(cc12)oc1ccccc13",
        "smarts": "[#6]1:[#6]:[#6]:[#6]2:[#6](:[#6]:1):[#7]:[#6]1:[#6]:[#6]3:[#6](:[#6]:[#6]:2:1):[#8]:[#6]1:[#6]:[#6]:[#6]:[#6]:[#6]:3:1",
        "n_rings": 5,
        "sites": {"*"},          # 所有非稠合、非桥头的环碳均可取代
        "banned": set(),
        "heavy_cap": 53,
    },
}
CORE_ORDER = sorted(CORE_REGISTRY, key=lambda k: -CORE_REGISTRY[k]["n_rings"])
_CORE_PATTERNS = {k: Chem.MolFromSmarts(v["smarts"]) for k, v in CORE_REGISTRY.items()}

PHOSPHONIC = Chem.MolFromSmarts("[PX4](=O)([OX2H])[OX2H]")
CARBOXYLIC = Chem.MolFromSmarts("[CX3](=O)[OX2H]")
ENAMINE = Chem.MolFromSmarts("[CX3]=[CX3]-[NX3;H1,H2]")
BANS = [("P=C", "[P]=[#6]"), ("P#C", "[P]#[#6]"), ("P-N", "[P]-[N]"),
        ("O-O", "[OX2][OX2]"), ("O-Cl", "[OX2][Cl]"),
        ("碳酸酯", "O[CX3](=O)O"), ("膦酸酯", "[PX4](=O)([OX2][#6])"),
        # 丙二烯/累积二烯：H56 的 4 元环丙二烯与环外丙二烯都属高风险结构，
        # 即使出现在合法白名单片段里也一律拒绝。（中间碳是 X2，不能写 [CX3]。）
        ("丙二烯", "[C]=[C]=[C]")]
BANS = [(n, Chem.MolFromSmarts(s)) for n, s in BANS]


def check_anchor_smarts(mol, anchor: str = "phosphonic") -> bool:
    """用精确 RDKit SMARTS 校验膦酸/羧酸锚定基团（彻底排除酯类、碳酸酯与混杂双锚定）。"""
    if mol is None:
        return False
    anc = (anchor or "any").strip().lower()
    n_pa = len(mol.GetSubstructMatches(PHOSPHONIC))
    n_ca = len(mol.GetSubstructMatches(CARBOXYLIC))
    if anc in ("phosphonic", "pa"):
        return n_pa == 1 and n_ca == 0
    if anc in ("carboxylic", "ca"):
        return n_ca == 1 and n_pa == 0
    return (n_pa == 1 and n_ca == 0) or (n_ca == 1 and n_pa == 0)


def check_hard_rules(mol_or_smi, anchor: str = "phosphonic", max_heavy: int = 68):
    """统一执行全部 11 条化学硬约束（锚定纯度、禁用不稳定键、烯胺、电中性、重原子上限）。"""
    mol = Chem.MolFromSmiles(mol_or_smi) if isinstance(mol_or_smi, str) else mol_or_smi
    if mol is None:
        return False, "BAD_SMILES"
    if not check_anchor_smarts(mol, anchor=anchor):
        return False, f"ANCHOR_{anchor}"
    for name, patt in BANS:
        if patt is not None and mol.HasSubstructMatch(patt):
            return False, f"BAN_{name}"
    if ENAMINE is not None and mol.HasSubstructMatch(ENAMINE):
        return False, "BAN_ENAMINE"
    if any(a.GetFormalCharge() != 0 for a in mol.GetAtoms()):
        return False, "CHARGED"
    if max_heavy and mol.GetNumHeavyAtoms() > max_heavy:
        return False, "TOO_HEAVY"
    return True, "OK"


def identify_core(mol):
    """最具体优先：环数多的核先试。返回 (core_name, match_tuple) 或 (None, None)。"""
    for name in CORE_ORDER:
        ms = mol.GetSubstructMatches(_CORE_PATTERNS[name])
        if ms:
            return name, list(ms[0])
    return None, None


def _frag(mol, core_set, nb_idx):
    """挂在该原子上的连通片段 -> [*] 标记 canonical SMILES。"""
    remove1 = sorted(core_set - {nb_idx}, reverse=True)
    rw = RWMol(mol)
    for idx in remove1:
        rw.RemoveAtom(idx)
    nb1 = nb_idx - sum(1 for x in remove1 if x < nb_idx)
    target = None
    for f in Chem.GetMolFrags(rw):
        if nb1 in f:
            target = set(f); break
    if target is None:
        return None
    remove2 = sorted(set(range(rw.GetNumAtoms())) - target, reverse=True)
    sub = RWMol(rw)
    for idx in remove2:
        sub.RemoveAtom(idx)
    nb2 = nb1 - sum(1 for x in remove2 if x < nb1)
    m2 = sub.GetMol()
    try:
        Chem.SanitizeMol(m2)
    except Exception:
        pass
    e = Chem.EditableMol(m2)
    e.AddAtom(Chem.Atom(0))
    dummy = m2.GetNumAtoms()
    bt = Chem.BondType.AROMATIC if m2.GetAtomWithIdx(nb2).GetIsAromatic() else Chem.BondType.SINGLE
    e.AddBond(nb2, dummy, bt)
    return Chem.MolToSmiles(e.GetMol())


def _is_fused(mol, atom_idx, core_set):
    """该原子的环外邻居是否通过【多原子连通】绕回核 —— 是则属于并环稠合，不是取代基。"""
    outside = [n.GetIdx() for n in mol.GetAtomWithIdx(atom_idx).GetNeighbors()
               if n.GetIdx() not in core_set]
    for o in outside:
        q = deque([o]); seen = {o, atom_idx}
        while q:
            cur = q.popleft()
            for nb in mol.GetAtomWithIdx(cur).GetNeighbors():
                j = nb.GetIdx()
                if j in core_set:
                    if j != atom_idx:
                        return True      # 绕回核的另一处 = 并环稠合
                    continue             # 回到起点不算稠合
                if j not in seen:
                    seen.add(j); q.append(j)
    return False


def _has_external_ring_extension(mol, core_name, match):
    """拒绝任何未注册的核空间扩展。

    两类情况都拒绝：
    1. 核外片段从某个核原子出发，绕回核的第二个原子（并环/桥环/spiro）；
    2. 直接在两个核原子之间新增一条注册核没有的键（跨 bay 区闭环等）。

    单点连接的苯、噻吩等取代基仍合法；形成新环系的扩展不在注册核空间内。
    """
    core_set = set(match)
    if any(_is_fused(mol, idx, core_set) for idx in core_set):
        return True
    query = _CORE_PATTERNS[core_name]
    expected_bonds = {
        frozenset((match[b.GetBeginAtomIdx()], match[b.GetEndAtomIdx()]))
        for b in query.GetBonds()
    }
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a in core_set and b in core_set and frozenset((a, b)) not in expected_bonds:
            return True
    return False


def _labels_carbazole(mol, match):
    """咔唑位号: d(N)=2→1/8, d=4→3/6, d=3邻桥→4/5 否则 2/7。"""
    n_idx = match[0]
    ring5 = None
    for ring in mol.GetRingInfo().AtomRings():
        if n_idx in ring and len(ring) == 5:
            ring5 = set(ring); break
    if ring5 is None:
        return None
    nbN = {a.GetIdx() for a in mol.GetAtomWithIdx(n_idx).GetNeighbors()}
    a_set = ring5 & nbN
    b_set = ring5 - a_set - {n_idx}
    mset = set(match)

    def dist(a, b):
        q = deque([(a, 0)]); seen = {a}
        while q:
            c, d = q.popleft()
            if c == b: return d
            for x in mol.GetAtomWithIdx(c).GetNeighbors():
                if x.GetIdx() in mset and x.GetIdx() not in seen:
                    seen.add(x.GetIdx()); q.append((x.GetIdx(), d + 1))
        return math.inf

    out = {}
    for idx in match:
        if idx in ring5 or idx == n_idx:
            continue
        at = mol.GetAtomWithIdx(idx)
        if at.GetSymbol() != "C":
            continue
        nbs = {x.GetIdx() for x in at.GetNeighbors()}
        d = dist(n_idx, idx)
        out[idx] = "1/8" if d == 2 else "3/6" if d == 4 else ("4/5" if (nbs & b_set) else "2/7")
    return out


def _labels_generic(mol, match, core_set):
    """通用位号：把可取代环碳按"距 N 的拓扑距离"分组成等价位点。
    返回 {atom_idx: site_name}；稠合点与桥头不计入。"""
    n_idx = None
    for idx in match:
        if mol.GetAtomWithIdx(idx).GetSymbol() == "N":
            n_idx = idx; break
    if n_idx is None:
        n_idx = match[0]
    mset = set(match)

    def dist(a, b):
        q = deque([(a, 0)]); seen = {a}
        while q:
            c, d = q.popleft()
            if c == b: return d
            for x in mol.GetAtomWithIdx(c).GetNeighbors():
                if x.GetIdx() in mset and x.GetIdx() not in seen:
                    seen.add(x.GetIdx()); q.append((x.GetIdx(), d + 1))
        return -1

    out = {}
    for idx in match:
        at = mol.GetAtomWithIdx(idx)
        if at.GetSymbol() != "C":
            continue
        if _is_fused(mol, idx, core_set):
            continue                     # 并环稠合点，不是可取代位点
        d = dist(n_idx, idx)
        if d < 0:
            continue
        out[idx] = "d%d" % d
    return out


def _analyze(mol):
    """返回 dict(core, labels, ring_subs, n_branches) 或 None。"""
    name, match = identify_core(mol)
    if name is None:
        return None
    core_set = set(match)
    if _has_external_ring_extension(mol, name, match):
        return None
    spec = CORE_REGISTRY[name]
    if name == "carbazole":
        labels = _labels_carbazole(mol, match)
    else:
        labels = _labels_generic(mol, match, core_set)
    if labels is None:
        return None

    # N 上的非核支链
    n_idx = match[0]
    for idx in match:
        if mol.GetAtomWithIdx(idx).GetSymbol() == "N":
            n_idx = idx; break
    n_branches = []
    for nb in mol.GetAtomWithIdx(n_idx).GetNeighbors():
        j = nb.GetIdx()
        if j not in core_set:
            n_branches.append(_frag(mol, core_set, j))

    # 环上的取代基（排除稠合点）
    ring_subs = {}
    for idx, lab in labels.items():
        for nb in mol.GetAtomWithIdx(idx).GetNeighbors():
            j = nb.GetIdx()
            if j in core_set:
                continue
            if _is_fused(mol, idx, core_set):
                continue
            ring_subs.setdefault(lab, []).append((j, _frag(mol, core_set, j)))
    return {"core": name, "labels": labels, "ring_subs": ring_subs, "n_branches": n_branches}


def learn_whitelists(seed_smiles):
    subs, chains, heavy_max = set(), set(), 0
    skipped = 0
    for smi in seed_smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            skipped += 1; continue
        heavy_max = max(heavy_max, mol.GetNumHeavyAtoms())
        r = _analyze(mol)
        if r is None:
            skipped += 1; continue
        for lab, items in r["ring_subs"].items():
            for _, fs in items:
                if fs: subs.add(fs)
        for fs in r["n_branches"]:
            if fs: chains.add(fs)
    return subs, chains, heavy_max, skipped


def make_core_family_filter(seed_file, extra_smiles_file=None, max_heavy=None,
                            verbose=True, pairwise_symmetric=False, anchor="phosphonic"):
    seeds = [l.strip() for l in open(seed_file) if l.strip()]
    learn_src = list(seeds)
    if extra_smiles_file:
        learn_src += [l.strip() for l in open(extra_smiles_file) if l.strip()]
    SUBS, CHAINS, hmax, skipped = learn_whitelists(learn_src)
    cap = max_heavy if max_heavy is not None else max(45, hmax)
    if verbose:
        print("[cf-filter] cores:", list(CORE_REGISTRY.keys()))
        print("[cf-filter] learned from %d mols (%d skipped): %d substituents, %d chains, heavy_cap=%d"
              % (len(learn_src), skipped, len(SUBS), len(CHAINS), cap))

    def filt(smi):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return False
        r = _analyze(mol)
        if r is None:
            return False
        core = r["core"]; spec = CORE_REGISTRY[core]
        ring_subs = r["ring_subs"]; n_branches = r["n_branches"]

        ok_hr, _ = check_hard_rules(mol, anchor=anchor, max_heavy=min(cap, spec["heavy_cap"] + 20))
        if not ok_hr:
            return False
        if len(n_branches) != 1:
            return False
        if anchor in ("phosphonic", "pa") and n_branches[0] not in CHAINS:
            return False

        sites = spec["sites"]
        banned = spec["banned"]
        for lab in ring_subs:
            if lab in banned:
                return False
            if "*" not in sites and lab not in sites:
                return False
        if "*" not in sites:
            s36 = ring_subs.get("3/6", []); s27 = ring_subs.get("2/7", [])
            if s36 and s27:
                return False
        for lab, items in ring_subs.items():
            if pairwise_symmetric and len(items) != 2:
                return False
            if pairwise_symmetric:
                f1, f2 = items[0][1], items[1][1]
                if f1 is None or f2 is None or f1 != f2:
                    return False
            for _, f in items:
                if f is None or f not in SUBS:
                    return False
        return True
    return filt, SUBS, CHAINS