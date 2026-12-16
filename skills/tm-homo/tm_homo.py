"""tm_homo — 用二次微调的 Transformer-M head 预测 HOMO（eV）。

链路是三段，缺一不可：

    SMILES --conformer3d--> 3D 坐标 --Transformer-M--> CLS -> *std + mean -> eV

中间那一步不是可有可无的：同一个分子换一个 ETKDG 随机种子，输出可以差 **0.2 eV**
（自检里会打印出来）。所以默认对 N 个构象取平均。

模型从本地源码构建（`TM_src/Transformer-M` + `tm_local/fairseq_shim`），
权重是 `tm_homo_ft_head.pt`。**不依赖 ogb**：原子特征在本文件里按 OGB 的 9 维约定自己算。

    homo(smiles) -> (eV | None, reason | None)
"""
from __future__ import annotations

import importlib
import os
import sys
import threading
import types
from argparse import Namespace
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

REASONS = {
    "UNPARSABLE": "SMILES 解析失败",
    "NO_CONFORMER": "3D 构象没建出来（见 conformer3d 的 reason）",
    "TOO_MANY_ATOMS": "加氢后原子数 > 192（Transformer-M 的 max_nodes）",
    "MODEL_UNAVAILABLE": "模型/权重/源码找不到，或权重结构对不上",
    "INFERENCE_FAILED": "前向传播抛异常",
}

# 训练时对 HOMO 做过标准化，预测要还原
TRAIN_MEAN = -5.785355719200036
TRAIN_STD = 0.39117979737099445
MAX_NODE = 192
# 默认 **1 个构象**。实测 188 条上：1 构象 MAE 0.050、R² 0.942；
# 5 构象平均反而变差（0.056 / 0.928）—— 因为微调时用的就是单个 ETKDG(seed=42)，
# 多构象平均是把训练时没见过的几何也掺进来了。要估不确定度再显式传大。
DEFAULT_CONFORMERS = 1

_HERE = Path(__file__).resolve()
_REPO = _HERE.parents[2]
TM_SRC = Path(os.environ.get("PEROV_TM_SRC", _REPO / "vendor" / "TM_src"))
TM_SHIM = Path(os.environ.get("PEROV_TM_SHIM", _REPO / "vendor" / "tm_local" / "fairseq_shim"))
FT_HEAD = Path(os.environ.get("PEROV_TM_FT_HEAD", _REPO / "models" / "tm_homo_ft_head_821.pt"))

# OGB atom feature 的 9 维允许值（顺序不能改，模型按这个顺序训练）
_A = dict(
    atom=list(range(1, 119)) + ["misc"],
    chir=["CHI_UNSPECIFIED", "CHI_TETRAHEDRAL_CW", "CHI_TETRAHEDRAL_CCW", "CHI_OTHER", "misc"],
    deg=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, "misc"],
    chg=[-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, "misc"],
    h=[0, 1, 2, 3, 4, 5, 6, 7, 8, "misc"],
    rad=[0, 1, 2, 3, 4, "misc"],
    hyb=["SP", "SP2", "SP3", "SP3D", "SP3D2", "misc"])


def _idx(lst, e):
    return lst.index(e) if e in lst else len(lst) - 1


def _atom_feature(a) -> List[int]:
    return [_idx(_A["atom"], a.GetAtomicNum()), _idx(_A["chir"], str(a.GetChiralTag())),
            _idx(_A["deg"], a.GetTotalDegree()), _idx(_A["chg"], a.GetFormalCharge()),
            _idx(_A["h"], a.GetTotalNumHs()), _idx(_A["rad"], a.GetNumRadicalElectrons()),
            _idx(_A["hyb"], str(a.GetHybridization())),
            int(a.GetIsAromatic()), int(a.IsInRing())]


_MODEL = None
_LOCK = threading.Lock()


def env_info() -> dict:
    """跑这个数用的什么环境。同一个分子在不同环境能差 0.4 eV，所以必须跟预测一起存。"""
    import torch
    import rdkit
    return {
        "rdkit": rdkit.__version__,
        "torch": torch.__version__,
        "python": sys.version.split()[0],
        "model_class": "TransformerMQM9",
        "weights": str(FT_HEAD),
        "train_mean_std": [TRAIN_MEAN, TRAIN_STD],
        "n_conformers_default": DEFAULT_CONFORMERS,
    }


def _build_model():
    """构模型 + 载 FT head。返回 model；失败抛 RuntimeError(MODEL_UNAVAILABLE 的原因)。"""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    with _LOCK:
        if _MODEL is not None:
            return _MODEL
        if not (TM_SRC / "Transformer-M").is_dir():
            raise RuntimeError(f"TM 源码不在: {TM_SRC}")
        if not FT_HEAD.is_file():
            raise RuntimeError(f"FT 权重不在: {FT_HEAD}")

        for p in (str(TM_SRC / "Transformer-M" / "data"), str(TM_SRC), str(TM_SHIM)):
            if p not in sys.path:
                sys.path.insert(0, p)
        # 包目录名带连字符（Transformer-M），语法上 `import` 不了；
        # 这里手工造一个合法名字的父包，__path__ 指向同一目录，
        # 这样就不会执行它的 __init__.py（那个会连带 import criterions，需要完整 fairseq）。
        if "TransformerM" not in sys.modules:
            pkg = types.ModuleType("TransformerM")
            pkg.__path__ = [str(TM_SRC / "Transformer-M")]
            sys.modules["TransformerM"] = pkg

        import torch
        mod = importlib.import_module("TransformerM.models.transformer_m")
        # 必须用 TransformerMQM9，不是 TransformerM。
        # 依据：model 的 build_model 写的是 `if args.load_qm9: TransformerMQM9 else TransformerM`，
        # 而训练时的 cfg 是 load_qm9=True。两者 encoder 不同（TransformerMEncoderQM9 vs
        # TransformerMEncoder），拿错类能 load 得下去但输出偏 0.3~0.4 eV（实测 MAE 0.21 vs 0.048）。
        model = mod.TransformerMQM9(Namespace(
            max_positions=512, num_atoms=4608, num_in_degree=512, num_out_degree=512,
            num_edges=1536, num_spatial=512, num_edge_dis=128, edge_type="multi_hop",
            multi_hop_max_dist=1, encoder_layers=12, encoder_embed_dim=768,
            encoder_ffn_embed_dim=768, encoder_attention_heads=32, dropout=0.0,
            attention_dropout=0.1, act_dropout=0.1, num_segment=2,
            no_token_positional_embeddings=False, encoder_normalize_before=True,
            # ↓ 这两个必须从 checkpoint_best.pt 的 cfg.model 里拄，不能凭默认值猜。
            # activation_fn 会传给 ClassificationHead；写成 gelu 参数形状一样、strict 也能过，
            # 但输出完全不同（实测 4PACz 偏 0.44 eV，全局 MAE 0.21 vs 0.049）。
            apply_init=False, activation_fn="relu", encoder_learned_pos=False,
            sandwich_ln=False, droppath_prob=0.0, add_3d=True, num_3d_bias_kernel=128,
            no_2d=True, mode_prob="0.2,0.2,0.6", remove_head=True, num_classes=1,
            max_nodes=MAX_NODE, seed=1))

        sd = torch.load(str(FT_HEAD), map_location="cpu", weights_only=False)
        # 权重存的是 wrapper（TransformerMModel）的 state_dict，key 比 encoder 多一层 "encoder."
        sd = {k[len("encoder."):] if k.startswith("encoder.") else k: v for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"权重结构不匹配: missing={list(missing)[:3]} unexpected={list(unexpected)[:3]}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.eval().to(device)
        model._sams_device = device
        _MODEL = model
        return _MODEL


def _ensure_conformer_path() -> None:
    p = str(_HERE.parents[1] / "conformer3d")
    if p not in sys.path:
        sys.path.insert(0, p)


def _to_device(obj, device):
    import torch
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(v, device) for v in obj)
    return obj


def _forward(smi: str, seed: int) -> Optional[float]:
    import torch
    from collator import collator_3d

    _ensure_conformer_path()
    from conformer3d import conformer

    mol, _why = conformer(smi, seed=seed, max_atoms=MAX_NODE)
    if mol is None:
        return None
    pos = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32)
    x = np.stack([_atom_feature(a) for a in mol.GetAtoms()]).astype(np.int64)
    n = x.shape[0]
    item = types.SimpleNamespace(
        idx=0, x=torch.from_numpy(x).long(), pos=torch.from_numpy(pos).float(),
        attn_bias=torch.zeros(n + 1, n + 1), attn_edge_type=torch.zeros(n, n, 3, dtype=torch.long),
        spatial_pos=torch.zeros(n, n, dtype=torch.long),
        in_degree=torch.zeros(n, dtype=torch.long), out_degree=torch.zeros(n, dtype=torch.long),
        edge_input=torch.zeros(n, n, 1, 3, dtype=torch.long), y=torch.tensor([1.0]))
    model = _build_model()
    device = getattr(model, "_sams_device", torch.device("cpu"))
    with _LOCK:
        batch = _to_device(collator_3d([item], max_node=MAX_NODE, multi_hop_max_dist=1), device)
        with torch.no_grad():
            out = model(batch)
        val = float(out[0][:, 0, :].reshape(-1)[0].detach().cpu().item())
    return val * TRAIN_STD + TRAIN_MEAN


def samples(smiles: str, n_conformers: int = DEFAULT_CONFORMERS) -> List[float]:
    """N 个构象各自的预测（用来估不确定度）。全失败返回 []。"""
    out = []
    for k in range(max(1, n_conformers)):
        v = _forward(smiles, seed=42 + 1009 * k)
        if v is not None:
            out.append(v)
    return out


def homo(smiles: str, n_conformers: int = DEFAULT_CONFORMERS) -> Tuple[Optional[float], Optional[str]]:
    """SMILES -> HOMO (eV)，对 n_conformers 个构象取平均。"""
    try:
        _build_model()
    except Exception as exc:                              # noqa: BLE001
        return None, f"MODEL_UNAVAILABLE: {str(exc)[:160]}"
    try:
        vals = samples(smiles, n_conformers)
    except Exception as exc:                              # noqa: BLE001
        return None, f"INFERENCE_FAILED: {str(exc)[:160]}"
    if not vals:
        _ensure_conformer_path()
        from conformer3d import conformer as _cf
        _mol, why = _cf(smiles, max_atoms=MAX_NODE)
        return None, "TOO_MANY_ATOMS" if why == "TOO_MANY_ATOMS" else (why or "NO_CONFORMER")
    return round(float(np.mean(vals)), 3), None


if __name__ == "__main__":
    import time

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    t0 = time.time()
    print(f"tm_homo — FT head: {FT_HEAD.name}  构象数 {DEFAULT_CONFORMERS}")
    info = env_info()
    print(f"  环境: rdkit {info['rdkit']} / torch {info['torch']} / {info['model_class']}")
    print("  基准（188 条自有 DFT）: MAE 0.050 eV / R² 0.942 / Pearson 0.974")
    try:
        _build_model()
        print(f"  模型加载 {time.time() - t0:.1f}s")
    except Exception as e:
        print(f"  模型加载失败: {e}")
        raise SystemExit(1)

    if len(sys.argv) > 1:                                 # 单个分子直接出数
        v, why = homo(" ".join(sys.argv[1:]))
        print(v if v is not None else why)
        raise SystemExit(0)

    CASES = [
        ("无取代", "O=P(O)(O)CCCCn1c2ccccc2c2ccccc21"),
        ("3,6-二甲基", "O=P(O)(O)CCCCn1c2ccc(C)cc2c2cc(C)ccc21"),
        ("3,6-二甲氧基", "O=P(O)(O)CCCCn1c2ccc(OC)cc2c2cc(OC)ccc21"),
        ("3,6-二氟", "O=P(O)(O)CCCCn1c2ccc(F)cc2c2cc(F)ccc21"),
        ("3,6-二溴", "O=P(O)(O)CCCCn1c2ccc(Br)cc2c2cc(Br)ccc21"),
    ]
    print(f"\n{'分子':<16} {'均值':>9} {'std':>7} {'n':>3}")
    for name, smi in CASES:
        vals = samples(smi)
        if vals:
            print(f"{name:<16} {np.mean(vals):>9.3f} {np.std(vals):>7.3f} {len(vals):>3}")

    v, why = homo("not_a_smiles")
    print(f"\n坏输入 -> {why}")
