"""回归测试：MACE-MDP 矢量头偶极默认、权重解析、回退与缓存分桶。

覆盖（ADR-0011）：
  1. 自动解析并加载 mdp821（model_tag=mdp821，vector=True）；
  2. 苯偶极 0.0 D；4PACz 矢量模长与分量合理且 ||vec_D|| ≈ dipole_D；
  3. 含 Si 分子返回 UNSUPPORTED_ELEMENT；
  4. PEROV_MACE_MODEL 回退至 samdomain_dipole_ft821.model（权重缺失时 skip）；
  5. score_cache 按 model_tag 分桶隔离（mdp821 与 ft821 不互串）；
  6. device-physics 刚性头基生产默认锁定 SAMS_HEADGROUP_DIPOLE=mdp。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SKILLS = ROOT / "skills"
for _p in (
    SKILLS / "dipole",
    SKILLS / "conformer3d",
    SKILLS / "device-physics",
    ROOT / "campaign",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


@pytest.fixture(autouse=True)
def _clean_model_env(monkeypatch):
    """每项测试前清空模型环境变量并重载模型缓存，避免外部环境污染。"""
    monkeypatch.delenv("PEROV_MACE_MODEL", raising=False)
    monkeypatch.delenv("PEROV_MACE_MODEL_DIR", raising=False)
    import dipole

    dipole.MODEL = dipole._DEFAULT_MODEL
    dipole.reload_model()
    yield
    dipole.reload_model()


def test_repo_resolves_mdp821_default() -> None:
    import dipole

    info = dipole.env_info()
    assert info["model_tag"] == "mdp821", info
    assert info["model"] == "samdomain_dipole_mdp_s2_821.model", info
    assert info["is_vector"] is True, info
    assert info["model_class"] == "AtomicDielectricMACE", info
    assert Path(info["model_path"]).is_file(), info
    assert "models" in Path(info["model_path"]).parts, info


def test_benzene_zero_and_4pacz_vector_consistency() -> None:
    import numpy as np

    import dipole

    bz, why = dipole.dipole_vector("c1ccccc1")
    assert bz is not None, why
    assert abs(float(bz["dipole_D"])) <= 0.01, bz
    assert max(abs(float(x)) for x in bz["vec_D"]) <= 0.01, bz

    smi_4pacz = "O=P(O)(O)CCCCn1c2ccccc2c2ccccc21"
    p4, why = dipole.dipole_vector(smi_4pacz)
    assert p4 is not None, why
    vec = np.asarray(p4["vec_D"], dtype=float)
    assert vec.shape == (3,) and np.isfinite(vec).all(), p4
    mag = float(np.linalg.norm(vec))
    assert 1.0 < float(p4["dipole_D"]) < 9.0, p4
    # dipole_D 与 vec_D 均为 4 位小数舍入，二者应一致
    assert abs(mag - float(p4["dipole_D"])) <= 5e-3, (mag, p4)
    # 分量不应退化为单轴（ETKDG 构象下 4PACz 三个分量均非零）
    assert np.count_nonzero(np.abs(vec) > 0.05) >= 2, p4


def test_si_returns_unsupported_element() -> None:
    import dipole

    res, why = dipole.dipole_vector("[Si](C)(C)(C)C")
    assert res is None
    assert why is not None and why.startswith("UNSUPPORTED_ELEMENT"), why


def test_ft821_scalar_rollback(monkeypatch) -> None:
    import dipole

    ft = None
    for cand in dipole._candidate_model_paths():
        if cand.name == "samdomain_dipole_ft821.model" and cand.is_file():
            ft = cand
            break
    if ft is None:
        pytest.skip("samdomain_dipole_ft821.model 不在候选目录中，无法实测标量回退")

    monkeypatch.setenv("PEROV_MACE_MODEL", str(ft))
    dipole.reload_model()
    try:
        assert dipole.model_tag() == "ft821"
        info = dipole.env_info()
        assert info["model_tag"] == "ft821", info
        assert info["is_vector"] is False, info
        d, why = dipole.dipole("c1ccccc1")
        assert d is not None and math.isfinite(float(d)), why
    finally:
        monkeypatch.delenv("PEROV_MACE_MODEL", raising=False)
        dipole.reload_model()


def test_score_cache_model_tag_isolation(tmp_path) -> None:
    import score_cache as SC

    cp = tmp_path / "score_cache.json"
    row_mdp = {
        "smiles": "c1ccccc1",
        "HOMO_eV": -5.60,
        "dipole_xtb_D": 3.21,
        "dipole_vec_D": [1.0, 2.0, 3.0],
        "SA": 1.2,
        "error": "",
    }
    row_ft = {
        "smiles": "c1ccccc1",
        "HOMO_eV": -5.60,
        "dipole_xtb_D": 7.77,
        "dipole_vec_D": "",
        "SA": 1.2,
        "error": "",
    }
    assert SC.put_many([row_mdp], "local", "mdp821", path=cp) == 1
    assert SC.put_many([row_ft], "local", "ft821", path=cp) == 1
    hm, mm = SC.get_many(["c1ccccc1"], "local", "mdp821", path=cp)
    hf, mf = SC.get_many(["c1ccccc1"], "local", "ft821", path=cp)
    assert not mm and not mf
    assert abs(float(hm["c1ccccc1"]["dipole_xtb_D"]) - 3.21) < 1e-9
    assert hm["c1ccccc1"]["dipole_vec_D"] == [1.0, 2.0, 3.0]
    assert abs(float(hf["c1ccccc1"]["dipole_xtb_D"]) - 7.77) < 1e-9
    # 未写入的模型分桶必须 miss，不得回落到别桶
    _, miss = SC.get_many(["c1ccccc1"], "local", "offmu821", path=cp)
    assert miss == ["c1ccccc1"]


def test_device_physics_headgroup_default_mdp(monkeypatch) -> None:
    monkeypatch.delenv("SAMS_HEADGROUP_DIPOLE", raising=False)
    import headgroup_xtb as HG

    assert HG.DEFAULT_HEADGROUP_DIPOLE == "mdp"
    smi = "O=C(O)c1ccc(F)cc1"
    cache = json.loads(HG.DEFAULT_CACHE_PATH.read_text(encoding="utf-8"))
    cs = HG.canon_smiles(smi)
    expected_mdp = cache[cs]["mu_head_par_mdp_v39_D"]
    expected_xtb = cache[cs]["mu_head_par_xtb_v39_D"]
    assert expected_mdp != expected_xtb  # 该条目用于区分两套模式
    hg = HG.compute_headgroup_descriptors(smi)
    assert hg is not None
    assert abs(float(hg["mu_head_par_D"]) - float(expected_mdp)) < 1e-6, hg
    assert abs(float(hg["mu_head_par_D"]) - float(expected_xtb)) > 1e-3, hg
