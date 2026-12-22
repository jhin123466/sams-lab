"""Smoke & physics-gate tests for skills/device-physics + agent_server + chat_runtime."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "campaign"))
sys.path.insert(0, str(ROOT / "skills" / "device-physics"))

import agent_server as srv
import chat_runtime as cr
import device_physics as DP
from fastapi.testclient import TestClient


def test_dark_equilibrium_mass_action_and_vbm_covariance() -> None:
    import math
    import headgroup_xtb as HG

    # 1. Exact Sandberg dielectric Robin BC must satisfy n(0)*p(0) == ni^2 in dark at V_app=0
    pdd = DP.make_pdd_solver(eg_eV=1.55, pvsk_vbm_eV=-5.68, f_eqe=0.93, phi_cath_eV=4.20, substrate="ITO", N_grid=81)
    _, n_d, p_d, J_d, ok = pdd.solve_bias(0.0, 5.45, 1.0e3, 100.0, d_sam_cm=1.2e-7, eps_sam=2.8, illum=0.0)
    assert ok, "Dark equilibrium solve failed"
    assert abs(J_d * 1e3) < 1e-6, f"Non-zero dark current at V=0: {J_d*1e3}"
    assert abs(float(n_d[0] * p_d[0] / pdd.ni2) - 1.0) < 1e-4, f"Mass-action violated: {n_d[0]*p_d[0]/pdd.ni2}"

    # 2. VBM-covariant contact pinning must not saturate all SAMs at narrow-gap VBM=-5.45 eV
    hg_me = HG.compute_headgroup_descriptors("Cc1ccc2c(c1)c1cc(C)ccc1n2CCCCP(=O)(O)O")
    hg_br = HG.compute_headgroup_descriptors("O=P(O)(O)CCCCn1c2ccc(Br)cc2c2cc(Br)ccc21")
    ifc_me = DP._build_interface_state(hg_me, -5.449, -0.930, 1.50, -5.45, "ITO/NiOx", 4.20)
    ifc_br = DP._build_interface_state(hg_br, -5.591, -1.207, 1.50, -5.45, "ITO/NiOx", 4.20)
    assert ifc_me["Phi_pvk_eff_eV"] < 5.33 and ifc_me["Phi_pvk_eff_eV"] != ifc_br["Phi_pvk_eff_eV"], (
        f"VBM=-5.45 dead-zone regression: me={ifc_me['Phi_pvk_eff_eV']}, br={ifc_br['Phi_pvk_eff_eV']}"
    )


def test_five_hard_physics_gates() -> None:
    st = DP.run_physics_self_tests()
    assert st["all_passed"], f"Physics gates failed: {st}"


def test_predict_device_pv_endpoint_niox_and_diagnostics() -> None:
    client = TestClient(srv.app)
    sams = [
        ("4PADCB", "O=P(O)(O)CCCCn1c2ccc3ccccc3c2c2c3ccccc3ccc21"),
        ("Br-4PACz", "O=P(O)(O)CCCCn1c2ccc(Br)cc2c2cc(Br)ccc21"),
        ("MeOph-4PACz", "COc1ccc(-c2ccc3c(c2)c2cc(-c4ccc(OC)cc4)ccc2n3CCCCP(=O)(O)O)cc1"),
    ]
    r = client.post("/tools/predict_device_pv", json={
        "smiles_list": [s for _, s in sams],
        "names": [n for n, _ in sams],
        "eg_eV": 1.53,
        "perovskite_vbm": -5.63,
        "substrate": "ITO/NiOx",
        "solver": "pdd",
        "phi_cath_eV": 4.24,
        "control_jsc": 26.198,
    })
    assert r.status_code == 200
    d = r.json()
    assert d["computed"] == 3
    # Returned items must be sorted by rank ascending [1, 2, 3]
    assert [it["rank"] for it in d["items"]] == [1, 2, 3]
    by_nm = {it["name"]: it for it in d["items"]}
    assert by_nm["Br-4PACz"]["interface"]["Phi_b_eV"] > 0.25
    assert by_nm["Br-4PACz"]["device_1b_pdd"]["FF_pct"] < by_nm["4PADCB"]["device_1b_pdd"]["FF_pct"] - 0.35
    assert by_nm["MeOph-4PACz"]["diagnostics"]["area_badge"]["level"] == "good"
    assert by_nm["MeOph-4PACz"]["diagnostics"]["esp_badge"]["level"] == "good"


def test_single_lab_calibration_1b_consistency_and_cache_isolation() -> None:
    import tempfile
    import headgroup_xtb as HG

    # 1. Headgroup cache isolation across distinct cache paths
    with tempfile.TemporaryDirectory() as td:
        cp1 = Path(td) / "c1.json"
        cp2 = Path(td) / "c2.json"
        HG._save_cache_entry(cp1, "CCC", {"area_mol_A2": 42.0})
        assert "CCC" in HG._load_cache(cp1)
        assert "CCC" not in HG._load_cache(cp2)

    # 2. Multi-fidelity 1B single-lab calibration must recover near-zero LOSO error on noiseless 1B data
    sams = [
        ("MeO-2PACz", "COc1ccc2c(c1)c1cc(OC)ccc1n2CCP(=O)(O)O", -5.086, -0.968),
        ("Me-4PACz", "Cc1ccc2c(c1)c1cc(C)ccc1n2CCCCP(=O)(O)O", -5.449, -0.930),
        ("Br-4PACz", "O=P(O)(O)CCCCn1c2ccc(Br)cc2c2cc(Br)ccc21", -5.591, -1.207),
        ("4PACz", "O=P(O)(O)CCCCn1c2ccccc2c2ccccc21", -5.673, -0.966),
    ]
    exp_recs = []
    for nm, smi, h, l in sams:
        r = DP.predict_device(smi, homo_eV=h, lumo_eV=l, eg_eV=1.53, pvsk_vbm_eV=-5.63, substrate="ITO/NiOx", phi_cath_eV=4.24)["device"]
        exp_recs.append({
            "name": nm, "smiles": smi, "homo_eV": h, "lumo_eV": l,
            "Voc_V": r["Voc_V"], "FF_pct": r["FF_pct"], "Jsc_mA_cm2": r["Jsc_mA_cm2"], "PCE_pct": r["PCE_pct"],
        })
    cal = DP.calibrate_single_lab(exp_recs, eg_eV=1.53, pvsk_vbm_eV=-5.63, substrate="ITO/NiOx", phi_cath_eV=4.24)
    assert not cal.get("error"), cal
    assert cal["loso_rmse"]["Voc_mV"] < 2.0, cal["loso_rmse"]
    assert cal["loso_rmse"]["FF_pct"] < 0.25, cal["loso_rmse"]


def test_chat_runtime_device_pv_compact_budget() -> None:
    names = [t["function"]["name"] for t in cr.OPENAI_TOOLS]
    assert "predict_device_pv" in names
    # Verify OpenAPI schema does not leak internal on_progress callback
    schema = srv.app.openapi()
    params = schema["paths"]["/tools/predict_device_pv"]["post"].get("parameters") or []
    assert all(p.get("name") != "on_progress" for p in params)
    res = cr._execute_local_tool(
        "predict_device_pv",
        {"smiles_list": ["O=P(O)(O)CCCCn1c2ccc3ccccc3c2c2c3ccccc3ccc21"], "names": ["4PADCB"], "substrate": "ITO/NiOx", "solver": "pdd"},
        {"perovskite_vbm": -5.63},
        session_id=None,
    )
    comp = cr._compact_for_llm("predict_device_pv", res)
    assert len(comp) <= 3200
    parsed = json.loads(comp)
    assert parsed["computed"] == 1
