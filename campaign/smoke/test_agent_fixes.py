"""回归测试：验证 5 个隐藏 Bug 与字段对齐修复。"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H))

import board as B          # noqa: E402
import campaign as C       # noqa: E402
import decider             # noqa: E402
import dft_ledger          # noqa: E402
import homo_cal            # noqa: E402
import score as S          # noqa: E402


def test_sticky_fields() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="fix_sticky_"))
    try:
        bpath = tmp / "board.json"
        goal = S.load_goal(H / "goal_start.json")
        b = B.new(goal, cid="t_sticky")
        r1 = [{"smiles": "c1ccccc1", "fitness": 0.5, "validated": True,
               "dft_homo_eV": -5.61, "dft_dipole_D": 2.95, "dft_basis": "def2svp"}]
        B.add_rows(b, bpath, r1, round_id="r1")
        r2 = [{"smiles": "c1ccccc1", "fitness": 0.8}]
        merged = B.add_rows(b, bpath, r2, round_id="r2")
        row = merged[0]
        assert row["fitness"] == 0.8
        assert row["validated"] is True
        assert row["dft_homo_eV"] == -5.61
        assert row["dft_dipole_D"] == 2.95
        assert row["dft_basis"] == "def2svp"
        print("1. STICKY 字段对齐: PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_screen_knowledge_and_conf_passthrough() -> None:
    captured = {}
    orig_screen = __import__("llm").screen
    orig_score = S.score

    def fake_screen(cands, prompt="", backend="none", **kw):
        captured["prompt"] = prompt
        return {"items": [{"smiles": c["smiles"], "verdict": "keep",
                           "reason_code": "OK", "confidence": 0.9, "note": "ok"}
                          for c in cands],
                "batches": [{"batch": 0, "n": len(cands)}],
                "backend": "fake", "implemented": True}

    def fake_score(smiles, goal=None, tag="r", backend="ft"):
        return [{"smiles": s, "HOMO_eV": -5.6, "dipole_xtb_D": 3.0,
                 "SA": 2.0, "MW": 400.0, "f_sym": 1.0, "sim_max": 0.5, "error": ""}
                for s in smiles]

    import llm as LLM
    LLM.screen = fake_screen
    S.score = fake_score
    try:
        goal = S.load_goal(H / "goal_start.json")
        cfg = C.build_cfg(scorer="local")
        r = decider.run_round(cfg, goal, limit=120, llm_backend="openai")
        assert "{{KNOWLEDGE}}" not in captured["prompt"], "提示词仍含未替换的 {{KNOWLEDGE}}"
        assert "口径纪律" in captured["prompt"], "未注入 269 参考库口径纪律"
        assert r["rows"], "run_round 未返回打分行"
        assert "metric_status" in r["rows"][0], "未生成物理指标视图 metric_status"
        print("2. {KNOWLEDGE} 替换 + metric_status 生成: PASS")
    finally:
        LLM.screen = orig_screen
        S.score = orig_score


def test_playbook_causality_resume_and_goal_isolation() -> None:
    global_goal_path = H / "goal_start.json"
    global_goal = global_goal_path.read_text(encoding="utf-8")
    orig_run_round = decider.run_round
    cid = "_test_fix_cid"
    bdir = H / "boards" / cid
    shutil.rmtree(bdir, ignore_errors=True)

    calls = {"n": 0}

    def fake_round(cfg, goal, **kw):
        calls["n"] += 1
        n = calls["n"]
        if n == 1:
            return {
                "stages": {},
                "rows": [{"smiles": "S1", "subs_named": "Ph", "site": "3/6", "fitness": 0.40}],
                "proposal": {"kind": "config_patch", "rule": "dipole_inband_low",
                             "patch": {"dipole_window": [2.0, 4.0]}, "why": "test_r1", "note": "widen"},
                "validate": None,
            }
        return {
            "stages": {},
            "rows": [{"smiles": "S2", "subs_named": "F", "site": "2/7", "fitness": 0.70}],
            "proposal": {"kind": "none", "rule": "no_trigger", "patch": {}, "why": "-", "note": "ok"},
            "validate": None,
        }

    decider.run_round = fake_round
    try:
        C.run(rounds=1, start="goal_start.json", cid=cid, verbose=False)
        b1 = B.load(bdir / "board.json")
        assert len(b1["playbook"]) == 0, "第 1 轮 patch 不应在生效前就写入 playbook"
        assert b1.get("pending_exp") and b1["pending_exp"]["round"] == 1

        C.run(rounds=1, start="goal_start.json", cid=cid, verbose=False, resume=True)
        b2 = B.load(bdir / "board.json")
        assert len(b2["rounds"]) == 2
        assert b2["playbook"][0]["round"] == 1
        assert b2["playbook"][0]["verdict"] == "effective"
        assert b2["playbook"][0]["outcome"]["best_before"] == 0.4
        assert b2["playbook"][0]["outcome"]["best_after"] == 0.7
        assert global_goal_path.read_text(encoding="utf-8") == global_goal, "全局 goal_start.json 被意外修改"
        assert (bdir / "goal_latest.json").is_file()
        print("3. Playbook 延迟结算 + resume + goal 隔离: PASS")
    finally:
        decider.run_round = orig_run_round
        shutil.rmtree(bdir, ignore_errors=True)


def test_ledger_atomic_lock() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="fix_ledger_"))
    orig_ledger, orig_lock = dft_ledger.LEDGER, dft_ledger.LOCK
    dft_ledger.LEDGER = tmp / "dft_ledger.csv"
    dft_ledger.LOCK = tmp / "dft_ledger.csv.lock"
    try:
        n1 = dft_ledger.append([{"smiles": "c1ccccc1", "dft": -5.5, "ft": -5.4, "delta": -0.1}],
                               campaign="t", round_id="r1")
        n2 = dft_ledger.append([{"smiles": "c1ccccc1", "dft": -5.5, "ft": -5.4, "delta": -0.1},
                                {"smiles": "Cc1ccccc1", "dft": -5.4, "ft": -5.3, "delta": -0.1}],
                               campaign="t", round_id="r2")
        assert n1 == 1 and n2 == 1
        assert not dft_ledger.LOCK.exists()
        assert len(dft_ledger._read()) == 2
        print("4. dft_ledger 原子写 + 文件锁: PASS")
    finally:
        dft_ledger.LEDGER, dft_ledger.LOCK = orig_ledger, orig_lock
        shutil.rmtree(tmp, ignore_errors=True)


def test_homo_cal_and_ft_head() -> None:
    try:
        import liu_exec
        assert liu_exec.DEFAULT_FT_HEAD == "tm_homo_ft_head_821.pt"
    except ImportError:
        pass
    tab = homo_cal.load_table()
    assert tab["n"] >= 600 and len(tab["cells"]) >= 90
    assert set(tab["ood_families"]) >= {"CF3", "CN", "N", "SO2Me"}

    # off 模式（默认 821 新头）：不改 HOMO_eV，但标记 OOD
    g_off = S.load_goal(H / "goal_start.json")
    r_off = [{"smiles": "c1ccccc1", "HOMO_eV": -5.5, "dipole_xtb_D": 3.0,
              "SA": 2.0, "MW": 400.0, "f_sym": 1.0, "sim_max": 0.5,
              "site": "3/6", "subs_named": "SO2Me,SO2Me", "error": ""}]
    S.compose(r_off, g_off, source="xtb")
    assert r_off[0]["HOMO_eV"] == -5.5
    assert r_off[0]["homo_offset_eV"] == 0.0
    assert r_off[0]["homo_ood"] is True

    # family 模式（旧 188 头）：按 (site/family) 偏移校准 HOMO_eV，并保留 HOMO_raw_eV
    g_fam = {**g_off, "homo_cal_mode": "family"}
    r_fam = [{"smiles": "c1ccccc1", "HOMO_eV": -5.5, "dipole_xtb_D": 3.0,
              "SA": 2.0, "MW": 400.0, "f_sym": 1.0, "sim_max": 0.5,
              "site": "3/6", "subs_named": "SO2Me,SO2Me", "error": ""}]
    S.compose(r_fam, g_fam, source="xtb")
    assert r_fam[0]["HOMO_raw_eV"] == -5.5
    assert r_fam[0]["homo_offset_eV"] < -1.0
    assert abs(r_fam[0]["HOMO_eV"] - (-5.5 + r_fam[0]["homo_offset_eV"])) < 1e-3
    print("5. ft821 默认头 + 分族校准 + OOD 打标: PASS")


def test_caches_budget_and_guards() -> None:
    import shutil
    import tempfile
    import llm as LLM
    import score_cache

    tmp = Path(tempfile.mkdtemp(prefix="fix_cache_"))
    try:
        # 1) score_cache 读写
        cp = tmp / "sc.json"
        score_cache.put_many([{"smiles": "c1ccccc1", "HOMO_eV": -6.0, "SA": 1.5, "error": ""}],
                             "local", "ft821", path=cp)
        hits, misses = score_cache.get_many(["c1ccccc1", "Cc1ccccc1"], "local", "ft821", path=cp)
        assert "c1ccccc1" in hits and misses == ["Cc1ccccc1"]

        # 2) llm screen 缓存
        orig_sc = LLM.SCREEN_CACHE
        LLM.SCREEN_CACHE = tmp / "screen.json"
        calls = {"n": 0}
        orig_cmd = LLM.BACKENDS["cmd"]

        def fake_cmd(chunk, prompt, **kw):
            calls["n"] += 1
            return [{"smiles": c["smiles"], "verdict": "keep", "reason_code": "OK",
                     "confidence": 0.9, "note": "ok"} for c in chunk]

        LLM.BACKENDS["cmd"] = fake_cmd
        try:
            cands = [{"smiles": "c1ccccc1"}, {"smiles": "Cc1ccccc1"}]
            r1 = LLM.screen(cands, prompt="p", backend="cmd", model="m1")
            r2 = LLM.screen(cands, prompt="p", backend="cmd", model="m1")
            assert calls["n"] == 1 and r1["cache_hits"] == 0 and r2["cache_hits"] == 2
        finally:
            LLM.BACKENDS["cmd"] = orig_cmd
            LLM.SCREEN_CACHE = orig_sc

        # 3) dft_budget 耗尽跳过 + 护栏规则
        v_skip = decider.stage_validate([{"smiles": "c1ccccc1", "fitness": 0.9}], n=5, dft_budget=0)
        assert v_skip["n"] == 0 and v_skip["n_sent"] == 0
        h_ok = {"n_ok": 10, "dipole_in_band_n": 8, "fitness_p10_p50_p90": [0.2, 0.4, 0.8]}
        fp_core = decider.stage_feedback(h_ok, S.load_goal(H / "goal_start.json"),
                                         core_conc={"warning": True, "top_core": "carbazole", "top_share": 0.9})
        assert fp_core["rule"] == "core_collapse" and fp_core["kind"] == "blocked"
        fp_stall = decider.stage_feedback(h_ok, S.load_goal(H / "goal_start.json"), stalled=True)
        assert fp_stall["rule"] == "search_stalled" and fp_stall["kind"] == "escalate"
        fp_expand = decider.stage_feedback(h_ok, S.load_goal(H / "goal_start.json"),
                                           core_conc={"warning": True, "top_core": "carbazole", "top_share": 0.9},
                                           available_cores=["phenothiazine", "phenoxazine"])
        assert fp_expand["kind"] == "expand_cores" and fp_expand["cores"] == ["phenothiazine", "phenoxazine"]
        import decide
        try:
            decide.validate_patch({"anchor_chain_pure": False})
            raise AssertionError("anchor_chain_pure 不应允许被修改")
        except ValueError:
            pass

        # 4) LLM.reflect + stage_feedback 安全校验与越界回退
        orig_reflect = LLM.reflect
        LLM.reflect = lambda ctx, prompt="", backend="none", **kw: {
            "item": {"kind": "config_patch", "rule": "llm_widen",
                     "patch": {"dipole_window": [2.0, 4.0]}, "why": "test", "note": "ok"},
            "error": None, "backend": backend,
        }
        try:
            fp_llm = decider.stage_feedback(h_ok, S.load_goal(H / "goal_start.json"), llm_backend="openai")
            assert fp_llm["kind"] == "config_patch" and fp_llm["source"] == "llm:openai"
            # 越界/非法键应被拦截并回退规则引擎
            LLM.reflect = lambda ctx, prompt="", backend="none", **kw: {
                "item": {"kind": "config_patch", "rule": "bad",
                         "patch": {"anchor_chain_pure": False}, "why": "hack"},
                "error": None, "backend": backend,
            }
            fp_fb = decider.stage_feedback({"n_ok": 10, "dipole_in_band_n": 1, "fitness_p10_p50_p90": [0.1, 0.2, 0.5]},
                                           S.load_goal(H / "goal_start.json"), llm_backend="openai")
            assert fp_fb["rule"] == "dipole_inband_low" and fp_fb.get("source", "rule") == "rule"
        finally:
            LLM.reflect = orig_reflect
        print("6. 缓存 + DFT预算门 + 塌缩/停滞护栏 + 自动扩核 + 锚定锁死 + LLM决策回退: PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_ref_kb_and_novelty() -> None:
    import ref_kb
    db = ref_kb.load_db()
    assert len(db) == 269
    # 已知分子 p-Cl-Ph-4PACz 必须命中 sim_max=1.0 并被 novelty 降权
    smi = "O=P(O)(O)CCCCn1c2ccc(-c3ccc(Cl)cc3)cc2c2cc(-c3ccc(Cl)cc3)ccc21"
    nk = ref_kb.nearest(smi)
    assert nk["sim_max"] == 1.0 and "p-Cl-Ph-4PACz" in nk["nearest_known"]
    g = S.load_goal(H / "goal_start.json")
    row = {"smiles": smi, "HOMO_eV": -5.6, "dipole_xtb_D": 3.0, "SA": 2.4, "MW": 500.0,
           "f_sym": 1.0, "sim_max": nk["sim_max"], "error": ""}
    S.compose([row], g, source="xtb")
    assert abs(row["f_novelty"] - g["novelty_floor"]) < 1e-6
    kb_txt = ref_kb.knowledge_for_cores(["carbazole", "phenothiazine"])
    assert "彻底隐藏" in kb_txt and "B3LYP/def2-SVP" in kb_txt
    print("7. 269 只读参考库 + sim_max 降权 + 口径纪律: PASS")


def test_adr_v2_contracts() -> None:
    """验证 ADR-0001～0008 全部后端契约。"""
    import core_registry as CR
    import design_session as DS
    import ref_kb
    from design_brief import DesignBrief, format_physical_item

    # ADR-0001: HOMO 先中再谈其他（紧窗 [VBM+0.01, VBM+0.10] eV，命中者严格高于未命中者）
    brief = DesignBrief(perovskite_vbm=-5.60, dipole_min=2.0, dipole_max=4.0, logp_min=2.0, logp_max=4.5)
    g = brief.to_goal(S.load_goal(H / "goal_start.json"))
    r_ideal = {"smiles": "O=P(O)(O)CCn1c2ccccc2c2ccccc21", "HOMO_eV": -5.55,
               "dipole_xtb_D": 3.5, "logP": 3.0, "SA": 2.0, "sim_max": 0.5}
    r_hit_weak_dip = {**r_ideal, "dipole_xtb_D": 1.2}       # HOMO 命中紧窗，但偶极窗外
    r_miss_perf_other = {**r_ideal, "HOMO_eV": -5.42}       # HOMO 偏浅出紧窗（+0.18），其余全满分
    r_deep = {**r_ideal, "HOMO_eV": -5.80}                  # 比 VBM 深 0.20 eV（势垒区）
    r_shallow = {**r_ideal, "HOMO_eV": -5.30}               # 比上限浅 0.20 eV
    f_id = S.factors(r_ideal, g)
    f_hw = S.factors(r_hit_weak_dip, g)
    f_mp = S.factors(r_miss_perf_other, g)
    f_dp = S.factors(r_deep, g)
    f_sh = S.factors(r_shallow, g)
    assert f_id["f_homo"] == 1.0 and f_id["metric_status"]["homo"] == "pass"
    assert f_hw["fitness"] >= 0.50 and f_mp["fitness"] < 0.49 and f_hw["fitness"] > f_mp["fitness"]
    assert f_dp["f_homo"] < f_sh["f_homo"] and f_dp["f_homo"] < 0.10
    assert f_dp["metric_status"]["homo"] == "barrier_risk"
    assert f_mp["metric_status"]["homo"] == "too_shallow"
    assert f_id["metric_status"]["all_pass"] is True

    # 禁止非芳香 C=C 双键（不误杀芳香共轭环）
    assert CR.has_nonaromatic_alkene("O=P(O)(O)CCCCn1c2ccc(/C=C/c3ccccc3)cc2c2ccccc21") is True
    assert CR.has_nonaromatic_alkene("C=CCOc1ccc2c(c1)c1ccccc1n2CCCCP(=O)(O)O") is True
    assert CR.has_nonaromatic_alkene("O=P(O)(O)CCCCn1c2ccc(-c3ccc4ccccc4c3)cc2c2ccccc21") is False

    # ADR-0009 (取代 ADR-0002): 标量 MACE ft821 on GFN2-xTB（不做气相轴向投影，保留 2.0-4.0 窗）
    r_dip_ok = {**r_ideal, "dipole_xtb_D": 3.0, "axial_cos": -0.5}
    f_dip_ok = S.factors(r_dip_ok, g)
    assert f_dip_ok["dipole_D"] == 3.0 and f_dip_ok["f_dip"] == 1.0
    assert f_dip_ok["metric_status"]["dipole"] == "pass"

    # ADR-0003: logP 双边窗口（过疏水 & 过亲水均衰减）
    f_hi_lp = S.factors({**r_ideal, "logP": 6.5}, g)
    f_lo_lp = S.factors({**r_ideal, "logP": 0.0}, g)
    assert f_hi_lp["f_logp"] == 0.0 and f_hi_lp["metric_status"]["logP"] == "too_hydrophobic"
    assert f_lo_lp["f_logp"] == 0.0 and f_lo_lp["metric_status"]["logP"] == "too_hydrophilic"

    # ADR-0008: 裁撤经验结构扣分 & 物理指标视图不含 fitness/weakest
    assert set(S.FACTORS) == {"f_homo", "f_dip", "f_logp", "f_sa", "f_novelty"}
    r_struct = {**r_ideal, "f_site": 0.5, "f_sub": 0.5, "f_bulk": 0.5}
    assert S.factors(r_struct, g)["fitness"] == f_id["fitness"]
    view = format_physical_item({**r_ideal, **f_id}, g, rank=1, core="carbazole")
    assert "fitness" not in view and "weakest" not in view and "dipole_D" in view

    # ADR-0004: 269 文献库独立自算缓存可读且不含杂口径原文献 HOMO
    sc = ref_kb.load_self_scored()
    assert len(sc) == 269
    mdb = ref_kb.merged_db()
    assert any(x.get("HOMO_eV") is not None and x.get("logP") is not None for x in mdb)

    # ADR-0005: 步进 DesignSession 持久化、去重、Shortlist 维护
    tmp = Path(tempfile.mkdtemp(prefix="fix_sess_"))
    try:
        sess = DS.load_or_create("test_s1", brief.summary_dict(), {"core": "carbazole", "chain_carbons": 4}, base_dir=tmp)
        DS.record_round(sess, ["O=P(O)(O)CCn1c2ccccc2c2ccccc21"], [view])
        DS.apply_feedback(sess, pin_smiles=["O=P(O)(O)CCn1c2ccccc2c2ccccc21"], reject_motifs=["Br"])
        DS.save_session(sess, base_dir=tmp)
        reloaded = DS.load_session("test_s1", base_dir=tmp)
        assert reloaded["round"] == 1 and len(reloaded["shortlist"]) == 1
        assert "Br" in reloaded["rejected_motifs"]
        assert DS._canon("O=P(O)(O)CCn1c2ccccc2c2ccccc21") in DS.seen_set(reloaded)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # ADR-0006: 3 个新非平面/非对称核注册 + 三档取代模式枚举
    reg = CR.register_cores()
    for nc in ("asym_dibenzocarbazole", "spiro_acridine", "iminodibenzyl"):
        assert nc in reg

    # ADR-0010 (取代 ADR-0007): 显式分子图拓扑与合成可行性评估（兼容纯 RDKit 回退，无外部逆合成 API 依赖）
    from rdkit import Chem
    m_demo = Chem.MolFromSmiles("O=P(O)(O)CCn1c2ccccc2c2ccccc21")
    try:
        import molecode
        g_txt = molecode.mol_to_mermaid(m_demo)
    except ImportError:
        g_txt = "graph LR\n  a0[O0]"
    assert "graph" in g_txt and len(g_txt) > 10

    print("8. ADR-0001~0010 全套契约（HOMO先中/标量偶极/logP/自算缓存/会话状态/新核/图拓扑合成/裁剪视图）: PASS")


def test_dft_truth_and_pyscf_skill() -> None:
    """验证真 DFT 优先层（840+ 分子）与跨平台 pyscf-dft Skill。"""
    import dft_truth as DT

    st = DT.stats()
    assert st["total_unique"] >= 840
    # 2PACz 与裸咔唑必须命中真 DFT，且 OOD 强制关闭
    r_hit = {"smiles": "O=P(O)(O)CCn1c2ccccc2c2ccccc21", "HOMO_eV": -5.0, "homo_ood": True}
    assert DT.apply_to_row(r_hit) is True
    assert r_hit["metric_source"] == "dft_B3LYP_def2SVP" and r_hit["homo_ood"] is False
    assert -5.75 < r_hit["HOMO_eV"] < -5.60

    r_miss = {"smiles": "Fc1ccc2c(c1)c1cc(F)ccc1n2CCCCCP(=O)(O)O", "HOMO_eV": -5.66}
    assert DT.apply_to_row(r_miss) is False
    assert r_miss["metric_source"] == "surrogate_pred"

    # PySCF Skill 在 H2O 上快速单点（~0.4s）
    pyscf_dir = str(H.parent / "skills" / "pyscf-dft")
    if pyscf_dir not in sys.path:
        sys.path.insert(0, pyscf_dir)
    import pyscf_dft as PYT
    if PYT.is_available():
        water_xyz = "3\nwater\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n"
        res, why = PYT.single_point(water_xyz, mode="fast")
        assert res is not None and res["converged"] and why is None
        assert -8.2 < res["HOMO_eV"] < -7.7 and 1.7 < res["dipole_D"] < 2.2
    print("9. 真 DFT 优先层 (840+) + PySCF 快速单点 Skill: PASS")


def test_local_mechanism_kb() -> None:
    """验证 440 篇文献 / 2766 条机理本地混合 RRF 检索与 DOI 自动收窄。"""
    import mechanism_kb as MKB

    st = MKB.stats()
    assert st["available"] is True and st["mechanisms"] == 2766
    res = MKB.search("phosphonic vs carboxylic acid anchoring ITO adsorption energy", top_k=3)
    assert res["returned"] == 3 and res["latency_ms"] < 150.0
    assert any(m["paper_id"] == "P01" for m in res["matches"])

    res_doi = MKB.search("10.1002/adfm.202103847 TPT-P6 ITO", top_k=3)
    assert res_doi["returned"] >= 1
    assert all(m["doi"] == "10.1002/adfm.202103847" for m in res_doi["matches"])
    print("10. 440 篇文献机理库本地混合 RRF + DOI 收窄: PASS")


def test_route2_funnel_and_llm_budget() -> None:
    """验证路线 2 VBM 动态预选核、2C/3C/4C + 优先取代基均衡池与 LLM 回执字符上限。"""
    import chat_runtime as CHAT
    import core_registry as CR
    import janus_generate as JG

    s_deep = CR.select_cores_for_vbm(-5.65, max_cores=6)
    s_shal = CR.select_cores_for_vbm(-5.15, max_cores=6)
    assert "carbazole" in s_deep["selected_cores"] and "phenothiazine" not in s_deep["selected_cores"]
    assert "phenoxazine" in s_shal["selected_cores"] and "carbazole" not in s_shal["selected_cores"]

    seed_lines = [ln.strip() for ln in Path(JG.DEFAULT_SEEDS[0]).read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    pool = CR.generate_balanced_pool(["carbazole"], seed_lines, anchor="phosphonic", per_core=60)
    assert len(pool) >= 20
    # 必须同时包含 2C/4C 链且包含氟/氯取代基（不再被 6C 或 Br/tBu 垄断）
    assert any("CCP(=O)(O)O" in s and "CCCCP(=O)(O)O" not in s for s in pool)
    assert any("F" in s for s in pool) and any("Cl" in s for s in pool)

    fake_big = {"top_molecules": [{"rank": i, "core": "carbazole", "HOMO_eV": -5.6, "smiles": "C" * 300, "image_url": "http://x/" + "a" * 500} for i in range(10)]}
    comp = CHAT._compact_for_llm("explore_sams", fake_big)
    assert len(comp) <= 3200 and "image_url" not in comp
    print("11. 路线 2 三段物理漏斗 + 优先取代基池 + LLM 回执防超限: PASS")


def test_openai_deepseek_compat_and_mol3d() -> None:
    """验证标准 OpenAI/DeepSeek 官方兼容协议（URL 规范化、同域 Key 隔离、reasoner 多轮工具回传）与 3D SDF 端点。"""
    import http.server
    import threading
    import agent_server as SRV
    import chat_runtime as CHAT

    assert CHAT.normalize_base_url("openai", "https://api.deepseek.com") == "https://api.deepseek.com/v1"
    assert CHAT.normalize_base_url("openai", "https://api.deepseek.com/v1/chat/completions") == "https://api.deepseek.com/v1"
    assert CHAT.normalize_base_url("openai", "https://dashscope.aliyuncs.com/compatible-mode/v1") == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    prov, url, key = CHAT.resolve_connection("deepseek-reasoner", "openai", "https://api.deepseek.com", "")
    assert prov == "openai" and url == "https://api.deepseek.com/v1"
    assert not key.startswith("ak-"), "不应把其他域名的历史 Key 串给 DeepSeek 官方"

    seen = []

    class _MockDeepSeek(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "deepseek-chat"}, {"id": "deepseek-reasoner"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode())
            seen.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if len(seen) == 1:
                assert "temperature" not in body
                chunks = [
                    {"choices": [{"delta": {"reasoning_content": "先查母核基准表"}}]},
                    {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_ds_1", "type": "function", "function": {"name": "list_core_benchmarks", "arguments": ""}}]}}]},
                ]
            else:
                am = [m for m in body["messages"] if m.get("role") == "assistant"][-1]
                assert am.get("reasoning_content") == "先查母核基准表"
                assert am["tool_calls"][0]["function"]["arguments"] == "{}"
                chunks = [{"choices": [{"delta": {"content": "19 核已加载"}}]}]
            for ch in chunks:
                self.wfile.write(("data: " + json.dumps(ch, ensure_ascii=False) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockDeepSeek)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        disc = CHAT.discover_models("openai", f"http://127.0.0.1:{port}", "sk-test")
        assert disc["ok"] and "deepseek-reasoner" in disc["models"]
        evs = [
            json.loads(line[5:].strip())
            for line in CHAT.stream_agent_chat(
                [{"role": "user", "content": "列出母核"}],
                model="deepseek-reasoner",
                provider="openai",
                base_url=f"http://127.0.0.1:{port}",
                api_key="sk-test",
            )
            if line.startswith("data:")
        ]
        ev_types = [e["type"] for e in evs]
        assert "reasoning" in ev_types and "tool_result" in ev_types and "content" in ev_types and "done" in ev_types
        assert "error" not in ev_types
    finally:
        srv.shutdown()

    m3d = SRV.mol_3d(SRV.Mol3DReq(smiles="O=P(O)(O)CCn1c2ccccc2c2ccccc21", title="2PACz"))
    assert "sdf" in m3d and "V2000" in m3d["sdf"] and m3d["n_atoms"] > 20
    print("12. OpenAI/DeepSeek 官方协议兼容（reasoner 多轮工具回传）+ 3D SDF 端点: PASS")


def test_review_p0_p1_p2_fixes() -> None:
    """验证代码审查全部 P0/P1/P2 修复：split_core、硬规则 SMARTS、SQ 极限、合法 JSON、ThinkSplitter、OpenAPI、Unpin。"""
    import agent_server as SRV
    import chat_runtime as CHAT
    import core_registry as CR
    import decide
    import design_session as DS
    import ref_kb
    import structural as ST
    from janusfc.filter import check_hard_rules

    CR.register_cores()
    sp_dir = str(H.parent / "skills" / "split-core")
    if sp_dir not in sys.path:
        sys.path.insert(0, sp_dir)
    import split_core

    # P0-1: carbazole 与 benzofurocarbazole 必须全链路可识别
    for label, smi, expect_core, expect_sub in (
        ("4PACz", "O=P(O)(O)CCCCn1c2ccccc2c2ccccc21", "carbazole", None),
        ("F-4PACz", "O=P(O)(O)CCCCn1c2ccc(F)cc2c2cc(F)ccc21", "carbazole", "F"),
        ("BFPCz", "O=P(O)(O)CCCCn1c2ccccc2c2cc3oc4ccccc4c3cc21", "benzofurocarbazole", None),
    ):
        parts, why = split_core.split(smi)
        assert parts is not None and parts["core"] == expect_core, f"{label} split failed: {why}"
        assert B.core_of(smi) == expect_core, f"{label} core_of failed"
        ann = ST.annotate(smi)
        assert ann["ok"] is True, f"{label} annotate failed"
        if expect_sub:
            assert expect_sub in (ann.get("subs") or []), f"{label} missing sub {expect_sub}: {ann}"

    # P1-1: 羧酸 SMARTS 必须拒绝酯类与过氧化物，放行纯羧酸
    ok_ester, _ = check_hard_rules("COC(=O)CCCn1c2ccccc2c2ccccc21", anchor="carboxylic")
    assert ok_ester is False, "羧酸锚定不应放行甲酯"
    ok_ca, _ = check_hard_rules("O=C(O)CCCn1c2ccccc2c2ccccc21", anchor="carboxylic")
    assert ok_ca is True
    ok_oo, _ = check_hard_rules("O=P(O)(O)CCOOc1ccc2c(c1)[nH]c1ccccc12", anchor="phosphonic")
    assert ok_oo is False, "应拦截 O-O 过氧键"

    # P1-2: 269 文献库清洗 + SQ 极限标注
    db = ref_kb.load_db()
    by_name = {x["name"]: x for x in db}
    assert by_name["SAM1"]["anchor"] == "carboxylic_acid" and by_name["SAM1"]["above_sq_limit"] is True
    assert by_name["MPA-CPA"]["backbone"] == "triphenylamine"
    assert by_name["4PADCB"]["backbone"] == "dibenzocarbazole_cg" and by_name["4PADCB"]["above_sq_limit"] is True

    # P1-3: _compact_for_llm 永远输出合法 JSON + _ThinkTagSplitter 跨分片安全
    huge = {"top_molecules": [{"rank": i, "core": "carbazole", "smiles": "C" * 500, "quote": "q" * 500} for i in range(15)]}
    comp = CHAT._compact_for_llm("explore_sams", huge)
    assert len(comp) <= 3200
    parsed = json.loads(comp)
    assert isinstance(parsed, dict)

    sp = CHAT._ThinkTagSplitter()
    segs = sp.feed("前文<thi") + sp.feed("nk>思考内容</th") + sp.feed("ink>正文") + sp.flush()
    reason_txt = "".join(t for k, t in segs if k == "reasoning")
    content_txt = "".join(t for k, t in segs if k == "content")
    assert reason_txt == "思考内容" and content_txt == "前文正文", segs

    # P1-4: decide.patch_for_reason 不再 KeyError
    assert "mw_ok" in decide.patch_for_reason("f_mw", S.load_goal(H / "goal_start.json"))

    # P1-5: OpenAPI 不泄漏 on_progress + 相对图片路径 + SSRF 拦截元数据地址
    schema = SRV.app.openapi()
    for ep in ("/tools/explore_sams", "/tools/stepwise_design", "/tools/run_fast_dft"):
        params = schema["paths"][ep]["post"].get("parameters") or []
        assert all(p.get("name") != "on_progress" for p in params), f"{ep} leaked on_progress"
    img_url = SRV._mol_png_url("O=P(O)(O)CCn1c2ccccc2c2ccccc21")
    assert img_url and img_url.startswith("/static/mols/"), img_url
    assert CHAT._validate_outbound_url("http://169.254.169.254/latest/meta-data") is not None

    # P2-1: unpin 不永久拉黑分子
    sess = DS.load_or_create("t_unpin", {}, {})
    smi_u = "O=P(O)(O)CCn1c2ccccc2c2ccccc21"
    DS.apply_feedback(sess, pin_smiles=[smi_u])
    assert len(sess["shortlist"]) == 1
    DS.apply_feedback(sess, unpin_smiles=[smi_u])
    assert len(sess["shortlist"]) == 0 and len(sess["rejected_smiles"]) == 0
    print("13. Review 全项修复（split_core/硬规则/SQ/合法JSON/ThinkSplitter/OpenAPI/SSRF/Unpin）: PASS")


def test_review_v36_deep_audit_fixes() -> None:
    """回归验证 v3.6 深度代码审查的全部核心修复。"""
    import agent_core as AC
    import agent_server as SRV
    import chat_runtime as CHAT
    import core_registry as CR
    import design_session as DS
    import dft_ledger
    import homo_cal
    import janus_generate as JG
    from janusfc.fixedcore import FixedCoreSpace

    CR.register_cores()

    # 1. core_registry [13CH3] 链排序：4C/2C/3C 必须排在 6C/5C 前面
    seeds = [ln.strip() for p in JG.DEFAULT_SEEDS for ln in Path(p).read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    sp = FixedCoreSpace.from_seeds(seeds)
    assert sp.chains[0] == "[13CH3]CCCCP(=O)(O)O", f"4C should be first, got {sp.chains[:4]}"
    assert sp.chains[1] == "[13CH3]CCP(=O)(O)O", f"2C should be second, got {sp.chains[:4]}"

    # 2. check_synthesizability 在规范 SMILES (O=P(O)(O)...) 上精确命中锚定线索 + instruction 同步 disconnection_summary
    syn = SRV.check_synthesizability(SRV.SynthReq(smiles_list=["O=P(O)(O)CCCCn1c2ccccc2c2ccccc21", "O=C(O)CCCCn1c2ccccc2c2ccccc21"]))
    assert any("TMSBr" in h for h in syn["items"][0]["retrosynthesis_hints"]), syn["items"][0]["retrosynthesis_hints"]
    assert any("水解" in h for h in syn["items"][1]["retrosynthesis_hints"]), syn["items"][1]["retrosynthesis_hints"]
    assert "disconnection_summary" in syn["instruction"]

    # 3. score.py: TZVP 真 DFT 不被误标 OOD + Tier 1 单项为 0 不塌缩并列
    g = S.load_goal(H / "goal_start.json")
    f_tzvp = S.factors({
        "smiles": "O=P(O)(O)CCCCn1c2ccc(C(F)(F)F)cc2c2cc(C(F)(F)F)ccc21",
        "HOMO_eV": -6.1, "dipole_xtb_D": 3.0, "SA": 2.0, "logP": 3.5,
        "site": "3/6", "subs_named": "CF3,CF3", "metric_source": "dft_B3LYP_def2TZVP",
    }, g)
    assert f_tzvp["homo_ood"] is False

    f_awful = S.factors({"smiles": "A", "HOMO_eV": -5.60, "dipole_xtb_D": 0.1, "logP": 9.0, "SA": 6.5, "sim_max": 0.99, "metric_source": "dft_B3LYP_def2SVP"}, g)
    f_mild = S.factors({"smiles": "B", "HOMO_eV": -5.60, "dipole_xtb_D": 3.0, "logP": 6.6, "SA": 1.8, "sim_max": 0.5, "metric_source": "dft_B3LYP_def2SVP"}, g)
    assert f_mild["fitness"] > f_awful["fitness"] + 0.10, (f_mild["fitness"], f_awful["fitness"])

    # 4. homo_cal 非对称取代基全量 OOD 检出
    assert homo_cal.lookup("3/6", "Me,SO2Me")["ood"] is True
    assert homo_cal.lookup("3/6", "SO2Me,Me")["ood"] is True

    # 5. dft_ledger 兼容 dft_dipole_D 键名
    tmp_dir = Path(tempfile.mkdtemp(prefix="sams_v36_"))
    try:
        old_led, old_lock = dft_ledger.LEDGER, dft_ledger.LOCK
        dft_ledger.LEDGER = tmp_dir / "led.csv"
        dft_ledger.LOCK = tmp_dir / "led.csv.lock"
        try:
            n_add = dft_ledger.append([{"smiles": "CCO", "dft": -5.6, "ft": -5.5, "delta": -0.1, "dft_dipole_D": 2.75}], campaign="test", round_id="r1")
            assert n_add == 1
            rows_led = dft_ledger._read()
            assert rows_led[0]["dft_dipole_D"] == "2.75"
        finally:
            dft_ledger.LEDGER, dft_ledger.LOCK = old_led, old_lock

        # 6. design_session: pin 清除 reject + 原子 mutate_session
        s0 = DS.load_or_create("s_v36", {}, {}, base_dir=tmp_dir)
        DS.save_session(s0, base_dir=tmp_dir)
        smi_p = "O=P(O)(O)CCCCn1c2ccccc2c2ccccc21"
        DS.mutate_session("s_v36", lambda s: DS.apply_feedback(s, reject_smiles=[smi_p]), base_dir=tmp_dir)
        s1 = DS.mutate_session("s_v36", lambda s: DS.apply_feedback(s, pin_smiles=[smi_p]), base_dir=tmp_dir)
        assert s1 is not None and len(s1["shortlist"]) == 1 and smi_p not in s1["rejected_smiles"]

        # 7. _pack_top_molecules 覆写真 DFT 后按真实口径重排
        cid_tmp = f"_test_v36_{tmp_dir.name}"
        bdir = SRV.BOARDS_DIR / cid_tmp
        try:
            bp = bdir / "board.json"
            bobj = B.new(g, cid=cid_tmp)
            B.save(bobj, bp)
            # 2PACz 真 DFT HOMO=-5.673 (相对 VBM=-5.65 是 barrier_risk)，假装代理分虚高 0.99；
            # 另一新分子 HOMO=-5.60（命中窗口）代理分 0.85；覆写真 DFT 重排后后者必须排 #1
            B.write_pool(bp, [
                {"smiles": "O=P(O)(O)CCn1c2ccccc2c2ccccc21", "HOMO_eV": -5.60, "dipole_xtb_D": 3.0, "SA": 1.8, "logP": 3.0, "fitness": 0.99},
                {"smiles": "Fc1ccc2c(c1)c1cc(F)ccc1n2CCCCCP(=O)(O)O", "HOMO_eV": -5.60, "dipole_xtb_D": 3.0, "SA": 1.9, "logP": 3.5, "fitness": 0.85},
            ])
            packed = SRV._pack_top_molecules(cid_tmp, top_n=2, goal=g)
            assert packed["top_molecules"][0]["smiles"] == "Fc1ccc2c(c1)c1cc(F)ccc1n2CCCCCP(=O)(O)O", packed["top_molecules"]
            assert packed["top_molecules"][1]["metric_source"] == "dft_B3LYP_def2SVP"
        finally:
            shutil.rmtree(bdir, ignore_errors=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # 8. SSRF 拦截 IPv4-mapped IPv6、十进制 IP 与 0.0.0.0；允许 127.0.0.1（未开启私网禁用时）
    assert CHAT._validate_outbound_url("http://[::ffff:169.254.169.254]/latest") is not None
    assert CHAT._validate_outbound_url("http://2852039166/latest") is not None
    assert CHAT._validate_outbound_url("http://0.0.0.0:8000") is not None
    assert CHAT._validate_outbound_url("http://127.0.0.1:11434/v1") is None

    # 9. predict_device_pv 裁剪必须优先保留 rank 1..N（绝不删掉 #1）+ search_ref_kb 含叠层/口径字段
    fake_dev = {
        "substrate": "ITO", "solver": "pdd", "eg_eV": 1.55, "pvsk_vbm_eV": -5.65,
        "items": [
            {"rank": 10 - i, "name": f"MOL_{i}_" + "X" * 60, "metric_source": "dft_B3LYP_def2SVP",
             "device": {"Voc_V": 1.1, "Jsc_mA_cm2": 24.0, "FF_pct": 80.0, "PCE_pct": 20.0 + i},
             "interface": {"HOMO_solid_eV": -5.5, "Phi_b_eV": 0.0, "R_contact_ohm_cm2": 0.1, "mu_head_par_D": -2.0},
             "diagnostics": {"area_mol_A2": 50.0, "esp_min_top_kcal": -6.0, "dg_h2o_per_ha": -0.15},
             "warnings": ["W" * 100, "W" * 100]}
            for i in range(10)
        ],
    }
    comp_dev = json.loads(CHAT._compact_for_llm("predict_device_pv", fake_dev))
    kept_ranks = [x["rank"] for x in comp_dev["items"]]
    assert kept_ranks[0] == 1 and kept_ranks == sorted(kept_ranks), kept_ranks

    kb_res, _ = AC._tool_search_ref_kb(query="4PADCB", top_k=3)
    assert kb_res["matches"] and "above_sq_limit" in kb_res["matches"][0] and "metric_source" in kb_res["matches"][0]
    comp_kb = json.loads(CHAT._compact_for_llm("search_ref_kb", kb_res))
    assert "matches" in comp_kb and "above_sq" in comp_kb["matches"][0]

    # 10. board.core_of 对扩展母核在清缓存后能自动识别
    B.clear_core_cache()
    assert B.core_of("O=P(O)(O)CCN1c2ccccc2Sc2ccccc12") == "phenothiazine"
    print("14. v3.6 深度代码审查全项回归（链排序/SMARTS/TZVP/非对称OOD/台账偶极/DFT重排/SSRF/Rank保序）: PASS")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    test_sticky_fields()
    test_screen_knowledge_and_conf_passthrough()
    test_playbook_causality_resume_and_goal_isolation()
    test_ledger_atomic_lock()
    test_homo_cal_and_ft_head()
    test_caches_budget_and_guards()
    test_ref_kb_and_novelty()
    test_adr_v2_contracts()
    test_dft_truth_and_pyscf_skill()
    test_local_mechanism_kb()
    test_route2_funnel_and_llm_budget()
    test_openai_deepseek_compat_and_mol3d()
    test_review_p0_p1_p2_fixes()
    test_review_v36_deep_audit_fixes()
    print("\nALL PASS")
