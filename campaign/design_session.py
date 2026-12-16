"""design_session.py — 步进协同设计的持久化状态机（ADR-0005）。

每个会话落盘到 `campaign/sessions/<session_id>.json`，记录：
  - `brief`: 关联的 DesignBrief 字典
  - `base_spec`: 当前母核、链长、锚定基团与取代模式（symmetric / mono / asymmetric）
  - `seen_smiles`: 跨轮已展示/已评估的 canonical SMILES 集合（天然翻页去重）
  - `shortlist`: 用户钦点保留的短名单分子（可直接送逆合成审查或 DFT 验真）
  - `rejected_smiles` / `rejected_motifs`: 用户否决的分子与取代基关键词
  - `history`: 轮次轨迹
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

from rdkit import Chem

HERE = Path(__file__).resolve().parent
SESSIONS_DIR = HERE / "sessions"
_LOCK = threading.RLock()


def _sanitize_id(session_id: Optional[str]) -> str:
    raw = (session_id or "").strip()
    safe = "".join(c for c in raw if c.isalnum() or c in ("_", "-"))[:48]
    return safe or f"sw_{uuid.uuid4().hex[:8]}"


def _canon(smi: str) -> str:
    s = (smi or "").strip()
    if not s:
        return ""
    mol = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(mol) if mol is not None else s


def _path(session_id: str, base_dir: Path = SESSIONS_DIR) -> Path:
    return base_dir / f"{_sanitize_id(session_id)}.json"


def load_session(session_id: str, base_dir: Path = SESSIONS_DIR) -> Optional[dict]:
    p = _path(session_id, base_dir)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:                                 # noqa: BLE001
        return None


def save_session(sess: dict, base_dir: Path = SESSIONS_DIR) -> Path:
    with _LOCK:
        base_dir.mkdir(parents=True, exist_ok=True)
        sess["session_id"] = _sanitize_id(sess.get("session_id"))
        sess["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        p = _path(sess["session_id"], base_dir)
        tmp = p.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
        tmp.write_text(json.dumps(sess, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, p)
        return p


def load_or_create(session_id: Optional[str], brief: dict, base_spec: dict,
                   base_dir: Path = SESSIONS_DIR) -> dict:
    if session_id:
        existing = load_session(session_id, base_dir)
        if existing is not None:
            existing["brief"] = brief
            existing["base_spec"] = base_spec
            return existing
    sid = _sanitize_id(session_id)
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    return {
        "session_id": sid,
        "created": now,
        "updated": now,
        "brief": brief,
        "base_spec": base_spec,
        "round": 0,
        "seen_smiles": [],
        "shortlist": [],
        "rejected_smiles": [],
        "rejected_motifs": [],
        "items_cache": {},
        "history": [],
    }


def mutate_session(session_id: str, mutator, base_dir: Path = SESSIONS_DIR) -> Optional[dict]:
    """在全局会话锁下原子执行 读 -> 修改 -> 写，防止并发更新 Shortlist 丢数据。"""
    with _LOCK:
        sess = load_session(session_id, base_dir)
        if sess is None:
            return None
        mutator(sess)
        save_session(sess, base_dir)
        return sess


def apply_feedback(sess: dict, *,
                   pin_smiles: list[str] | None = None,
                   unpin_smiles: list[str] | None = None,
                   reject_smiles: list[str] | None = None,
                   reject_motifs: list[str] | None = None) -> dict:
    """将本轮用户钦点（pin）、仅移出短名单（unpin）与明确否决（reject）写入会话记忆。"""
    shortlist_by_can = {_canon(x["smiles"]): x for x in sess.get("shortlist") or [] if x.get("smiles")}
    cache = sess.get("items_cache") or {}
    rej_smis = set(sess.get("rejected_smiles") or [])

    for smi in (pin_smiles or []):
        can = _canon(smi)
        if not can:
            continue
        rej_smis.discard(can)
        if can not in shortlist_by_can:
            item = dict(cache.get(can) or {"smiles": can})
            item["smiles"] = can
            item["pinned_round"] = sess.get("round", 0)
            shortlist_by_can[can] = item

    for smi in (unpin_smiles or []):
        can = _canon(smi)
        if can:
            shortlist_by_can.pop(can, None)

    for smi in (reject_smiles or []):
        can = _canon(smi)
        if can:
            rej_smis.add(can)
            shortlist_by_can.pop(can, None)

    rej_motifs = list(sess.get("rejected_motifs") or [])
    existing_lower = {m.lower() for m in rej_motifs}
    for m in (reject_motifs or []):
        m_clean = (m or "").strip()
        if m_clean and m_clean.lower() not in existing_lower:
            rej_motifs.append(m_clean)
            existing_lower.add(m_clean.lower())

    sess["shortlist"] = list(shortlist_by_can.values())
    sess["rejected_smiles"] = sorted(rej_smis)
    sess["rejected_motifs"] = rej_motifs
    return sess


def seen_set(sess: dict) -> set[str]:
    return set(sess.get("seen_smiles") or []) | set(sess.get("rejected_smiles") or [])


def record_round(sess: dict, evaluated_smiles: list[str], shown_items: list[dict]) -> dict:
    sess["round"] = int(sess.get("round") or 0) + 1
    seen = list(sess.get("seen_smiles") or [])
    seen_s = set(seen)
    for smi in evaluated_smiles:
        can = _canon(smi)
        if can and can not in seen_s:
            seen.append(can)
            seen_s.add(can)
    sess["seen_smiles"] = seen

    cache = sess.setdefault("items_cache", {})
    for it in shown_items:
        can = _canon(it.get("smiles") or "")
        if can:
            cache[can] = {k: v for k, v in it.items() if k != "rank"}

    sess.setdefault("history", []).append({
        "round": sess["round"],
        "base_spec": dict(sess.get("base_spec") or {}),
        "evaluated_count": len(evaluated_smiles),
        "shown_smiles": [_canon(it.get("smiles") or "") for it in shown_items],
    })
    return sess


def list_sessions(base_dir: Path = SESSIONS_DIR) -> list[dict]:
    if not base_dir.is_dir():
        return []
    out = []
    for p in base_dir.glob("*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            out.append({
                "session_id": d.get("session_id", p.stem),
                "updated": d.get("updated", ""),
                "round": d.get("round", 0),
                "base_spec": d.get("base_spec") or {},
                "seen_count": len(d.get("seen_smiles") or []),
                "shortlist_count": len(d.get("shortlist") or []),
            })
        except Exception:                             # noqa: BLE001
            continue
    out.sort(key=lambda x: x.get("updated", ""), reverse=True)
    return out
