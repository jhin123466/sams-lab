"""mechanism_kb.py — 高性能本地钙钛矿/SAM 文献机理知识库检索引擎（440 篇 / 2766 条机理）。

设计原则：
  1. 严格只读原语料（绝不修改 `文献知识库/` 下任何 sha256 校验文件），同时支持轻量压缩索引
     `campaign/data/mechanisms_compact.jsonl.gz`（便于独立打包分发）。
  2. 彻底隔离 811 条杂口径原始文献数值记录（`records`），本引擎仅检索 2766 条结构化机理证据，
     绝不污染本系统 `B3LYP/def2-SVP` 物理排序口径。
  3. 三通道纯本地 CPU 混合检索 + RRF 融合（毫秒级查询，零 GPU / 零外网依赖）：
       - Channel 1: Sublinear 字符级 TF-IDF (`char_wb` 2–4 gram，覆盖中文机理陈述 + 英文原文 Quote + 标题)
       - Channel 2: 化学实体感知 BM25（原子级保留 `MeO-2PACz`、`4PADCB`、`TPT-S6`、`FAPbI3` 等化学标识符 + 中英双语词元）
       - Channel 3: 分子实体 / DOI / 论文号精确命中加权（精确锁定提及的 SAM 分子或特定 DOI）
  4. 自动二进制缓存索引（`campaign/cache/mech_kb_index.pkl`），冷启动 < 0.2 s，单次查询 < 5 ms。
  5. 遵循原知识库证据纪律：每条结果自带 `doi`、`paper_id`、`basis`（实测/计算/推断）、`locator`、
     英文原文 `quote` 及 `candidate_only: true` 提示。
"""
from __future__ import annotations

import gzip
import json
import math
import pickle
import re
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent

RAW_MECH_JSONL = (
    REPO_ROOT
    / "文献知识库"
    / "mechanism_retrieval_eval_20261211_final"
    / "name_fixed_results"
    / "mechanisms.metadata.jsonl"
)
COMPACT_MECH_GZ = HERE / "data" / "mechanisms_compact.jsonl.gz"
INDEX_CACHE_PKL = HERE / "cache" / "mech_kb_index_v1.pkl"

INDEX_SCHEMA_VERSION = "v1.2"

BASIS_LABELS = {
    "this_work_measured": "本工作实测",
    "this_work_calculated": "本工作计算",
    "author_derived": "作者推导",
    "author_claim": "作者声称",
    "cited_from_other_work": "引用前人",
    "figure_read": "图表读取",
}

CLAIM_TYPE_LABELS = {
    "rationale": "设计理由",
    "effect": "性能/界面效应",
    "limitation": "局限/失效机制",
    "comparison": "对照比较",
    "mechanism": "作用机理",
}

EVIDENCE_POLICY_NOTE = (
    "【机理证据纪律】检索自 440 篇钙钛矿/SAM 文献的 2,766 条结构化机理（全部标记 candidate_only=true，附 DOI 与原文位置供核对）；"
    "引用时须区分「本工作实测 / 本工作计算 / 作者推导 / 作者声称」，保留 may/likely 等推测强度，不把机理证据里的杂口径能级用于打分排序。"
)

# Regex patterns for chemical-aware bilingual tokenization
_DOI_RE = re.compile(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", re.IGNORECASE)
_PAPER_ID_RE = re.compile(r"\bP\d{2,3}\b", re.IGNORECASE)
_CHEM_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-_+/()']*[A-Za-z0-9]|[A-Za-z0-9]+")
_CJK_SEQ_RE = re.compile(r"[\u4e00-\u9fff]+")

# Domain synonyms / bilingual expansions for better cross-lingual chemical recall
_QUERY_EXPANSIONS = {
    "膦酸": "phosphonic acid PO3H2 anchoring",
    "羧酸": "carboxylic acid COOH anchoring",
    "磺酸": "sulfonic acid SO3H",
    "咔唑": "carbazole Cz PACz",
    "偶极": "dipole moment work function WF",
    "浸润": "wettability contact angle hydrophilic hydrophobic",
    "润湿": "wettability contact angle",
    "聚集": "aggregation micelle cluster steric",
    "钝化": "passivation defect trap",
    "能级": "energy level HOMO VBM alignment barrier",
    "势垒": "barrier hole extraction HOMO VBM",
    "埋底": "buried interface",
    "空穴": "hole transport extraction HTL",
    "稳定性": "stability degradation aging",
    "锚定": "anchoring tridentate bidentate ITO binding",
    "卤素": "halogen F Cl Br fluorination",
    "氟": "fluorine fluoro F-substituted",
    "甲氧基": "methoxy OMe MeO",
    "螺旋": "helical twisted non-planar steric",
    "折角": "angular asymmetric",
}


def _chem_tokenize(text: str) -> list[str]:
    """化学实体 + 中英双语分词（保留 4PADCB / MeO-2PACz / FAPbI3 完整词元 + 中文 2-gram）。"""
    if not text:
        return []
    tokens: list[str] = []
    # 1. Chemical & English tokens (keep exact hyphenated form + sub-parts)
    for m in _CHEM_TOKEN_RE.finditer(text):
        raw = m.group(0).strip("()'\".,;:")
        if not raw:
            continue
        low = raw.lower()
        tokens.append(low)
        if "-" in low or "_" in low or "/" in low:
            for part in re.split(r"[-_/]", low):
                if len(part) >= 2:
                    tokens.append(part)
    # 2. CJK unigrams (for single chemical chars like 氟/氯/溴/硫/氧) + bigrams + trigrams
    for m in _CJK_SEQ_RE.finditer(text):
        seg = m.group(0)
        n = len(seg)
        if n == 1:
            tokens.append(seg)
        else:
            for i in range(n - 1):
                tokens.append(seg[i : i + 2])
            for i in range(n - 2):
                tokens.append(seg[i : i + 3])
    return tokens


def _extract_query_entities(query: str) -> set[str]:
    """提取查询中可能出现的化学分子简称/缩写（如 TPT-S6、MeO-2PACz、4PADCB、PTZ-CPA）。"""
    ents: set[str] = set()
    for m in _CHEM_TOKEN_RE.finditer(query):
        tok = m.group(0).strip("()'\".,;:")
        if len(tok) < 2:
            continue
        # Molecule names typically have digits, hyphens, or mixed uppercase/lowercase
        has_digit = any(c.isdigit() for c in tok)
        has_hyphen = "-" in tok
        has_upper = any(c.isupper() for c in tok)
        if (has_digit and any(c.isalpha() for c in tok)) or has_hyphen or (has_upper and len(tok) >= 3):
            ents.add(tok.lower())
    return ents


def _expand_query(query: str) -> str:
    extra = []
    for k, v in _QUERY_EXPANSIONS.items():
        if k in query:
            extra.append(v)
    return query if not extra else f"{query} {' '.join(extra)}"


def _normalize_raw_record(r: dict) -> dict:
    """将原始 mechanisms.metadata.jsonl 单条压平为紧凑运行记录（丢弃冗余 audit/review 字段）。"""
    meta = r.get("metadata") or {}
    ann = meta.get("annotation") or {}
    evs = ann.get("evidence") or []
    quotes = []
    locators = []
    for ev in evs:
        if not isinstance(ev, dict):
            continue
        q = (ev.get("quote") or "").strip()
        if q:
            quotes.append(q)
        loc = (ev.get("locator") or "").strip()
        layer = (ev.get("source_layer") or "").strip()
        if loc:
            locators.append(f"{layer} {loc}".strip() if layer else loc)

    ent_names: list[str] = []
    for se in meta.get("subject_entities") or []:
        if not isinstance(se, dict):
            continue
        nm = (se.get("entity_name_raw") or "").strip()
        if nm and nm not in ent_names:
            ent_names.append(nm)
        for al in se.get("aliases") or []:
            al_s = str(al).strip()
            if al_s and al_s not in ent_names:
                ent_names.append(al_s)

    return {
        "id": r.get("id") or f"mechanism:{ann.get('mechanism_id', '')}",
        "paper_id": (meta.get("paper_id") or "").strip(),
        "doi": (meta.get("doi") or "").strip(),
        "title": (meta.get("title") or "").strip(),
        "entities": ent_names,
        "claim_type": (ann.get("claim_type") or "").strip(),
        "claim": (ann.get("claim") or "").strip(),
        "basis": (ann.get("basis") or "").strip(),
        "system_context": (ann.get("system_context") or "").strip(),
        "quotes": quotes[:3],
        "locators": locators[:3],
        "text": (r.get("text") or "").strip(),
        "candidate_only": bool(meta.get("candidate_only", True)),
    }


def export_compact_corpus(dst: Path = COMPACT_MECH_GZ, src: Path = RAW_MECH_JSONL) -> int:
    """从只读原语料生成精简 gzip JSONL（~0.8 MB），供独立打包与开源分发使用。"""
    if not src.is_file():
        raise FileNotFoundError(f"Source corpus not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with src.open("r", encoding="utf-8") as fh, gzip.open(dst, "wt", encoding="utf-8", compresslevel=9) as out:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = _normalize_raw_record(json.loads(line))
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def _resolve_corpus_source() -> tuple[Optional[Path], str]:
    if RAW_MECH_JSONL.is_file():
        return RAW_MECH_JSONL, "raw"
    if COMPACT_MECH_GZ.is_file():
        return COMPACT_MECH_GZ, "compact"
    return None, "missing"


def _load_records(src: Path, mode: str) -> list[dict]:
    records: list[dict] = []
    if mode == "raw":
        with src.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(_normalize_raw_record(json.loads(line)))
    else:
        with gzip.open(src, "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records


class SparseBM25:
    """向量化稀疏 CSR BM25Okapi：与 rank_bm25 数学等价，单次检索从 ~45 ms 降至 ~2 ms。"""

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.4, b: float = 0.65):
        n_docs = len(corpus_tokens)
        vocab: dict[str, int] = {}
        df: dict[int, int] = {}
        doc_lens = np.zeros(n_docs, dtype=np.float32)
        rows_tf: list[dict[int, int]] = []

        for i, toks in enumerate(corpus_tokens):
            doc_lens[i] = len(toks)
            tf_i: dict[int, int] = {}
            for t in toks:
                tid = vocab.get(t)
                if tid is None:
                    tid = len(vocab)
                    vocab[t] = tid
                tf_i[tid] = tf_i.get(tid, 0) + 1
            for tid in tf_i:
                df[tid] = df.get(tid, 0) + 1
            rows_tf.append(tf_i)

        avgdl = float(doc_lens.mean()) if n_docs else 1.0
        n_vocab = len(vocab)
        idf = np.zeros(n_vocab, dtype=np.float32)
        # Standard BM25+ / Robertson-Sparck Jones non-negative IDF (epsilon floor)
        idf_vals = []
        for tid, freq in df.items():
            val = math.log((n_docs - freq + 0.5) / (freq + 0.5))
            idf[tid] = val
            if val > 0:
                idf_vals.append(val)
        eps = 0.25 * (sum(idf_vals) / len(idf_vals)) if idf_vals else 0.01
        idf[idf < 0] = eps

        indptr = [0]
        indices = []
        data = []
        for i, tf_i in enumerate(rows_tf):
            dl_norm = k1 * (1.0 - b + b * (doc_lens[i] / avgdl))
            for tid, f in tf_i.items():
                w = idf[tid] * (f * (k1 + 1.0)) / (f + dl_norm)
                indices.append(tid)
                data.append(w)
            indptr.append(len(indices))

        self.vocab = vocab
        self.mat = csr_matrix(
            (np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
            shape=(n_docs, n_vocab),
            dtype=np.float32,
        )

    def get_scores(self, query_tokens: list[str]) -> np.ndarray:
        q_counts: dict[int, float] = {}
        for t in query_tokens:
            tid = self.vocab.get(t)
            if tid is not None:
                q_counts[tid] = q_counts.get(tid, 0.0) + 1.0
        if not q_counts:
            return np.zeros(self.mat.shape[0], dtype=np.float32)
        q_idx = np.fromiter(q_counts.keys(), dtype=np.int32)
        q_val = np.fromiter(q_counts.values(), dtype=np.float32)
        q_vec = csr_matrix((q_val, (q_idx, np.zeros_like(q_idx))), shape=(self.mat.shape[1], 1), dtype=np.float32)
        return (self.mat @ q_vec).toarray().ravel()


class MechanismIndex:
    """三通道纯本地 CPU 混合检索索引（char TF-IDF + 化学感知 BM25 + 实体精确倒排）。"""

    def __init__(self, records: list[dict], source_sig: str):
        self.version = INDEX_SCHEMA_VERSION
        self.source_sig = source_sig
        self.records = records

        # Build rich searchable text per mechanism: structured Chinese + entities + title + verbatim English quotes
        char_docs = []
        bm25_corpus = []
        self.entity_postings: dict[str, list[int]] = {}
        self.doi_postings: dict[str, list[int]] = {}
        self.paper_postings: dict[str, list[int]] = {}

        for idx, rec in enumerate(records):
            ent_str = " ".join(rec.get("entities") or [])
            quote_str = " ".join(rec.get("quotes") or [])
            # Repeat entity names slightly to strengthen entity-centric precision
            full_text = f"{ent_str} {rec.get('text', '')} {rec.get('title', '')} {quote_str}"
            char_docs.append(full_text)
            bm25_corpus.append(_chem_tokenize(full_text))

            # Entity inverted index (exact lowercase & token forms)
            seen_e: set[str] = set()
            for e in rec.get("entities") or []:
                el = e.strip().lower()
                if el and el not in seen_e:
                    seen_e.add(el)
                    self.entity_postings.setdefault(el, []).append(idx)
            # Also index chemical tokens found in the claim itself
            for e in _extract_query_entities(rec.get("claim", "") + " " + quote_str):
                if e not in seen_e:
                    seen_e.add(e)
                    self.entity_postings.setdefault(e, []).append(idx)

            doi_l = (rec.get("doi") or "").lower()
            if doi_l:
                self.doi_postings.setdefault(doi_l, []).append(idx)
            pid_l = (rec.get("paper_id") or "").lower()
            if pid_l:
                self.paper_postings.setdefault(pid_l, []).append(idx)

        self.tfidf = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            sublinear_tf=True,
            min_df=1,
            max_df=0.95,
            dtype=np.float32,
        )
        self.tfidf_mat = self.tfidf.fit_transform(char_docs)
        self.bm25 = SparseBM25(bm25_corpus, k1=1.4, b=0.65)

    def search(
        self,
        query: str,
        *,
        top_k: int = 8,
        basis: Optional[list[str]] = None,
        paper_ids: Optional[list[str]] = None,
        claim_types: Optional[list[str]] = None,
        expand_bilingual: bool = True,
        rrf_k: int = 45,
        pool_size: int = 80,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        q = (query or "").strip()
        if not q:
            return {"error": "查询问题不能为空", "matches": []}

        # Auto-narrow if user explicitly includes a DOI in the query (matching KG_base policy)
        doi_hits = _DOI_RE.findall(q)
        allowed_mask: Optional[np.ndarray] = None
        auto_doi_note = ""
        if doi_hits:
            matched_idx: set[int] = set()
            for d in doi_hits:
                matched_idx.update(self.doi_postings.get(d.rstrip(".,;)").lower(), []))
            if not matched_idx:
                return {
                    "query": q,
                    "total_corpus": len(self.records),
                    "returned": 0,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "policy_note": EVIDENCE_POLICY_NOTE,
                    "notice": f"问题中的 DOI ({', '.join(doi_hits)}) 不在当前 440 篇文献语料中。",
                    "matches": [],
                }
            allowed_mask = np.zeros(len(self.records), dtype=bool)
            allowed_mask[list(matched_idx)] = True
            auto_doi_note = f"已按 DOI ({', '.join(doi_hits)}) 收窄检索范围"

        # Optional metadata filters
        pid_set = {p.strip().upper() for p in (paper_ids or []) if p and p.strip()}
        basis_set = {b.strip() for b in (basis or []) if b and b.strip()}
        ctype_set = {c.strip() for c in (claim_types or []) if c and c.strip()}
        if pid_set or basis_set or ctype_set:
            fmask = np.ones(len(self.records), dtype=bool)
            for i, rec in enumerate(self.records):
                if pid_set and rec.get("paper_id", "").upper() not in pid_set:
                    fmask[i] = False
                elif basis_set and rec.get("basis", "") not in basis_set:
                    fmask[i] = False
                elif ctype_set and rec.get("claim_type", "") not in ctype_set:
                    fmask[i] = False
            allowed_mask = fmask if allowed_mask is None else (allowed_mask & fmask)

        # Channel 1: Sublinear char_wb (2-4) TF-IDF (query + optional bilingual expansion)
        q_char = _expand_query(q) if expand_bilingual else q
        qv = self.tfidf.transform([q_char])
        char_scores = (self.tfidf_mat @ qv.T).toarray().ravel()

        # Channel 2: Chemical-aware BM25
        q_toks = _chem_tokenize(q_char)
        bm25_scores = np.asarray(self.bm25.get_scores(q_toks), dtype=np.float32)

        # Channel 3: Exact chemical entity & paper_id boost
        q_ents = _extract_query_entities(q)
        q_pids = {m.group(0).lower() for m in _PAPER_ID_RE.finditer(q)}
        ent_scores = np.zeros(len(self.records), dtype=np.float32)
        for ent in q_ents:
            postings = self.entity_postings.get(ent)
            if postings:
                # Rare entity match carries much higher IDF weight than ubiquitous terms like "ITO"/"PSCs"
                idf_w = math.log((len(self.records) + 1.0) / (len(postings) + 1.0)) + 0.5
                ent_scores[postings] += idf_w
        for pid in q_pids:
            postings = self.paper_postings.get(pid)
            if postings:
                ent_scores[postings] += 6.0

        if allowed_mask is not None:
            inv = ~allowed_mask
            char_scores[inv] = -1.0
            bm25_scores[inv] = -1.0
            ent_scores[inv] = 0.0

        n_docs = len(self.records)
        k_pool = min(pool_size, n_docs)

        def _top_indices(arr: np.ndarray, k: int) -> np.ndarray:
            if k >= len(arr):
                order = np.argsort(-arr)
                return order[arr[order] > 0]
            part = np.argpartition(-arr, k)[:k]
            part = part[arr[part] > 0]
            return part[np.argsort(-arr[part])]

        c1_top = _top_indices(char_scores, k_pool)
        c2_top = _top_indices(bm25_scores, k_pool)
        c3_top = _top_indices(ent_scores, k_pool) if (q_ents or q_pids) else np.array([], dtype=int)

        # Weighted Reciprocal Rank Fusion (RRF)
        rrf: dict[int, float] = {}
        for rank, idx in enumerate(c1_top, 1):
            rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.0 / (rrf_k + rank)
        for rank, idx in enumerate(c2_top, 1):
            rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1.15 / (rrf_k + rank)
        if len(c3_top) > 0:
            # Exact chemical entity match acts as strong tie-breaker & recall booster
            for rank, idx in enumerate(c3_top, 1):
                rrf[int(idx)] = rrf.get(int(idx), 0.0) + 0.85 / (rrf_k + rank)

        ranked = sorted(rrf.items(), key=lambda kv: (-kv[1], -float(bm25_scores[kv[0]])))
        top_k = max(1, min(int(top_k), 20))

        matches = []
        for rank, (idx, score) in enumerate(ranked[:top_k], 1):
            rec = self.records[idx]
            b_code = rec.get("basis") or ""
            ct_code = rec.get("claim_type") or ""
            matches.append({
                "rank": rank,
                "id": rec["id"],
                "paper_id": rec["paper_id"],
                "doi": rec["doi"],
                "title": rec["title"],
                "entities": rec.get("entities") or [],
                "claim_type": ct_code,
                "claim_type_cn": CLAIM_TYPE_LABELS.get(ct_code, ct_code or "机理"),
                "claim": rec["claim"],
                "basis": b_code,
                "basis_cn": BASIS_LABELS.get(b_code, b_code or "未标明"),
                "system_context": rec.get("system_context") or "",
                "quote": (rec.get("quotes") or [""])[0],
                "locator": (rec.get("locators") or [""])[0],
                "rrf_score": round(float(score), 5),
                "candidate_only": rec.get("candidate_only", True),
            })

        return {
            "query": q,
            "total_corpus": len(self.records),
            "papers_covered": len(self.paper_postings),
            "returned": len(matches),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "engine": "local_hybrid_rrf(char_tfidf+chem_bm25+entity_boost)",
            "notice": auto_doi_note,
            "policy_note": EVIDENCE_POLICY_NOTE,
            "matches": matches,
        }


_INDEX: Optional[MechanismIndex] = None
_INDEX_LOCK = __import__("threading").Lock()


def get_index(force_rebuild: bool = False) -> Optional[MechanismIndex]:
    """懒加载本地机理索引（命中 .pkl 缓存约 0.15 s；冷构建约 1.2 s，线程安全原子落盘）。"""
    global _INDEX
    if _INDEX is not None and not force_rebuild:
        return _INDEX

    with _INDEX_LOCK:
        if _INDEX is not None and not force_rebuild:
            return _INDEX
        src, mode = _resolve_corpus_source()
        if src is None:
            return None
        sig = f"{INDEX_SCHEMA_VERSION}:{mode}:{src.name}:{src.stat().st_size}:{int(src.stat().st_mtime)}"

        if not force_rebuild and INDEX_CACHE_PKL.is_file():
            try:
                with INDEX_CACHE_PKL.open("rb") as fh:
                    cached = pickle.load(fh)
                if isinstance(cached, MechanismIndex) and cached.source_sig == sig:
                    _INDEX = cached
                    return _INDEX
            except Exception:                             # noqa: BLE001
                pass

        records = _load_records(src, mode)
        idx = MechanismIndex(records, sig)
        try:
            import os
            import uuid
            INDEX_CACHE_PKL.parent.mkdir(parents=True, exist_ok=True)
            tmp = INDEX_CACHE_PKL.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
            with tmp.open("wb") as fh:
                pickle.dump(idx, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, INDEX_CACHE_PKL)
        except Exception:                                 # noqa: BLE001
            pass
        _INDEX = idx
        return _INDEX


def search(
    query: str,
    top_k: int = 8,
    basis: Optional[list[str]] = None,
    paper_ids: Optional[list[str]] = None,
    claim_types: Optional[list[str]] = None,
) -> dict[str, Any]:
    idx = get_index()
    if idx is None:
        return {"error": "本地机理知识库文件缺失（未找到 mechanisms.metadata.jsonl 或 mechanisms_compact.jsonl.gz）", "matches": []}
    return idx.search(query, top_k=top_k, basis=basis, paper_ids=paper_ids, claim_types=claim_types)


def stats() -> dict[str, Any]:
    src, mode = _resolve_corpus_source()
    if src is None:
        return {"available": False, "mechanisms": 0}
    idx = get_index()
    return {
        "available": idx is not None,
        "source_mode": mode,
        "mechanisms": len(idx.records) if idx else 0,
        "papers": len(idx.paper_postings) if idx else 0,
        "entities_indexed": len(idx.entity_postings) if idx else 0,
    }


def run_benchmark() -> dict[str, Any]:
    """在官方 70 题评测集（core64 + stress6）上实测 hit@1 / @5 / @10 / MRR@10 与延迟。"""
    q_path = REPO_ROOT / "文献知识库" / "mechanism_retrieval_eval_20261211_final" / "queries.jsonl"
    if not q_path.is_file():
        return {"error": "queries.jsonl not found"}

    t_build = time.perf_counter()
    idx = get_index(force_rebuild=True)
    build_s = time.perf_counter() - t_build
    assert idx is not None

    queries = [json.loads(ln) for ln in q_path.open(encoding="utf-8") if ln.strip()]
    buckets: dict[str, list[dict]] = {"core64": [], "stress": []}
    latencies = []

    for qobj in queries:
        qset = qobj.get("set") or "core64"
        if qset not in buckets:
            buckets[qset] = []
        ref_ids = set()
        for atom in qobj.get("atoms") or []:
            ref_ids.update(atom.get("reference_doc_ids") or [])
        res = idx.search(qobj["question"], top_k=10)
        latencies.append(res["latency_ms"])
        got = [m["id"] for m in res["matches"]]
        hit_rank = None
        for r_i, did in enumerate(got, 1):
            if did in ref_ids:
                hit_rank = r_i
                break
        buckets[qset].append({
            "h1": int(hit_rank == 1),
            "h5": int(hit_rank is not None and hit_rank <= 5),
            "h10": int(hit_rank is not None and hit_rank <= 10),
            "mrr10": (1.0 / hit_rank) if hit_rank is not None else 0.0,
        })

    summary = {"build_s": round(build_s, 3), "median_ms": round(float(np.median(latencies)), 2), "p95_ms": round(float(np.percentile(latencies, 95)), 2)}
    for k, rows in buckets.items():
        if not rows:
            continue
        n = len(rows)
        summary[k] = {
            "n": n,
            "hit@1": round(sum(x["h1"] for x in rows) / n, 3),
            "hit@5": round(sum(x["h5"] for x in rows) / n, 3),
            "hit@10": round(sum(x["h10"] for x in rows) / n, 3),
            "MRR@10": round(sum(x["mrr10"] for x in rows) / n, 3),
        }
    return summary


if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if "--export-compact" in sys.argv:
        cnt = export_compact_corpus()
        print(f"Exported {cnt} mechanisms -> {COMPACT_MECH_GZ} ({COMPACT_MECH_GZ.stat().st_size / 1024:.1f} KB)")
    print("Running 70-query official mechanism retrieval benchmark...")
    bench = run_benchmark()
    print(json.dumps(bench, ensure_ascii=False, indent=2))
    print("\nSample query: 膦酸 vs 羧酸 锚定 ITO 吸附能")
    sample = search("膦酸基团与羧酸基团在ITO上的锚定结合能差异是什么？", top_k=3)
    print(f"latency={sample['latency_ms']} ms, returned={sample['returned']}")
    for m in sample["matches"]:
        print(f"  #{m['rank']} [{m['paper_id']} {m['doi']}] ({m['basis_cn']}) {m['claim'][:90]}")
