#!/usr/bin/env python3
"""llm.py — ③ 的模型接口。**换模型只改这里，不碰流水线。**

    raw = screen(candidates, backend="openai", model="gpt-4o-mini")

backend 四种，都不引第三方依赖：

    none    不调模型，全 keep（跑通链路用）
    file    读预先写好的 verdict JSON（人 / 别的 agent 手工产，可复现）
    openai  OpenAI 兼容 /chat/completions（base_url + key 走环境变量）
    cmd     任意命令行：stdin 喂 prompt，stdout 取 JSON（接本地模型 / 别的 agent CLI）

约定：返回的是**原始 items**（list[dict]），校验交给 `decider.validate_screen`。
分批默认 30 个/批；解析失败重试 2 次，仍失败则该批全 keep 并标记 LLM_PARSE_FAIL。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

BATCH = int(os.environ.get("PEROV_LLM_BATCH", "10"))
TIMEOUT = float(os.environ.get("PEROV_LLM_TIMEOUT", "120"))
SCREEN_CACHE = Path(__file__).resolve().parent / "cache" / "screen_cache.json"


def _extract_json(text: str):
    """从模型输出里抠出第一个 JSON 数组 / 对象（容忍 ```json 围栏和前后散文）。"""
    if not text:
        return None
    t = re.sub(r"```(?:json)?", "", text).strip("` \n\t")
    for opener, closer in (("[", "]"), ("{", "}")):
        i, j = t.find(opener), t.rfind(closer)
        if i >= 0 and j > i:
            for cand in (t[i:j + 1],):
                try:
                    return json.loads(cand)
                except json.JSONDecodeError:
                    continue
    return None


def _prompt_for(chunk: list, prompt: str) -> str:
    body = json.dumps(chunk, ensure_ascii=False, indent=1)
    return f"{prompt}\n\n## 待判断的候选（{len(chunk)} 个）\n\n```json\n{body}\n```\n"


# ------------------------------------------------------------------ backends

def _call_none(chunk, prompt, **kw):
    return [{"smiles": c["smiles"], "verdict": "keep", "reason_code": "OK",
             "confidence": None, "note": "LLM_OFF"} for c in chunk]


def _call_file(chunk, prompt, path=None, **kw):
    """读一份 verdict JSON（{items:[{idx|smiles, verdict, ...}]} 或直接 list）。"""
    if not path:
        raise ValueError("file backend 需要 path=")
    data = json.loads(open(path, encoding="utf-8").read())
    items = data["items"] if isinstance(data, dict) else data
    by_smi = {c["smiles"]: c for c in chunk}
    by_idx = {c.get("idx"): c for c in chunk}
    out = []
    for it in items:
        c = by_smi.get(it.get("smiles")) or by_idx.get(it.get("idx"))
        if c is None:
            continue
        out.append({**it, "smiles": c["smiles"]})
    return out


def _call_openai_text(prompt_text: str, model=None, base_url=None, key_env="OPENAI_API_KEY",
                      key=None, no_proxy=True, **kw):
    base = base_url or os.environ.get("PEROV_LLM_BASE_URL", "https://api.openai.com/v1")
    if base.rstrip("/").endswith("/v1") is False and "/v1" not in base:
        base = base.rstrip("/") + "/v1"
    key = key or os.environ.get(key_env) or os.environ.get("PEROV_LLM_KEY")
    if not key:
        raise RuntimeError(f"缺少 API key：--key / 环境变量 {key_env} / PEROV_LLM_KEY")
    payload = {
        "model": model or os.environ.get("PEROV_LLM_MODEL", "gpt-4o-mini"),
        "temperature": 0,
        "messages": [{"role": "user", "content": prompt_text}],
    }
    req = urllib.request.Request(
        f"{base.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    # 本地代理关掉时，urllib 默认会拿 HTTPS_PROXY 去连 127.0.0.1:7897 -> 直接拒。
    # 默认绕过系统代理（探测实测这个 endpoint 直连可达）。
    opener = (urllib.request.build_opener(urllib.request.ProxyHandler({}))
              if no_proxy else urllib.request.build_opener())
    with opener.open(req, timeout=TIMEOUT) as resp:
        body = json.loads(resp.read().decode())
    content = body["choices"][0]["message"]["content"]
    return _extract_json(content)


def _call_openai(chunk, prompt, model=None, base_url=None, key_env="OPENAI_API_KEY",
                 key=None, no_proxy=True, **kw):
    return _call_openai_text(_prompt_for(chunk, prompt), model=model, base_url=base_url,
                              key_env=key_env, key=key, no_proxy=no_proxy, **kw)


def _call_cmd(chunk, prompt, cmd=None, **kw):
    """把 prompt 从 stdin 喂给任意命令，从 stdout 取 JSON。"""
    if not cmd:
        raise ValueError("cmd backend 需要 cmd=")
    p = subprocess.run(shlex.split(cmd), input=_prompt_for(chunk, prompt),
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=TIMEOUT)
    if p.returncode != 0:
        raise RuntimeError(f"cmd 退出码 {p.returncode}: {(p.stderr or '')[-200:]}")
    return _extract_json(p.stdout)


BACKENDS = {"none": _call_none, "file": _call_file,
            "openai": _call_openai, "cmd": _call_cmd}


def _cache_key(backend: str, model: str, prompt: str, smiles: str) -> str:
    h = hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:10]
    return f"{backend}|{model}|{h}|{smiles}"


def _load_screen_cache() -> dict:
    if SCREEN_CACHE.is_file():
        try:
            return json.loads(SCREEN_CACHE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def _save_screen_cache(data: dict) -> None:
    SCREEN_CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = SCREEN_CACHE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=0), encoding="utf-8")
    os.replace(tmp, SCREEN_CACHE)


# ------------------------------------------------------------------ 主入口

def screen(candidates: list, prompt: str = "", backend: str = "none",
           batch: int = BATCH, retries: int = 2, use_cache: bool = True, **kw) -> dict:
    """分批问模型。candidates 里每个元素至少要有 smiles（其余字段原样进 prompt）。"""
    fn = BACKENDS.get(backend)
    if fn is None:
        raise ValueError(f"未知 backend {backend!r}，可选 {sorted(BACKENDS)}")
    model_id = str(kw.get("model") or os.environ.get("PEROV_LLM_MODEL", "default"))
    cache_enabled = use_cache and backend not in ("none", "file")
    cache_db = _load_screen_cache() if cache_enabled else {}

    cached_items, todo = [], []
    for c in candidates:
        s = c.get("smiles")
        if cache_enabled and s:
            hit = cache_db.get(_cache_key(backend, model_id, prompt, s))
            if isinstance(hit, dict) and hit.get("verdict") in ("keep", "drop"):
                cached_items.append({**hit, "smiles": s, "cached": True})
                continue
        todo.append(c)

    items, log = list(cached_items), []
    if cached_items:
        log.append({"cache_hits": len(cached_items)})
    new_cache_added = 0
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        print(f"  [llm.screen] batch {i // batch + 1}/{(len(todo) + batch - 1) // batch} "
              f"({len(chunk)} 个) -> {backend}...", file=sys.stderr, flush=True)
        raw, err = None, None
        for attempt in range(retries + 1):
            try:
                raw = fn(chunk, prompt, **kw)
                if isinstance(raw, dict):          # 允许 {"items": [...]}
                    raw = raw.get("items")
                if isinstance(raw, list):
                    break
                err = "返回不是 JSON 数组"
            except Exception as exc:              # noqa: BLE001
                err = f"{type(exc).__name__}: {str(exc)[:120]}"
            raw = None
        if raw is None:
            print(f"  [llm.screen] batch {i // batch + 1} 失败兜底: {err}",
                  file=sys.stderr, flush=True)
            log.append({"batch": i // batch, "error": err})
            items += [{"smiles": c["smiles"], "verdict": "keep", "reason_code": "OTHER",
                       "confidence": None, "note": "LLM_PARSE_FAIL"} for c in chunk]
            continue
        if cache_enabled:
            for it in raw:
                if isinstance(it, dict) and it.get("smiles") and it.get("verdict") in ("keep", "drop"):
                    if it.get("note") != "LLM_PARSE_FAIL":
                        cache_db[_cache_key(backend, model_id, prompt, it["smiles"])] = it
                        new_cache_added += 1
        items += raw
        log.append({"batch": i // batch, "n": len(raw)})
    if new_cache_added:
        _save_screen_cache(cache_db)
    return {"items": items, "batches": log, "backend": backend,
            "implemented": backend != "none", "cache_hits": len(cached_items)}


def reflect(context: dict, prompt: str = "", backend: str = "none",
            retries: int = 1, **kw) -> dict:
    """⑤ 反思决策调用：返回 {'item': dict | None, 'error': str | None, 'backend': str}。"""
    if backend in ("none", "file"):
        return {"item": None, "error": None, "backend": backend}
    body = json.dumps(context, ensure_ascii=False, indent=1)
    full_prompt = f"{prompt}\n\n## 本轮状态输入\n\n```json\n{body}\n```\n"
    err = None
    for _ in range(retries + 1):
        try:
            if backend == "openai":
                res = _call_openai_text(full_prompt, **kw)
            elif backend == "cmd":
                cmd = kw.get("cmd")
                if not cmd:
                    raise ValueError("cmd backend 需要 cmd=")
                p = subprocess.run(shlex.split(cmd), input=full_prompt,
                                   capture_output=True, text=True, encoding="utf-8",
                                   errors="replace", timeout=TIMEOUT)
                if p.returncode != 0:
                    raise RuntimeError(f"cmd 退出码 {p.returncode}: {(p.stderr or '')[-200:]}")
                res = _extract_json(p.stdout)
            else:
                raise ValueError(f"未知 backend {backend!r}")
            if isinstance(res, dict) and res.get("kind"):
                return {"item": res, "error": None, "backend": backend}
            err = "返回不是合法决策 JSON 对象"
        except Exception as exc:                  # noqa: BLE001
            err = f"{type(exc).__name__}: {str(exc)[:160]}"
    return {"item": None, "error": err, "backend": backend}


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    fake = [{"smiles": "c1ccccc1", "core": "benzene", "chain": "-", "subs": [], "sites": []},
            {"smiles": "Cc1ccccc1", "core": "benzene", "chain": "-", "subs": [], "sites": []}]
    for be in ("none", "openai", "cmd"):
        kw = {}
        if be == "openai":
            kw = {"model": "dummy", "key_env": "NO_SUCH_KEY"}
        if be == "cmd":
            kw = {"cmd": "python -c \"import json,sys;sys.stdin.read();print('[{\\\"smiles\\\":\\\"c1ccccc1\\\",\\\"verdict\\\":\\\"keep\\\"}]')\""}
        try:
            r = screen(fake, prompt="测试", backend=be, **kw)
            print(f"{be:<7} -> {len(r['items'])} 条  {r['batches']}")
        except Exception as exc:                  # noqa: BLE001
            print(f"{be:<7} -> 预期外失败 {exc}")
