"""dft_ledger.py — DFT 真值台账：每算完一个分子追加一行，给 TM / MACE 微调当数据集。

为什么单独一个文件：这是**跨 campaign 的资产**，不能因为换 board 或改 goal 就丢。
每行带口径（basis / 几何来源 / 工具版本），否则以后没法复用。

    from dft_ledger import append
    append(rows, campaign="c8", round_id="r2", basis="def2svp")
"""
from __future__ import annotations

import csv
import os
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEDGER = HERE / "data" / "dft_ledger.csv"
LOCK = LEDGER.with_suffix(".csv.lock")

FIELDS = ["smiles", "core", "chain", "subs", "site", "ft_homo_eV", "dft_homo_eV",
          "dft_lumo_eV", "dft_gap_eV",
          "delta_eV", "dft_dipole_D", "basis", "geometry", "campaign", "round",
          "added"]


@contextmanager
def _lock(timeout: float = 15.0):
    """简单跨进程文件锁（O_CREAT | O_EXCL），避免并发读写台账发生竞态。"""
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + timeout
    fd = None
    while True:
        try:
            fd = os.open(str(LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()} {time.time():.3f}\n".encode())
            break
        except FileExistsError:
            try:
                if time.time() - LOCK.stat().st_mtime > 60.0:
                    LOCK.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            if time.time() >= deadline:
                raise TimeoutError(f"等待台账锁超时: {LOCK}")
            time.sleep(0.05)
    try:
        yield
    finally:
        if fd is not None:
            os.close(fd)
        LOCK.unlink(missing_ok=True)


def _read() -> list:
    if not LEDGER.is_file():
        return []
    with LEDGER.open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def append(rows: list, campaign: str = "", round_id: str = "",
           basis: str = "def2svp", geometry: str = "xtb-gfn2 seed42") -> int:
    """把一个 validate 结果里的行追加进台账。同 (smiles, basis) 已存在就跳过。"""
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with _lock():
        old = _read()
        seen = {(r["smiles"], r["basis"]) for r in old}
        new = []
        for r in rows or []:
            if r.get("dft") in (None, ""):
                continue
            key = (r["smiles"], basis)
            if key in seen:
                continue
            seen.add(key)
            dip_val = r.get("dipole") if r.get("dipole") not in (None, "") else r.get("dft_dipole_D", "")
            lumo_val = r.get("lumo")
            if lumo_val in (None, ""):
                lumo_val = r.get("dft_lumo_eV") if r.get("dft_lumo_eV") not in (None, "") else r.get("LUMO_eV", "")
            gap_val = r.get("gap")
            if gap_val in (None, ""):
                gap_val = r.get("dft_gap_eV") if r.get("dft_gap_eV") not in (None, "") else r.get("gap_eV", "")
            if gap_val in (None, "") and lumo_val not in (None, ""):
                try:
                    gap_val = round(float(lumo_val) - float(r["dft"]), 4)
                except (TypeError, ValueError):
                    gap_val = ""
            new.append({"smiles": r["smiles"], "core": r.get("core", ""),
                        "chain": r.get("chain", ""), "subs": r.get("subs", ""),
                        "site": r.get("site", ""),
                        "ft_homo_eV": r.get("ft"), "dft_homo_eV": r.get("dft"),
                        "dft_lumo_eV": lumo_val, "dft_gap_eV": gap_val,
                        "delta_eV": r.get("delta"), "dft_dipole_D": dip_val,
                        "basis": basis, "geometry": geometry,
                        "campaign": campaign, "round": round_id,
                        "added": time.strftime("%Y-%m-%d %H:%M")})
        if new:
            tmp = LEDGER.with_suffix(".csv.tmp")
            with tmp.open("w", newline="", encoding="utf-8-sig") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(old + new)
            os.replace(tmp, LEDGER)
        return len(new)


def summary() -> dict:
    rows = _read()
    by_fam = {}
    for r in rows:
        fam = (r["site"] or "?") + "/" + (r["subs"].split(",")[0].split("(")[0] or "?")
        by_fam.setdefault(fam, []).append(abs(float(r["delta_eV"])))
    return {"n": len(rows),
            "mae": round(sum(abs(float(r["delta_eV"])) for r in rows) / len(rows), 4)
            if rows else None,
            "by_family": {k: {"n": len(v), "mae": round(sum(v) / len(v), 3)}
                          for k, v in sorted(by_fam.items())}}


if __name__ == "__main__":
    import json
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    s = summary()
    print(f"台账 {LEDGER}：{s['n']} 条，总 MAE {s['mae']}")
    for k, v in s["by_family"].items():
        print(f"  {k:<18} n={v['n']:<3} MAE {v['mae']}")
    if "--json" in sys.argv:
        print(json.dumps(s, ensure_ascii=False))
