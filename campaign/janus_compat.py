"""janus_compat — 让 JANUS 在 Windows 上能跑 GA。

问题：`janus/janus.py` 用 `multiprocessing.Pool` 并行做变异 / 交叉 / 片段解析。
Linux 用 fork，子进程直接继承内存，什么都不用 pickle；
Windows 只有 spawn，子进程要重新 import `__main__` 并 pickle 任务，
这条链在 JANUS 里会**死锁**（不是慢：实测 Pool 本身 0.5 s 正常、
假 fitness 也挂、跑满 1 小时 CPU 只用了 2.7 s）。

用法：**在 `import janus` 之前** import 本模块：

    from janus_compat import enable_serial
    enable_serial()          # 把 mp.Pool 换成单进程替身
    from janus import JANUS

代价：失去并行。JANUS 单进程下 1 代 30 个约 1.6 s（假 fitness）/ 90 s（TM-HOMO 真 fitness）。
正式大批量跑仍然应该在 liu（Linux）上做，那里原样不动就行。
"""
from __future__ import annotations

import multiprocessing as mp


class SerialPool:
    """单进程 Pool：接口够 JANUS 用（map / starmap / imap / 上下文管理）。"""

    def __init__(self, processes=None, *a, **k):
        self.processes = 1

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def map(self, fn, iterable, chunksize=None):
        return [fn(x) for x in iterable]

    def starmap(self, fn, iterable, chunksize=None):
        return [fn(*x) for x in iterable]

    def imap(self, fn, iterable, chunksize=None):
        return iter([fn(x) for x in iterable])

    def imap_unordered(self, fn, iterable, chunksize=None):
        return iter([fn(x) for x in iterable])

    def apply(self, fn, args=(), kwds=None):
        return fn(*args, **(kwds or {}))

    def apply_async(self, fn, args=(), kwds=None):
        raise NotImplementedError("SerialPool 不支持 apply_async")

    def close(self):
        pass

    def join(self):
        pass

    def terminate(self):
        pass


def enable_serial() -> bool:
    """把 `multiprocessing.Pool` 换成串行替身。返回是否生效。"""
    if mp.Pool is SerialPool:
        return True
    mp.Pool = SerialPool
    return True


if __name__ == "__main__":
    import sys
    import time

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    enable_serial()
    t0 = time.time()
    with mp.Pool(4) as pool:
        out = pool.map(lambda x: x * 2, range(5))
    print(f"SerialPool 自检: {out}  {time.time() - t0:.2f}s  (应该是 [0,2,4,6,8])")
