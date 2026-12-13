"""Leaf-by-leaf diff of two result JSON files, timing fields ignored (keys containing ms / seconds / time / latency).

  python scripts/diff_results.py BEFORE.json AFTER.json [--max 60]
"""
import json
import re
import sys

SKIP = re.compile(r"(^|_)(ms|s|sec|seconds|time|timings|latency|elapsed|load_s)($|_)|_ms$|timings", re.I)


def leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            if SKIP.search(str(k)):
                continue
            yield from leaves(v, f"{path}.{k}" if path else str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, x


def diff(a, b):
    la, lb = dict(leaves(a)), dict(leaves(b))
    return [(k, la.get(k, "<absent>"), lb.get(k, "<absent>")) for k in sorted(set(la) | set(lb)) if la.get(k, "<absent>") != lb.get(k, "<absent>")]


if __name__ == "__main__":
    a, b = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
    mx = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else 60
    d = diff(a, b)
    print(f"{len(d)} differing leaves")
    for k, x, y in d[:mx]:
        print(f"  {k}: {str(x)[:110]!s} -> {str(y)[:110]!s}")
