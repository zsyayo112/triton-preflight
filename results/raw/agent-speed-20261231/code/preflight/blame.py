"""起不来的时候，说清楚共享内存是谁占的、超在哪一行。

做法：拿编译结果里的 ttgir，让后端自己的代码再往下走，走到「分配共享内存」那一步就停，读它写下的偏移和源码行号。
步骤和参数都由那一版 Triton 自己决定，这里不抄，所以换版本、换成 N 卡都能用。
自查：重跑得到的总数必须等于编译结果里的 metadata.shared，不等就写「说不清」，不猜。"""
import math, os, re, tempfile

BYTES = {"i1": 1, "i8": 1, "i16": 2, "i32": 4, "i64": 8, "f16": 2, "bf16": 2, "f32": 4, "f64": 8, "f8E4M3FN": 1, "f8E5M2": 1, "f8E4M3FNUZ": 1, "f8E5M2FNUZ": 1}
TEMP = {"ttg.convert_layout": "换排法", "tt.reduce": "归约", "tt.scan": "逐项累积", "tt.histogram": "直方图", "tt.sort": "排序", "tt.gather": "取数"}


class Here(Exception):
    def __init__(self, pm): self.pm = pm


def place(ttgir, target, options):
    """返回分配完共享内存那一刻的中间代码"""
    from triton._C.libtriton import amd, ir, nvidia
    from triton.compiler.compiler import Language, make_backend
    backend, ctx = make_backend(target), ir.context()
    ir.load_dialects(ctx); backend.load_dialects(ctx)
    with tempfile.NamedTemporaryFile("w", suffix=".ttgir") as f:
        f.write(ttgir); f.flush()
        mod = ir.parse_mlir_module(f.name, ctx)
    mod.context = ctx
    P, name = (amd.passes.ttgpuir, "add_allocate_shared_memory") if target.backend == "hip" else (nvidia.passes.ttgpuir, "add_allocate_shared_memory_nv")
    stages, add = {}, getattr(P, name)
    backend.add_stages(stages, backend.parse_options(dict(options)), Language.TRITON)

    def stop(pm, *a):
        add(pm, *a)
        raise Here(pm)
    setattr(P, name, stop)
    try: stages["llir"](mod, {})
    except Here as h: h.pm.run(mod, "why")
    finally: setattr(P, name, add)
    return str(mod)


def ints(line, attr):
    """属性里的数。单个写成 5 : i32，几个写成 [5 : i32, 6 : i32]"""
    m = re.search(rf"{attr} = (\[[^\]]*\]|\d+ : i32)", line)
    return [int(n) for n in re.findall(r"\d+", m[1].replace(": i32", ""))] if m else []


def rows(text):
    """返回 (总字节数, [谁占了哪一段])"""
    total = int(re.search(r"ttg\.shared = (\d+)", text)[1])
    locs = dict(re.findall(r"^(#loc\d*) = loc\((.*)\)$", text, re.M))

    def where(ref, depth=0):
        """顺着位置信息往下找：(变量名, [(文件, 行)])。行从最里层写起，后面是谁调用的"""
        d = locs.get(ref, "")
        m = re.match(r'"([^"]+)":(\d+):\d+', d)
        if m: return None, [(os.path.basename(m[1]), int(m[2]))]
        m, at = re.match(r'"([^"]+)"\(', d), []
        for r in re.findall(r"#loc\d*", d) if depth < 12 else []:
            for x in where(r, depth + 1)[1]:
                if x not in at: at.append(x)
        return m and m[1], at
    out = []
    for l in text.splitlines():
        offsets, sizes = ints(l, r"allocation\.offset"), ints(l, r"allocation\.size")
        if not offsets: continue
        op = re.search(r"(?:= |^\s*)\"?([a-z_]+\.[a-z_.]+)", l)[1]
        name, at = where((re.findall(r"loc\((#loc\d*)\)", l) or [""])[-1])
        for i, off in enumerate(offsets):
            r = dict(start=off, bytes=sizes[i] if i < len(sizes) else None, kind="临时空间", op=op, type=None, copies=None, name=name, at=at)
            if op == "ttg.local_alloc":
                *dims, el = re.search(r"memdesc<([0-9x]+x\w+)", l.split("->")[-1])[1].split("x")
                dims = [int(d) for d in dims]
                r.update(kind="缓冲", copies=dims[0] if len(dims) > 2 else 1, type="x".join(map(str, dims[1:] if len(dims) > 2 else dims)) + f" {el}", bytes=math.prod(dims) * BYTES[el])
            else:
                shape = re.findall(r"tensor<([0-9x]+)x(\w+)", l)
                if shape: r["type"] = f"{shape[-1][0]} {shape[-1][1]}"
            if r not in out: out.append(r)
    for r in out:  # 老版本不写临时空间多大。最上面那块可以从总数减出来，别的就空着
        if r["bytes"] is None and r["start"] == max(x["start"] for x in out): r["bytes"] = total - r["start"]
    return total, sorted(out, key=lambda r: r["start"])


def stack(total, found):
    """从最高处往下，一块压一块排到 0：[(起, 止, 占着这一段的)]。同一段地址先后给几个人用过的，算一层"""
    layers, top, known = [], total, [r for r in found if r["bytes"]]
    while top > 0:
        end = max((e for r in known if (e := r["start"] + r["bytes"]) <= top), default=0)
        if not end: break
        same = [r for r in known if r["start"] + r["bytes"] == end]
        top = min(r["start"] for r in same)
        layers.append((top, end, [r for r in same if r["start"] == top]))
    return layers


def say(layer):
    """一层说成一句话。同一段地址有几种用法的，分开写"""
    start, end, rs = layer
    groups = {}
    for r in rs: groups.setdefault((r["kind"], r["op"]), []).append(r)
    out = []
    for (kind, op), g in groups.items():
        lines = list(dict.fromkeys((r["at"] or [("?", 0)])[0] for r in g))
        at = "、".join(f"{f}:{n}" if i == 0 or f != lines[i - 1][0] else str(n) for i, (f, n) in enumerate(lines))
        name, kinds = "、".join(dict.fromkeys(r["name"] for r in g if r["name"])), "、".join(dict.fromkeys(r["type"] for r in g if r["type"]))
        if kind == "缓冲": out.append(f"{at} 的缓冲 {name} {end - start:,}（存 {g[0]['copies']} 份，每份 {kinds}）")
        else: out.append(f"{at} {TEMP.get(op, '')}用的临时空间 {end - start:,}（{'，'.join(x for x in (name, kinds) if x) or op}）")
    return "，同一段先后还给过 ".join(out)


def explain(kernel, target, options, limit):
    """返回 {why: 一句话, alloc: 明细}。只按地址说话：谁在最上面，下面垫着谁"""
    total, found = rows(place(kernel.asm["ttgir"], target, options))
    if total != kernel.metadata.shared: return dict(why=f"说不清：重跑得到 {total} 字节，编译结果写的是 {kernel.metadata.shared}")
    layers = stack(total, found)
    if not layers or layers[0][1] != total: return dict(why="说不清：最高的那一块对不上总数", alloc=found)
    over, under = [say(l) for l in layers if l[1] > limit], [say(l) for l in layers if l[1] <= limit]
    text = f"要 {total:,} 字节，上限 {limit:,}，超 {total - limit:,}。越过上限的是 {'；'.join(over)}。" if over else ""
    return dict(why=text + (f"垫在下面的是 {'；'.join(under)}。" if under else ""), alloc=found)
