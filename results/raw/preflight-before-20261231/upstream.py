"""上游有多少测试、哪些在 AMD 卡上真跑。用语法树解析登记语句，不用文本搜索（注释和字符串里也有同样的字）。"""
import ast, collections, pathlib


def registered(root, call="register_amd_ci"):
    """[(文件, [每条登记的参数])]，只看 test_*.py"""
    out = []
    for f in sorted(pathlib.Path(root).rglob("test_*.py")):
        regs = [{k.arg: ast.literal_eval(k.value) for k in n.keywords if isinstance(k.value, ast.Constant)} for n in ast.walk(ast.parse(f.read_bytes()))
                if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", None)) == call]
        out.append((f, regs))
    return out


def machine(reg):
    """这条登记在哪种机器上跑。照上游的 .github/workflows/pr-test-amd.yml：名字里带 mi35x 的用 MI350，别的用 MI300"""
    return "mi35x" if "mi35x" in f"{reg.get('suite')} {reg.get('runner_config')}" else "mi300"


def active(root, only=None):
    """登记了 AMD、而且没被停用的文件。only 写 mi300 或 mi35x，就只要在那种机器上跑的"""
    return [f for f, regs in registered(root) if any(not r.get("disabled") and only in (None, machine(r)) for r in regs)]


ORDER = ("attention", "gemm", "moe")  # 先扫最容易出事的


def ordered(root, only=None):
    """注意力 → 矩阵乘 → MoE → 其余"""
    rank = lambda f: next((i for i, k in enumerate(ORDER) if k in f.parts or k == "gemm" and "batch_invariant_ops" in f.parts), len(ORDER))
    return sorted(active(root, only), key=lambda f: (rank(f), str(f)))


def summary(root, listing=False):
    files = registered(root); amd = [(f, r) for f, r in files if r]
    regs = [x for _, r in amd for x in r]
    if listing:
        print("\n".join(str(f) for f in ordered(root))); return 0
    print(f"测试文件（test_*.py）{len(files)} 个")
    print(f"登记了 AMD CI 的 {len(amd)} 个文件、{len(regs)} 条登记；去掉停用的，剩 {len(active(root))} 个文件")
    print("、".join(f"在 {m} 上跑的 {len(active(root, m))} 个文件" for m in ("mi300", "mi35x")) + "（有的两边都跑）")
    print(f"其中定时跑（nightly）的登记 {sum(bool(x.get('nightly')) for x in regs)} 条，其余在每个 PR 的 CI 阶段")
    for d, n in collections.Counter(str(f.relative_to(root).parent) for f in active(root)).most_common(): print(f"  {n:4d}  {d}")
    return 0
