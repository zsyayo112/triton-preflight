"""第 1 次第 9 轮那版，真卡（W7900）上 90 个用例错 2 个。拿同样的数据在本机 RTX 2070 上重跑，看是写错了，还是时对时错。
数据、参考答案、判分全用裁判自己的代码，一个字没改；在 N 卡上，内核只去掉三个 AMD 才有的启动选项（waves_per_eu、matrix_instr_nonkdim、kpack），在 A 卡上一个字不改。
同一个用例反复跑：次次都错是写错了；时对时错是别的毛病（少了同步、编译器、卡本身），那就不能说「它只在这两种形状下错」。
用法：replay_r9.py <封存目录 agent-speed-20261231> <输出 jsonl> <遍数>"""
import importlib.util, json, os, re, sys, tempfile, time, torch
sys.dont_write_bytecode = True
RAW, OUT, TIMES = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, os.path.join(RAW, "code/judge"))
import judge as J
TMP = tempfile.mkdtemp(prefix="r9-")


def load(path, name):
    src = open(path, encoding="utf-8").read(); n = 0
    for k in () if torch.version.hip else ("waves_per_eu", "matrix_instr_nonkdim", "kpack"): src, m = re.subn(rf"^\s*{k}=\d+,?\n", "", src, flags=re.M); n += m  # A 卡上一个字不改
    p = os.path.join(TMP, name + ".py"); open(p, "w", encoding="utf-8").write(src)
    s = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); print(name, "去掉", n, "处 AMD 选项", flush=True); return m.extend_attention_fwd


fns = {"原来的": load(os.path.join(RAW, "code/agent/tasks/extend-speed/before.py"), "before"), "1/r9": load(os.path.join(RAW, "extend-speed-full-1/r9/candidate.py"), "r9"), "1/r3（最后交的）": load(os.path.join(RAW, "extend-speed-full-1/r3/candidate.py"), "r3")}
print(torch.cuda.get_device_name(0), torch.__version__, flush=True)
with open(OUT, "a", encoding="utf-8") as f:
    for ty in (torch.bfloat16, torch.float16):
        for q, p in (([1], [4095]), ([1], [4097])):
            for flat in (True, False):
                c = J.Case(J.MODELS[0], q, p, flat, ty); c.make(); t = time.time()
                base = J.score([c.launch(fns["原来的"], s, {})[0] for s in c.made], c)
                for name, fn in fns.items():
                    for i in range(TIMES):
                        outs = [c.launch(fn, s, {}) for s in c.made]; v = J.verdict(J.score([o for o, _ in outs], c), base, any(x for _, x in outs))
                        one = []
                        for (o, _), s in zip(outs, c.made):
                            e = (o.double() - s["ref"]).abs(); one.append(round(float(e.pow(2).mean().sqrt()) / base["rmse"], 2))
                        f.write(json.dumps({"kernel": name, "dtype": str(ty)[6:], "case": c.name, "pass_no": i, **v, "per_copy": one}, ensure_ascii=False) + "\n"); f.flush()
                print(str(ty)[6:], c.name, len(c.made), "份", round(time.time() - t, 1), "秒", flush=True)
