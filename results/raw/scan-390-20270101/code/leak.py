"因为前一个测试文件设的环境变量而在导入时中断的文件，挑出来单独重跑。用法：leak.py <一种芯片的结果目录> <测试所在的上级目录>；每行一个文件"
import sys, os, json, glob
bad, ran = set(), set()
for f in glob.glob(sys.argv[1] + "/*.log.jsonl"):
    for l in open(f, encoding="utf-8"):
        try: e = json.loads(l)
        except ValueError: continue
        if e.get("event") != "test": continue
        if e["test"] == "(导入)" and "SGLANG_USE_AITER is set to True" in (e.get("why") or ""): bad.add(e["file"])
        elif e["test"] != "(导入)": ran.add(e["file"])
for f in sorted(bad - ran): print(os.path.join(sys.argv[2], f))
