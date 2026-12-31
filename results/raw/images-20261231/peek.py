"""流式读一层的文件名，不落盘：找 site-packages 里和 Triton 有关的条目（装上的、删掉的），读出它的版本，读完那一段就停"""
import json, re, sys, tarfile, time, urllib.request
repo, digest = sys.argv[1], sys.argv[2]; t = time.time()
def get(url, h={}): return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl/8", **h}), timeout=60)
tok = json.load(get(f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"))["token"]
class Count:
    def __init__(s, r): s.r, s.n = r, 0
    def read(s, k=-1): b = s.r.read(k); s.n += len(b); return b
src = Count(get(f"https://registry-1.docker.io/v2/{repo}/blobs/{digest}", {"Authorization": "Bearer " + tok}))
top, last, seen = set(), "", 0
with tarfile.open(fileobj=src, mode="r|*") as tar:
    for m in tar:
        seen += 1; n = m.name; last = n; k = "/".join(n.split("/")[:2])
        if k not in top: top.add(k); print(f"[{time.time() - t:.0f}s {src.n / 2**20:.0f}MB] 走到 {n}", flush=True)
        s = re.search(r"site-packages/((?:\.wh\.)?(?:amd_|pytorch_)?[Tt]riton[^/]*)(/|$)(.*)", n)
        if s and (s.group(3) in ("", "METADATA", "WHEEL", "INSTALLER", "direct_url.json", "__init__.py")):
            print(f"[{src.n / 2**20:.0f}MB]", n, m.size, flush=True)
            if s.group(3) in ("METADATA", "direct_url.json", "WHEEL"): print("    ", " | ".join(tar.extractfile(m).read().decode("utf-8", "replace").splitlines()[:6]), flush=True)
            if s.group(3) == "__init__.py": print("    ", [l for l in tar.extractfile(m).read().decode("utf-8", "replace").splitlines() if "__version__" in l], flush=True)
        if n.startswith(("sgl-workspace/", "usr/", "var/")): print("过了 venv 那一段，停", n, flush=True); break
print("看了", seen, "个条目，下了", round(src.n / 2**20), "MB，最后", last)
