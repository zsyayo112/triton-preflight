"""F24、F19 各找一个当时发布的 rocm720-mi35x 镜像，读装 Triton 那一层里的版本。匿名，不落盘"""
import json, re, sys, tarfile, time, urllib.request
def get(url, h={}): return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl/8", **h}), timeout=60)
repo = "rocm/sgl-dev"
def token(): return json.load(get(f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"))["token"]
def tags(name):
    out, url = [], f"https://hub.docker.com/v2/repositories/{repo}/tags?page_size=100&name={name}"
    while url and len(out) < 300: d = json.load(get(url)); out += d["results"]; url = d.get("next")
    return sorted((t["name"], t["last_updated"][:19]) for t in out)
for month in sys.argv[1:]:
    ts = [t for t in tags(month) if "rocm720" in t[0] and "mi35x" in t[0]]; print("==", month, len(ts), ts[:3], "…", ts[-2:], flush=True)
    if not ts: continue
    name = ts[0][0]; A = {"Authorization": "Bearer " + token(), "Accept": "application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.manifest.v1+json"}
    r = get(f"https://registry-1.docker.io/v2/{repo}/manifests/{name}", A); dg = r.headers.get("Docker-Content-Digest"); m = json.load(r)
    if "manifests" in m: m = json.load(get(f"https://registry-1.docker.io/v2/{repo}/manifests/" + next(x["digest"] for x in m["manifests"] if x.get("platform", {}).get("architecture") == "amd64"), A))
    c = json.load(get(f"https://registry-1.docker.io/v2/{repo}/blobs/{m['config']['digest']}", A)); it = iter(m["layers"]); hit = []
    for h in c["history"]:
        l = None if h.get("empty_layer") else next(it)
        if l and re.search(r"triton", h.get("created_by", ""), re.I) and re.search(r"pip install|setup\.py", h["created_by"]): hit.append((l, h["created_by"]))
    print(name, dg, "建于", c.get("created"), "相关的层", [(l["digest"][7:19], round(l["size"] / 2**20)) for l, _ in hit], flush=True)
    for l, by in reversed(hit):
        t0, found = time.time(), 0
        with tarfile.open(fileobj=get(f"https://registry-1.docker.io/v2/{repo}/blobs/{l['digest']}", {"Authorization": "Bearer " + token()}), mode="r|*") as tar:
            for e in tar:
                if re.search(r"(site-packages|dist-packages)/(\.wh\.)?[^/]*triton[^/]*\.(dist-info|egg-link)(/METADATA)?$", e.name, re.I):
                    print("  ", l["digest"][7:19], e.name, flush=True); found += 1
                    if e.name.endswith("METADATA"): print("      ", [x for x in tar.extractfile(e).read().decode("utf-8", "replace").splitlines() if x.startswith("Version")], flush=True)
                if time.time() - t0 > 600: print("   看了十分钟还没到头，停"); break
        print("   这一层看完", found, round(time.time() - t0), "秒", flush=True)
        if found: break
