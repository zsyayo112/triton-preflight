"""匿名读 Docker Hub 上一个公开镜像的清单和配置：有哪些层、每层多大、是哪条命令建的。不登录，不下层"""
import json, sys, urllib.request
repo, ref = sys.argv[1], sys.argv[2]
def get(url, h={}): return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl/8", **h}), timeout=40)
tok = json.load(get(f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"))["token"]
A = {"Authorization": "Bearer " + tok, "Accept": "application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.manifest.v1+json"}
r = get(f"https://registry-1.docker.io/v2/{repo}/manifests/{ref}", A); m = json.load(r); print("清单", r.headers.get("Docker-Content-Digest"), m.get("mediaType"))
if "manifests" in m:
    for x in m["manifests"]: print("  ", x["digest"], x.get("platform"), x.get("annotations", {}).get("vnd.docker.reference.type"))
    d = next(x["digest"] for x in m["manifests"] if x.get("platform", {}).get("architecture") == "amd64"); m = json.load(get(f"https://registry-1.docker.io/v2/{repo}/manifests/{d}", A))
c = json.load(get(f"https://registry-1.docker.io/v2/{repo}/blobs/{m['config']['digest']}", A))
json.dump(dict(manifest=m, config=c), open(sys.argv[3], "w"))
layers = iter(m["layers"]); print("建于", c.get("created"), "层", len(m["layers"]), "共", round(sum(l["size"] for l in m["layers"]) / 2**30, 2), "GB")
for h in c["history"]:
    l = None if h.get("empty_layer") else next(layers)
    print(f"{'' if l is None else round(l['size'] / 2**20, 1)!s:>9} MB {'' if l is None else l['digest'][7:19]:12s} {h.get('created_by', '')[:int(sys.argv[4]) if len(sys.argv) > 4 else 230]!r}")
print("环境变量", [e for e in c["config"].get("Env", []) if any(k in e.upper() for k in ("TORCH", "TRITON", "ROCM", "AITER"))]); print("标签", c["config"].get("Labels"))
