"""SGLang 1.0.1 的官方 ROCm 镜像安装的是哪一份 Triton：匿名读 Docker Hub 上的清单和配置，不下载镜像层。用法：python3 read.py 标签…"""
import sys, json, re, hashlib, urllib.request
R = "lmsysorg/sglang-rocm"; ACC = ", ".join(f"application/vnd.{k}+json" for k in ("oci.image.index.v1", "docker.distribution.manifest.list.v2", "oci.image.manifest.v1", "docker.distribution.manifest.v2"))
get = lambda u, **h: urllib.request.urlopen(urllib.request.Request(u, headers=h), timeout=40).read()
tok = "Bearer " + json.loads(get(f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{R}:pull"))["token"]
part = lambda kind, ref: get(f"https://registry-1.docker.io/v2/{R}/{kind}/{ref}", Authorization=tok, Accept=ACC)
for tag in sys.argv[1:]:
    m = json.loads(part("manifests", tag))
    if "manifests" in m: m = json.loads(part("manifests", next(x["digest"] for x in m["manifests"] if x["platform"]["architecture"] == "amd64")))
    dig = m["config"]["digest"]; raw = part("blobs", dig); assert "sha256:" + hashlib.sha256(raw).hexdigest() == dig
    j = json.loads(raw); env = dict(e.split("=", 1) for e in j["config"]["Env"]); steps = [re.sub(r"\s+", " ", h.get("created_by", "")) for h in j["history"]]
    print(f"{R}:{tag}\n  配置 {dig}，建于 {j['created'][:19]}Z\n  GPU_ARCH={env['GPU_ARCH']}  BUILD_TRITON={env.get('BUILD_TRITON')}  AITER_USE_SYSTEM_TRITON={env.get('AITER_USE_SYSTEM_TRITON')}")
    s = next(x for x in steps if 'if [ "$BUILD_TRITON" = "1" ]' in x); s = s[s.index('if [ "$BUILD_TRITON"'):]; src = re.search(r'case "\$\{GPU_ARCH\}" in (\S+)\)', s)[1].split("|")
    if env.get("BUILD_TRITON") != "1": print("  不走 BUILD_TRITON 这一步，保留前面装好的：", " ".join(sorted({v for x in steps for v in re.findall(r"ROCM1000_TRITON_OVERRIDE_VERSION=\S+", x)})), "（安装语句为 triton==${triton_override}.rocm${sdk}）")
    elif env["GPU_ARCH"] in src: print("  从源码构建，提交", env["TRITON_COMMIT"])
    else: print("  安装固定版本：", re.search(r'pip install (?:--extra-index-url \S+ )?"triton==[^;]*', s)[0].strip()); print("  其中", " ".join(sorted({v for x in steps for v in re.findall(r"\bTRITON(?:_KERNELS)?_VERSION=\S+amd\S+", x)})))
