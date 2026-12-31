"""问模型。两种：真接口（OpenAI 兼容格式）、回放（按写好的剧本）。
密钥只从环境变量读，只放进请求头，不写进任何文件、日志和报错。"""
import json, os, time, urllib.error, urllib.parse, urllib.request


class Stop(Exception):
    """额度、限流、鉴权出了问题。这次运行先停，之后用同一条命令接着跑"""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """不跟着跳转走，免得把密钥带到别的网站"""
    def redirect_request(self, *a): return None


wait = time.sleep  # 测试里换掉
ASK = dict(temperature=1.0, top_p=0.95, reasoning_effort="high")  # 两组一样，每轮写进账本。前两个照模型卡；思考档不用最高的 max，怕一次回复 2.4 万 token 不够


def ask(): return dict(model=os.environ.get("AGENT_MODEL", "").strip(), **{**ASK, **json.loads(os.environ.get("AGENT_EXTRA") or "{}")})


def live(messages, max_tokens, seed=None):
    base, key, name = (os.environ.get(k, "").strip() for k in ("AGENT_BASE_URL", "AGENT_API_KEY", "AGENT_MODEL"))
    if not (base and key and name): raise Stop("没设 AGENT_BASE_URL、AGENT_MODEL、AGENT_API_KEY。不想花钱就加 --replay")
    u = urllib.parse.urlsplit(base)
    if u.scheme != "https" and u.hostname not in ("127.0.0.1", "localhost"): raise Stop("接口地址要用 https，不然密钥会明文传出去")
    body = dict(ask(), messages=messages, max_tokens=max_tokens, stream=True, stream_options=dict(include_usage=True), **({} if seed is None else dict(seed=seed)))
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "triton-preflight-agent"})
    opener, limited, broken = urllib.request.build_opener(NoRedirect), 0, 0
    while True:
        t = time.time()
        try:
            with opener.open(req, timeout=float(os.environ.get("AGENT_TIMEOUT", 600))) as r: return dict(read(r), model=name, sec=round(time.time() - t, 1), broken=broken)
        except urllib.error.HTTPError as e:
            why = e.read(500).decode(errors="replace").replace(key, "<密钥>")
            if e.code == 429:  # 有的平台把「被限流还接着调」算滥用，所以只再试一次，等够时间
                limited += 1
                if limited == 2: raise Stop(f"连着两次被限流。过一阵再接着跑。{why}")
                wait(min(300, float(e.headers.get("Retry-After") or 60)))
            elif e.code >= 500 and broken < 2: broken += 1; wait(10 * broken)
            else: raise Stop(f"接口报错 {e.code}：{why}")
        except (OSError, ValueError, urllib.error.URLError) as e:  # 断线、超时、回了半截
            broken += 1
            if broken > 2: raise Stop(f"连不上接口：{type(e).__name__}：{str(e)[:300]}".replace(key, "<密钥>"))
            wait(10 * broken)


def read(r):
    """流式和一次返回都认。thought 是思考的原文。接口没给用量就是 None，不替它估"""
    text, think, usage, end = [], [], None, None
    if "json" in (r.headers.get("Content-Type") or ""):
        d = json.loads(r.read()); c = d["choices"][0]
        return dict(text=c["message"].get("content") or "", thought=c["message"].get("reasoning_content") or "", usage=d.get("usage"), finish=c.get("finish_reason"))
    for line in r:
        if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]": continue
        d = json.loads(line[5:]); usage = d.get("usage") or usage
        for c in d.get("choices") or ():
            m = c.get("delta") or {}
            text.append(m.get("content") or ""); think.append(m.get("reasoning_content") or ""); end = c.get("finish_reason") or end
    if end is None: raise ValueError("回复没说完就断了")
    return dict(text="".join(text), thought="".join(think), usage=usage, finish=end)


def replay(folder, n):
    """第 n 轮的剧本：folder/n.md"""
    path = os.path.join(folder, f"{n}.md")
    if not os.path.exists(path): raise Stop("剧本到头了")
    with open(path, encoding="utf-8") as f: return dict(text=f.read(), usage=None, model="回放", sec=0, broken=0, finish="stop", thought="")
