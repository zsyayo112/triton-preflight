"""公共部分：显卡状态采样（NVIDIA / AMD / 读不到）、降温等待、环境信息、分位数、按组重抽样的区间。

NVIDIA：有 pynvml 就用，没有就后台开 nvidia-smi 持续读。AMD：直接读驱动放在 /sys 里的数，一次 0.1 毫秒；读不到就后台轮询 amd-smi，再没有就 rocm-smi。
测速时用 Gpu.busy() 读：只认卡正忙的时候读到的，空载的数不算。
读不到的一律记 null，不报错、不退出。
可用环境变量：KBENCH_HOT（到这个温度停下等）、KBENCH_COOL（降到多少继续）、KBENCH_GPU（状态工具里的卡号，默认 0）、
KBENCH_TELEMETRY（只用哪个来源读：nvml / nvidia-smi / sysfs / amd-smi / rocm-smi / none；run.sh 体检后会填上，免得每段都去试读不到的）。
"""
import atexit
import glob
import importlib.metadata as md
import json
import os
import platform
import random
import re
import shutil
import struct
import subprocess
import sys
import threading
import time

NV_BITS = {0x1: "idle", 0x2: "app_clocks", 0x4: "sw_power_cap", 0x8: "hw_slowdown", 0x10: "sync_boost", 0x20: "sw_thermal", 0x40: "hw_thermal", 0x80: "hw_power_brake", 0x100: "display"}
NV_FIELDS = ("temperature.gpu", "clocks.sm", "clocks.mem", "power.draw", "enforced.power.limit", "clocks_throttle_reasons.active")
EMPTY = {"temp_c": None, "sm_mhz": None, "mem_mhz": None, "power_w": None, "power_limit_w": None, "throttle": None}
# amdgpu 的 indep_throttle_status：哪几位是功耗、电流、温度（Linux 内核 swsmu/inc/amdgpu_smu.h）
AMD_BITS = (("power_cap", 0, 8), ("current_limit", 16, 24), ("hw_thermal", 32, 48))
HERE = os.path.dirname(os.path.abspath(__file__))


def num(x):
    """'(300Mhz)'、'53.0'、{'value': 12, 'unit': 'W'}、'N/A' 都能吃，读不出就是 None。"""
    if isinstance(x, dict):
        x = x.get("value")
    if isinstance(x, (list, tuple)):
        x = next((y for y in x if num(y) is not None), None)
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip()
    if s.lower().startswith("0x"):
        try:
            return float(int(s, 16))
        except ValueError:
            return None
    m = re.search(r"-?\d+(\.\d+)?", s)
    return float(m.group()) if m else None


def nv_bits(v):
    return None if v is None else [n for b, n in NV_BITS.items() if int(v) & b]


def parse_gpu_metrics(b):
    """amdgpu 的 gpu_metrics 二进制表。只认 1.3 版（RDNA 独立显卡用的），别的版本返回 None，改读 hwmon。频率是驱动给的短时平均。"""
    if len(b) < 120 or (b[2], b[3]) != (1, 3):
        return None
    f, ok = struct.unpack_from("<HBB6H3HHQQ7H7HI4HII4HQ4HQ", b), lambda x: None if x == 65535 else float(x)
    th = f[45]
    if th != 2**64 - 1 and max(f[3], f[4]) < 85:  # 实测 W7900 空载 40°C 时「热点温度」那一位也时不时亮，不能当真：不到 85°C 的温度位不认
        th &= (1 << 32) - 1
    return {**EMPTY, "temp_c": ok(f[3]), "hotspot_c": ok(f[4]), "busy_pct": ok(f[9]), "power_w": ok(f[12]), "sm_mhz": ok(f[15]), "mem_mhz": ok(f[24]),
            "throttle": None if th == 2**64 - 1 else [n for n, lo, hi in AMD_BITS if th >> lo & ((1 << hi - lo) - 1)]}


def amd_card():
    """本进程用的那张 AMD 卡在 /sys 里的目录。共用的机器上能看见别人的卡，所以按 PCI 编号认；认不出再看容器里只放进来哪一张。返回 (目录, 认不出的原因)。
    KBENCH_CARD 给了就用它：首字那一档，读频率的进程自己不碰显卡，由别的进程认好了告诉它。"""
    if os.environ.get("KBENCH_CARD"):
        return os.environ["KBENCH_CARD"], None
    import torch

    p = torch.cuda.get_device_properties(0)
    if getattr(p, "pci_bus_id", None) is not None:
        d = f"/sys/bus/pci/devices/{getattr(p, 'pci_domain_id', 0):04x}:{p.pci_bus_id:02x}:{getattr(p, 'pci_device_id', 0):02x}.0"
        if glob.glob(d + "/hwmon/hwmon*"):
            return d, None
    cs = [c for c in sorted(glob.glob("/sys/class/drm/card*/device")) if glob.glob(c + "/hwmon/hwmon*") and os.path.exists(c + "/gpu_busy_percent")]
    mine = [c for c in cs if os.path.exists("/dev/dri/" + c.split("/")[4])]
    for x in (mine, cs):
        if len(x) == 1:
            return x[0], None
    return None, f"/sys 里有 {len(cs)} 张卡，认不出用的是哪张" if cs else "/sys 里没有显卡的读数"


def vram():
    """(这张卡空着多少, 一共多少, 驱动报的空闲)，字节。
    AMD 上驱动会把同一台主机上别人那张卡的占用也算进来，空闲能报成 0。所以按这张卡自己算：总量减去 /sys 里它的已用。读不到 /sys（NVIDIA，或认不出是哪张卡）就用驱动的数。"""
    import torch

    told, total = torch.cuda.mem_get_info()
    try:
        with open(f"{amd_card()[0]}/mem_info_vram_used") as f:
            return max(0, total - int(f.read())), total, told
    except (OSError, ValueError):
        return told, total, told


def room(need, what):
    """要 need 字节显存，不够就停下报错，不悄悄减量：放少了，数据会留在大缓存里，测出来偏快。退出码 5，run.sh 见了不重试。"""
    free, _, told = vram()
    if free < need:
        print(f"显存不够，停下：{what}要空出 {need / 2**30:.1f} GB，这张卡现在只空着 {free / 2**30:.1f} GB（驱动报 {told / 2**30:.1f} GB）。先看是谁占着", flush=True)
        sys.exit(5)


def parse_amd_smi(text, index=0):
    d = json.loads(text[text.index("[") if text.lstrip().startswith("[") else text.index("{"):])
    d = d.get("gpu_data", d) if isinstance(d, dict) else d
    c = next((x for x in d if x.get("gpu") == index), d[0]) if isinstance(d, list) else d
    ck, t, p = c.get("clock") or {}, c.get("temperature") or {}, c.get("power") or {}
    gfx = [num(v.get("clk")) for k, v in ck.items() if k.startswith("gfx") and isinstance(v, dict)]
    gfx = [x for x in gfx if x is not None]
    temp = num(t.get("edge"))
    st = p.get("throttle_status")
    return {**EMPTY, "temp_c": temp if temp is not None else num(t.get("hotspot")), "hotspot_c": num(t.get("hotspot")), "sm_mhz": max(gfx) if gfx else None,
            "mem_mhz": num((ck.get("mem_0") or {}).get("clk")) if isinstance(ck.get("mem_0"), dict) else None, "power_w": num(p.get("socket_power")),
            "throttle": None if st in (None, "N/A") else ([] if st == "UNTHROTTLED" else [str(st).lower()])}


def parse_rocm_smi(text, index=0):
    d = json.loads(text[text.index("{"):])
    c = d.get(f"card{index}") or next(v for k, v in d.items() if k.startswith("card"))
    f = lambda *ks: next((num(c[k]) for k in ks if num(c.get(k)) is not None), None)
    return {**EMPTY, "temp_c": f("Temperature (Sensor edge) (C)", "Temperature (Sensor junction) (C)"), "hotspot_c": f("Temperature (Sensor junction) (C)"),
            "sm_mhz": f("sclk clock speed:"), "mem_mhz": f("mclk clock speed:"),
            "power_w": f("Average Graphics Package Power (W)", "Current Socket Graphics Package Power (W)"), "power_limit_w": f("Max Graphics Package Power (W)")}


class Gpu:
    STOP = 95  # 到这个温度直接停，不硬撑

    def __init__(self, hip=None, index=None):
        self.index = int(os.environ.get("KBENCH_GPU", "0")) if index is None else index
        self.waits, self.src, self.err, self.last = [], "none", [], dict(EMPTY)
        if hip is None:
            import torch

            hip = torch.version.hip is not None
        self.HOT = float(os.environ.get("KBENCH_HOT", "85" if hip else "80"))
        self.COOL = float(os.environ.get("KBENCH_COOL", str(self.HOT - 5)))
        only = os.environ.get("KBENCH_TELEMETRY")
        for name in (("sysfs", "amd-smi", "rocm-smi") if hip else ("nvml", "nvidia-smi")):
            if only and name != only:
                continue
            try:
                if getattr(self, "_open_" + name.replace("-", "_"))():
                    self.src = name
                    return
            except Exception as e:  # noqa: BLE001
                self.err.append(f"{name}: {type(e).__name__}: {e}"[:160])

    # ---- NVIDIA
    def _open_nvml(self):
        import pynvml as nv

        nv.nvmlInit()
        self.nv, self.h = nv, nv.nvmlDeviceGetHandleByIndex(self.index)
        return True

    def _open_nvidia_smi(self):
        if not shutil.which("nvidia-smi"):
            self.err.append("没有 nvidia-smi")
            return False
        p = subprocess.Popen(["nvidia-smi", f"--id={self.index}", "--query-gpu=" + ",".join(NV_FIELDS), "--format=csv,noheader,nounits", "-lms", "200"],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        atexit.register(p.kill)

        def pump():
            for line in p.stdout:
                v = [num(x) for x in line.split(",")]
                if len(v) == len(NV_FIELDS):
                    self.last = {"temp_c": v[0], "sm_mhz": v[1], "mem_mhz": v[2], "power_w": v[3], "power_limit_w": v[4], "throttle": nv_bits(v[5]), "at": time.time()}

        return self._start(pump)

    # ---- AMD
    def _open_sysfs(self):
        d, why = amd_card()
        if d is None:
            self.err.append("sysfs: " + why)
            return False
        h, self.fd, self.card = sorted(glob.glob(d + "/hwmon/hwmon*"))[0], {}, d
        label = {open(p).read().strip(): p[: -len("label")] + "input" for p in glob.glob(h + "/*_label")}
        for k, p in {"metrics": d + "/gpu_metrics", "sclk": label.get("sclk"), "mclk": label.get("mclk"), "edge": label.get("edge"), "junction": label.get("junction"),
                     "power": next((x for x in (h + "/power1_average", h + "/power1_input") if os.path.exists(x)), None), "cap": h + "/power1_cap"}.items():
            try:
                self.fd[k] = os.open(p, os.O_RDONLY)
            except (OSError, TypeError):  # 有的驱动、有的容器不给某一项
                pass
        s = self._sysfs()
        if s["sm_mhz"] is None and s["temp_c"] is None:
            self.err.append("sysfs: 频率和温度都读不出")
            return False
        return True

    def _sysfs(self):
        rd = lambda k: self._try(lambda: os.pread(self.fd[k], 4096, 0))
        f = lambda k, div: (lambda b: int(b) / div if b and b.strip().lstrip(b"-").isdigit() else None)(rd(k))
        s = parse_gpu_metrics(rd("metrics") or b"") or {**EMPTY, "temp_c": f("edge", 1e3), "hotspot_c": f("junction", 1e3), "sm_mhz": f("sclk", 1e6), "mem_mhz": f("mclk", 1e6), "power_w": f("power", 1e6)}
        return {**s, "power_limit_w": f("cap", 1e6), "at": time.time()}

    def _open_amd_smi(self):
        return self._poll(["amd-smi", "metric", "-g", str(self.index), "-c", "-t", "-p", "--json"], parse_amd_smi)

    def _open_rocm_smi(self):
        return self._poll(["rocm-smi", "--showtemp", "--showclocks", "--showpower", "--json"], parse_rocm_smi)

    def _poll(self, cmd, parse):
        if not shutil.which(cmd[0]):
            self.err.append("没有 " + cmd[0])
            return False

        def read():
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            self.last = {**parse(r.stdout, self.index), "at": time.time()}

        read()  # 先读一次：工具在但用不了就马上报错换下一个，不干等

        def loop():
            bad = 0
            while bad < 5:
                time.sleep(1)
                try:
                    read()
                    bad = 0
                except Exception:  # noqa: BLE001
                    bad += 1

        return self._start(loop)

    def _start(self, fn, limit=6):
        threading.Thread(target=fn, daemon=True).start()
        end = time.time() + limit
        while time.time() < end:
            if "at" in self.last:
                return True
            time.sleep(0.1)
        return False

    # ---- 统一读法
    def _try(self, fn):
        try:
            return fn()
        except Exception:  # noqa: BLE001  有的卡、有的驱动不给某一项
            return None

    def busy(self, since):
        """卡正忙的时候调。后台轮询的来源，最近一次读数要是在 since 以前读的，就不算，全记读不到，免得把空载的数当成忙时的。"""
        s = self.snap()
        return s if self.src in ("nvml", "sysfs") or s.get("at", 0) >= since else {**EMPTY, "at": s.get("at", 0)}

    def snap(self):
        if self.src == "sysfs":
            return self._sysfs()
        if self.src != "nvml":
            return dict(self.last)
        nv, h, t = self.nv, self.h, self._try
        return {"temp_c": t(lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)), "sm_mhz": t(lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)),
                "mem_mhz": t(lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM)), "power_w": t(lambda: nv.nvmlDeviceGetPowerUsage(h) / 1000),
                "power_limit_w": t(lambda: nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000), "throttle": nv_bits(t(lambda: nv.nvmlDeviceGetCurrentClocksThrottleReasons(h))), "at": time.time()}

    def thermal_us(self):
        """NVIDIA 驱动累计的温控降频时长（微秒），前后相减就是这段时间降了多久。读不到是 None。"""
        if self.src != "nvml":
            return None

        def f():
            v = self.nv.nvmlDeviceGetFieldValues(self.h, [self.nv.NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_THERM_SLOWDOWN])[0]
            return v.value.ullVal / 1e3 if v.nvmlReturn == 0 else None

        return self._try(f)

    def mem_floor(self):
        """忙时显存频率低于最高档的 89% 就算没起来（W7900 最高 1124，线在 1000 MHz）。只查一次。"""
        if not hasattr(self, "_floor"):
            m = self.max_mem_mhz()
            self._floor = 0.89 * m if m else None
        return self._floor

    def max_mem_mhz(self):
        if self.src == "nvml":
            return self._try(lambda: self.nv.nvmlDeviceGetMaxClockInfo(self.h, self.nv.NVML_CLOCK_MEM))
        if self.src == "nvidia-smi":
            return self._try(lambda: num(subprocess.run(["nvidia-smi", f"--id={self.index}", "--query-gpu=clocks.max.mem", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout))
        if self.src == "sysfs":
            return self._try(lambda: max(num(l.split(":")[1]) for l in _lines(self.card + "/pp_dpm_mclk") if ":" in l))
        return None

    def cool(self, limit=300):
        """到 HOT 就停下，等到 COOL 再继续；等了多久记进 waits。"""
        t = self.snap()["temp_c"]
        if t is None or t < self.HOT:
            return False
        s = time.time()
        while (self.snap()["temp_c"] or 0) > self.COOL and time.time() - s < limit:
            time.sleep(1)
        now = self.snap()["temp_c"]
        self.waits.append({"from_c": t, "to_c": now, "s": round(time.time() - s, 1)})
        if now is not None and now >= self.STOP:
            raise SystemExit(f"显卡 {now}°C 降不下来，停")
        if now is not None and now > self.COOL:  # 等满时限也降不到：这台机器空转就这么热，把线抬高，免得每次都白等
            self.COOL, self.HOT = now, min(self.STOP - 2, max(self.HOT, now + 3))
            print(f"等了 {limit} 秒只降到 {now:.0f}°C，停下等的温度线改为 {self.HOT:.0f}°C", flush=True)
        return True


def at_end(gpu, ev, nxt, since):
    """等 ev 这一段跑完，趁后面的活还在跑，读一次状态。读完发现后面那段（nxt）也跑完了，这次就读晚了，不算。"""
    ev.synchronize()
    s = gpu.busy(since)
    return {**EMPTY, "at": s.get("at", 0)} if nxt.query() else s


def mix(ss):
    """几次读数合成一条：数取中位，清单（限制频率的原因）取并集。一次都没读到的项是 None。"""
    out = {}
    for k in dict.fromkeys(k for s in ss for k in s if k != "at"):
        v = [s[k] for s in ss if s.get(k) is not None]
        out[k] = None if not v else sorted({x for y in v for x in y}) if isinstance(v[0], list) else pct(v, 50)
    return {**EMPTY, **out}


def why_blind(session, health):
    """这一次为什么读不到频率和温度。每段只试指定的来源，原因可能只记在体检里。"""
    return "；".join((session or {}).get("telemetry_errors") or (health or {}).get("telemetry_errors") or []) or "原因没记下来"


def clock_note(rs):
    """测的时候卡是什么状态，写成一两句话。rs 是带 state() 那几项的记录。"""
    out, v = [], lambda k: [r[k] for r in rs if r.get(k)]
    if v("sm_mhz") and max(v("sm_mhz")) > 1.05 * min(v("sm_mhz")):
        out.append(f"频率没有锁定，测的时候核心频率在 {min(v('sm_mhz')):.0f}–{max(v('sm_mhz')):.0f} MHz 之间。绝对毫秒数受它影响，加速比是成对测的。")
    if v("power_w") and v("power_limit_w"):
        cap = sum("power_cap" in (r.get("throttle_seen") or []) or "sw_power_cap" in (r.get("throttle_seen") or []) for r in rs)
        out.append(f"跑的时候功耗 {min(v('power_w')):.0f}–{max(v('power_w')):.0f} W，上限 {max(v('power_limit_w')):.0f} W" + (f"；{len(rs)} 项里有 {cap} 项驱动报过「被功耗上限压着」。" if cap else "，没有顶到上限。"))
    return out


def bad_group(s1, s2, th0, th1, mem_floor=None):
    """这段测量算不算数：返回作废原因列表。s1、s2 是同一个内核的头一段和最后一段快跑完时的状态；mem_floor 是忙时显存频率的下限，不给就不查。"""
    why = []
    if mem_floor and any(s["mem_mhz"] is not None and s["mem_mhz"] < mem_floor for s in (s1, s2)):
        why.append("显存频率没起来")
    if any(set(s["throttle"] or []) & {"sw_thermal", "hw_thermal"} for s in (s1, s2)) or (th0 is not None and th1 is not None and th1 > th0):
        why.append("温控降频")
    a, b = s1["sm_mhz"], s2["sm_mhz"]
    if a and b and s1.get("at") != s2.get("at") and abs(a - b) > 0.1 * max(a, b):
        why.append("频率变化超过 10%")
    return why


def pct(xs, q):
    s = sorted(xs)
    k = (len(s) - 1) * q / 100
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summ(xs):
    return {"n": len(xs), "median": pct(xs, 50), "p10": pct(xs, 10), "p90": pct(xs, 90), "min": min(xs), "max": max(xs)}


def boot_ci(xs, stat=lambda v: pct(v, 50), n=2000, seed=0):
    r = random.Random(seed)
    b = sorted(stat([xs[r.randrange(len(xs))] for _ in xs]) for _ in range(n))
    return [b[int(0.025 * n)], b[int(0.975 * n) - 1]]


def _first(*paths):
    for p in paths:
        try:
            return open(p).read().split()
        except OSError:
            pass
    return []


def cpus():
    """真能用的核数：容器常把核数限得比宿主机少。"""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    v = _first("/sys/fs/cgroup/cpu.max") or _first("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") + _first("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if len(v) == 2 and v[0].isdigit() and int(v[1]):
        n = min(n, max(1, round(int(v[0]) / int(v[1]))))
    return n


def throttled():
    """容器至今有几个调度周期被限了 CPU。没有限额的机器上是 None。"""
    v = _first("/sys/fs/cgroup/cpu.stat", "/sys/fs/cgroup/cpu/cpu.stat")
    return int(v[v.index("nr_throttled") + 1]) if "nr_throttled" in v else None


def mem_mb():
    """可用内存（MB）；容器有上限就取小的那个。读不到就当够用。"""
    v = [int(l.split()[1]) // 1024 for l in _lines("/proc/meminfo") if l.startswith("MemAvailable")]
    lim = _first("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes")
    return min(v + [int(x) // 2**20 for x in lim if x.isdigit()] + [10**6])


def _lines(p):
    try:
        return open(p).read().splitlines()
    except OSError:
        return []


def driver(hip):
    run = lambda *c: subprocess.run(c, capture_output=True, text=True, timeout=20).stdout.strip()
    try:
        if not hip:
            return run("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader").splitlines()[0]
        if os.path.exists("/sys/module/amdgpu/version"):
            return "amdgpu " + open("/sys/module/amdgpu/version").read().strip()
        s = run("rocm-smi", "--showdriverversion", "--json")
        return "amdgpu " + json.loads(s[s.index("{"):])["system"]["Driver version"]
    except Exception:  # noqa: BLE001
        return None


def device():
    """机器和软件环境。不记主机名、用户名和路径。"""
    import torch

    p, hip = torch.cuda.get_device_properties(0), torch.version.hip
    v = {}
    for n in ("torch", "triton", "numpy"):
        try:
            v[n] = md.version(n)
        except md.PackageNotFoundError:
            v[n] = None
    # 以真正导入的为准：同一台机器上可能装了不止一份 triton
    import triton

    v["triton"], v["torch"] = triton.__version__, torch.__version__
    return {"platform": "hip" if hip else "cuda", "name": p.name, "arch": getattr(p, "gcnArchName", "").split(":")[0] if hip else "sm_%d%d" % torch.cuda.get_device_capability(0),
            "memory_gb": round(p.total_memory / 2**30, 2), "cores": p.multi_processor_count, "driver": driver(bool(hip)), "runtime": hip or torch.version.cuda, "packages": v,
            "python": platform.python_version(), "kernel": platform.release(), "cpu_count": os.cpu_count(), "cpus_usable": cpus()}


def matrix_unit_ok(dev):
    """正式计时只认：AMD 的卡，或 sm_80 以上的 NVIDIA 卡。更老的卡 Triton 用不上张量核，只能冒烟。"""
    return dev["platform"] == "hip" or int(dev["arch"].split("_")[1]) >= 80


def append(path, *rows_):
    """追加并立刻落盘，断了能接着跑，机器突然被收走也只丢正在测的那一条（或那一批）。"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows_))
        f.flush()
        os.fsync(f.fileno())


def save(path, text):
    """整份写：先写临时文件再改名，任何时候拿走的都是完整的一份。"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Mark:
    """记下正在测哪一项。进程崩了、卡死被杀，下次启动能看出是哪一项，不会一直栽在同一处。"""

    def __init__(self, out):
        self.p, self.last = os.path.join(out, "inflight.json"), {}
        try:
            self.last = json.load(open(self.p))
        except (OSError, ValueError):
            pass

    def crashes(self, key):
        return self.last.get("n", 0) if self.last.get("key") == key else 0

    def start(self, key):
        save(self.p, json.dumps({"key": key, "n": self.crashes(key) + 1}, ensure_ascii=False))

    def done(self):
        if os.path.exists(self.p):
            os.remove(self.p)


def rows(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for l in f:
            try:
                out.append(json.loads(l))
            except ValueError:
                pass  # 上次写到一半被杀掉的那一行
    return out
