"""在体检的影子里跑一个用例：候选自己的启动代码算参数，只编译、不启动。
由 python -m preflight run 拉起；脚本的文件名就是用例名。结果一行一个用例，追加到 AGENT_NOTES 指的文件。"""
import importlib, json, os

import spy


def go(script):
    import torch
    from triton.runtime.driver import driver
    from triton.runtime.errors import OutOfResources
    from preflight.core import read
    props, case = torch.cuda.get_device_properties(0), os.path.basename(script).removesuffix(".py").replace("-", ":")
    hip = torch.version.hip is not None
    gpu = props.gcnArchName if hip else f"sm_{props.major}{props.minor}"
    limit = driver.active.utils.get_device_properties(0)["max_shared_mem"]
    # PyTorch 里能查到上限：AMD 上是 shared_memory_per_block，N 卡上这个恒为 48 KiB，真上限是 _optin
    props.shared_memory_per_block = limit if hip else 49152
    if not hip: props.shared_memory_per_block_optin = limit
    tries, end = [], dict(end="跑完")

    def launch(run0, fn, args, grid, kw):
        t = dict(spy.describe(fn, args, kw))
        tries.append(t)
        try: t.update(read(run0(fn, *args, grid=grid, **kw), gpu))
        except BaseException as e: t.update(verdict="起不来·编译", error=spy.brief(e)); raise
        if t["shared"] > limit:  # 真卡在这里抛错。照样抛，候选里「失败了就降级重试」的写法才体检得了
            raise OutOfResources(t["shared"], limit, "shared memory")
        return None
    drive = importlib.import_module(os.environ["AGENT_DRIVER"])
    try:
        with spy.wrap(launch): drive.shape_case(spy.load(os.environ["AGENT_CANDIDATE"]), case)
    except OutOfResources as e: end = dict(end="超内存", error=str(e))
    except Exception as e: end = dict(end="报错", error=spy.brief(e))
    with open(os.environ["AGENT_NOTES"], "a") as f:
        f.write(json.dumps(dict(gpu=gpu, case=case, limit=limit, **end, tries=tries), ensure_ascii=False) + "\n")
