"""Python 每次起来都会先找这个名字的文件。preflight record 把这个目录放进 PYTHONPATH，SGLang 另起的调度进程也就跟着录上了。
没设 PREFLIGHT_RECORD 时什么都不做。做完再把原来那份 sitecustomize 接着载入，不挡别人的路。"""
import importlib.util, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p) != HERE]


class Watch:
    """等到有人真的导入 Triton，导完马上装钩子。这个进程不用 Triton，就什么都不会发生"""
    busy = False

    @classmethod
    def find_spec(cls, name, path=None, target=None):
        if name != "triton" or cls.busy: return None
        cls.busy = True  # 不能在这里就把自己撤掉：torch 会先问一声有没有 Triton，问完并不导入
        try: spec = importlib.util.find_spec(name)
        finally: cls.busy = False
        if spec is None or spec.loader is None: return spec
        load = spec.loader.exec_module

        def exec_module(module):
            load(module)
            sys.meta_path.remove(cls)
            root = os.path.dirname(HERE)  # 按路径载入 preflight，不往服务的搜索路径里加东西
            if "preflight" not in sys.modules:
                s = importlib.util.spec_from_file_location("preflight", os.path.join(root, "__init__.py"), submodule_search_locations=[root])
                sys.modules["preflight"] = m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
            from preflight.record import hook
            hook()
        spec.loader.exec_module = exec_module
        return spec


if os.environ.get("PREFLIGHT_RECORD"): sys.meta_path.insert(0, Watch)
me = sys.modules.pop("sitecustomize")
try: import sitecustomize
except ModuleNotFoundError as e:
    if e.name != "sitecustomize": raise
finally: sys.modules.setdefault("sitecustomize", me)
