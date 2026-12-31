"""让扫描用的进程看不到镜像里装的 aiter，和没有安装它的电脑一样。镜像里那一份是给 SGLang 0.5.19 开发版配的，1.0.1 要的模块它没有，也不认识 gfx1201；一导入就报错，用例走不到内核。
只拦「按路径找到 aiter」这一步：预检第二遍会自己垫空壳，照常起作用。显卡上的测试不经过这里。"""
import importlib.machinery as m

real = m.PathFinder.find_spec
m.PathFinder.find_spec = staticmethod(lambda name, path=None, target=None: None if name == "aiter" else real(name, path, target))
