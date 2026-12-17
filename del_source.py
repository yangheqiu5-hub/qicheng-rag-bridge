# 按文件名删除 kotaemon index_1 里的指定来源（连同 chunk / section / 向量）
# 只删命令行指定的文件，不动其他来源。用法：python del_source.py <文件名> [<文件名> ...]
import sys
import os

ROOT = r"D:\项目\261106\rag\kotaemon"
if not os.path.isdir(ROOT):
    # 非本机（云端 rag/ 根布局或仓根布局）：按脚本所在目录推导
    _HERE = os.path.dirname(os.path.abspath(__file__))
    ROOT = _HERE if os.path.isdir(os.path.join(_HERE, "libs")) else os.path.join(_HERE, "kotaemon")
sys.path.insert(0, os.path.join(ROOT, "libs"))
sys.path.insert(0, os.path.join(ROOT, "libs", "ktem"))
sys.path.insert(0, os.path.join(ROOT, "libs", "kotaemon"))
os.chdir(ROOT)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

INDEX_ID = 1


def pin_windows_runtime():
    """与 upload_kotaemon.py 一致：lancedb/pyarrow 导入前加载 MSVCP140.dll。"""
    if os.name != "nt":
        return
    dll = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "MSVCP140.dll")
    if not os.path.isfile(dll):
        return
    try:
        import ctypes

        ctypes.WinDLL(dll)
    except OSError:
        pass


pin_windows_runtime()

from ktem.app import BaseApp
from ktem.settings import BaseSettingGroup, SettingGroup, SettingReasoningGroup
from theflow.settings import settings as flow_settings


class MiniApp(BaseApp):
    def __init__(self):
        self.dev_mode = False
        self.app_name = "Kotaemon"
        self.app_version = "local"
        self.f_user_management = False
        self._theme = None
        self.user_id = None
        self._tabs = None
        self.default_settings = SettingGroup(
            application=BaseSettingGroup(settings=flow_settings.SETTINGS_APP),
            reasoning=SettingReasoningGroup(settings=flow_settings.SETTINGS_REASONING),
        )
        self.register_extensions()
        self.register_reasonings()
        self.initialize_indices()


targets = [a for a in sys.argv[1:] if not a.startswith("--")]
if not targets:
    print("用法：python del_source.py <文件名> [...]")
    sys.exit(1)

app = MiniApp()
raw = app.index_manager._indices
indices = list(raw.values()) if hasattr(raw, "values") else list(raw)
fi = next((i for i in indices if i.id == INDEX_ID), None)
if fi is None:
    print(f"❌ 找不到 index {INDEX_ID}")
    sys.exit(1)

from sqlalchemy import select
from sqlalchemy.orm import Session
from ktem.db.models import engine

from sqlalchemy import delete, select
from sqlalchemy.orm import Session
from ktem.db.models import engine

Source = fi._resources["Source"]
Index = fi._resources["Index"]

with Session(engine) as s:
    rows = s.execute(select(Source)).scalars().all()
    want = {r.name: str(r.id) for r in rows if r.name in targets}

for name in targets:
    if name not in want:
        print(f"⚠️ 库里没有：{name}")
        continue
    sid = want[name]
    # 逻辑同 FileIndex pipeline 的 delete_file，但顺序改为「先清存储、后删记录」：
    # 中途失败时记录还在，重跑可继续，不会留下删不掉引用的孤儿文档。
    with Session(engine) as s:
        vs_ids, ds_ids = [], []
        for each in s.execute(select(Index).where(Index.source_id == sid)).scalars().all():
            if each.relation_type == "vector":
                vs_ids.append(each.target_id)
            elif each.relation_type in ("document", "section"):
                ds_ids.append(each.target_id)
        index_rows = s.execute(select(Index).where(Index.source_id == sid)).scalars().all()
    if vs_ids and fi._vs:
        fi._vs.delete(vs_ids)
    if ds_ids and fi._docstore:
        fi._docstore.delete(ds_ids)
    with Session(engine) as s:
        for each in index_rows:
            s.delete(each)
        s.execute(delete(Source).where(Source.id == sid))
        s.commit()
    print(f"✅ 已删除：{name}（向量 {len(vs_ids)} / 文档 {len(ds_ids)}）")

with Session(engine) as s:
    left = s.execute(select(fi._resources["Source"])).scalars().all()
print(f"\n剩余 source 数：{len(left)}")
