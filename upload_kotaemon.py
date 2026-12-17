#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量将 rag入库包 目录下的 .md 文件上传到 kotaemon RAG 系统
直接调用 App + FileIndex 的 pipeline，不启动 Web UI
"""
import sys
import os
import json
from datetime import datetime
from pathlib import Path

# --- 路径配置 ---
# 云端目录是 /opt/qicheng/rag/kotaemon 与 /opt/qicheng/doc/ruku，布局与本机一致；
# 本机路径不存在时按「脚本所在目录」推导，避免云端还要改一遍常量（2026-12-14）。
# 2026-12-17 入仓（qicheng-rag-bridge）后脚本可能位于 kotaemon 仓根：两种布局都适配——
# rag/ 根布局取 _HERE/kotaemon，仓根布局 _HERE 本身就是 kotaemon。
_HERE = Path(__file__).resolve().parent
_ROOT_WIN = Path(r"D:\项目\261106\rag\kotaemon")
ROOT = str(_ROOT_WIN if _ROOT_WIN.is_dir() else (
    _HERE / "kotaemon" if (_HERE / "kotaemon").is_dir() else _HERE))
# 唯一入库语料目录。一级子目录 = 一个知识库（选科/、规划/…），目录名就是类别名，
# 脚本递归扫描，所以子目录里的 .md 会被入库，不再需要摊平。
# 文件名仍是唯一键（库里按 name 判重），不同目录的同名文件会互相顶掉，放进来之前先改名。
_SRC_WIN = Path(r"D:\项目\261106\doc\ruku")
SOURCE_DIR = str(_SRC_WIN if _SRC_WIN.is_dir() else (
    _HERE.parent / "doc" / "ruku" if (_HERE.parent / "doc").is_dir()
    else _HERE.parent.parent / "doc" / "ruku"))
# --source <目录>：临时改入库来源目录，绕过上面的固定目录（调试用，常规入库不要用）
if "--source" in sys.argv:
    SOURCE_DIR = sys.argv[sys.argv.index("--source") + 1]
    print(f"[0] 来源目录已被 --source 覆盖为：{SOURCE_DIR}")
INDEX_ID = 1  # 使用 index_1


def _category_of(fp):
    """文件归属的知识库 = 相对入库目录的一级子目录名；直接放根下的算 _root。"""
    parts = Path(fp).parent.relative_to(SOURCE_DIR).parts
    return parts[0] if parts else "_root"

sys.path.insert(0, os.path.join(ROOT, "libs"))
sys.path.insert(0, os.path.join(ROOT, "libs", "ktem"))
sys.path.insert(0, os.path.join(ROOT, "libs", "kotaemon"))
os.chdir(ROOT)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
# theflow 的节点缓存默认落在 %TEMP%\theflow_<user>：Windows 清理会把它连缓存带锁一起删掉，
# 而锁是 diskcache 的磁盘锁，进程被杀就赖着不走（2026-11-17 卡死一整轮入库的原因）。
# 挪到 app data 目录，跟索引同生共死。必须在 import theflow 之前设 —— CACHE 的 path
# 在 theflow.settings 导入时就定型了（settings/default.py 的模块级常量）。
os.environ.setdefault("THEFLOW_TEMP_PATH", os.path.join(ROOT, "ktem_app_data", "theflow"))

# 库隔离锚点（2026-11-30）：ktem import 链上的模块（ktem/main.py 等）会先于本工程的
# flowsettings 调 decouple 的 config()，把进程级配置仓库锁到别家 .env——本进程会跟着
# 写进别家的向量库（桥接端同因静默读错库，11-26~11-30 全站检索瘫，诊断见启程主仓
# .scratch/retrieval-route-intent/）。os.environ 永远优先于任何 .env，import ktem
# 之前设锚即免疫；外部仍可用环境变量覆盖。
os.environ.setdefault("KH_VECTORSTORE_PROJECT", "qicheng")


def pin_windows_runtime():
    """必须在 lancedb/pyarrow 导入之前加载 MSVCP140.dll（见 rag_bridge.py 同名函数）。

    不加载的话，连续索引多个文件会在中途段错误（实测 179 个文件跑到第 4 个崩）。
    """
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


def clear_stale_flow_lock():
    """清掉 theflow 文件缓存里「持锁进程已死」的残留锁。

    theflow 的 FileCache 用 diskcache.RLock，锁状态 (pid-tid, count) 存在磁盘上。
    进程被杀时不会释放，之后每个进程都会在 acquire 里 1ms 自旋无限等待 ——
    表现就是入库卡在 "Got 0 page thumbnails" 之后、CPU 3%、无网络、永不返回。
    只清持有者已退出的锁，正在跑的兄弟进程不受影响。
    """
    try:
        import diskcache
        from theflow.utils.paths import temp_path

        # 锁在 FileCache 的目录里：theflow/settings/default.py 的 CACHE path =
        # temp_path()/cache（受 THEFLOW_TEMP_PATH 控制）。不能用 default_theflow_path()
        # —— 那是 .theflow/（节点缓存），两个目录不同，2026-11-24 实测清错地方
        # 导致残留锁漏清、入库卡死在「Got 0 page thumbnails」后自旋。
        path = str(Path(temp_path()) / "cache")
        if not os.path.isdir(path):
            return
        cache = diskcache.Cache(path)
        value = cache.get("__lock__")
        if value:
            pid = int(str(value[0]).split("-")[0])
            alive = pid == os.getpid()
            if not alive:
                try:
                    import psutil
                    alive = psutil.pid_exists(pid) and psutil.Process(pid).is_running()
                except Exception:
                    alive = False
            if not alive:
                cache.delete("__lock__")
                print(f"   已清除残留缓存锁（持有者 PID {pid} 已退出）")
        cache.close()
    except Exception as exc:
        print(f"   缓存锁检查跳过：{exc}")


print(f"[1] 加载模块...")
from ktem.app import BaseApp
from ktem.index import IndexManager
from sqlalchemy.orm import Session
from ktem.db.models import engine
from ktem.settings import BaseSettingGroup, SettingGroup, SettingReasoningGroup
from theflow.settings import settings as flow_settings


class MiniApp(BaseApp):
    """精简版 App：只初始化索引管线，不渲染 UI"""

    def __init__(self):
        self.dev_mode = False
        self.app_name = "Kotaemon"
        self.app_version = "local"
        self.f_user_management = False
        self._theme = None
        self.user_id = None
        self._tabs = None
        # register_reasonings 之前必须先建 default_settings（与 BaseApp.__init__ 一致）
        self.default_settings = SettingGroup(
            application=BaseSettingGroup(settings=flow_settings.SETTINGS_APP),
            reasoning=SettingReasoningGroup(settings=flow_settings.SETTINGS_REASONING),
        )
        self.register_extensions()
        self.register_reasonings()
        self.initialize_indices()


def write_manifest(fi):
    """按目录分组写出「类别 → 文件名 → doc_id」快照，供桥接做检索范围映射。

    kotaemon 只存文件名和 sha256，不保留原始路径，类别只能靠这份快照。
    每次入库后重写；missing 列出目录里有、库里没有的文件，用来发现两边漂移。
    """
    from sqlalchemy import select
    from sqlalchemy.orm import Session
    from ktem.db.models import engine

    with Session(engine) as s:
        rows = s.execute(select(fi._resources["Source"])).scalars().all()
    name2id = {r.name: str(r.id) for r in rows}

    cats = {}
    for fp in sorted(Path(SOURCE_DIR).rglob("*.md")):
        cats.setdefault(_category_of(fp), []).append(fp.name)

    out = {"generated": datetime.now().isoformat(timespec="seconds"), "categories": {}}
    for cat, names in sorted(cats.items()):
        out["categories"][cat] = {
            "files": sorted(names),
            "doc_ids": [name2id[n] for n in names if n in name2id],
            "missing": sorted(n for n in names if n not in name2id),
        }
    path = Path(SOURCE_DIR) / "_manifest.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"   范围快照已写入 {path}")
    for cat, v in out["categories"].items():
        flag = f"，⚠️ {len(v['missing'])} 个未入库" if v["missing"] else ""
        print(f"      {cat}: {len(v['doc_ids'])} 个 doc_id{flag}")


def main():
    clear_stale_flow_lock()
    print("[1/5] 初始化 App ...")
    app = MiniApp()

    # 获取 index_manager
    from ktem.index.file.index import FileIndex

    mgr = app.index_manager
    raw = mgr._indices
    indices = list(raw.values()) if hasattr(raw, "values") else list(raw)
    if not indices:
        print("❌ 未找到任何索引，请先在 Web UI 中创建 file index")
        return
    idx = [i for i in indices if i.id == INDEX_ID]
    if not idx:
        print(f"❌ 未找到 id={INDEX_ID} 的索引，当前有: {[i.id for i in indices]}")
        return
    fi = idx[0]
    print(f"✅ 使用索引: {fi.name} (id={fi.id})")

    user_id = "default"
    settings = fi.get_user_settings()

    print("[2/5] 扫描源文件 ...")
    if not Path(SOURCE_DIR).is_dir():
        print(f"❌ 语料目录不存在：{SOURCE_DIR}")
        return
    # 递归扫子目录：一级子目录名即知识库类别，入库范围按目录分组
    md_files = sorted(Path(SOURCE_DIR).rglob("*.md"))
    if not md_files:
        print(f"❌ 语料目录里没有 .md 文件：{SOURCE_DIR}")
        return
    # 判重按文件名（kotaemon 的 Source.name），不同目录的同名文件会互相顶掉。
    # 职业库下每个行业目录都有 01-… 这类重名文件，必须提前拦住，不能静默漏。
    name2paths = {}
    for fp in md_files:
        name2paths.setdefault(fp.name, []).append(str(fp.relative_to(SOURCE_DIR)))
    dups = {n: ps for n, ps in name2paths.items() if len(ps) > 1}
    if dups:
        print(f"❌ 发现 {len(dups)} 组同名文件：入库按文件名判重，同名会互相顶掉。")
        print("   处理方式：给文件名加来源前缀（如「集成电路-01-行业概览.md」）后重跑。")
        for n, ps in list(dups.items())[:10]:
            print(f"   {n}")
            for p in ps:
                print(f"      - {p}")
        if len(dups) > 10:
            print(f"   ...共 {len(dups)} 组")
        return
    # 可选 --under <相对路径>：只处理该目录下的文件（如 --under 职业），默认全量。
    # 用于新知识库分批入库，避免顺带把其他目录里尚未决策的文件一起灌进去。
    if "--under" in sys.argv:
        prefix = sys.argv[sys.argv.index("--under") + 1].replace("\\", "/").strip("/")
        md_files = [f for f in md_files
                    if str(f.relative_to(SOURCE_DIR)).replace("\\", "/").startswith(prefix + "/")]
        if not md_files:
            print(f"❌ --under {prefix} 下没有 .md 文件")
            return
        print(f"   --under {prefix}：只处理该目录下 {len(md_files)} 份")
    by_cat = {}
    for fp in md_files:
        by_cat.setdefault(_category_of(fp), []).append(fp.name)
    print(f"   共 {len(md_files)} 个 .md，按目录分 {len(by_cat)} 类：")
    for cat in sorted(by_cat):
        print(f"      {cat}: {len(by_cat[cat])} 份")
    # 可选 --only <文件名>：只索引指定文件（默认仍全量）。支持逗号分隔多个名字，
    # 便于「改了几十份源文件后只重入这些」——逐个传 --only 每次都要重载索引管线。
    if "--only" in sys.argv:
        want = {n.strip() for n in sys.argv[sys.argv.index("--only") + 1].split(",") if n.strip()}
        missing = want - {f.name for f in md_files}
        if missing:
            print(f"❌ --only 里有 {len(missing)} 个名字不在本次范围：{sorted(missing)[:5]}")
            return
        md_files = [f for f in md_files if f.name in want]
        print(f"   --only：{len(md_files)} 份指定文件")
    # 可选 --from <文件名>：断点续跑——按脚本自身排序（sorted rglob）从该文件起重入。
    # 全量重标被中断（待机、关机、误关窗口）后接着跑，避免整库 --force 再烧一遍。
    resume_from = None
    if "--from" in sys.argv:
        start = sys.argv[sys.argv.index("--from") + 1]
        names = [f.name for f in md_files]
        if start not in names:
            print(f"❌ --from {start} 不在本次处理范围内")
            return
        resume_from = names.index(start)
        md_files = md_files[resume_from:]
        print(f"   --from {start}：从第 {resume_from + 1} 份起，共 {len(md_files)} 份（隐含 --force）")
    # kotaemon 对 reindex=False 的重复文件名直接抛 ValueError；这里先查库跳过，
    # 支持断点续跑（中断后重跑只补未入库的文件）。
    from sqlalchemy import select as _select
    from sqlalchemy.orm import Session as _Session
    from ktem.db.models import engine as _engine

    # 「已入库」只认真正有 chunk 的文件：入库被中断时 Source 行先落库、chunk 还没写，
    # 这种文件对检索不可见，却会被 name 判重永久跳过（2026-11-17 实测 10 篇踩过）。
    # 所以按 Source ⋈ Index 求交集算已入库，剩下有 Source 无 chunk 的算残档，重跑时强制 reindex。
    _Src, _Idx = fi._resources["Source"], fi._resources["Index"]
    with _Session(_engine) as _s:
        existing = {n for (n,) in _s.execute(
            _select(_Src.name).join(_Idx, _Idx.source_id == _Src.id).distinct())}
        ghosts = {r.name for r in _s.execute(_select(_Src)).scalars().all()} - existing
    before = len(md_files)
    # 可选 --force：已入库的文件也重入（pipeline 的 reindex=True 会先删旧记录再写）。
    # 改了切分或元数据逻辑后必须用它——否则旧 chunk 永远带着旧标签。
    force = "--force" in sys.argv or resume_from is not None
    if not force:
        md_files = [f for f in md_files if f.name not in existing]
    else:
        print(f"   --force：{len(md_files)} 份全部重入（含已入库）")
    if ghosts:
        print(f"   ⚠️ {len(ghosts)} 个残档（有记录无 chunk，上次入库被中断）：重跑时强制 reindex")
    print(f"   共 {before} 个 .md 文件，跳过已入库 {before - len(md_files)} 个，待处理 {len(md_files)} 个")
    if not md_files:
        print("✅ 全部文件均已入库，无需处理")
        # 上一次入库若被中断，FTS 索引可能停在半成品状态（向量能查、全文查不到），
        # 早退前也重建一次收尾——别让「都入库了」掩盖索引不一致（分析文档 F8，
        # code review 抓过早退跳过重建的口子）。
        try:
            if getattr(fi, "_docstore", None):
                fi._docstore.refresh_fts_index()
                print("   ✅ FTS 索引已重建（收尾）")
        except Exception as exc:
            print(f"   ⚠️ FTS 索引重建失败（不影响向量检索）：{exc}")
        write_manifest(fi)
        return

    print("[3/5] 创建索引管线 ...")
    pipeline = fi.get_indexing_pipeline(settings, user_id)

    total_ok = total_err = 0
    errors_detail = []

    print("[4/5] 开始索引 ...")
    for i, fp in enumerate(md_files, 1):
        try:
            output_stream = pipeline.stream([str(fp)], reindex=(fp.name in ghosts) or force)
            while True:
                resp = next(output_stream)
                if resp is None:
                    continue
                if resp.channel == "debug":
                    print(f"      [DEBUG] {resp.text}")
        except StopIteration as e:
            results, errors, docs = e.value
            ok = len([r for r in results if r])
            err_cnt = len([x for x in errors if x])
            total_ok += ok
            total_err += err_cnt
            if err_cnt > 0:
                for er in errors:
                    if er:
                        errors_detail.append((fp.name, er))
            status = "✅" if ok else "⚠️"
            print(f"  [{i}/{len(md_files)}] {status} {fp.name} → {ok} chunk(s), {err_cnt} error(s)")
        except Exception as exc:
            total_err += 1
            errors_detail.append((fp.name, str(exc)))
            print(f"  [{i}/{len(md_files)}] ❌ {fp.name} → ERROR: {exc}")

    print("[5/5] 汇总 ...")
    print(f"   ✅ 成功: {total_ok} 个块 / ⚠️ 失败: {total_err} 个块")
    if errors_detail:
        print("\n错误详情:")
        for name, err in errors_detail:
            print(f"   - {name}: {err}")
    print(f"\n完成！共处理 {len(md_files)} 个文件")
    write_manifest(fi)
    # FTS 索引收尾（分析文档 F8）：add() 每批都会重建索引，但最后一批之后
    # 再重建一次才保证覆盖全量；中途崩溃/批边界会留下「向量查得到、FTS 查不到」
    # 的静默不一致。失败不阻断入库（向量主路可用），只告警。
    try:
        if getattr(fi, "_docstore", None):
            fi._docstore.refresh_fts_index()
            print("   ✅ FTS 索引已重建（收尾）")
    except Exception as exc:
        print(f"   ⚠️ FTS 索引重建失败（不影响向量检索）：{exc}")


if __name__ == "__main__":
    main()
