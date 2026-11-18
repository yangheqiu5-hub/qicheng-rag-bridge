#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, os
from pathlib import Path

ROOT = r"D:\项目\261106\rag\kotaemon"
SOURCE_DIR = r"D:\项目\261026\03-蓝皮书与课程体系\教育规划营详细内容\2980 教育规划营详细内容"
INDEX_ID = 1

sys.path.insert(0, os.path.join(ROOT, "libs"))
sys.path.insert(0, os.path.join(ROOT, "libs", "ktem"))
sys.path.insert(0, os.path.join(ROOT, "libs", "kotaemon"))
os.chdir(ROOT)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from ktem.settings import BaseSettingGroup, SettingGroup, SettingReasoningGroup
from ktem.index import IndexManager
import theflow.settings as flowsettings


class MiniApp:
    def __init__(self):
        self.dev_mode = getattr(flowsettings.settings, "KH_MODE", "") == "dev"
        self.app_name = getattr(flowsettings.settings, "KH_APP_NAME", "Kotaemon")
        self.app_version = getattr(flowsettings.settings, "KH_APP_VERSION", "")
        self.f_user_management = False
        self.user_id = "default"
        self.default_settings = SettingGroup(
            application=BaseSettingGroup(settings=flowsettings.settings.SETTINGS_APP),
            reasoning=SettingReasoningGroup(settings=flowsettings.settings.SETTINGS_REASONING),
        )
        self.index_manager = IndexManager(self)
        self.index_manager.on_application_startup()


def main():
    print("[1/5] 初始化 App ...")
    app = MiniApp()

    mgr = app.index_manager
    indices = mgr._indices
    if not indices:
        print("ERROR: 未找到任何索引")
        return

    # 找到 index id = INDEX_ID
    fi = None
    for i in indices:
        if i.id == INDEX_ID:
            fi = i
            break
    if fi is None:
        print(f"ERROR: 未找到 id={INDEX_ID} 的索引")
        return

    print(f"OK: 使用索引 {fi.name} (id={fi.id})")

    user_id = "default"
    user_settings = fi.get_user_settings()

    print("[2/5] 扫描源文件 ...")
    # 要添加的额外文件。
    # 2026-11-18：整本《阿留教育规划蓝皮书（2025版）_文字整理.md》不再入库——
    # 它与 doc/ruku/规划 下的 12 个分片内容 1:1 重复（764.5KB 对 764.5KB），
    # 1297 个块占全库 21%，把 FTS 排名全挤满（见 混合检索实施分析.md F1）。
    # 分片已完整覆盖正文，删整本内容零损失；不要再把它加回清单。
    extra_files = [
        "教育政策类型资料汇编-蓝皮书2025版×规划营6.0.md",
        "教育路径类型资料汇编-蓝皮书2025版×规划营6.0.md",
        "阿留教育规划营 6.0 课程_详尽版总结(1).docx"
    ]
    md_files = [Path(SOURCE_DIR) / f for f in extra_files if (Path(SOURCE_DIR) / f).exists()]
    print(f"   共 {len(md_files)} 个文件待处理")
    if not md_files:
        print("ERROR: 未找到任何文件")
        return

    print("[3/5] 创建索引管线 ...")
    pipeline = fi.get_indexing_pipeline(user_settings, user_id)

    total_ok = total_err = 0
    errors_detail = []

    print("[4/5] 开始索引 ...")
    for i, fp in enumerate(md_files, 1):
        try:
            print(f"  [{i}/{len(md_files)}] 索引: {fp.name} ...")
            output_stream = pipeline.stream([str(fp)], reindex=True)
            while True:
                resp = next(output_stream)
                if resp is None:
                    continue
                if resp.channel == "debug":
                    print(f"    {resp.text}")
        except StopIteration as e:
            results, errors, docs = e.value if e.value else ([], [], [])
            ok = len([r for r in results if r])
            err_cnt = len([x for x in errors if x])
            total_ok += ok
            total_err += err_cnt
            if err_cnt > 0:
                for er in errors:
                    if er:
                        errors_detail.append((fp.name, er))
            status = "OK" if ok else "WARN"
            print(f"    {status} {fp.name} -> {ok} chunks, {err_cnt} errors")
        except Exception as exc:
            total_err += 1
            errors_detail.append((fp.name, str(exc)))
            print(f"    FAIL {fp.name} -> ERROR: {exc}")

    print("[5/5] 汇总 ...")
    print(f"   成功: {total_ok} 个块 / 失败: {total_err} 个块")
    if errors_detail:
        print("\n错误详情:")
        for name, err in errors_detail:
            print(f"   - {name}: {err}")
    print(f"\n完成！共处理 {len(md_files)} 个文件")


if __name__ == "__main__":
    main()