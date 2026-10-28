import os


def pin_windows_runtime():
    """抢先加载系统 VC++ 运行库，避免 pyarrow 自带的旧版 MSVCP140 抢占。

    `import ktem.main` 会经 lancedb 拉起 pyarrow，而 pyarrow 16.1 自带
    MSVCP140 14.28（VS2019）。Windows 按同名模块先到先得，随后加载的
    hnswlib.pyd（VS2022）会绑到这份旧运行库，第一次 HNSW 查询
    就在 msvcp140+0x12eb0 处 ACCESS_VIOLATION。先加载 System32 的新版，
    后续扩展都会复用它。Linux 服务器上此函数直接返回。
    """
    if os.name != "nt":
        return
    candidate = os.path.join(
        os.environ.get("SystemRoot", r"C:\Windows"), "System32", "MSVCP140.dll"
    )
    if not os.path.isfile(candidate):
        return
    try:
        import ctypes

        ctypes.WinDLL(candidate)
    except OSError as exc:
        print(f"[warn] 预加载 {candidate} 失败：{exc}")


pin_windows_runtime()

from theflow.settings import settings as flowsettings

KH_APP_DATA_DIR = getattr(flowsettings, "KH_APP_DATA_DIR", ".")
KH_GRADIO_SHARE = getattr(flowsettings, "KH_GRADIO_SHARE", False)
# 端口必须固定：不能依赖 gradio "从 7860 起自动 +1"。本机 7860 归另一套
# rag-system 用，自动 +1 会让本项目漂到 7861/7862…，启动脚本既无法判断
# "是不是自己已经在跑"，也可能误开出别人的界面。默认 7861，用
# KH_APP_PORT 覆盖（服务器部署按需改，配合 MIGRATION.md）。
KH_APP_PORT = int(os.getenv("KH_APP_PORT", "7861"))
GRADIO_TEMP_DIR = os.getenv("GRADIO_TEMP_DIR", None)
# override GRADIO_TEMP_DIR if it's not set
if GRADIO_TEMP_DIR is None:
    GRADIO_TEMP_DIR = os.path.join(KH_APP_DATA_DIR, "gradio_tmp")
    os.environ["GRADIO_TEMP_DIR"] = GRADIO_TEMP_DIR


from ktem.main import App  # noqa
from webui_zh import apply as localize_ui  # noqa

app = App()
demo = app.make()
# 界面文案中文化：必须卡在 make() 之后、launch() 之前，
# Gradio 是在 launch() 里序列化 Blocks 属性的。
localize_ui(demo)
demo.queue().launch(
    favicon_path=app._favicon,
    server_port=KH_APP_PORT,
    inbrowser=True,
    allowed_paths=[
        "libs/ktem/ktem/assets",
        GRADIO_TEMP_DIR,
    ],
    share=KH_GRADIO_SHARE,
)
