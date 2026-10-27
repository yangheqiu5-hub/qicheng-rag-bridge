"""把 kotaemon 网页端界面文案整体替换成中文。

kotaemon 没有任何 i18n 机制——界面文字是硬编码在 `libs/ktem/ktem/**` 里的英文
字符串（实测 21 个 Tab 标题 + 75 种组件 label + 9 种 placeholder + 一批按钮文字）。
直接改上游源码会让以后 `git pull` 大面积冲突，所以这里走另一条路：

    demo = app.make()      # Gradio Blocks 构建完毕
    localize(demo)         # 遍历 demo.blocks 改文案
    demo.queue().launch()  # 再启动

Gradio 是在 `launch()` 时序列化 Blocks 属性的，所以这一步能生效。

好处：上游文件一个都不动，词条集中在下面这几张表里，`app.py` 只加两行。
代价：**按精确匹配替换**，上游一旦改了英文原文，那条就会静默漏翻（退回英文，
不会报错）。所以升级后跑一次 `eval/probe_ui.py` 看有没有新增或未覆盖的词条。

一个例外：「帮助」页那两篇长文档不是逐句替换的。HelpPage 在构造时就把
`docs/about.md`、`docs/usage.md` 整篇读进了 gr.Markdown，上百行正文靠词条表没意义，
所以按正文特征串认出是哪一篇，然后整块换成 `docs_zh/` 下的中文译稿。

明确不翻译的东西：
  - 提示词模板（System Prompt / QA Prompt / Planner Prompt …）—— 那是发给 LLM 的
    指令，翻译会改变回答质量；QA Prompt 里的 `{lang}` 占位符是控制回答语言的。
  - 组件的 value 配置值（`openai` / `hybrid` / `en` / `simple` / `default` /
    `highlight` / `disabled`）—— 改了会破坏 Settings 表里的键值匹配。
  - 品牌名 Kotaemon、技术名词 MMR / GraphRAG / LightRAG / MCP、MCP 工具名。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# --- Tab 标题与组件 label -------------------------------------------------
# 两者都是 `component.label`，合成一张表。未列出的保持英文。
LABELS: dict[str, str] = {
    # 导航与页签
    "Chat": "对话",
    "Resources": "模型与资源",
    "Settings": "设置",
    "Help": "帮助",
    "General": "通用",
    "View": "查看",
    "Add": "添加",
    "Files": "文件",
    "Groups": "分组",
    "Upload Files": "上传文件",
    "Use Web Links": "使用网页链接",
    "Index Collections": "索引集合",
    "LLMs": "大语言模型",
    "Embeddings": "向量化模型",
    "Rerankings": "重排序模型",
    "MCP Servers": "MCP 服务器",
    "Retrieval settings": "检索设置",
    "Reasoning settings": "推理设置",
    "Chat settings": "对话设置",
    "File Collection": "文件集合",
    "GraphRAG Collection": "GraphRAG 集合",
    "LightRAG Collection": "LightRAG 集合",
    # 索引 / 文件页
    "Index name": "索引名称",
    "Index type": "索引类型",
    "Index config": "索引配置",
    "Advanced indexing options": "高级索引选项",
    "Advance options": "高级选项",
    "Force reindex file": "强制重新索引",
    "Upload result": "上传结果",
    "Upload info": "上传信息",
    "Attached files": "已附加文件",
    "Download": "下载",
    "Download all files": "下载全部文件",
    "Filter by name:": "按名称筛选：",
    "Group name": "分组名称",
    "Chunk type": "分块类型",
    "File loader": "文件解析器",
    "Quick Upload": "快速上传",
    "Input web URLs": "输入网页地址",
    # 模型资源页
    "Name": "名称",
    "Specification": "规格说明",
    "Set default": "设为默认",
    "Vendors": "供应商",
    "Configuration (JSON)": "配置（JSON）",
    "Test connection": "测试连接",
    "Select your model provider": "选择模型供应商",
    "LLM model name": "模型名称",
    "LLM name": "模型名称",
    "LLM vendors": "模型供应商",
    "Embedding model name": "向量化模型名称",
    # 检索与推理设置
    "Number of document chunks to retrieve": "检索分块数量",
    "Retrieval mode": "检索模式",
    "Prioritize table": "优先召回表格",
    "Use MMR": "启用 MMR 多样性",
    "Use reranking": "启用重排序",
    "Use LLM relevant scoring": "启用 LLM 相关性打分",
    "LLM for relevant scoring": "相关性打分模型",
    "Citation style": "引用样式",
    "Highlight Citation": "引用高亮",
    "Search type": "搜索类型",
    "Create Mindmap": "生成思维导图",
    "Mindmap (on)": "思维导图（已开启）",
    "Create Embeddings Visualization": "生成向量可视化",
    "Use Multimodal Input": "使用多模态输入",
    "Language": "回答语言",
    "Max context length (LLM)": "最大上下文长度（LLM）",
    "Reasoning options": "推理方式",
    "Language model": "语言模型",
    "Language model for Planner": "规划器模型",
    "Language model for Solver": "求解器模型",
    "System Prompt": "系统提示词",
    "QA Prompt": "问答提示词",
    "QA Prompt (contains {context}, {question}, {lang})": "问答提示词（含 {context}、{question}、{lang}）",
    "Decompose Prompt": "问题拆解提示词",
    "Planner Prompt": "规划提示词",
    "Solver Prompt": "求解提示词",
    "Number of interactions to include": "携带的历史对话轮数",
    "Maximum message length for context rewriting": "上下文改写最大长度",
    "Maximum number of iterations the LLM can go through": "LLM 最大迭代轮数",
    "Tools for knowledge retrieval": "知识检索工具",
    # 对话页
    "Chat sessions": "会话列表",
    "Suggest chat": "推荐提问",
    "Chat Suggestion": "追问建议",
    "Share this conversation": "分享此会话",
    "(Enter) to save": "（回车保存）",
    "Information panel": "信息面板",
    "Feedback": "反馈",
    "Correctness:": "正确性：",
    "Other issue:": "其他问题：",
    "About": "关于",
    "User Guide": "使用指南",
}

# --- 输入框占位符 ---------------------------------------------------------
PLACEHOLDERS: dict[str, str] = {
    "Type a message, use @WebSearch, or tag a file with @filename":
        "输入问题；用 @WebSearch 联网检索，用 @文件名 限定检索范围",
    "Group name": "分组名称",
    "Conversation name": "会话名称",
    "Or paste URLs": "或粘贴网页地址",
    "OpenAI API Key": "填入 OpenAI API Key",
    "Cohere API Key": "填入 Cohere API Key",
    "Google API Key": "填入 Google API Key",
    "More detail (e.g. how wrong is it, what is the correct answer, etc...)":
        "补充说明（比如错在哪、正确答案是什么）",
    "This is the beginning of a new conversation.\n"
    "Start by uploading a file or a web URL. "
    "Visit Files tab for more options (e.g: GraphRAG).":
        "新会话从这里开始。\n先在「文件」页上传文档或填入网页地址，"
        "那里还有 GraphRAG 等更多选项。",
}

# --- 按钮文字（只作用于 gr.Button 的 value，避免误伤提示词和配置值）------
BUTTON_VALUES: dict[str, str] = {
    "Save": "保存",
    "Save & Close": "保存并关闭",
    "Cancel": "取消",
    "Close": "关闭",
    "Delete": "删除",
    "Confirm Delete": "确认删除",
    "Confirm delete": "确认删除",
    "Delete all files": "删除全部文件",
    "Add": "添加",
    "Add LLM": "添加模型",
    "Add MCP Servers": "添加 MCP 服务器",
    "Go to Chat": "前往对话",
    "Upload and Index": "上传并索引",
    "Clear Upload Info and Close": "清除信息并关闭",
    "Test": "测试",
    "Report": "上报",
    "Proceed": "继续",
    "I am an advance user. Skip this.": "我是高级用户，跳过引导",
}

# --- 短提示性 Markdown / HTML --------------------------------------------
MARKDOWN_VALUES: dict[str, str] = {
    "# Spec description": "# 规格说明",
    "## Upload Progress": "## 上传进度",
    "## Conversations": "## 会话",
    "(separated by new line)": "（每行一个）",
    "Selected file: (please select above)": "已选文件：（请在上方选择）",
    "Logs": "日志",
    "Reasoning method": "推理方式",
    "Model": "模型",
    "Language": "语言",
    "# Spec description\n\nSelect a model to view the spec description.":
        "# 规格说明\n\n选择一个模型查看其参数说明。",
    "# Spec description\n\nSelect an index to view the spec description.":
        "# 规格说明\n\n选择一个索引查看其参数说明。",
    "# Spec description\n\nSelect an LLM to view the spec description.":
        "# 规格说明\n\n选择一个 LLM 查看其参数说明。",
    "# Spec description\n\nSelect or add an MCP server to view its tools.":
        "# 规格说明\n\n选择或添加一个 MCP 服务器以查看它提供的工具。",
    "# Available Tools\n\nSelect or add an MCP server to view its tools.":
        "# 可用工具\n\n选择或添加一个 MCP 服务器以查看它提供的工具。",
    "This will send the current chat and the user settings to help with investigation":
        "提交时会把当前对话和用户设置一并发送，便于排查问题",
    "IMPORTANT: Changing or deleting the index will require restarting the system. Some config changes take effect immediately, some require restarting the system.":
        "重要：修改或删除索引需要重启系统。部分配置改动立即生效，部分必须重启。",
    "<mark>Note</mark>: After creating index, please restart the app":
        "<mark>注意</mark>：新建索引后请重启应用",
    "### Reasoning-specific settings": "### 当前推理方式的专属设置",
    # index/ui.py:66 —— 跟上面那条 IMPORTANT 不是同一句话（后半句提了重建索引），
    # 两处都存在，所以得分开列。
    "IMPORTANT: Changing or deleting the index will require restarting the system. Some config settings will require rebuilding the index for the index to work properly.":
        "重要：修改或删除索引需要重启系统。部分配置改动需要重新构建索引才会生效。",
    # 推理流水线说明（reasoning/simple.py:478、:602，react.py:356，rewoo.py:510 的
    # "desc" 字段）。这只是页面上的介绍文字，不是发给模型的提示词，可以放心翻。
    "**Simple QA**: Simple RAG-based question answering pipeline. This pipeline can perform both keyword search and similarity search to retrieve the context. After that it includes that context to generate the answer.":
        "**简单问答**：基础的 RAG 问答流程。同时做关键词检索和向量相似度检索来拿到上下文，再把上下文交给模型生成回答。",
    "**Complex QA**: Use multi-step reasoning to decompose a complex question into multiple sub-questions. This pipeline can perform both keyword search and similarity search to retrieve the context. After that it includes that context to generate the answer.":
        "**复杂问答**：用多步推理把复杂问题拆成若干子问题。同时做关键词检索和向量相似度检索来拿到上下文，再把上下文交给模型生成回答。",
    "**ReAct Agent**: Implementing ReAct paradigm: https://arxiv.org/abs/2210.03629. ReAct agent answers the user's request by iteratively formulating plan and executing it. The agent can use multiple tools to gather information and generate the final answer.":
        "**ReAct 智能体**：实现 ReAct 范式（https://arxiv.org/abs/2210.03629）。它通过「构思计划—执行—再构思」的循环来回答，可以调用多种工具收集信息并给出最终答案。",
    "**ReWOO Agent**: Implementing ReWOO paradigm: https://arxiv.org/abs/2305.18323. The ReWOO agent makes a step by step plan in the first stage, then solves each step in the second stage. The agent can use external tools to help in the reasoning process. Once all stages are completed, the agent will summarize the answer.":
        "**ReWOO 智能体**：实现 ReWOO 范式（https://arxiv.org/abs/2305.18323）。第一阶段先列出分步计划，第二阶段逐步求解，期间可调用外部工具辅助推理，全部步骤完成后汇总出答案。",
    # 首次设置向导（pages/setup.py:77-119）。只有 KH_ENABLE_FIRST_SETUP 为真才渲染，
    # flowsettings.py:29 默认就是 True，所以这几个块确实在 config 里。
    "#### OpenAI API Key\n\n(create at https://platform.openai.com/api-keys)":
        "#### OpenAI API Key\n\n（在 https://platform.openai.com/api-keys 申请）",
    "#### Cohere API Key\n\n(register your free API key at https://dashboard.cohere.com/api-keys)":
        "#### Cohere API Key\n\n（在 https://dashboard.cohere.com/api-keys 免费注册）",
    "#### Google API Key\n\n(register your free API key at https://aistudio.google.com/app/apikey)":
        "#### Google API Key\n\n（在 https://aistudio.google.com/app/apikey 免费注册）",
    "#### Setup Ollama\n\nDownload and install Ollama from https://ollama.com/. Check out latest models at https://ollama.com/library.":
        "#### 配置 Ollama\n\n先从 https://ollama.com/ 下载并安装 Ollama，可用模型列表见 https://ollama.com/library。",
}

# --- 「帮助」页的长文档（整篇替换，不是逐句匹配）-------------------------
# HelpPage 在构造时就把 `docs/about.md`、`docs/usage.md` 整个读进了 gr.Markdown
# （见 libs/ktem/ktem/pages/help.py:52 与 :82），文档目录是 flowsettings.py:94
# 的 KH_DOC_DIR = 仓库根 / "docs"。这种上百行的正文靠词条表逐句替换没意义，
# 所以改成：按正文里的特征串认出是哪一篇，然后换成我们自己维护的中文译稿。
# 译稿放在 docs_zh/（与本文件同级），上游 docs/ 一个字都不改。
# 特征串取的是标题行：它比正文稳定；而且 help.py 会在 about 那篇前面拼一行
# 版本号，用开头匹配会漏，用“包含”就没事。
HELP_DOCS: list[tuple[str, str]] = [
    ("# About Kotaemon", "about.md"),
    ("## 1. Add your AI models", "usage.md"),
]

# 明确跳过、不做任何替换的组件类型（图表/文件树之类没有文案概念）
_SKIP_TYPES = {"TabItem", "Column", "Row", "Group", "Form"}

# --- 单选/多选/下拉框的选项文字 ------------------------------------------
# 只改显示用的 label，元组里的 value（"all" / "highlight" / "off"）必须原样保留，
# 它们会被写进 Settings 表并被后端字符串比较读到，改了就断。
CHOICES: dict[str, str] = {
    "Search All": "检索全部文件",
    "Search In File(s)": "只在指定文件中检索",
    "citation: highlight": "引用：高亮标注",
    "citation: inline": "引用：行内编号",
    "no citation": "不显示引用",
    # 反馈表单
    "The answer is correct": "回答正确",
    "The answer is incorrect": "回答有误",
    "The answer is offensive": "回答不当",
    "The evidence is incorrect": "引用证据有误",
    # 文件解析器选项（高级索引选项）
    "Default (open-source)": "默认（开源）",
    "Local LLM (for completely *private RAG*)": "本地大模型（完全私有）",
    "Docling (figure+table extraction)": "Docling（图表与表格抽取）",
    "PaddleOCR PPStructureV3 (table+figure extraction)":
        "PaddleOCR PPStructureV3（表格与图表抽取）",
    "PaddleOCR-VL (VLM document parsing)": "PaddleOCR-VL（多模态文档解析）",
    "Adobe API (figure+table extraction)": "Adobe API（图表与表格抽取）",
    "Azure AI Document Intelligence (figure+table extraction)":
        "Azure AI 文档智能（图表与表格抽取）",
    "Cohere API (*free registration*) - recommended":
        "Cohere API（免费注册）· 推荐",
    "Google API (*free registration*)": "Google API（免费注册）",
    "OpenAI API (for GPT-based models)": "OpenAI API（GPT 系列模型）",
    # 回答语言下拉框（SUPPORTED_LANGUAGE_MAP 的显示名，元组里的 code 不变）
    "English": "英语",
    "Chinese": "中文",
    "Japanese": "日语",
    "Korean": "韩语",
    "Vietnamese": "越南语",
    "Thai": "泰语",
    "Indonesian": "印尼语",
    "Malay": "马来语",
    "Hindi": "印地语",
    "Bengali": "孟加拉语",
    "Punjabi": "旁遮普语",
    "Arabic": "阿拉伯语",
    "Hebrew": "希伯来语",
    "Russian": "俄语",
    "Ukrainian": "乌克兰语",
    "Polish": "波兰语",
    "Czech": "捷克语",
    "Slovak": "斯洛伐克语",
    "Hungarian": "匈牙利语",
    "Romanian": "罗马尼亚语",
    "Bulgarian": "保加利亚语",
    "Greek": "希腊语",
    "Turkish": "土耳其语",
    "Spanish": "西班牙语",
    "Portuguese": "葡萄牙语",
    "French": "法语",
    "German": "德语",
    "Italian": "意大利语",
    "Dutch": "荷兰语",
    "Swedish": "瑞典语",
    "Danish": "丹麦语",
    "Norwegian": "挪威语",
    "Finnish": "芬兰语",
}

# --- 组件下方的灰色说明文字（info=）--------------------------------------
INFOS: dict[str, str] = {
    "(1) Case-insensitive. (2) Search with empty string to show all files.":
        "（1）不区分大小写；（2）留空则显示全部文件。",
}

# --- 表格列头（gr.Dataframe.headers）-------------------------------------
DATAFRAME_HEADERS: dict[str, str] = {
    "id": "ID",
    "name": "名称",
    "size": "大小",
    "tokens": "分块数",
    "loader": "解析器",
    "date_created": "创建时间",
    "index type": "索引类型",
    "chunk_type": "分块类型",
    "chunk_size": "分块大小",
    "files": "文件数",
    "vendor": "供应商",
    "default": "默认",
    "config": "配置",
    "Next Question": "下一个问题",
}

# --- 动态拼出来的 Markdown（精确匹配没用，只能正则）---------------------
# 比如 index/file/ui.py:208 的 f"- Supported file types: {…}"，文件类型列表是
# 从索引 config 里读的，每个库都不一样，写不成固定词条。
MARKDOWN_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^- Supported file types: (.+)$", re.M), r"- 支持的文件类型：\1"),
    (re.compile(r"^Supported file types: (.+)$", re.M), r"支持的文件类型：\1"),
    (re.compile(r"^- Maximum file size: (\d+) MB$", re.M), r"- 单个文件最大 \1 MB"),
    (re.compile(r"^- The index can have maximum (\d+) files$", re.M), r"- 该索引最多 \1 个文件"),
    # setup.py:58 的欢迎标题是 f"# Welcome to {app.app_name} first setup!"，
    # app_name 走配置，写不成固定词条。
    (re.compile(r"^# Welcome to (\S+) first setup!$", re.M), r"# 欢迎进入 \1 首次设置向导"),
]

# --- 由前端 JS 写进去的文案 --------------------------------------------
# assets/js/main.js:24 在页面加载时把会话下拉框的 placeholder 硬写成
# "Browse conversation"，那是 Python 侧的 Blocks 对象摸不到的，只能再注一段 JS
# 盖回去。走 `Blocks.head`（gradio/blocks.py:2018 会把它写进启动配置），
# 而不是 `demo.load(js=…)` —— 后者必须在 `with demo:` 上下文里才能注册。
_JS_FIXUP = """<script>
(function () {
  var ZH = "选择或新建会话";
  var apply = function (el) {
    if (el && el.placeholder === "Browse conversation") el.placeholder = ZH;
  };
  // 右上角那个角标是 main.js:10 现造的 <p>，内容写死 "version: …"。
  var fixVersion = function () {
    var nodes = document.querySelectorAll("p");
    for (var i = 0; i < nodes.length; i++) {
      var n = nodes[i];
      if (n.dataset.zhLocalized) continue;
      if (/^version:\s/.test(n.textContent || "")) {
        n.dataset.zhLocalized = "1";
        n.textContent = n.textContent.replace(/^version:\s*/, "版本：");
      }
    }
  };

  var bind = function () {
    var el = document.querySelector("#conversation-dropdown input");
    if (!el) return false;
    apply(el);
    if (!el.dataset.zhLocalized) {
      el.dataset.zhLocalized = "1";
      new MutationObserver(function () { apply(el); })
        .observe(el, { attributes: true, attributeFilter: ["placeholder"] });
    }
    return true;
  };

  // 组件是 Gradio 异步渲染的，轮询到元素出现为止；拿到后由 MutationObserver 接管。
  // 角标那个 <p> 是 main.js 追参加 DOM 的，每轮都扫一下（命中后打标记，不重复处理）。
  var timer = setInterval(function () { fixVersion(); if (bind()) clearInterval(timer); }, 300);
})();
</script>"""


def _get(obj, name):
    """安全取属性：Gradio 组件不保证都有 label / placeholder / value。"""
    return getattr(obj, name, None)


def _translate_choices(comp) -> int:
    """翻译选项组的显示文字。Gradio 4 里 choices 可以是 str / tuple / dict 三种写法。"""
    raw = _get(comp, "choices")
    if not isinstance(raw, (list, tuple)):
        return 0

    hit = 0
    rebuilt = []
    for item in raw:
        if isinstance(item, str):
            # 字串形式下 Gradio 把同一个串既当显示名又当提交值，直接替换会改变
            # 后端收到的值（会写进 Settings 表）。所以改成 (中文, 原值) 元组。
            if item in CHOICES:
                rebuilt.append((CHOICES[item], item))
                hit += 1
            else:
                rebuilt.append(item)
        elif isinstance(item, dict):
            label = item.get("label")
            if isinstance(label, str) and label in CHOICES:
                rebuilt.append({**item, "label": CHOICES[label]})
                hit += 1
            else:
                rebuilt.append(item)
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            label, value = item
            if isinstance(label, str) and label in CHOICES:
                rebuilt.append((CHOICES[label], value))
                hit += 1
            else:
                rebuilt.append(item)
        else:
            rebuilt.append(item)

    if hit:
        comp.choices = rebuilt
    return hit


def _translate_headers(comp) -> int:
    """翻译 gr.Dataframe 的列头。

    两处都要改：`headers` 属性，以及 `value["headers"]`。后者是因为
    `Block.get_config()`（gradio/blocks.py:241）是直接把 `__init__` 形参同名属性
    原样序列化到 config 的，不走 postprocess；而 Dataframe 构造时已经把
    DataFrame 列名存成了 `self.value["headers"]`，前端又优先用这份。
    """
    hit = 0

    headers = _get(comp, "headers")
    if isinstance(headers, (list, tuple)):
        rebuilt = []
        for header in headers:
            if isinstance(header, str) and header in DATAFRAME_HEADERS:
                rebuilt.append(DATAFRAME_HEADERS[header])
                hit += 1
            else:
                rebuilt.append(header)
        if hit:
            comp.headers = rebuilt

    value = _get(comp, "value")
    if isinstance(value, dict):
        value_headers = value.get("headers")
        if isinstance(value_headers, (list, tuple)):
            translated = [
                DATAFRAME_HEADERS.get(str(header), header) for header in value_headers
            ]
            if translated != list(value_headers):
                comp.value = {**value, "headers": translated}
                hit += 1

    return hit


def _apply_markdown_patterns(text: str) -> str:
    for pattern, repl in MARKDOWN_PATTERNS:
        text = pattern.sub(repl, text)
    return text


# 帮助页译稿目录。用 __file__ 定位而不用 CWD， probe_ui.py 从 eval/ 跑也能读到。
_DOCS_ZH_DIR = Path(__file__).resolve().parent / "docs_zh"
_zh_doc_cache: dict[str, str | None] = {}


def _read_zh_doc(name: str) -> str | None:
    """读帮助页译稿。读不到就返回 None，那一篇退回英文，不能挡住启动。"""
    if name not in _zh_doc_cache:
        path = _DOCS_ZH_DIR / name
        try:
            _zh_doc_cache[name] = path.read_text(encoding="utf-8")
        except OSError as exc:
            print(f"[warn] 帮助页译稿不可用 {path}：{exc}", file=sys.stderr)
            _zh_doc_cache[name] = None
    return _zh_doc_cache[name]


def _translate_help_doc(text: str) -> str | None:
    """认出这是哪一篇帮助文档，返回中文版本；认不出返回 None。"""
    for signature, filename in HELP_DOCS:
        if signature not in text:
            continue
        body = _read_zh_doc(filename)
        if body is None:
            return None
        # about 那篇被 help.py:63 在开头拼了一行版本号，保留它
        match = re.match(r"(Version: [^\n]*\n\n)", text)
        return (match.group(1) if match else "") + body
    return None


def _patch_dataframe_postprocess() -> bool:
    """让 `gr.Dataframe` 在 postprocess 出口也把列头翻译掉。

    只改 `comp.headers` 不够：gradio 4.39 的 `Dataframe.postprocess` 返回的
    `DataframeData.headers` 是从 DataFrame 列名现取的（components/dataframe.py:266），
    前端优先用 payload 里那份。而文件列表每次刷新都是从数据库现查的
    `pd.DataFrame.from_records(...)`，列名永远是英文 `id/name/size/...`。
    所以在出口拦一道，否则用户一点刷新列头就变回英文。
    """
    try:
        import gradio as gr
    except Exception:  # noqa: BLE001 - 没装 gradio 时跳过，不挡住其他翻译
        return False

    cls = getattr(gr, "Dataframe", None)
    if cls is None or getattr(cls, "_zh_patched", False):
        return False

    original = cls.postprocess

    def postprocess(self, value):  # type: ignore[no-redef]
        output = original(self, value)
        try:
            headers = output.get("headers") if isinstance(output, dict) else None
            if headers:
                output["headers"] = [
                    DATAFRAME_HEADERS.get(str(header), header) for header in headers
                ]
        except Exception:  # noqa: BLE001 - 翻译失败不能影响表格本身渲染
            pass
        return output

    cls.postprocess = postprocess
    cls._zh_patched = True
    return True


def localize(demo, report: bool = False) -> dict:
    """就地翻译 Gradio Blocks，返回统计信息。

    Args:
        demo: `app.make()` 返回的 `gr.Blocks`。
        report: 是否在 stderr 打印未被覆盖的英文 label，用于升级后查漏。
    """
    stats = {
        "label": 0,
        "placeholder": 0,
        "value": 0,
        "choice": 0,
        "info": 0,
        "header": 0,
        "doc": 0,
        "untranslated": [],
    }

    _patch_dataframe_postprocess()

    blocks = getattr(demo, "blocks", None) or {}
    for comp in blocks.values():
        cls = type(comp).__name__
        if cls in _SKIP_TYPES:
            continue

        label = _get(comp, "label")
        if isinstance(label, str):
            stripped = label.strip()
            if stripped in LABELS:
                comp.label = LABELS[stripped]
                stats["label"] += 1
            elif report and stripped and stripped.isascii() and len(stripped) > 2:
                stats["untranslated"].append(f"[label] {stripped}")

        placeholder = _get(comp, "placeholder")
        if isinstance(placeholder, str):
            stripped = placeholder.strip()
            if stripped in PLACEHOLDERS:
                comp.placeholder = PLACEHOLDERS[stripped]
                stats["placeholder"] += 1

        info = _get(comp, "info")
        if isinstance(info, str) and info.strip() in INFOS:
            comp.info = INFOS[info.strip()]
            stats["info"] += 1

        stats["choice"] += _translate_choices(comp)
        stats["header"] += _translate_headers(comp)

        value = _get(comp, "value")
        if isinstance(value, str):
            stripped = value.strip()
            if cls == "Button" and stripped in BUTTON_VALUES:
                comp.value = BUTTON_VALUES[stripped]
                stats["value"] += 1
            elif cls in ("Markdown", "HTML"):
                if stripped in MARKDOWN_VALUES:
                    comp.value = MARKDOWN_VALUES[stripped]
                    stats["value"] += 1
                else:
                    translated_doc = _translate_help_doc(value)
                    if translated_doc is not None:
                        comp.value = translated_doc
                        stats["doc"] += 1
                    else:
                        rewritten = _apply_markdown_patterns(value)
                        if rewritten != value:
                            comp.value = rewritten
                            stats["value"] += 1

    _attach_js_fixup(demo)

    if report and stats["untranslated"]:
        seen = set()
        for line in stats["untranslated"]:
            if line not in seen:
                seen.add(line)
                print(line, file=sys.stderr)

    return stats


def _attach_js_fixup(demo) -> None:
    """把 JS 文案补丁挂到 `Blocks.head` 上，启动时随页面一起下发。

    失败不影响启动，那一处退回英文而已。
    """
    try:
        current = getattr(demo, "head", None) or ""
        demo.head = current + _JS_FIXUP
    except Exception as exc:  # noqa: BLE001 - 前端补丁挂了不能挡住应用启动
        print(f"[warn] JS 文案补丁未注册：{exc}", file=sys.stderr)


def apply(demo) -> dict:
    """翻译界面并打一行摘要，给 app.py 用。"""
    stats = localize(demo, report=False)
    print(
        "界面中文本地化："
        f"label {stats['label']} 处、"
        f"placeholder {stats['placeholder']} 处、"
        f"按钮/提示 {stats['value']} 处、"
        f"选项 {stats['choice']} 处、"
        f"说明 {stats['info']} 处、"
        f"列头 {stats['header']} 处、"
        f"帮助页长文档 {stats['doc']} 篇"
    )
    return stats
