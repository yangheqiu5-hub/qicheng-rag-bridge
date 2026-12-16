# -*- coding: utf-8 -*-
"""
kotaemon -> 启程 检索桥接服务

用 kotaemon 自己的 venv 运行，复用它的索引、embedding 与检索管线：
    .venv\\Scripts\\python.exe rag_bridge.py

对外（默认 7871）：
    GET  /health              -> 就绪状态（含各 agent 的语料份数、类目份数）
    POST /search {query, top_k, agent, category_recall}
                              -> {ok, items:[{title, content, source, year, ...}]}

    agent 决定检索范围（见 kb_scope.json）；不传就是全量，用于自检与 A/B。
    files（如 ["04-029_1.1北京的制度定性.md", ...]）= 文件级检索（F2）：只在这些
    文件里召回（仍与 agent 范围取交集），上限 60 份；与 category_recall 互斥
    （带 files 时分类召回按未携带处理），且不回退全量——0 份命中直接返回空，
    由应用侧显式回退（E-11）。账本见 stats.files{requested,matched,unknown}。
    category_recall（如 {"C":24,"P":12,"D":12,"I":8}）= 分类召回（R1）：按类各跑
    一次子集检索、类内每文件限段、各类截各自配额、跨类去重后合并，合并后单次
    覆盖判定；携带该参数时忽略 agent 范围（agent 只记日志，由应用侧保证
    learning/talent 永不下发）。不带该参数时请求路径与旧版完全一致（回归底线）。

设计取舍：
  - 复用 DocumentRetrievalPipeline，而不是直连 Chroma —— 保证 embedding / 分节扩展
    与 kotaemon 界面里看到的检索结果一致，换 embedding 不用改这里。
  - 单进程单锁串行检索：kotaemon 的 pipeline 不保证线程安全，串行最稳，
    单次检索 1 秒上下，对本地体验足够。
  - 启动先开 HTTP 再做索引初始化（约 20-80 秒），期间 /search 返回 503，
    调用方据此降级，不会卡死。
"""
import fnmatch
import json
import logging
import os
import re
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _ensure_utf8_mode():
    """Windows 控制台在 936 代码页下会让 open() 默认用 GBK，
    kotaemon 读 .env / 索引文件（都是 UTF-8）时会 UnicodeDecodeError。
    这里强制以 UTF-8 模式重启自身，避免依赖启动脚本的环境设置。
    """
    if os.name != "nt" or sys.flags.utf8_mode or os.environ.get("QC_REEXEC") == "1":
        return
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["QC_REEXEC"] = "1"
    try:
        os.execve(sys.executable, [sys.executable, os.path.abspath(__file__)] + sys.argv[1:], env)
    except OSError:
        pass


_ensure_utf8_mode()

os.environ.setdefault("HF_HUB_OFFLINE", "1")
# theflow 的节点缓存默认落在 %TEMP%\theflow_<user>：Windows 清理会把它连缓存带锁一起删掉，
# 而锁是 diskcache 的磁盘锁，进程被杀就赖着不走（2026-11-17 卡死一整轮入库的原因）。
# 挪到 app data 目录，跟索引同生共死。必须在 import theflow 之前设 —— CACHE 的 path
# 在 theflow.settings 导入时就定型了（settings/default.py 的模块级常量）。
os.environ.setdefault(
    "THEFLOW_TEMP_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "ktem_app_data", "theflow"),
)
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# 库隔离锚点（2026-11-30）：ktem import 链上的模块（ktem/main.py 等）会先于本工程的
# flowsettings 调 decouple 的 config()，把进程级配置仓库锁到别家 .env（问答机器人/
# kotaemon/.env 的 KH_VECTORSTORE_PROJECT 会把本进程的向量库静默指到
# D:\ktem_vectorstore\edu-qarobot，检索恒 0 条——11-26~11-30 全站检索瘫的真因，
# 诊断见启程主仓 .scratch/retrieval-route-intent/）。os.environ 永远优先于任何 .env，
# 在 import ktem 之前设锚即免疫；外部仍可用环境变量覆盖。
os.environ.setdefault("KH_VECTORSTORE_PROJECT", "qicheng")

# 章节路由：flowsettings 在 import 时读环境变量，这里先占位，避免改 .env。
# 实测默认关：补进来的是整节文档（score=0），「高中语文」那题被塞进「初中阶段」
# 整节并占掉最终 6 段里的一个位置。RAG_SECTION_ROUTE=1 可重新打开做 A/B。
os.environ.setdefault("KH_SECTION_ROUTE", os.environ.get("RAG_SECTION_ROUTE", "0"))

PORT = int(os.environ.get("RAG_BRIDGE_PORT", "7871"))
TOP_K_DEFAULT = int(os.environ.get("RAG_TOP_K", "6"))
# 宽召回条数：先按这个量取，再按文件配额收敛到调用方要的 top_k。
RETRIEVE_K_DEFAULT = int(os.environ.get("RAG_RETRIEVE_K", "100"))

# 日志目录：优先 QC_LOG_DIR（start_rag.bat 会设置）；
# 否则向上找兄弟目录里带 qclog.py + server.py 的工程（即启程项目），用它的 logs/；
# 都找不到才落本地 logs/。这样不管从哪种方式启动，日志都在一处。
_HERE = os.path.dirname(os.path.abspath(__file__))
_LOCAL_LOG_DIR = os.path.join(_HERE, "logs")


def _find_app_dir():
    """向上找带 qclog.py + server.py 的兄弟目录：即启程主程序的根。

    日志目录、检索范围映射（data/kb_scope.json）都挂在它下面，一处找到两处用，
    不再写死绝对路径（写死的 _KB_DIR 已经是教训）。
    """
    cur = _HERE
    for _ in range(3):
        parent = os.path.dirname(cur)
        if not parent or parent == cur:
            break
        cur = parent
        try:
            for name in sorted(os.listdir(cur)):
                cand = os.path.join(cur, name)
                if os.path.isfile(os.path.join(cand, "qclog.py")) and os.path.isfile(
                    os.path.join(cand, "server.py")
                ):
                    return cand
        except OSError:
            continue
    return None


_APP_DIR = _find_app_dir()
_LOG_DIR = os.environ.get("QC_LOG_DIR") or (
    os.path.join(_APP_DIR, "logs") if _APP_DIR else _LOCAL_LOG_DIR)
try:
    os.makedirs(_LOG_DIR, exist_ok=True)
except OSError:
    _LOG_DIR = _LOCAL_LOG_DIR
    os.makedirs(_LOG_DIR, exist_ok=True)

LOG = logging.getLogger("qc.rag")
if not LOG.handlers:
    LOG.setLevel(logging.INFO)
    _fmt = logging.Formatter("%(asctime)s | %(levelname)-5s | %(message)s", "%H:%M:%S")
    _fh = logging.FileHandler(os.path.join(_LOG_DIR, "rag-%s.log" % time.strftime("%Y%m%d")), encoding="utf-8")
    _fh.setFormatter(_fmt)
    LOG.addHandler(_fh)
    try:
        _stream = open(sys.stdout.fileno(), "w", encoding=sys.stdout.encoding or "utf-8",
                       errors="replace", closefd=False)
    except Exception:
        _stream = sys.stdout
    _sh = logging.StreamHandler(_stream)
    _sh.setFormatter(_fmt)
    LOG.addHandler(_sh)

STATE = {"ready": False, "error": None, "docs": 0, "sources": [], "init_seconds": None}
LOCK = threading.Lock()
PIPE = {}
# 按检索模式各存一个管线实例。theflow 的 Node 结果按依赖缓存，
# 同一实例 run() 之后再改 retrieval_mode 不会重建 vector_retrieval，
# 改动静默无效；只能换实例。
# 默认 vector：5 题实测中，hybrid 把口语转录的泛化段顶到前面（火星题被判 full、
# 北京小学题取到身份规划段），vector 的命中段更贴题且快 2—4 倍。逐次请求可用
# body.mode 覆盖（hybrid/vector/text），用于 A/B。
PIPES = {}
MODE_DEFAULT = os.environ.get("RAG_RETRIEVAL_MODE", "vector")
MODE_CHOICES = ("hybrid", "vector", "text")


def pin_windows_runtime():
    """must run before lancedb/pyarrow import (see app.py)"""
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


def q_safe(text, limit=50):
    """日志里展示 query：压掉换行、截断。"""
    s = " ".join(str(text or "").split())
    return s[:limit] + ("…" if len(s) > limit else "")


def clean_title(text):
    m = re.search(r"^\s*#{1,4}\s*(.+)$", text or "", re.M)
    if m:
        t = m.group(1).strip()
        t = re.sub(r"[*_`]", "", t)
        return t[:80]
    return ""


def guess_year(name, text):
    for scope, pattern in (
        (name, r"(20\d{2})\s*版"),
        (name, r"(20\d{2})"),
        ((text or "")[:400], r"(20\d{2})\s*版"),
        ((text or "")[:800], r"(?:更新|发布|修订|印发)时间[：:\s]*(20\d{2})"),
    ):
        m = re.search(pattern, scope or "")
        if m:
            return m.group(1)
    return ""


def section_title(text):
    """取 contextual 切片头里的【章节】名；没有就退回 Markdown 标题。"""
    m = re.search(r"^【章节】\s*(.*?)(?:\n|【)", text or "")
    return m.group(1).strip() if m else clean_title(text)


def _chunk_types(raw):
    """chunk_types 还原成列表：库内存的是逗号分隔串（旧索引可能没有该键）。

    兼容三种形态：None → 空；list → 原样；str → split(",") 滤空项。
    """
    if not raw:
        return []
    if isinstance(raw, str):
        return [t for t in raw.split(",") if t]
    return list(raw)


# 选科 kb 溯源映射：file_name -> (src_list, credibility, basis)。
# 背景：build_ingest_corpus.py 烤进正文的"> 来源/可信度"标注行会在 kotaemon
# 入库的 chunk 切分阶段被剥掉，但 file_name 元数据完整穿过整条管线——
# 所以检索侧按文件名 join 入库清单.jsonl + sources.jsonl 补回来源字段。
# 非选科 kb 语料（教育规划营）不在清单里，来源字段保持为空，行为不变。
_KB_DIR = os.environ.get("KB_SOURCE_DIR", r"D:\项目\261111高中选科\kb")
_KB_MAP = {}
_KB_LOADED = False
_BASIS_DESC = {"own": "逐条核实", "chapter": "章级继承", "doc": "文档级继承"}


DADIAN_META = {
    "org": "国家职业分类大典修订工作委员会",
    "doc_no": "《中华人民共和国职业分类大典（2022 年版）》",
    "date": "2022",
    "credibility": "官方（社会公示稿）",
}


def kb_source_meta(file_name):
    """按入库文件名查溯源信息；首次调用时懒加载清单。未命中返回 None。

    「大典-」开头的是由 gen_dadian_md.py 从职业字典生成的语料，不在入库清单里，
    直接返回固定溯源（同一本书、同一版本），保证依据链五字段不空。
    """
    global _KB_LOADED, _KB_MAP
    if (file_name or "").startswith("大典-"):
        src = {"src_id": "dadian2022", "issuer": DADIAN_META["org"],
               "published": DADIAN_META["date"], "doc_no": DADIAN_META["doc_no"]}
        return {"src_list": [src], "credibility": DADIAN_META["credibility"], "basis": "doc"}
    if not _KB_LOADED:
        _KB_LOADED = True
        try:
            manifest = {}
            with open(os.path.join(_KB_DIR, "rag入库包", "入库清单.jsonl"), encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        manifest[row["file"]] = row
            srcs = {}
            with open(os.path.join(_KB_DIR, "sources.jsonl"), encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        s = json.loads(line)
                        srcs[s["src_id"]] = s
            for fname, row in manifest.items():
                ids = row.get("src_ids") or []
                _KB_MAP[fname] = {
                    "src_list": [srcs[s] for s in ids if s in srcs],
                    "credibility": row.get("credibility") or "",
                    "basis": row.get("credibility_basis") or "doc",
                }
            LOG.info("溯源清单已加载：%d 个文件", len(_KB_MAP))
        except OSError as exc:
            LOG.warning("溯源清单加载失败，来源字段将为空：%s", exc)
    return _KB_MAP.get(file_name or "")


def _src_priority(src):
    """来源排序权重：国家级在前，地方在后；同档按官网域名再分（ADR-0070）。

    判定只看发文机关与文号前缀，不做地名枚举：
      - 国务院 / 教育部 / 中央 / 国家 等字样，或文号以「国发/国办发/教学/教基」开头 → 0
      - 地方机关（含「北京教育考试院」「XX省教育厅」等）→ 2
      - 认不出 → 1（放中间，不因为认不出就被压到最后）
    同档内：带 .gov.cn 部委域名（moe.gov.cn / www.gov.cn）的优先于 .cn 地方站。
    """
    issuer = str((src or {}).get("issuer") or "")
    no = str((src or {}).get("doc_no") or "")
    url = str((src or {}).get("url") or "").lower()
    national_words = ("国务院", "教育部", "中央", "国家", "中华人民共和国")
    national_nos = ("国发", "国办发", "教学", "教基", "教考", "教厅")
    local_words = ("考试院", "教育厅", "教育局", "委员会", "省", "市", "区", "县")

    if any(w in issuer for w in national_words) or any(no.startswith(p) for p in national_nos):
        tier = 0
    elif any(w in issuer for w in local_words):
        tier = 2
    else:
        tier = 1
    gov = 0 if ("gov.cn" in url or "moe.gov.cn" in url) else 1
    return (tier, gov)


def fmt_kb_meta(meta):
    """把一条 chunk 的溯源信息压成 (org, doc_no, publish_date, credibility, links)。

    来源最多展示 3 条文号，超出收进"等 N 份"；可信度必须带精度标注，
    章级/文档级继承不算逐条核实，照实写。
    links 是按文号配对的官方链接（最多 3 条、去重），给生成侧做可核实溯源用；
    没有链接的来源不编造，保持空列表。
    """
    srcs = meta.get("src_list") or []
    basis = meta.get("basis") or "doc"
    cred = meta.get("credibility") or ""
    label = "%s（%s）" % (cred, _BASIS_DESC.get(basis, basis)) if cred else ""

    # 【国家级优先排序】入库清单的 src_ids 顺序按「引用密度」排，地方文件常排在全国性
    # 文件前面（如 02-012 模式总览：S-04 北京市招生规定、S-07 北京市报名通知、
    # S-34 国发〔2014〕35号、S-35 教育部教学〔2026〕3号）。下游 links 只取前几条、
    # primary（org/date）只取第一条 —— 于是「适用范围：全国通用」的资料挂上了北京出处，
    # 问广东/河北时这些链接被省份过滤（ADR-0061），家长只能看到教育部那一条
    # （2026-12-08 实测「为什么只有教育部的」）。按发文机关重排：国务院/教育部/部委
    # 在前，地方机关在后；稳定排序，同类保持原相对顺序。
    srcs = sorted(srcs, key=_src_priority)

    nos = [s.get("doc_no") for s in srcs if s.get("doc_no")]
    doc_no = "；".join(nos[:3])
    if len(srcs) > 3:
        doc_no = (doc_no + "；" if doc_no else "") + "等 %d 份" % len(srcs)

    primary = srcs[0] if srcs else {}
    org = primary.get("issuer") or ""
    date = primary.get("published") or ""
    if not re.match(r"^20\d{2}-\d{2}-\d{2}$", date):
        date = ""

    # 链接按来源顺序取，跟上面的文号顺序一致，模型看到 "文号 -> 链接" 才能对上句子。
    # 只认 http(s) 开头的，避免把清单里的占位文本当链接传出去。
    links, seen = [], set()
    for s in srcs:
        url = (s.get("url") or "").strip()
        if not url.startswith("http") or url in seen:
            continue
        seen.add(url)
        links.append({
            "no": s.get("doc_no") or "",
            # 没有文号的来源（如考试院发布页）靠标题自说明，否则模型看到一条裸链接不知道是什么
            "title": (s.get("title") or "")[:40],
            "url": url,
        })
        if len(links) >= 3:
            break
    return org, doc_no, date, label, links


# --- 检索范围：agent → 语料子集 ---
# kb_scope.json 声明每个 agent 能看哪些语料（glob 相对 doc/ruku）；shared 合并进每个 agent。
# 过滤靠给 pipe.run 传 doc_ids：kotaemon 会转成 MetadataFilters(file_id IN ...)，
# 在召回前就切断，与物理隔离等价，不需要建多个索引。
# 语料目录与 upload_kotaemon.py 的 SOURCE_DIR 保持一致，改一处别忘另一处。
_PROJECT_DIR = os.path.dirname(_APP_DIR) if _APP_DIR else _HERE
_RUKU_DIR = os.environ.get("KB_RUKU_DIR") or os.path.join(_PROJECT_DIR, "doc", "ruku")
_SCOPE_JSON = os.environ.get("KB_SCOPE_JSON") or (
    os.path.join(_APP_DIR, "data", "kb_scope.json") if _APP_DIR else "")
_SCOPE = {"mtime": None, "agents": {}, "warned": ""}


def _rel_md_files(root):
    """入库目录下所有 .md 的相对路径（统一 / 分隔）。"""
    out = []
    for dirpath, _dirs, names in os.walk(root):
        for n in names:
            if n.lower().endswith(".md"):
                p = os.path.relpath(os.path.join(dirpath, n), root)
                out.append(p.replace("\\", "/"))
    return out


def _scope_table():
    """agent -> doc_id 列表。按 kb_scope.json 的 mtime 热重载，改映射不用重启桥接。

    kotaemon 只存文件名（Source.name），不保留路径，类别只能靠「扫盘 + 按名字对 doc_id」
    复原。这里不用 _manifest.json：它是入库时的快照，库和盘一旦漂移就会拿着旧账查。
    fnmatch 的 * 跨 / 匹配，所以 `规划/*.md` 等于「规划下所有层级」。
    返回 None = 映射不可用（文件缺失/解析失败），调用方按全量检索，行为与接入前一致。
    """
    path = _SCOPE_JSON
    try:
        mtime = os.path.getmtime(path)
    except OSError as exc:
        if _SCOPE["warned"] != "miss":
            _SCOPE["warned"] = "miss"
            LOG.warning("范围映射不存在（%s），所有 agent 按全量检索：%s", path, exc)
        return None
    if _SCOPE["mtime"] == mtime:
        return _SCOPE["agents"]
    try:
        with open(path, encoding="utf-8") as f:
            decl = json.load(f)
    except (OSError, ValueError) as exc:
        _SCOPE["warned"] = "bad"
        LOG.error("范围映射读取失败，沿用上一次结果：%s", exc)
        return _SCOPE["agents"] or None

    fid = {}
    for did, name in (PIPE.get("names") or {}).items():
        fid.setdefault(name, []).append(did)
    files = _rel_md_files(_RUKU_DIR)
    shared = [p for p in (decl.get("shared") or []) if p]
    table = {}
    for agent, pats in (decl.get("agents") or {}).items():
        pats = list(pats or []) + shared
        names = {f.rsplit("/", 1)[-1] for f in files
                 if any(fnmatch.fnmatchcase(f, p) for p in pats)}
        table[agent] = sorted({d for n in names for d in fid.get(n, [])})
    _SCOPE.update(mtime=mtime, agents=table, warned="")
    LOG.info("范围映射已加载（语料 %d 份）：%s",
             len(files), "，".join("%s=%d" % (k, len(v)) for k, v in sorted(table.items())))
    return table


# --- 类目表（R1 分类召回）：文件名规则内建分类，不动 kb_scope.json ---
# 四类：C 选科（NN-NNN_ 编号语料）、P 规划（其余）、D 大典（职业字典语料）、
# I 集成电路。规则与全库实际分布对得上（285 份 = 179 + 12 + 79 + 15，
# 2026-11-19 按 doc/ruku 全量核对）；与「往 kb_scope.json 加四类 globs」语义等价，
# 但不碰共享配置、不给 agent 过滤引入任何新输入。
_CATEGORY_PREFIXES = (("大典-", "D"), ("集成电路-", "I"))
_CATEGORY_C_RE = re.compile(r"^\d\d-\d\d\d_")


def doc_category(name):
    """文件名 -> 类目（C 选科 / P 规划 / D 大典 / I 集成电路）。纯函数，供自测复用。"""
    n = str(name or "")
    for prefix, cat in _CATEGORY_PREFIXES:
        if n.startswith(prefix):
            return cat
    return "C" if _CATEGORY_C_RE.match(n) else "P"


def _category_table():
    """类目 -> doc_id 列表（全库分类，与 agent 无关）。

    分类召回按这张表取样；kb_scope.json 的 agent 过滤语义不受影响。
    """
    table = {}
    for did, name in (PIPE.get("names") or {}).items():
        table.setdefault(doc_category(name), []).append(did)
    return table


def _category_counts(names):
    """/health 的 categories：各类目入库文件数（C/P/D/I）。"""
    cnt = {}
    for name in (names or {}).values():
        cat = doc_category(name)
        cnt[cat] = cnt.get(cat, 0) + 1
    return cnt


_SLOT_CACHE = {}

# 学段前缀：抽主体用。不剥掉它，「高中语文」的实体头是「高中」，
# 数学/英语转录里满篇「初高中」「高考水平」全命中，判定完全反向。
GRADE_PREFIXES = ("幼儿园", "学前", "小学", "初中", "高中", "中职", "大学", "研究生")
# 学科词：剥完学段前缀正好是学科的主体，按「词在正文或文件名里出现」判，
# 文件名（02_大语文规划.md ↔ 语文）对这套语料比正文头匹配可靠。
SUBJECT_WORDS = ("语文", "数学", "英语", "物理", "化学", "生物", "历史", "地理",
                 "政治", "奥数", "文言文", "作文", "古诗", "阅读", "编程", "信息学",
                 "艺术", "体育", "音乐", "美术")


def _grams(text, n=2):
    s = re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9]", "", text or "")
    return {s[i:i + n] for i in range(len(s) - n + 1)}


# 时间限定词不算主体：口语问「今年北京的选科政策是什么」时，确定性回退会把
# 「今年」和地区粘成一个主体「今年北京」，覆盖判定按 2-gram 要求命中「今年」
# （普通话料里没有这个词），于是北京选科 30 段全被判跑题、按「无资料」作答
# （2026-11-18 实测）。LLM 抽取偶尔也会把年份并进主体，统一在这里剥掉。
_TIME_QUALIFIER = re.compile(
    r"(?:19|20)\d{2}\s*年(?:度)?|今年|去年|明年|前年|当年|本年|近几年|近年|这两年")


def _strip_time_qualifiers(subjects):
    """把时间限定从主体里剥掉（「今年北京」→「北京」），剥空的丢弃。"""
    out = []
    for item in subjects or []:
        text = _TIME_QUALIFIER.sub("", str(item or "")).strip()
        if len(text) >= 2 and text not in out:
            out.append(text)
    return out


# 主体前面的口语动词/愿望词：LLM 抽槽位常把「我想学医」整句当主体，
# 之后按「学医」去找命中率极低，覆盖判定会把整批证据判成跑题（2026-11-19
# 实测「孩子想学医应该怎么选科」主体=['想学医']，30 段全 False，partial 全剔）。
_LEAD_VERB = re.compile(
    r"^(?:我想|我要|我打算|我准备|我希望|考虑|想|要|打算|准备|希望|计划|以后|将来|未来|请问|帮我|麻烦)"
)


def _clean_subjects(subjects):
    """剥掉主体里的口语前缀；剥不动的（过长/整句）直接丢弃，宁可跳过判定也不误杀。"""
    out = []
    for item in subjects or []:
        text = str(item or "").strip()
        for _ in range(3):
            m = _LEAD_VERB.match(text)
            if not m:
                break
            text = text[m.end():].strip()
        if len(text) < 2 or len(text) > 8 or text in out:
            continue
        out.append(text)
    return out


def _doc_key(d):
    """去重键：优先 chunk id，退回归一化后的正文前 60 字。"""
    md = getattr(d, "metadata", {}) or {}
    cid = str(md.get("id") or md.get("doc_id") or "").strip()
    if cid:
        return "c:" + cid
    text = re.sub(r"\s+", "", getattr(d, "text", "") or "")[:60]
    return "t:%s|%s" % (md.get("file_name") or md.get("source") or "", text)


def _doc_name(d):
    md = getattr(d, "metadata", {}) or {}
    return str(md.get("file_name") or md.get("source") or "")


def _ensure_core(query, docs, core_files, total_cap, pipe):
    """总览页兜底：检索缺了「定义/定性/算例」类文档时，定向补 1 段放到最前。

    2026-11-19 实测：「北京地区的高中选科政策是怎么样的」向量把讨论段排前，
    「1.1 北京的制度定性」排 19 名，8 段里没有它，模型据此把北京说成 3+1+2
    （事实错误）。这类 4 块的定义页是 dense 检索的结构性盲区，只能代码兜。
    """
    if not core_files:
        return docs, []
    names = PIPE.get("names") or {}
    present = {_doc_name(d) for d in docs or []}
    added, cand = [], []
    for fname in core_files:
        if fname in present:
            continue
        ids = [did for did, name in names.items() if name == fname]
        if not ids:
            LOG.warning("核心页不在索引里，跳过补位：%s", fname)
            continue
        try:
            pipe.top_k = max(3, int(getattr(pipe, "top_k", 3) or 3))
            hits = pipe.run(text=query, doc_ids=ids) or []
        except Exception as exc:
            LOG.warning("核心页定向检索失败（%s）：%s", fname, str(exc)[:80])
            continue
        best = None
        for h in hits:
            if best is None or float(getattr(h, "score", 0) or 0) > float(getattr(best, "score", 0) or 0):
                best = h
        if best is None:
            continue
        md = dict(getattr(best, "metadata", {}) or {})
        md["core_backfill"] = True
        try:
            best.metadata = md
        except Exception:
            pass
        cand.append((float(getattr(best, "score", 0) or 0), best, fname))
        present.add(fname)
    # 缺席的核心页可能有多张（定义/总览/定性/档位表），按定向检索的分数取前 2，
    # 不按清单顺序取——否则「北京政策」会先补「一句话定义」而把「制度定性」漏掉。
    cand.sort(key=lambda x: -x[0])
    for score, best, fname in cand[:2]:
        added.append(best)
        LOG.info("核心页补位 | %s | 分数=%.4f", fname, score)
    if not added:
        return docs, []
    keep = list(docs or [])[:max(0, int(total_cap) - len(added))]
    return added + keep, [_doc_name(d) for d in added]


def _dedup_and_order(docs):
    """只去重，不重排——顺序就是管线给的相关性顺序。

    2026-11-19 实测：候选池 30 段里有 5 对重复（09-177/01-009/09-171/08-160/
    08-163 各出现两次），重复占掉名额，把「1.1 北京的制度定性」从 16 名推到
    21 名，所以必须去重。

    但**不能顺手把 score=0 的段后置**：那些是 kotaemon 的 section 级补全段，
    常常正好是核心定义页（05-053 北京官方到底怎么算、06-102 首都医科大学），
    后置会让它们直接掉出 30 段候选池（实测赋分题核心段从第 3 名变成未召回、
    学医题从第 2 名掉到第 10 名）。是否采用交给应用侧 _pick_diverse 决定。
    """
    seen, kept = set(), []
    for d in docs or []:
        key = _doc_key(d)
        if key in seen:
            continue
        seen.add(key)
        kept.append(d)
    return kept, len(docs or []) - len(kept)


def plan_slots(query):
    """主体/属性槽位；优先 LLM（与 kotaemon 界面同一套），失败退回确定性切分。

    确定性切分对口语转录语料切得太碎（「段位才算特长」「围棋达到」），
    会把真相关的片段判成跑题；LLM 只抽一次，按问题文本缓存，不重复花钱。
    """
    if query in _SLOT_CACHE:
        return _SLOT_CACHE[query]
    from ktem.reasoning.prompt_optimization.slots import SlotPlanner

    try:
        slots = SlotPlanner(use_llm=True).run(query)
    except Exception as exc:
        LOG.warning("LLM 槽位抽取失败，退回确定性切分：%s: %s", type(exc).__name__, exc)
        slots = SlotPlanner(use_llm=False).run(query)
    raw_subjects = list((slots or {}).get("subject") or [])
    subjects = _strip_time_qualifiers(raw_subjects)
    if subjects != raw_subjects:
        LOG.info("槽位主体剥离时间限定：%s → %s", raw_subjects, subjects)
        slots = dict(slots)
        slots["subject"] = subjects
    if len(_SLOT_CACHE) > 128:
        _SLOT_CACHE.clear()
    _SLOT_CACHE[query] = slots
    return slots


def judge_coverage(query, docs):
    """判断「问题要素是否被同一条证据覆盖」，复用 kotaemon 的 EvidenceCoverage。

    检索本身永远返回 top-k 最近邻，没有「没找到」这个结果；要判断资料是否
    真的讲这个问题，必须看主体/属性是否落在同一条证据里。这里直接复用
    kotaemon 的判定（与界面回答里「没有相关资料」同一套），不再自己造阈值。
    """
    empty = {"status": "skipped", "subjects": [], "attributes": [],
             "missing": [], "usable_scope": [], "subject_match": {}}
    try:
        from ktem.reasoning.coverage import EvidenceCoverage, is_junk_slot

        slots = plan_slots(query)
        raw_subjects = [s for s in (slots.get("subject") or [])
                        if s and not is_junk_slot(s) and len(s) >= 2]
        subjects = _clean_subjects(raw_subjects)
        if not subjects:
            # 主体为空时不能给 full —— 那是「什么都没判」的假绿灯（2026-11-19
            # 实测「程序员是干什么的」「孩子注意力不集中怎么办」主体=[]、覆盖=full，
            # 上层据此以为资料齐了）。
            LOG.warning("覆盖判定 | 主体为空（原始=%s），跳过判定", raw_subjects)
            return dict(empty, subjects=[])

        evidence_map = {}
        for i, d in enumerate(docs or [], start=1):
            text = getattr(d, "text", "") or ""
            evidence_map[str(i)] = {"text": text, "section_title": ""}

        cov = EvidenceCoverage()
        verdict = cov.run(slots, evidence_map)
        subject_match = {}
        if subjects:
            # 用实体头判断跑题：LLM 抽出的主体有时是「围棋」，有时是「围棋段位」
            # 「围棋集训费用」，按完整词或 n-gram 命中都会漂；实体头（围棋 / 火星）
            # 稳定得多，也避免「移民」命中海外身份。
            # 但学段前缀会毒化实体头：「高中语文」的头是「高中」，数学/英语口语转录
            # 里到处是「初高中」「高考水平」，全被判命中，真语文段反而落选
            # （2026-11-12 10:38 实测反例：数学段 True、大语文段 False）。
            # 所以先剥学段前缀再取头；剥完正好是学科词的，改按学科词本身 +
            # 文件名判（02_大语文规划.md ↔ 语文），对这套语料最可靠。
            heads, whole, subj_words = set(), [], set()
            for s in subjects:
                core = s
                for p in GRADE_PREFIXES:
                    if core.startswith(p) and len(core) > len(p):
                        core = core[len(p):]
                        break
                if core in SUBJECT_WORDS:
                    subj_words.add(core)
                    continue
                if len(core) >= 2:
                    heads.add(core[:2])
                if len(s) >= 3:
                    whole.append(s)
            for i, d in enumerate(docs or [], start=1):
                text = getattr(d, "text", "") or ""
                name = (getattr(d, "metadata", {}) or {}).get("file_name") or ""
                subject_match[str(i)] = (
                    any(w in text or w in name for w in subj_words)
                    or any(h in text for h in heads)
                    or any(w in text for w in whole)
                )
            # 反证闸：自家实体头/整词匹配一条都没命中，就不许判 none 把证据全剔。
            # 2026-11-19 实测「你能举个例子…赋分规则」核心段排第 3，覆盖却判 none，
            # 应用侧据此剔光证据 → 模型无依据作答（11-18 那次自造映射的同类病灶）。
            if verdict.get("status") == "none" and subject_match and not any(subject_match.values()):
                verdict = dict(verdict, status="skipped")
                LOG.warning("覆盖判定 | 判 none 但主体匹配全 False（主体=%s），降级 skipped", subjects)
        LOG.info("覆盖判定 | 状态=%s | 主体=%s | 主体命中=%s | 缺失=%s",
                 verdict.get("status"), subjects, subject_match,
                 [m.get("value") for m in (verdict.get("missing") or [])])
        return {
            "status": verdict.get("status"),
            "subjects": subjects,
            "attributes": list(slots.get("attribute") or []),
            "missing": verdict.get("missing") or [],
            "usable_scope": verdict.get("usable_scope") or [],
            "subject_match": subject_match,
        }
    except Exception as exc:
        LOG.warning("覆盖判定失败，按不判定处理：%s: %s", type(exc).__name__, exc)
        return empty


def _build_pipe(mode):
    """按检索模式新建一个管线实例（模式是实例属性，不能热改）。"""
    from ktem.index.file.pipelines import DocumentRetrievalPipeline

    s = dict(PIPE["settings"])
    s["retrieval_mode"] = mode
    pipe = DocumentRetrievalPipeline.get_pipeline(s, PIPE["config"], PIPE["doc_ids"])
    res = PIPE["res"]
    pipe.Source = res["Source"]
    pipe.Index = res["Index"]
    pipe.VS = res["VS"]
    pipe.DS = res["DS"]
    pipe.FSPath = res["fs_path"]
    pipe.user_id = "default"
    return pipe


def _get_pipe(mode):
    m = str(mode or MODE_DEFAULT).lower()
    if m not in MODE_CHOICES:
        m = MODE_DEFAULT
    if m not in PIPES:
        PIPES[m] = _build_pipe(m)
        LOG.info("已建检索管线 | 模式=%s", m)
    return PIPES[m]


def init_engine():
    t0 = time.time()
    try:
        LOG.info("加载 kotaemon 索引…（首次约 20-80 秒）")
        pin_windows_runtime()
        from ktem.main import App

        app = App()
        if not app.index_manager.indices:
            raise RuntimeError("kotaemon 里没有任何索引")
        idx = app.index_manager.indices[0]

        from sqlalchemy import select
        from sqlalchemy.orm import Session
        from ktem.db.models import engine

        Source = idx._resources["Source"]
        with Session(engine) as s:
            rows = s.execute(select(Source)).scalars().all()
        doc_ids = [str(r.id) for r in rows]
        names = {str(r.id): (r.name or "") for r in rows}
        LOG.info("已入库文件 %d 个：%s", len(doc_ids), list(names.values())[:6])

        from ktem.index.file.pipelines import DocumentRetrievalPipeline

        raw = DocumentRetrievalPipeline.get_user_settings()
        us = {k: (v.get("value") if isinstance(v, dict) else v) for k, v in raw.items()}
        us["num_retrieval"] = max(TOP_K_DEFAULT, 5)
        us["use_reranking"] = False
        us["use_llm_reranking"] = False
        us["retrieval_mode"] = MODE_DEFAULT

        PIPE.update({
            "settings": us,
            "config": idx.config,
            "doc_ids": doc_ids,
            "names": names,
            # 文件名 -> doc_id（文件级检索用，F1/F2）：names 是 doc_id -> 文件名，
            # 请求体只带文件名，这里反查一次，避免每次请求扫 names
            "name2id": {os.path.basename(n): str(i) for i, n in names.items() if n},
            "res": {
                "Source": idx._resources["Source"],
                "Index": idx._resources["Index"],
                "VS": idx._vs,
                "DS": idx._docstore,
                "fs_path": idx._fs_path,
            },
        })
        PIPE["pipe"] = _build_pipe(MODE_DEFAULT)

        # 启动时就把范围映射算一遍：agent 命中 0 份是配置错或语料没入库，
        # 要在启动日志里炸出来，不能等第一个提问才暴露成「没查到资料」。
        scope = _scope_table() or {}
        STATE.update(
            ready=True,
            docs=len(doc_ids),
            sources=list(names.values()),
            init_seconds=round(time.time() - t0, 1),
            mode=MODE_DEFAULT,
            scope={k: len(v) for k, v in sorted(scope.items())},
            categories=_category_counts(names),
            vector_ok=_canary_probe(PIPE["pipe"], doc_ids),
            fts_ok=_fts_canary_probe(),
            # 文件级过滤（F2）已上线：/health 直接可见，免得靠翻代码判断桥接版本
            files_filter=True,
        )
        LOG.info("就绪，用时 %.1fs，模式=%s，向量=%s，全文=%s，监听 http://127.0.0.1:%d/ | 日志目录=%s",
                 time.time() - t0, MODE_DEFAULT,
                 _probe_text(STATE.get("vector_ok")),
                 _probe_text(STATE.get("fts_ok")), PORT, _LOG_DIR)
    except Exception as exc:
        STATE["error"] = "%s: %s" % (type(exc).__name__, exc)
        LOG.error("初始化失败：%s", STATE["error"])


def _canary_probe(pipe, doc_ids):
    """启动时自检向量支路：跑一句固定查询，hybrid/vector 模式下分数全 ≤0
    说明向量库空了或与文档库不同步（Chroma 在非 ASCII 路径下会静默失败）。

    不探的话要等第一句真实提问才暴露，而且表现为「检索结果不相关」，
    很难联想到是向量库坏了。返回 None = 未测（text 模式）。
    """
    if MODE_DEFAULT == "text":
        return None
    try:
        probe = pipe
        probe.top_k = 5
        docs = probe.run(text="北京市义务教育入学政策", doc_ids=doc_ids) or []
        scores = [float(getattr(d, "score", 0) or 0) for d in docs]
        ok = any(s > 0 for s in scores)
        if not ok:
            vs_count = probe.VS.count() if getattr(probe, "VS", None) else "?"
            LOG.error("canary 探针：向量支路无结果（%d 段分数全≤0，向量数=%s）。"
                      "向量库可能为空或与文档库不同步，检索将只剩字面匹配，"
                      "请重建索引或检查 flowsettings 的 Chroma 路径。",
                      len(docs), vs_count)
        else:
            LOG.info("canary 探针：向量支路正常（最高分 %.3f）", max(scores))
        return ok
    except Exception as exc:
        LOG.warning("canary 探针失败（不影响启动）：%s: %s", type(exc).__name__, exc)
        return None


def _probe_text(value):
    """自检状态转人话：True=正常，None=未测，False=异常。"""
    if value is True:
        return "正常"
    return "未测" if value is None else "异常（见上）"


def _fts_canary_probe():
    """启动时自检全文支路（分析文档 F8）：一句固定查询走 docstore FTS，0 条即异常。

    专抓「向量正常、FTS 静默失效」：lancedb 预过滤 bug、FTS 索引缺失或
    未覆盖全量数据，都会让这里空手。不探的话要等 hybrid 上线才发现，
    而默认 vector 模式下 FTS 坏了也看不出来。
    这里不带 scope（传文件 id 会与 docstore 的块 id 对不上）；scope 过滤
    路径由真实检索验证（/search mode=text 带 agent）。
    返回 None = 无法判定（docstore 未挂载/异常）。
    """
    ds = (PIPE.get("res") or {}).get("DS")
    if not ds:
        return None
    try:
        docs = ds.query("北京市义务教育入学政策", top_k=5)
        ok = bool(docs)
        if ok:
            LOG.info("canary 探针：全文支路正常（命中 %d 条）", len(docs))
        else:
            LOG.error("canary 探针：全文支路无结果——FTS 索引缺失或查询失效，"
                      "hybrid 将只剩向量支路（检查 lancedb 版本与 text_idx）")
        return ok
    except Exception as exc:
        LOG.warning("FTS canary 探针失败（不影响启动）：%s: %s", type(exc).__name__, exc)
        return None


def _doc_name(d):
    md = getattr(d, "metadata", {}) or {}
    return md.get("file_name") or md.get("source") or ""


def _is_section(d):
    md = getattr(d, "metadata", {}) or {}
    return str(md.get("relation_type") or "") == "section"


# 各章末尾的「参考来源清单」是纯 URL 表（机构名 + 文章名 + 链接），不含任何知识内容。
# 向量表征极度泛化，几乎任何问题都能蹭进前排：11-16 实测问「什么时候报名补报」，
# 第 3、6 位都是清单，真正的 13-192 排第 7；即使排到第一，生成侧读到的也只有一堆链接。
# 默认从候选池剔除；只有查询本身在问出处时才保留，免得答不了「官方原文在哪」这类问题。
_SOURCE_LIST_RE = re.compile(r"参考来源清单")
_SOURCE_ASK_RE = re.compile(r"参考来源|来源清单|链接|原文|出处|官方文件|哪份文件|文号")


def _drop_source_lists(docs, query):
    """剔除「参考来源清单」类噪音段。返回 (保留, 剔除数)。

    按文件名判断而非内容：这 9 份文件的命名由整理产出模板固定，是确定性规则；
    按正文 URL 占比判断反而会误伤 04 模块里带表格的正文。
    """
    if not docs:
        return docs, 0
    if _SOURCE_ASK_RE.search(query or ""):
        return docs, 0
    kept = [d for d in docs if not _SOURCE_LIST_RE.search(_doc_name(d))]
    return kept, len(docs) - len(kept)


# 「纯目录」段：整讲所有小标题列一遍，关键词全覆盖，向量分虚高却没有实质内容
# （2026-12-08 实测：问「选科六步分析法怎么做」，第 9 讲的目录块 96 字、0.679 排第 1，
# 把真正讲方法的「第二节 八因素逐项判断标准」挤到后面）。只丢「纯目录」——首行恰好是
# 目录且正文八成以上是列表行；正文里顺带提到「目录」二字的正常段不动。问的本身就是
# 提纲/目录时保留，否则答不了「这讲有哪些小节」。
_TOC_HEAD_RE = re.compile(r"^(?:目\s*录|本讲目录|章节目录|本节目录|本讲提纲)$")
_TOC_ASK_RE = re.compile(r"目录|提纲|大纲")
_TOC_LINE_RE = re.compile(
    r"^(?:[-*+•·]|\d+[.、)）]|[一二三四五六七八九十]+[、.）)]"
    r"|第[一二三四五六七八九十百]+[节讲章])")


def _is_toc_chunk(text):
    """判断一段正文是不是「纯目录」。

    入库后正文有两种信封：普通 chunk 直接以正文开头（"## 目录\n- 第一节 …"），
    带章节卡的是 "【章节】目录\n【正文】…"。所以先剥信封，再看：
    章节标题（或首个标题行）恰为目录 + 至少 3 条「第N节」列表 + 真正的散文不足 200 字。

    为什么不按「列表行占比」一刀切：目录小节太短时会和后面的正文挤进同一个 chunk
    （第12/15讲实测：目录列表后面直接接「## 第一节 …」全文），那种段确实带着正文，
    删掉会丢内容，只该在正文几乎为空时才丢。
    """
    lines = [l.strip() for l in (text or "").splitlines() if l.strip()]
    if not lines:
        return False
    sec, body = "", []
    for l in lines:
        m = re.match(r"^【章节】(.+)$", l)
        if m:
            sec = m.group(1).strip()
            continue
        m = re.match(r"^【正文】(.*)$", l)
        if m:
            if m.group(1).strip():
                body.append(m.group(1).strip())
            continue
        body.append(l)
    if not body:
        return False
    # 有的 chunk 前面还压着文件头（"> 路径…/可信度/来源/关键词"）和讲座大标题，
    # 首个标题行是「第6讲 …」而不是「目录」，所以要扫完全部标题行，
    # 只要其中任意一个恰好是目录/提纲，就算目录候选段（正文量再另行把关）。
    heads = [m.group(1).strip() for m in
             (re.match(r"^#+\s*(.+)$", l) for l in body) if m]
    if sec:
        if not _TOC_HEAD_RE.match(sec):
            return False
    elif not any(_TOC_HEAD_RE.match(h) for h in heads):
        return False
    toc_lines, prose_chars = 0, 0
    for l in body:
        if l.startswith(">"):
            continue                      # 文件头（路径/可信度/来源）不是回答内容
        if re.match(r"^#+\s*", l):
            continue                      # 标题行
        if _TOC_LINE_RE.match(l):
            toc_lines += 1
            continue
        prose_chars += len(l)
    # 两类都丢：真目录（3 条以上小节 + 没有正文），以及「空目录」——
    # 实测第5/6/8/13/14讲的这一段只有文件头（> 路径/可信度/来源/关键词）和讲座大标题，
    # 连列表行都没有，是纯样板：既不能回答，又把路径/关键词这些高权重词堆进了向量。
    if prose_chars < 120:
        return True
    return toc_lines >= 3 and prose_chars < 200


def _drop_toc(docs, query):
    """剔除纯目录段。返回 (保留, 剔除数)。"""
    if not docs:
        return docs, 0
    if _TOC_ASK_RE.search(query or ""):
        return docs, 0
    kept = [d for d in docs if not _is_toc_chunk(getattr(d, "text", "") or "")]
    return kept, len(docs) - len(kept)


def _cap_per_doc(docs, cap):
    """按文件限制段数，避免 top-k 被同一篇口语转录占满。"""
    if not cap or cap <= 0:
        return docs
    seen, kept = {}, []
    for d in docs or []:
        md = getattr(d, "metadata", {}) or {}
        name = md.get("file_name") or md.get("source") or ""
        if seen.get(name, 0) >= cap:
            continue
        seen[name] = seen.get(name, 0) + 1
        kept.append(d)
    return kept


def _retrieval_source(d):
    """文档的召回来源（vector / fts / both）；旧索引无标记时返回空串。"""
    md = getattr(d, "metadata", {}) or {}
    return str(md.get("retrieval_source") or "")


_ASK_ROSTER_RE = re.compile(r"(哪些|哪个|什么|那几|有啥).{0,6}(大学|学校|院校|高校)|(大学|学校|院校|高校).{0,4}(能上|有哪些|名单|排名|实力|强)|A\+")

# 名单节标题：学科评估档位与双一流建设学科都列校名
_ROSTER_HEAD_RE = re.compile(r"^#{0,4}\s*(A\+|A-?\s*高校|双一流建设学科高校)", re.M)


def _is_roster_chunk(text):
    """这一段是不是院校名单段（A+/A/A- 高校 或 双一流建设学科高校）。"""
    t = str(text or "")
    if not t:
        return False
    # 【章节】信封里的节名优先：入库时 contextual.py 会把段落标题写进去
    m = re.search(r"【章节】\s*([^\n【]{0,40})", t)
    if m and _ROSTER_HEAD_RE.match("### " + m.group(1).strip()):
        return True
    return bool(_ROSTER_HEAD_RE.search(t))


def _prefer_roster(docs, query):
    """问题问到「哪些学校/大学」时，把院校名单段提前。返回 (docs, 提升数)。

    背景（2026-12-14）：学科优势卡的结构是「前 300 字讲这个专业学什么，
    500-900 字才是 A+/A/A-/双一流 的高校名单」。向量对「生物学 优势 大学」
    打分时更偏向「学科说明」那 300 字（词面覆盖率更高），名单段排不进 top_k，
    家长问「哪些大学能上」反而答不出校名。

    只在问题**明确问院校**时才重排；问「这个专业学什么」时不动排序，否则会
    把专业介绍挤掉，变成另一种病。名单段保持原相对顺序移到前面。
    """
    docs = list(docs or [])
    q = str(query or "")
    if not q or not _ASK_ROSTER_RE.search(q):
        return docs, 0
    roster, rest = [], []
    for d in docs:
        if _is_roster_chunk(getattr(d, "text", "") or ""):
            roster.append(d)
        else:
            rest.append(d)
    if not roster:
        return docs, 0
    # 问句点名档位（「A+」「A-」「双一流」）时，含该档位名单的段排在其它名单段前面，
    # 组内保持原相对顺序（文件级检索里 A+ 名单段和双一流段常常同时在池里）。
    wanted = set(_ASK_TIER_RE.findall(q))
    if wanted:
        hit_ids = {id(d) for d in roster
                   if _tier_hit(getattr(d, "text", "") or "", wanted)}
        roster = ([d for d in roster if id(d) in hit_ids]
                  + [d for d in roster if id(d) not in hit_ids])
    return roster + rest, len(roster)


def _rescue_roster(docs, raw_docs, per_doc_cap=3, total_cap=30, max_rescue=6):
    """问院校时把池里的非名单段换成同文件的名单段，返回换了几段。

    为什么需要：学科卡一份文件切成 2-3 块（学科说明 / A+·A·A- 名单 / 双一流名单 /
    来源），而 `_quota_docs` 第一轮就给**每个文件**保底 1 段——候选文件数 ≥ total_cap
    时第一轮就把名额用光，第二轮进不去，于是每文件永远只出 1 段（2026-12-14 实测
    「哪些大学的临床医学是A+」6 个医学子学科各出 1 段「补充：本轮参评规模」，
    名单段一段都进不来）。

    做法：对已在池里的文件，如果它的名单段在**宽召回**里却没进池，就把该文件
    在池里的非名单段**原位置换掉**（不新增条目、不撑爆 total_cap、不拖入无关文件）。
    高分段（前 2 条）不动——那里的「学科说明」是问题主体本身的介绍，要留着。"""
    if not docs or not raw_docs:
        return 0
    have = {_doc_key(d) for d in docs}
    by_file = {}
    for d in raw_docs:
        if _is_roster_chunk(getattr(d, "text", "") or ""):
            by_file.setdefault(_doc_name(d), []).append(d)
    if not by_file:
        return 0
    out = list(docs)
    used, swapped = set(), 0
    # 从尾部往前换，但保住前 2 条（问题主体本身的介绍）。池子只有 2 条时
    # range(len-1,1,-1) 是空区间，要退成 1，否则名单永远换不进来。
    start = max(1, len(out) - 1)
    for i in range(start, 0, -1):
        if swapped >= max_rescue:
            break
        cur = out[i]
        name = _doc_name(cur)
        if _is_roster_chunk(getattr(cur, "text", "") or ""):
            continue
        cand = [d for d in by_file.get(name, [])
                if _doc_key(d) not in have and id(d) not in used]
        if not cand:
            continue
        best = max(cand, key=lambda x: float(getattr(x, "score", 0) or 0))
        out[i] = best
        have.add(_doc_key(best))
        used.add(id(best))
        swapped += 1
    if swapped:
        docs[:] = out
    return swapped


_ASK_TIER_RE = re.compile(r"A\+|A-|双一流")
_TIER_HEAD = {
    "A+": r"^#{0,4}\s*A\+\s*高校",
    "A-": r"^#{0,4}\s*A-\s*高校",
    "双一流": r"^#{0,4}\s*双一流建设学科高校",
}


def _tier_hit(text, wanted):
    """这一段有没有问句点名的那个档位名单。

    按**节标题**判，不按正文里顺带出现的字样：双一流段尾巴常带着
    「进入 A 档（含 A+/A/A-）的 N 所高校」那句参评规模说明，按字面判会把
    双一流段误当成 A+ 名单段。
    """
    if not wanted:
        return False
    t = str(text or "")
    head = re.search(r"【章节】\s*([^\n【]{0,40})", t)
    for w in wanted:
        pat = _TIER_HEAD.get(w)
        if not pat:
            continue
        if re.search(pat, t, re.M):
            return True
        if head and re.match(pat, "### " + head.group(1).strip()):
            return True
    return False


def _ensure_roster(docs, raw_docs, query="", max_rescue=6):
    """配额之后：问院校名单时，把池里各文件的非名单段换成同文件的名单段。

    与 `_rescue_roster` 的区别：那个跑在配额**之前**，只补「宽召回里有、配额
    前被目录/噪音/去重丢掉」的名单段；配额本身仍会按每文件最高分保底，把名单段
    挤掉（学科卡最高分是「本轮参评规模」那句 A 档说明）。这里在配额**之后**兜底：
    池里哪个文件在宽召回里有名单段，就把它在池里的非名单段原位置换掉。

    只换内容不动结构：文件集合、条目数、位置都不变，不撑爆 total_cap、不拖入
    池外文件；已经是名单段的条目不动。返回换了几段。

    问句点名了档位（「A+」「A-」「双一流」）时，同文件里**含该档位名单**的那段
    优先于分数更高的双一流段——家长问「哪些大学是A+」就该拿到 A+ 那两所，
    而不是双一流那十一所（2026-12-14 实测：临床医学 A+ 问句原样按分数换进来
    的是双一流段，A+ 名单仍然答不出）。
    """
    if not docs or not raw_docs:
        return 0
    wanted = set(_ASK_TIER_RE.findall(str(query or "")))
    have = {_doc_key(d) for d in docs}
    by_file = {}
    for d in raw_docs:
        if _is_roster_chunk(getattr(d, "text", "") or ""):
            by_file.setdefault(_doc_name(d), []).append(d)
    if not by_file:
        return 0
    swapped = 0
    for i, cur in enumerate(list(docs)):
        if swapped >= max_rescue:
            break
        if _is_roster_chunk(getattr(cur, "text", "") or ""):
            continue
        cand = [d for d in by_file.get(_doc_name(cur), [])
                if _doc_key(d) not in have]
        if not cand:
            continue
        best = max(cand, key=lambda x: (
            _tier_hit(getattr(x, "text", "") or "", wanted),
            float(getattr(x, "score", 0) or 0)))
        have.discard(_doc_key(cur))
        have.add(_doc_key(best))
        docs[i] = best
        swapped += 1
    return swapped


def _quota_docs(docs, per_doc_cap=3, total_cap=30, min_score_ratio=0.7):
    """按文件分名额，返回 (保留, 限流丢弃数, 每文件段数)。

    硬切（前 N 段之后全丢）会让长文档包场：同一篇前 3 段把名额占满，
    排第 7 的真相关片段连门都进不来。改成两轮分配：
      第一轮 每个文件保底 1 段（整节文档优先），避免整本资料缺席；
      第二轮 按原顺序补到每文件 per_doc_cap，总数到 total_cap 即停。
    保底带分数门槛：该文件最高分 < 全局最高分 × min_score_ratio 的不参与保底，
    免得把明显不相关的文件硬塞进池子。

    混合检索的两条通道：只被关键词命中的段（retrieval_source="fts"，score=-1）
    不参与向量分门槛——它们的价值恰恰是「向量没召回、关键词能召回」，
    按原始分比会被系统性丢弃（分析文档 F4）。FTS-only 段每文件保底 1 段、
    按 RRF 顺序补位；向量段仍按全局最高分 × 比例设门槛。
    """
    docs = list(docs or [])
    if not docs:
        return [], 0, {}

    scores = [float(getattr(d, "score", 0) or 0) for d in docs]
    srcs = [_retrieval_source(d) for d in docs]
    # 门槛只看向量段：FTS-only 的 -1 不参与最高分计算，也不受门槛约束
    vs_scores = [scores[i] for i in range(len(docs)) if srcs[i] != "fts"]
    top = max(vs_scores) if vs_scores else 0
    floor = top * float(min_score_ratio) if top > 0 else None
    # 每个文件挑最高分的那一段做代表：按原顺序取第一个会把 0 分的
    # 整节文档/表格段选进来，正片被顶掉。
    best_i = {}
    for i, d in enumerate(docs):
        name = _doc_name(d)
        if name not in best_i or scores[i] > scores[best_i[name]]:
            best_i[name] = i

    # 单文档语料：防「长文档霸榜」的每文件配额退化成自残——86 段召回
    # 只剩 3 段（文件=1）。只有 1 个文件时跳过配额，按顺序取满 total_cap；
    # 配额表照填，日志「文件=N」与账本 stats 才不失真。
    single = len(best_i) <= 1
    if not per_doc_cap or per_doc_cap <= 0 or single:
        kept = docs[:max(1, int(total_cap or len(docs)))]
        per_file = {_doc_name(docs[0]): len(kept)} if single else {}
        return kept, len(docs) - len(kept), per_file

    # 混合检索：管线返回的列表已按 RRF 排好序，且每条都带来源标记。
    # 这时不能走「两轮配额」——第一轮按文件保底会把 total_cap 用光
    # （文件数 ≥ 30 时第二轮根本轮不到），把 RRF 精选出来的关键词命中段
    # 全部挤掉（2026-11-18 实测：「校额到校」6 条 both 全被丢）。
    # 有融合标记时直接按 RRF 顺序做每文件限额。
    if any(_retrieval_source(d) for d in docs):
        kept = _cap_per_doc(docs, per_doc_cap)[:max(1, int(total_cap or len(docs)))]
        per_file = {}
        for d in kept:
            name = _doc_name(d)
            per_file[name] = per_file.get(name, 0) + 1
        return kept, len(docs) - len(kept), per_file

    chosen, per_file = set(), {}
    # 第一轮：每文件一个代表；向量段低于门槛的不保底，FTS-only 段不受门槛约束
    for name, i in best_i.items():
        if srcs[i] != "fts" and floor is not None and scores[i] < floor:
            continue
        if len(chosen) >= total_cap:
            break
        chosen.add(i)
        per_file[name] = 1
    # 第二轮：按原顺序补位；向量段过门槛，FTS-only 段不限分
    for i, d in enumerate(docs):
        if i in chosen:
            continue
        if srcs[i] != "fts" and floor is not None and scores[i] < floor:
            continue
        name = _doc_name(d)
        if per_file.get(name, 0) >= per_doc_cap:
            continue
        if len(chosen) >= total_cap:
            break
        chosen.add(i)
        per_file[name] = per_file.get(name, 0) + 1

    kept = [d for i, d in enumerate(docs) if i in chosen]
    return kept, len(docs) - len(kept), per_file


def _quota_docs_files(docs, per_doc_cap=3, total_cap=30):
    """文件级检索的配额：每个短名单文件保底 1 段，再按原顺序补到 per_doc_cap。

    为什么不能直接用 _quota_docs：hybrid 模式下它走「RRF 顺序 + 每文件上限」，
    没有任何文件保底——20 份文件的池子里，一两个高分文件就能把 30 段预算占满，
    其余文件一段都进不来（2026-11-20 实测：注意力题、赋分题的期望文件在短名单里，
    取段阶段仍被挤掉）。这里只做两件事：先每文件取 1 段（按各文件最高分的顺序），
    再按原顺序补到 per_doc_cap，总数到 total_cap 即停。分数只在「谁先拿到保底」上
    起作用，不再设分数门槛——文件集合已经是应用侧选过的，不应在这里二次严筛。
    """
    docs = list(docs or [])
    if not docs:
        return [], 0, {}
    cap = max(1, int(total_cap or len(docs)))
    per_cap = max(1, int(per_doc_cap or 1))
    best = {}
    for i, d in enumerate(docs):
        name = _doc_name(d)
        sc = float(getattr(d, "score", 0) or 0)
        if name not in best or sc > best[name][0]:
            best[name] = (sc, i)
    chosen, per_file = set(), {}
    for _sc, i in sorted(best.values(), key=lambda x: (-x[0], x[1]))[:cap]:
        chosen.add(i)
        per_file[_doc_name(docs[i])] = 1
    for i, d in enumerate(docs):
        if i in chosen or len(chosen) >= cap:
            continue
        name = _doc_name(d)
        if per_file.get(name, 0) >= per_cap:
            continue
        chosen.add(i)
        per_file[name] = per_file.get(name, 0) + 1
    kept = [d for i, d in enumerate(docs) if i in chosen]
    return kept, len(docs) - len(kept), per_file


def _category_retrieve(query, quotas, wide, per_doc_cap, mode=None):
    """分类召回（R1）：每类一次子集检索（并行），类内限段截额，跨类去重后合并。

    配额来自请求体 category_recall（如 {"C":24,"P":12,"D":12,"I":8}）。类内
    每文件 ≤per_doc_cap 段（复用 _cap_per_doc）后截到该类配额，跨类按 chunk_id
    去重（类目表按文件名规则互斥，这里是保险）。
    2026-11-19 首字优化（v9 §15 风险表预案）：四次子集检索改并行——每类一个
    独立管线实例（_build_pipe，避免共享实例的 top_k 属性竞争；嵌入底层
    onnxruntime / lancedb / chroma 均为并发安全读，theflow context 锁为短
    临界区排队）。语义与串行版完全一致：类内后处理各线程独立，跨类去重按
    请求键序在主线程合并（确定性保持）；某类检索异常照旧向 search() 传播
    （与串行版一致，不吞不改）。
    覆盖判定不在这里做——合并结果走 search() 里与单次检索完全相同的一次判定。
    返回 (合并候选, 账本)：账本的 raw/dropped_* 与单次检索同名同义
    （dropped_dup 只含类内去重，跨类去重的极少数并入 dropped_cap），
    cat/cat_raw 给 stats.category / stats.category_raw 组装。
    """
    from concurrent.futures import ThreadPoolExecutor

    m = str(mode or MODE_DEFAULT).lower()
    if m not in MODE_CHOICES:
        m = MODE_DEFAULT
    table = _category_table()
    items = []  # (类, 配额, doc_ids)：保持请求键序（合并顺序的确定性靠它）
    for cat, raw_quota in (quotas or {}).items():
        try:
            quota = int(raw_quota)
        except (TypeError, ValueError):
            LOG.warning("分类召回 | 类目 %s 配额不是整数，跳过：%r", cat, raw_quota)
            continue
        if quota <= 0:
            continue
        items.append((str(cat), quota, table.get(str(cat)) or []))

    def run_one(task):
        """单类任务：独立管线实例检索 + 类内后处理；跨类去重留给主线程。"""
        cat, quota, ids = task
        if not ids:
            return cat, quota, 0, 0, 0, 0, [], 0.0
        t0 = time.time()
        cpipe = _build_pipe(m)
        cpipe.top_k = max(wide, min(quota, 200))
        docs = cpipe.run(text=query, doc_ids=ids) or []
        n_raw = len(docs)
        docs, dn = _drop_source_lists(docs, query)
        docs, dd = _dedup_and_order(docs)
        n_pre = len(docs)  # 去重后段数（串行版限流账本口径：限段/截额/跨类丢的都计入 dropped_cap）
        docs = _cap_per_doc(docs, per_doc_cap)[:quota]
        return cat, quota, n_raw, dn, dd, n_pre, docs, time.time() - t0

    t_all = time.time()
    if len(items) > 1:
        with ThreadPoolExecutor(max_workers=min(len(items), 4)) as ex:
            results = list(ex.map(run_one, items))
    else:
        results = [run_one(x) for x in items]

    merged, seen = [], set()
    acc = {"raw": 0, "dropped_noise": 0, "dropped_dup": 0, "dropped_cap": 0,
           "per_file": {}, "cat": {}, "cat_raw": {}}
    serial_cost = 0.0
    for cat, quota, n_raw, dn, dd, n_pre, docs, cost in results:
        kept = []
        for d in docs:
            key = _doc_key(d)
            if key in seen:
                continue
            seen.add(key)
            kept.append(d)
            fname = _doc_name(d)
            acc["per_file"][fname] = acc["per_file"].get(fname, 0) + 1
        acc["cat"][cat] = len(kept)
        acc["cat_raw"][cat] = n_raw
        acc["raw"] += n_raw
        acc["dropped_noise"] += dn
        acc["dropped_dup"] += dd
        acc["dropped_cap"] += n_pre - len(kept)
        merged.extend(kept)
        serial_cost += cost
        if n_raw == 0:
            LOG.warning("分类召回 | 类=%s | 无语料或检索为空（检查文件名分类规则）", cat)
        LOG.info("分类召回 | 类=%s | 配额=%d | 原始=%d 噪音=%d 去重=%d 限流=%d 取样=%d | 耗时=%.2fs",
                 cat, quota, n_raw, dn, dd, len(docs) - len(kept), len(kept), cost)
    LOG.info("分类召回 | %d 类并行 | 合并=%d 段 | 总耗时=%.2fs（各类耗时合计=%.2fs，并行省的部分）",
             len(results), len(merged), time.time() - t_all, serial_cost)
    return merged, acc


def _norm_file_names(files):
    """请求体 files -> 去空、取 basename、去重、限 60 个。

    应用侧可能传相对路径/Windows 路径，桥接只认索引里的文件名（Source.name 无
    目录）。非 list/tuple 一律当未携带（[]），保证不带该参数的旧请求零变化。
    """
    if not isinstance(files, (list, tuple)):
        return []
    out, seen = [], set()
    for x in files:
        n = str(x or "").strip().replace("\\", "/").rsplit("/", 1)[-1]
        if not n or n in seen:
            continue
        seen.add(n)
        out.append(n)
        if len(out) >= 60:
            break
    return out


def search(query, top_k, per_doc_cap=3, skip_coverage=False,
           retrieve_k=None, quota=True, mode=None, agent=None, core_files=None,
           category_recall=None, files=None):
    doc_ids = PIPE.get("doc_ids") or []
    if not PIPE.get("pipe"):
        raise RuntimeError("索引未就绪")
    # 分类召回开关：只认非空对象（{"C":24,...}）；非对象/空对象按未携带处理，
    # 保证不带该参数的请求路径与旧版完全一致（回归底线）。
    if category_recall is not None and not isinstance(category_recall, dict):
        LOG.warning("category_recall 不是对象，按未携带处理：%r", category_recall)
        category_recall = None
    if isinstance(category_recall, dict) and not category_recall:
        category_recall = None
    # 文件级检索（F2）：请求带了文件集合就只在这些文件里召回。与分类召回互斥
    # （分类召回按全库类目取样，语义上就是「不限文件」），谁带 files 谁说了算。
    files = _norm_file_names(files)
    if files:
        category_recall = None
        LOG.info("文件过滤 | 请求=%d 份", len(files))
    # 范围收敛：给了 agent 就只看该 agent 的语料。声明了却一份都对不上时返回空，
    # 绝不回退全量——回退等于把刚装上的隔离拆掉，还会把「语料没入库/glob 写错」
    # 这条真问题掩盖成一句「没查到资料」。
    # 分类召回（category_recall）按全库类目表取样，agent 不参与过滤，仅记录日志。
    scope = {"agent": None, "docs": len(doc_ids)}
    if category_recall and agent:
        LOG.info("分类召回 | agent=%s 参数仅记录，不参与过滤（按全库类目表取样）", agent)
    if agent and not category_recall:
        table = _scope_table()
        ids = (table or {}).get(agent)
        if ids is None:
            LOG.warning("范围映射里没有 agent=%s，按全量检索（检查 kb_scope.json 的键名）", agent)
        else:
            doc_ids = ids
            scope = {"agent": agent, "docs": len(ids)}
            if not ids:
                LOG.error("范围映射命中 0 份 | agent=%s —— 语料未入库或 glob 写错，本次按无资料返回", agent)
    if files:
        # 文件集合收窄：文件名 -> doc_id；仍与 agent 范围取交集（agent 隔离不拆）。
        # 一份都没对上就返回空，不回退全量——回退会让「短名单文件不在索引」这个
        # 真问题伪装成「检索没查到资料」；回退由应用侧显式决定（E-11）。
        name2id = PIPE.get("name2id") or {}
        unknown = [f for f in files if f not in name2id]
        matched = [name2id[f] for f in files if f in name2id]
        if agent:
            table = _scope_table()
            if table is not None and agent in table:
                allowed = set(table[agent])
                matched = [i for i in matched if i in allowed]
            else:
                LOG.warning("文件过滤 | 范围映射没有 agent=%s，按文件集合检索", agent)
        if not matched:
            LOG.error("文件过滤 | 0 份命中，未知=%s", unknown)
            return [], {"status": "none", "subjects": [], "attributes": [],
                        "missing": [], "usable_scope": [], "subject_match": {}}, {
                "files": {"requested": len(files), "matched": 0, "unknown": unknown}}
        doc_ids = matched
        scope = {"agent": agent, "docs": len(matched), "files": len(files)}
        # 应用侧已把核心页并入 files：这里再补核心页会污染文件级指标
        core_files = None
        LOG.info("文件过滤 | 命中=%d/%d | agent=%s | 未知=%s",
                 len(matched), len(files), agent or "-", unknown)
    pipe = _get_pipe(mode)
    t0_search = time.time()
    total_cap = max(1, min(int(top_k or TOP_K_DEFAULT), 30))
    wide = max(total_cap, min(int(retrieve_k or RETRIEVE_K_DEFAULT), 200))
    cat_acc = None
    with LOCK:
        if category_recall:
            # 分类召回（R1）：各类子集检索的配额/限段/类内去重在 _category_retrieve
            # 完成，合并结果走下面与单次检索完全相同的覆盖判定与出参组装。
            docs, cat_acc = _category_retrieve(
                query, category_recall, wide, per_doc_cap, mode=mode)
            raw_n = cat_acc["raw"]
            docs, dropped_toc = _drop_toc(docs, query)
            dropped_noise = cat_acc["dropped_noise"]
            dropped_dup = cat_acc["dropped_dup"]
            dropped_cap = cat_acc["dropped_cap"]
            per_file = cat_acc["per_file"]
        else:
            if doc_ids:
                pipe.top_k = wide
                docs = pipe.run(text=query, doc_ids=doc_ids)
            else:
                docs = []
            raw_n = len(docs or [])
            raw_docs = list(docs or [])
            docs, dropped_toc = _drop_toc(docs, query)
            docs, dropped_noise = _drop_source_lists(docs, query)
            docs, dropped_dup = _dedup_and_order(docs)
            # 名单保底（2026-12-14）：A+/A/A-/双一流 名单段只有 200-300 字全是校名，
            # 与问句的向量相似度天然低，会先被配额分数线抺下去、根本进不了池。
            # 问院校时从**原始召回**里把名单段补回来（不进分数线），再走配额。
            if _ASK_ROSTER_RE.search(str(query or "")):
                added = _rescue_roster(docs, raw_docs, per_doc_cap, total_cap)
                if added:
                    LOG.info("名单优先 | 池内非名单段换成同文件名单段 %d 段", added)
            if quota:
                if files:
                    # 文件模式：短名单已收窄过范围，这里按「每文件保底 1 段」分配
                    # 段预算，避免高分文件把 30 段占满、其余文件一段都进不来
                    docs, dropped_cap, per_file = _quota_docs_files(
                        docs, per_doc_cap, total_cap)
                else:
                    # 问院校名单时每文件多给一段：学科卡的第 1 段是「学科说明」、
                    # 第 2 段才是 A+/双一流 名单，per_doc_cap=1 时名单永远进不了池。
                    cap = per_doc_cap
                    if _ASK_ROSTER_RE.search(str(query or "")):
                        try:
                            cap = max(int(per_doc_cap or 1), 2)
                        except (TypeError, ValueError):
                            cap = 2
                    docs, dropped_cap, per_file = _quota_docs(docs, cap, total_cap)
            else:
                docs = _cap_per_doc(docs, per_doc_cap)[:total_cap]
                dropped_cap, per_file = raw_n - len(docs), {}
            # 名单保底·配额后（2026-12-14）：配额是按「每文件最高分段」保底的，而
            # 学科卡里分数最高的恰恰是「补充：本轮参评规模」——那句「进入 A 档
            # （含 A+/A/A-）的 10 所高校」与问句字面重合度最高，名单段在配额这一
            # 步被整段挤掉（实测宽召回 98 段里 14 段是名单，配额后 8 段一段都没有）。
            # 问院校时把池里各文件的非名单段**原位置换**成同文件的名单段：
            # 文件集合、条目数、位置全不变，只换内容。
            if _ASK_ROSTER_RE.search(str(query or "")):
                added = _ensure_roster(docs, raw_docs, query)
                if added:
                    LOG.info("名单保底 | 配额后换入同文件名单段 %d 段", added)
            # 名单优先（2026-12-14）：家长问「哪些大学能上这个专业」时，向量更爱
            # 召回「学科说明」（大段描述专业学什么），而 A+/A/A-/双一流 这些真正
            # 回答「哪些大学」的名单段被挤到后面甚至到不了 top_k。
            # 只在问题明确问到「学校/大学/院校」时把名单段提前，其余问法不动。
            docs, boosted = _prefer_roster(docs, query)
            if boosted:
                LOG.info("名单优先 | 提升 %d 段（问题问到院校名单）", boosted)
        core_added = []
        if core_files:
            # 分类召回的池子由各类配额决定（不按 top_k 的 30 上限截）：核心页
            # 补位以当前池大小为上限，替换末位，而不是把 56 条池子砍回 30。
            docs, core_added = _ensure_core(
                query, docs, core_files,
                len(docs) if cat_acc is not None else total_cap, pipe)
        if skip_coverage:
            coverage = {"status": "skipped"}
        elif files:
            # 文件模式（2026-11-23 20 题评测修正）：范围已由文件级两段式收敛，
            # 旧覆盖判定（问题主体 × 段文词面匹配）在这条链路上只剩误导——
            # 「合格考只要及格」被误判 none，负面标注把段级挑证带成「资料不足」
            # 挑空（Q3/Q5 实测：14 份文件下发、桥接池 20 段、最终 0 段）。
            # 文件模式的覆盖语义交给应用侧挑证（挑空=无资料），这里出 skipped。
            coverage = {"status": "skipped", "note": "files-scope"}
        elif docs:
            coverage = judge_coverage(query, docs)
        else:
            coverage = {"status": "none", "subjects": [], "attributes": [],
                        "missing": [], "usable_scope": [], "subject_match": {}}
        LOG.info("检索 | query=%s | 模式=%s | 范围=%s/%d 份 | 宽召回=%d 配额后=%d（文件=%d）| 覆盖=%s | 丢弃：限流=%d 噪音=%d 去重=%d 目录=%d | 耗时=%.2fs",
                 q_safe(query), str(mode or MODE_DEFAULT).lower(), scope["agent"] or "-", scope["docs"],
                 raw_n, len(docs or []),
                 len(per_file or {}), coverage.get("status"), dropped_cap, dropped_noise, dropped_dup,
                 dropped_toc, time.time() - t0_search)
        items = []
        for idx, d in enumerate(docs or [], start=1):
            text = getattr(d, "text", "") or ""
            md = getattr(d, "metadata", {}) or {}
            name = md.get("file_name") or md.get("source") or ""
            # 选科 kb 的切片头是"【文档】《文件名》：标题"（见 contextual.py），
            # 卡片头里的原标题比文件名干净，能提出来就优先用
            m_card = re.match(r"^【文档】《(.+?)》：(.+)", text)
            if m_card and m_card.group(2).strip():
                title = m_card.group(2).strip()
            else:
                # 2026-12-16：标题优先吃【章节】信封，别再用 clean_title 抓正文第一个
                # Markdown 标题。切块会把下一个小节的标题行留在上一块的尾巴里，
                # clean_title 于是取到「下一节」的名字：第5讲 §1.1 的块
                # title=「2、两类首选的覆盖率与核心风险」而正文是「1、首选制度的三条理由」，
                # 第3讲/第11讲同样整体错一节。挑证模型按标题判相关性，被这种错位
                # 误导会把该拿的段落判成不相关（题②「数学中上/偏弱」丢失的帮凶）。
                # 章节串过长（切片头把整段话当小节名）时仍退回 clean_title。
                _sect = section_title(text)
                if _sect and len(_sect) <= 40:
                    title = _sect
                else:
                    title = clean_title(text) or name or "片段"
            source = name
            page = md.get("page_label")
            if page:
                source = "%s（第 %s 页）" % (source, page)
            kb_meta = kb_source_meta(name)
            if kb_meta:
                org, doc_no, publish_date, credibility, links = fmt_kb_meta(kb_meta)
            else:
                org = doc_no = publish_date = credibility = ""
                links = []
            item = {
                "title": title[:90],
                # 2026-12-14：原来固定截 1200 字，而学科优势卡全文 900–1330 字、切块后
                # 第 1 段标题（学科说明）+ 正文 + 【章节】信封加起来就逼近 1200，
                # 「A+ 高校」「双一流」整段被切在后面几块——家长问「哪些大学能上」时
                # 检索到的只有学科说明，95 个学科卡里 46 份受影响。
                # 改成按当前块的完整长度返回（块本身已由切块器限长），保留 2000 硬上限
                # 只作防御，防止异常超长块撑爆提示词。
                "content": text[:2000],
                "source": source,
                "year": guess_year(name, text),
                "publish_date": publish_date,
                "org": org,
                "doc_no": doc_no,
                "credibility": credibility,
                "links": links,
                "score": float(getattr(d, "score", 0) or 0),
                # 融合分与来源：应用侧 _pick_diverse 靠它区分「向量命中」
                # 与「只有关键词命中」，不再按原始分一刀切（分析文档 F5）
                "rrf_score": (md.get("rrf_score")
                              if isinstance(md.get("rrf_score"), (int, float)) else None),
                "retrieval_source": str(md.get("retrieval_source") or ""),
                "subject_match": coverage.get("subject_match", {}).get(str(idx)),
                "chunk_id": md.get("id") or md.get("doc_id") or "",
                "file_name": name,
                # chunk 级类型标签（chunk-types 计划 M2）：入库时由 contextual.py 写入，
                # 存的是逗号分隔串（llama_index metadata 不收 list），这里还原成列表。
                # 应用侧据此判断「本题需要的类型是否已在证据里」；旧索引没有该键时为空表。
                "chunk_types": _chunk_types(md.get("chunk_types")),
                "section_title": section_title(text),
                "section_path": str(md.get("section_path") or ""),
                "is_section": _is_section(d),
            }
            # category 只在分类召回路径携带：不带 category_recall 的响应与旧版逐字节一致
            if cat_acc is not None:
                item["category"] = doc_category(name)
            items.append(item)
        # 向量检索故障是静默的：索引重建中断时文档库有 chunk 而向量库还是旧的，
        # hybrid/vector 模式会只剩字面匹配段（无 retrieval_source 且分数全 ≤0）。
        # 这些段的相关性没有语义保证，照常返回的话生成侧会拿数学段答语文题
        # （11-12 10:38 实测）。这里显式降级：置空 items + 打 degraded 标志，
        # 让应用侧按「无资料」作答，不再把字面匹配段当真资料喂出去。
        mode_used = str(mode or MODE_DEFAULT).lower()
        if mode_used not in MODE_CHOICES:
            mode_used = MODE_DEFAULT
        # 降级判定看「向量支路是否空手」这一事实，而不是分数正负：
        # hybrid 下 FTS-only 段 score=-1 是正常现象，不能因此把整批清空。
        if mode_used == "text":
            degraded = False
        else:
            def _is_vector_hit(it):
                src = str(it.get("retrieval_source") or "")
                if src:
                    return src in ("vector", "both")
                return float(it.get("score") or 0) > 0
            degraded = bool(items) and not any(_is_vector_hit(it) for it in items)
        if degraded:
            vs_count = pipe.VS.count() if getattr(pipe, "VS", None) else "?"
            LOG.error("向量支路无命中（%d 段全为字面匹配，模式=%s，向量数=%s）："
                      "本次检索按 degraded 降级，不返回字面匹配段",
                      len(items), mode_used, vs_count)
            items = []
            coverage = {"status": "degraded",
                        "subjects": (coverage or {}).get("subjects") or [],
                        "attributes": [], "missing": [], "usable_scope": [],
                        "subject_match": {}}
            STATE["vector_ok"] = False
        elif mode_used != "text" and items:
            STATE["vector_ok"] = True
        fts_kept = sum(1 for d in (docs or []) if _retrieval_source(d) == "fts")
        # raw = quota + dropped_cap + dropped_noise（噪音在配额前就剔除了）
        stats = {"raw": raw_n, "quota": len(items), "files": len(per_file or {}),
                 "dropped_cap": dropped_cap, "dropped_noise": dropped_noise,
                 "dropped_dup": dropped_dup, "dropped_toc": dropped_toc,
                 "core_added": core_added,
                 "per_file": per_file, "fts_kept": fts_kept,
                 "retrieve_k": wide, "quota_on": bool(quota),
                 "mode": mode_used, "degraded": degraded, "scope": scope}
        if files:
            # 文件过滤账本（F2）：requested=请求份数，matched=索引命中份数，
            # unknown=索引里没有的文件名（应用侧据此判断短名单是否与库漂移）
            stats["files"] = {"requested": len(files), "matched": len(matched),
                              "unknown": unknown}
        if cat_acc is not None:
            # 分类召回账本：category=各类实际取样数，category_recall=请求配额
            # （取样构成），category_raw=各类宽召回原始数（诊断用）
            stats["category"] = cat_acc["cat"]
            stats["category_recall"] = dict(category_recall)
            stats["category_raw"] = cat_acc["cat_raw"]
        return items, coverage, stats


class Handler(BaseHTTPRequestHandler):
    server_version = "KotaemonBridge/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.split("?")[0] == "/health":
            return self._json({"ok": STATE["ready"], **STATE})
        return self._json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path.split("?")[0] != "/search":
            return self._json({"error": "not found"}, 404)
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        except Exception:
            body = {}
        if not STATE["ready"]:
            return self._json({"ok": False, "error": STATE["error"] or "warming", "items": []}, 503)
        q = (body.get("query") or "").strip()
        if not q:
            return self._json({"ok": False, "error": "empty query", "items": []}, 400)
        t0 = time.time()
        try:
            items, coverage, stats = search(
                q,
                body.get("top_k"),
                per_doc_cap=body.get("per_doc_cap", 3),
                skip_coverage=bool(body.get("skip_coverage")),
                retrieve_k=body.get("retrieve_k"),
                quota=body.get("quota", True) is not False,
                mode=body.get("mode"),
                agent=(body.get("agent") or "").strip() or None,
                core_files=body.get("core_files") or None,
                # 空对象/非对象都按未携带处理（search 内统一归一）
                category_recall=body.get("category_recall") or None,
                files=body.get("files") or None,
            )
        except Exception as exc:
            return self._json({"ok": False, "error": "%s: %s" % (type(exc).__name__, exc), "items": []}, 500)
        return self._json({"ok": True, "source": "kotaemon", "count": len(items),
                           "elapsed": round(time.time() - t0, 2),
                           "degraded": bool(stats.get("degraded")),
                           "coverage": coverage, "stats": stats, "items": items})


class LocalServer(ThreadingHTTPServer):
    """本地单实例服务（与启程 server.py 同款防双开，known issue #9）。

    Windows 上默认的 SO_REUSEADDR 允许第二个进程绑同一端口且两边都不报错，
    请求被系统随机分给新旧两个实例——表现为「改了配置重启后行为没变」。
    关掉 reuse 之后第二个实例会正常抛 OSError；这里再先探测端口，
    给一句人话提示而不是裸 traceback。
    """

    allow_reuse_address = False
    allow_reuse_port = False
    daemon_threads = True


def _port_busy(port):
    """端口上有没有人在听。只探测连接，不绑定，避免影响 TIME_WAIT。"""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.3)
    try:
        return s.connect_ex(("127.0.0.1", port)) == 0
    except OSError:
        return False
    finally:
        s.close()


def main():
    if _port_busy(PORT):
        print("端口 %d 已被占用：桥接服务已在运行，本实例退出。" % PORT)
        print("先关掉旧的 start_rag.bat 窗口再启动。")
        return
    server = LocalServer(("127.0.0.1", PORT), Handler)
    threading.Thread(target=init_engine, daemon=True).start()
    print("=" * 56)
    print("  kotaemon 检索桥接")
    print("  地址：http://127.0.0.1:%d/search" % PORT)
    print("  索引在后台加载，就绪前 /search 返回 503")
    print("=" * 56)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")


if __name__ == "__main__":
    main()
