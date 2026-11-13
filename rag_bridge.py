# -*- coding: utf-8 -*-
"""
kotaemon -> 启程 检索桥接服务

用 kotaemon 自己的 venv 运行，复用它的索引、embedding 与检索管线：
    .venv\\Scripts\\python.exe rag_bridge.py

对外（默认 7871）：
    GET  /health              -> 就绪状态
    POST /search {query, top_k} -> {ok, items:[{title, content, source, year, ...}]}

设计取舍：
  - 复用 DocumentRetrievalPipeline，而不是直连 Chroma —— 保证 embedding / 分节扩展
    与 kotaemon 界面里看到的检索结果一致，换 embedding 不用改这里。
  - 单进程单锁串行检索：kotaemon 的 pipeline 不保证线程安全，串行最稳，
    单次检索 1 秒上下，对本地体验足够。
  - 启动先开 HTTP 再做索引初始化（约 20-80 秒），期间 /search 返回 503，
    调用方据此降级，不会卡死。
"""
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
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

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


def _find_shared_log_dir():
    env = os.environ.get("QC_LOG_DIR")
    if env and os.path.isdir(os.path.dirname(env.rstrip("\\/")) or _HERE):
        return env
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
                    return os.path.join(cand, "logs")
        except OSError:
            continue
    return None


_LOG_DIR = _find_shared_log_dir() or _LOCAL_LOG_DIR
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
        subjects = [s for s in (slots.get("subject") or [])
                    if s and not is_junk_slot(s) and len(s) >= 2]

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
            "res": {
                "Source": idx._resources["Source"],
                "Index": idx._resources["Index"],
                "VS": idx._vs,
                "DS": idx._docstore,
                "fs_path": idx._fs_path,
            },
        })
        PIPE["pipe"] = _build_pipe(MODE_DEFAULT)

        STATE.update(
            ready=True,
            docs=len(doc_ids),
            sources=list(names.values()),
            init_seconds=round(time.time() - t0, 1),
            mode=MODE_DEFAULT,
            vector_ok=_canary_probe(PIPE["pipe"], doc_ids),
        )
        LOG.info("就绪，用时 %.1fs，模式=%s，向量=%s，监听 http://127.0.0.1:%d/ | 日志目录=%s",
                 time.time() - t0, MODE_DEFAULT,
                 "正常" if STATE.get("vector_ok") else "异常（见上）", PORT, _LOG_DIR)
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


def _doc_name(d):
    md = getattr(d, "metadata", {}) or {}
    return md.get("file_name") or md.get("source") or ""


def _is_section(d):
    md = getattr(d, "metadata", {}) or {}
    return str(md.get("relation_type") or "") == "section"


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


def _quota_docs(docs, per_doc_cap=3, total_cap=30, min_score_ratio=0.7):
    """按文件分名额，返回 (保留, 限流丢弃数, 每文件段数)。

    硬切（前 N 段之后全丢）会让长文档包场：同一篇前 3 段把名额占满，
    排第 7 的真相关片段连门都进不来。改成两轮分配：
      第一轮 每个文件保底 1 段（整节文档优先），避免整本资料缺席；
      第二轮 按原顺序补到每文件 per_doc_cap，总数到 total_cap 即停。
    保底带分数门槛：该文件最高分 < 全局最高分 × min_score_ratio 的不参与保底，
    免得把明显不相关的文件硬塞进池子。
    """
    docs = list(docs or [])
    if not docs:
        return [], 0, {}

    scores = [float(getattr(d, "score", 0) or 0) for d in docs]
    top = max(scores) if scores else 0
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

    chosen, per_file = set(), {}
    # 第一轮：每文件一个代表；该文件最高分低于门槛的不保底
    for name, i in best_i.items():
        if floor is not None and scores[i] < floor:
            continue
        if len(chosen) >= total_cap:
            break
        chosen.add(i)
        per_file[name] = 1
    # 第二轮：按原顺序补位，同样过门槛
    for i, d in enumerate(docs):
        if i in chosen:
            continue
        if floor is not None and scores[i] < floor:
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


def search(query, top_k, per_doc_cap=3, skip_coverage=False,
           retrieve_k=None, quota=True, mode=None):
    doc_ids = PIPE.get("doc_ids") or []
    if not PIPE.get("pipe"):
        raise RuntimeError("索引未就绪")
    pipe = _get_pipe(mode)
    t0_search = time.time()
    total_cap = max(1, min(int(top_k or TOP_K_DEFAULT), 30))
    wide = max(total_cap, min(int(retrieve_k or RETRIEVE_K_DEFAULT), 200))
    with LOCK:
        pipe.top_k = wide
        docs = pipe.run(text=query, doc_ids=doc_ids)
        raw_n = len(docs or [])
        if quota:
            docs, dropped_cap, per_file = _quota_docs(docs, per_doc_cap, total_cap)
        else:
            docs = _cap_per_doc(docs, per_doc_cap)[:total_cap]
            dropped_cap, per_file = raw_n - len(docs), {}
        coverage = judge_coverage(query, docs) if not skip_coverage else {"status": "skipped"}
        LOG.info("检索 | query=%s | 模式=%s | 宽召回=%d 配额后=%d（文件=%d）| 覆盖=%s | 丢弃：限流=%d | 耗时=%.2fs",
                 q_safe(query), str(mode or MODE_DEFAULT).lower(), raw_n, len(docs or []),
                 len(per_file or {}), coverage.get("status"), dropped_cap, time.time() - t0_search)
        items = []
        for idx, d in enumerate(docs or [], start=1):
            text = getattr(d, "text", "") or ""
            md = getattr(d, "metadata", {}) or {}
            name = md.get("file_name") or md.get("source") or ""
            title = clean_title(text) or name or "片段"
            source = name
            page = md.get("page_label")
            if page:
                source = "%s（第 %s 页）" % (source, page)
            items.append(
                {
                    "title": title[:90],
                    "content": text[:1200],
                    "source": source,
                    "year": guess_year(name, text),
                    "publish_date": "",
                    "org": "",
                    "doc_no": "",
                    "score": float(getattr(d, "score", 0) or 0),
                    "subject_match": coverage.get("subject_match", {}).get(str(idx)),
                    "chunk_id": md.get("id") or md.get("doc_id") or "",
                    "file_name": name,
                    "section_title": section_title(text),
                    "section_path": str(md.get("section_path") or ""),
                    "is_section": _is_section(d),
                }
            )
        # 向量检索故障是静默的：索引重建中断时文档库有 chunk 而向量库还是旧的，
        # hybrid/vector 模式只剩 BM25 字面匹配，分数全为 -1。这些段的相关性没有
        # 语义保证，照常返回的话生成侧会拿数学段答语文题（11-12 10:38 实测）。
        # 这里显式降级：置空 items + 打 degraded 标志，让应用侧按「无资料」作答，
        # 不再把字面匹配段当真资料喂出去。
        mode_used = str(mode or MODE_DEFAULT).lower()
        if mode_used not in MODE_CHOICES:
            mode_used = MODE_DEFAULT
        degraded = bool(items) and mode_used != "text" and not any(it["score"] > 0 for it in items)
        if degraded:
            vs_count = pipe.VS.count() if getattr(pipe, "VS", None) else "?"
            LOG.error("向量支路无结果（%d 段分数全为 -1，模式=%s，向量数=%s）："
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
        stats = {"raw": raw_n, "quota": len(items), "files": len(per_file or {}),
                 "dropped_cap": dropped_cap, "per_file": per_file,
                 "retrieve_k": wide, "quota_on": bool(quota),
                 "mode": mode_used, "degraded": degraded}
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
