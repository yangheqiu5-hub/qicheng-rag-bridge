import os
from importlib.metadata import version
from inspect import currentframe, getframeinfo
from pathlib import Path

from decouple import config
from ktem.utils.lang import SUPPORTED_LANGUAGE_MAP
from theflow.settings.default import *  # noqa

cur_frame = currentframe()
if cur_frame is None:
    raise ValueError("Cannot get the current frame.")
this_file = getframeinfo(cur_frame).filename
this_dir = Path(this_file).parent

# change this if your app use a different name
KH_PACKAGE_NAME = "kotaemon_app"

KH_APP_VERSION = config("KH_APP_VERSION", None)
if not KH_APP_VERSION:
    try:
        # Caution: This might produce the wrong version
        # https://stackoverflow.com/a/59533071
        KH_APP_VERSION = version(KH_PACKAGE_NAME)
    except Exception:
        KH_APP_VERSION = "local"

KH_GRADIO_SHARE = config("KH_GRADIO_SHARE", default=False, cast=bool)
KH_ENABLE_FIRST_SETUP = config("KH_ENABLE_FIRST_SETUP", default=True, cast=bool)
KH_DEMO_MODE = config("KH_DEMO_MODE", default=False, cast=bool)
KH_OLLAMA_URL = config("KH_OLLAMA_URL", default="http://localhost:11434/v1/")

# App can be ran from anywhere and it's not trivial to decide where to store app data.
# So let's use the same directory as the flowsetting.py file.
KH_APP_DATA_DIR = this_dir / "ktem_app_data"
KH_APP_DATA_EXISTS = KH_APP_DATA_DIR.exists()
KH_APP_DATA_DIR.mkdir(parents=True, exist_ok=True)

# User data directory
KH_USER_DATA_DIR = KH_APP_DATA_DIR / "user_data"
KH_USER_DATA_DIR.mkdir(parents=True, exist_ok=True)

# markdown output directory
KH_MARKDOWN_OUTPUT_DIR = KH_APP_DATA_DIR / "markdown_cache_dir"
KH_MARKDOWN_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# chunks output directory
KH_CHUNKS_OUTPUT_DIR = KH_APP_DATA_DIR / "chunks_cache_dir"
KH_CHUNKS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# zip output directory
KH_ZIP_OUTPUT_DIR = KH_APP_DATA_DIR / "zip_cache_dir"
KH_ZIP_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# zip input directory
KH_ZIP_INPUT_DIR = KH_APP_DATA_DIR / "zip_cache_dir_in"
KH_ZIP_INPUT_DIR.mkdir(parents=True, exist_ok=True)

# HF models can be big, let's store them in the app data directory so that it's easier
# for users to manage their storage.
# ref: https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache
os.environ["HF_HOME"] = str(KH_APP_DATA_DIR / "huggingface")
os.environ["HF_HUB_CACHE"] = str(KH_APP_DATA_DIR / "huggingface")

# fastembed does the same thing, but defaults to the OS temp directory, which can be
# wiped between restarts and is missed by any `ktem_app_data` backup. Pin it to the
# app data directory as well.
# NOTE: the bundled BAAI/bge-small-zh-v1.5 entry in fastembed only declares a GCS
# source, which is unreachable from some networks, so `eval/set_embedding.py` seeds
# this directory from the equivalent HuggingFace repo.
os.environ.setdefault(
    "FASTEMBED_CACHE_PATH", str(KH_APP_DATA_DIR / "huggingface")
)

# 本地定制：把 .docx / .csv 接到原生 loader 上。
# 默认的 KH_DEFAULT_FILE_EXTRACTORS 把 .docx、.csv、.doc、.pptx、.xls、图片全部指向
# unstructured，而本项目故意没装 unstructured（它是 kotaemon 的 [adv] extra）。
# DocxReader 基于 python-docx，会把表格抽成独立的 CSV Document，对“问表格数字”友好。
FILE_INDEX_PIPELINE_FILE_EXTRACTORS = {
    ".docx": "kotaemon.loaders.DocxReader",
    ".csv": "kotaemon.loaders.TxtReader",
}

# 切块参数。index config 里的 chunk_size/chunk_overlap 为 0 时会回退到这里；
# eval/build_index.py 会显式把值写进 index config，这里只作为兜底默认。
FILE_INDEX_PIPELINE_SPLITTER_CHUNK_SIZE = int(
    config("KH_CHUNK_SIZE", default=512)
)
FILE_INDEX_PIPELINE_SPLITTER_CHUNK_OVERLAP = int(
    config("KH_CHUNK_OVERLAP", default=64)
)

# 建库时给每个 chunk 补上下文卡片（本地复刻智谱知识库的“上下文增强”）：
# 文档摘要 + 所在章节 + 本节摘要会拼在正文前，一起参与向量化和全文索引。
# 卡片缓存在 ktem_app_data/contextual_cache.json，重建索引不会重复调 LLM；
# LLM 失败会自动退化为结构卡片，不阻断建库。用 .env 的
# KH_CONTEXTUAL_RETRIEVAL=false 可以整体关掉。
FILE_INDEX_PIPELINE_CONTEXTUAL = config(
    "KH_CONTEXTUAL_RETRIEVAL", default=True, cast=bool
)
# 卡片生成并发数。免费档 LLM 有 RPM 限流，4 并行会成片撞 429 并把重试烧光，
# 留下永久失败的空卡片（坑 #20）。限流环境下在 .env 设 KH_CONTEXTUAL_WORKERS=1 串行补卡。
FILE_INDEX_CONTEXTUAL_WORKERS = int(config("KH_CONTEXTUAL_WORKERS", default=4))

# 章节标题识别模式（见 contextual.py 顶部的说明）。
#   auto     按文档形态自动判断：有 markdown 骨架就只认 # 标题，
#            否则退回 "6.2.2 xxx" 这类纯文本编号行（默认，推荐）
#   markdown 强制只认 # 标题
#   numeric  强制只认纯文本编号行（旧的、会产生假标题的行为，留作回滚）
# 蓝皮书实测：auto 下 8.2 整节 4165 字；numeric 下只剩 19 字。
KH_HEADING_MODE = config("KH_HEADING_MODE", default="auto")

# 上下文卡片缓存是否按模型区分（默认 True）。
# 换模型后应保留 True，让旧卡片自动失效；只想验证切分结构、
# 不想重新烧一遍 LLM 时可临时设 KH_CARD_MODEL_TAG=false 复用旧卡片。
KH_CARD_MODEL_TAG = config("KH_CARD_MODEL_TAG", default=True, cast=bool)

# 是否调用 LLM 生成文档卡/章节卡（默认 True）。
# 设 false 时卡片退化为结构兜底（文档名 + 章节标题），不再调 LLM：
# 章节元数据（section_title/section_level/section_path）照常写入，
# 章节级指标完全可比，只有需要语义摘要的指标会偏低。
# 用途：只验证切分改动、或 LLM 不可用时快速建库。
KH_CONTEXTUAL_CARDS = config("KH_CONTEXTUAL_CARDS", default=True, cast=bool)

# 卡片生成失败后的重试次数（默认 2，即最多调用 3 次）。
# 超时/连接重置属可恢复错误，重试能让长尾请求补回来；
# 重试间隔为 2s、4s（线性退避）。设为 0 可退回"失败即放弃"。
KH_CARD_RETRIES = int(config("KH_CARD_RETRIES", default=2))

# 多查询检索：规划器把多实体/对比问题拆成 1~3 条子查询，分别检索后合并。
# 这些开关走 .env，不写 Settings 表，避免 44 键整体替换导致的 KeyError。
KH_MULTI_QUERY = config("KH_MULTI_QUERY", default=True, cast=bool)
KH_MAX_SUB_QUERIES = int(config("KH_MAX_SUB_QUERIES", default=3))
KH_MIN_DOCS_PER_SUBQUERY = int(config("KH_MIN_DOCS_PER_SUBQUERY", default=1))
KH_MAX_TOTAL_DOCS = int(config("KH_MAX_TOTAL_DOCS", default=12))

# 有据回答：证据块编号 + 引用程序校验；默认开，可用 .env 关闭。
KH_ANSWER_VERIFY = config("KH_ANSWER_VERIFY", default=True, cast=bool)

# 引用面板是否额外列出"本次发给模型的全部证据块"（默认开）。
# prepare_citations 靠句子匹配决定显示哪些证据，模型改写过句子就匹配不上，
# 该块会从面板消失、正文却仍挂 [E#]。这份清单不做文本匹配，按 evidence_map
# 原样列出并标注"已引用/未引用"。设 false 可退回只有匹配结果的面板。
KH_EVIDENCE_INDEX = config("KH_EVIDENCE_INDEX", default=True, cast=bool)

# 标题确定性加权（默认开）。
# 问题与 section_title/section_path 的 2-gram 覆盖率 ≥ 阈值的章节整体前置，
# 用来隔开"8.6 K12路线 / 8.7 本科路线"这类字面相近的相邻章节。
# 字面不重合时完全不干预，所以关掉就是原行为。
# 2026-11-02 实测（golden_local 28 条，top_k=10）：section_hit@5 0.667→1.000，
# mrr 0.605→0.633，keyword_recall 0.893→0.929，no_hit 0.250→0.071。
KH_TITLE_BOOST = config("KH_TITLE_BOOST", default=True, cast=bool)
KH_TITLE_BOOST_MIN = float(config("KH_TITLE_BOOST_MIN", default=0.5))

# 校验器默认走确定性 n-gram 覆盖率校验（不调 LLM，避免超时拖慢回答）。
# 结论句的字符 n-gram 有多大比例落在证据里才算"有原文依据"。
KH_VERIFY_USE_LLM = config("KH_VERIFY_USE_LLM", default=False, cast=bool)
KH_VERIFY_MIN_COVERAGE = float(config("KH_VERIFY_MIN_COVERAGE", default=0.6, cast=float))
KH_VERIFY_NGRAM = int(config("KH_VERIFY_NGRAM", default=2))
KH_VERIFY_MAX_EVIDENCE = int(config("KH_VERIFY_MAX_EVIDENCE", default=4000))

# 引用校验：跳过缺口声明这类元陈述（“资料中没有专门针对 X 的内容”）。
# 关掉则退回旧行为（把声明句也当结论校验，通过率会凭空变低）。
KH_VERIFY_SKIP_META = config("KH_VERIFY_SKIP_META", default=True, cast=bool)

# 证据块头是否带“｜章节：X”。它是覆盖判定的依据之一，但也会改变发给模型的
# prompt；关掉后（配合 KH_SLOT_CHECK/KH_ABSENCE_DECLARE 一起关）与 R12 字节级一致。
KH_EVIDENCE_SECTION_HEADER = config(
    "KH_EVIDENCE_SECTION_HEADER", default=True, cast=bool
)

# 章节扩展：命中章节后补全整节（需要重建索引生成 section 文档）。
KH_SECTION_EXPANSION = config("KH_SECTION_EXPANSION", default=True, cast=bool)
KH_MAX_SECTION_DOCS = int(config("KH_MAX_SECTION_DOCS", default=3))
KH_MAX_SECTION_CHARS = int(config("KH_MAX_SECTION_CHARS", default=6000))

# 节级定位（默认关，待 A/B 实测通过后再开）：在已检索到的文件内部，按「章节全文向量余弦
# + IDF 加权 2-gram」给每一节打分，只把最确定且与第二名有明显差距的一节整节前置补进证据。
# 不做文档级路由（跨文档选文件实测只有 0.688），且只加不删：分数不够就完全不干预。
# 关掉即回到 R14 行为（无需重建索引，建库只是多写了整节文档）。
# 阈值已按生产口径标定（eval/route_calibrate_margin.py，报告在 eval/reports/）：
# 分节用 contextual._sections()，打分与 SectionRouter 完全一致，余弦用 plain embed
# （fastembed 的 query_embed 未被模型覆写，内部就是 embed，无 query 前缀，
#  所以探针口径与生产一致，不存在量纲错位）。
# 生产口径 28 条 margin mean 0.174；MARGIN=0.06 是能同时兜住两条"选错节"题
# （q19 0.0015、q21 0.0525）的最小值，三条目标题（q26/q27/q28）仍有 2.8 倍余量。
KH_SECTION_ROUTE = config("KH_SECTION_ROUTE", default=False, cast=bool)
KH_SECTION_ROUTE_MIN = float(config("KH_SECTION_ROUTE_MIN", default=0.45))
KH_SECTION_ROUTE_MARGIN = float(config("KH_SECTION_ROUTE_MARGIN", default=0.06))
KH_SECTION_ROUTE_TOP = int(config("KH_SECTION_ROUTE_TOP", default=1))
KH_SECTION_ROUTE_DEBUG = config("KH_SECTION_ROUTE_DEBUG", default=False, cast=bool)

# 学科过滤：问题点名了某学科（语文/英语/数学…）时，检索结果里"章节标题明确属于
# 其它学科"的证据整条丢弃，从源头杜绝跨学科串料。问题没点名学科则不启用（不误伤
# 对比类/综合类问题）。开关走 .env，不写 Settings 表。
KH_DISCIPLINE_FILTER = config("KH_DISCIPLINE_FILTER", default=True, cast=bool)

# 要素覆盖判定：把问题拆成 slot（主体/属性/约束），逐条证据判断是否同时满足，
# 输出 full / partial / none 三态。解决"问细答粗"——问古诗词资源、语料里只有
# 语文资源时，证据看似相关、实际只覆盖一半，靠提示词治不了。
# 判定本身不调 LLM（只有槽位抽取调一次），失败一律回退原行为。
KH_SLOT_CHECK = config("KH_SLOT_CHECK", default=True, cast=bool)
# 槽位抽取的 LLM 调用开关；关掉则只用确定性抽取（砍功能词取名词片段）。
KH_SLOT_USE_LLM = config("KH_SLOT_USE_LLM", default=True, cast=bool)
KH_SLOT_MAX_SUBJECTS = int(config("KH_SLOT_MAX_SUBJECTS", default=3))
# 主体匹配阈值：字面 2-gram 覆盖率，使"古诗词"与原文"古诗文"能判为同一主体。
KH_SLOT_GRAM_MATCH = float(config("KH_SLOT_GRAM_MATCH", default=0.5, cast=float))
# 槽位抽取线程的等待上限（秒）。超时就不做判定（跳过而非补抽）——
# LLM 端点半开时，无上限的等待会把整条回答一起挂住。
KH_SLOT_TIMEOUT = float(config("KH_SLOT_TIMEOUT", default=6.0, cast=float))

# 缺口声明：判定为 partial 时，答案开头必须先说明"资料中没有专门针对 X 的内容"。
# 先在证据头部注入范围说明（让模型自己措辞），再程序兜底插入（保证一定出现）。
KH_ABSENCE_DECLARE = config("KH_ABSENCE_DECLARE", default=True, cast=bool)

# doc directory
KH_DOC_DIR = this_dir / "docs"

KH_MODE = "dev"
KH_SSO_ENABLED = config("KH_SSO_ENABLED", default=False, cast=bool)

KH_FEATURE_CHAT_SUGGESTION = config(
    "KH_FEATURE_CHAT_SUGGESTION", default=False, cast=bool
)
KH_FEATURE_USER_MANAGEMENT = config(
    "KH_FEATURE_USER_MANAGEMENT", default=True, cast=bool
)
KH_USER_CAN_SEE_PUBLIC = None
KH_FEATURE_USER_MANAGEMENT_ADMIN = str(
    config("KH_FEATURE_USER_MANAGEMENT_ADMIN", default="admin")
)
KH_FEATURE_USER_MANAGEMENT_PASSWORD = str(
    config("KH_FEATURE_USER_MANAGEMENT_PASSWORD", default="admin")
)
KH_ENABLE_ALEMBIC = False
KH_DATABASE = f"sqlite:///{KH_USER_DATA_DIR / 'sql.db'}"
KH_FILESTORAGE_PATH = str(KH_USER_DATA_DIR / "files")
KH_WEB_SEARCH_BACKEND = (
    "kotaemon.indices.retrievers.tavily_web_search.WebSearch"
    # "kotaemon.indices.retrievers.jina_web_search.WebSearch"
)

KH_DOCSTORE = {
    # "__type__": "kotaemon.storages.ElasticsearchDocumentStore",
    # "__type__": "kotaemon.storages.SimpleFileDocumentStore",
    "__type__": "kotaemon.storages.LanceDBDocumentStore",
    "path": str(KH_USER_DATA_DIR / "docstore"),
}
def _vectorstore_path() -> str:
    """Chroma 的落盘路径。

    Windows 坑（2026-10 实测）：chromadb 0.5.16 的 chroma-hnswlib 在**非 ASCII
    路径**下会静默失败——向量写进了 chroma.sqlite3，但段目录里只生成
    index_metadata.pickle，data_level0.bin / header.bin 等索引文件一个不写。
    下次进程启动加载时报 `RuntimeError: Cannot open header file`，检索永远
    返回 0 条（表现为"索引建了但问什么都说没找到"）。

    所以：数据目录路径含中文时，把向量库整体挪到同盘的 ASCII 目录。
    可用 KH_VECTORSTORE_PATH（.env）显式覆盖；Linux 服务器路径一般是 ASCII，
    走默认（ktem_app_data/user_data/vectorstore）不受影响。
    """
    project = config("KH_VECTORSTORE_PROJECT", default="qarobot").strip()
    if not project:
        project = "qarobot"
    override = config("KH_VECTORSTORE_PATH", default="").strip()
    if override:
        return override
    default = str(KH_USER_DATA_DIR / "vectorstore")
    if os.name == "nt" and not default.isascii():
        return str(Path(Path(default).anchor) / "ktem_vectorstore" / project)
    return default


def vectorstore_project() -> str:
    """本项目向量库归属标识（默认 qarobot，可用 KH_VECTORSTORE_PROJECT 覆盖）。

    作为 owner.json 归属校验与向量库子目录命名的唯一出处；build_index.py 的
    write_owner_marker / reset_vectorstore 复用它，避免两处默认值背离。
    """
    return config("KH_VECTORSTORE_PROJECT", default="qarobot").strip() or "qarobot"


KH_VECTORSTORE = {
    # "__type__": "kotaemon.storages.LanceDBVectorStore",
    "__type__": "kotaemon.storages.ChromaVectorStore",
    # "__type__": "kotaemon.storages.MilvusVectorStore",
    # "__type__": "kotaemon.storages.QdrantVectorStore",
    "path": _vectorstore_path(),
}
KH_LLMS = {}
KH_EMBEDDINGS = {}
KH_RERANKINGS = {}

# populate options from config
if config("AZURE_OPENAI_API_KEY", default="") and config(
    "AZURE_OPENAI_ENDPOINT", default=""
):
    if config("AZURE_OPENAI_CHAT_DEPLOYMENT", default=""):
        KH_LLMS["azure"] = {
            "spec": {
                "__type__": "kotaemon.llms.AzureChatOpenAI",
                "temperature": 0,
                "azure_endpoint": config("AZURE_OPENAI_ENDPOINT", default=""),
                "api_key": config("AZURE_OPENAI_API_KEY", default=""),
                "api_version": config("OPENAI_API_VERSION", default="")
                or "2024-02-15-preview",
                "azure_deployment": config("AZURE_OPENAI_CHAT_DEPLOYMENT", default=""),
                "timeout": 20,
            },
            "default": False,
        }
    if config("AZURE_OPENAI_EMBEDDINGS_DEPLOYMENT", default=""):
        KH_EMBEDDINGS["azure"] = {
            "spec": {
                "__type__": "kotaemon.embeddings.AzureOpenAIEmbeddings",
                "azure_endpoint": config("AZURE_OPENAI_ENDPOINT", default=""),
                "api_key": config("AZURE_OPENAI_API_KEY", default=""),
                "api_version": config("OPENAI_API_VERSION", default="")
                or "2024-02-15-preview",
                "azure_deployment": config(
                    "AZURE_OPENAI_EMBEDDINGS_DEPLOYMENT", default=""
                ),
                "timeout": 10,
            },
            "default": False,
        }

OPENAI_DEFAULT = "<YOUR_OPENAI_KEY>"
OPENAI_API_KEY = config("OPENAI_API_KEY", default=OPENAI_DEFAULT)
GOOGLE_API_KEY = config("GOOGLE_API_KEY", default="your-key")
IS_OPENAI_DEFAULT = len(OPENAI_API_KEY) > 0 and OPENAI_API_KEY != OPENAI_DEFAULT

if OPENAI_API_KEY:
    KH_LLMS["openai"] = {
        "spec": {
            "__type__": "kotaemon.llms.ChatOpenAI",
            "temperature": 0,
            "base_url": config("OPENAI_API_BASE", default="")
            or "https://api.openai.com/v1",
            "api_key": OPENAI_API_KEY,
            "model": config("OPENAI_CHAT_MODEL", default="gpt-4o-mini"),
            # 超时按供应商的实际长尾定，不要写死 20s。
            # 智谱 glm-4-flash 通常 2~3s，20s 够；Agnes 3.0 Flash 实测有
            # 35~50s 的长尾，20s 会让建库出现大批 "Connection error"/
            # "Request timed out"，看起来像 key 或代理有问题，其实是超时。
            "timeout": int(config("OPENAI_TIMEOUT", default=120)),
        },
        "default": IS_OPENAI_DEFAULT,
    }
    KH_EMBEDDINGS["openai"] = {
        "spec": {
            "__type__": "kotaemon.embeddings.OpenAIEmbeddings",
            "base_url": config("OPENAI_API_BASE", default="https://api.openai.com/v1"),
            "api_key": OPENAI_API_KEY,
            "model": config(
                "OPENAI_EMBEDDINGS_MODEL", default="text-embedding-3-large"
            ),
            "timeout": 10,
            "context_length": 8191,
        },
        "default": IS_OPENAI_DEFAULT,
    }

VOYAGE_API_KEY = config("VOYAGE_API_KEY", default="")
if VOYAGE_API_KEY:
    KH_EMBEDDINGS["voyageai"] = {
        "spec": {
            "__type__": "kotaemon.embeddings.VoyageAIEmbeddings",
            "api_key": VOYAGE_API_KEY,
            "model": config("VOYAGE_EMBEDDINGS_MODEL", default="voyage-3-large"),
        },
        "default": False,
    }
    KH_RERANKINGS["voyageai"] = {
        "spec": {
            "__type__": "kotaemon.rerankings.VoyageAIReranking",
            "model_name": "rerank-2",
            "api_key": VOYAGE_API_KEY,
        },
        "default": False,
    }

if config("LOCAL_MODEL", default=""):
    KH_LLMS["ollama"] = {
        "spec": {
            "__type__": "kotaemon.llms.ChatOpenAI",
            "base_url": KH_OLLAMA_URL,
            "model": config("LOCAL_MODEL", default="qwen2.5:7b"),
            "api_key": "ollama",
        },
        "default": False,
    }
    KH_LLMS["ollama-long-context"] = {
        "spec": {
            "__type__": "kotaemon.llms.LCOllamaChat",
            "base_url": KH_OLLAMA_URL.replace("v1/", ""),
            "model": config("LOCAL_MODEL", default="qwen2.5:7b"),
            "num_ctx": 8192,
        },
        "default": False,
    }

    KH_EMBEDDINGS["ollama"] = {
        "spec": {
            "__type__": "kotaemon.embeddings.OpenAIEmbeddings",
            "base_url": KH_OLLAMA_URL,
            "model": config("LOCAL_MODEL_EMBEDDINGS", default="nomic-embed-text"),
            "api_key": "ollama",
        },
        "default": False,
    }
    KH_EMBEDDINGS["fast_embed"] = {
        "spec": {
            "__type__": "kotaemon.embeddings.FastEmbedEmbeddings",
            "model_name": "BAAI/bge-base-en-v1.5",
        },
        "default": False,
    }

# additional LLM configurations
KH_LLMS["claude"] = {
    "spec": {
        "__type__": "kotaemon.llms.chats.LCAnthropicChat",
        "model_name": "claude-3-5-sonnet-20240620",
        "api_key": "your-key",
    },
    "default": False,
}
KH_LLMS["google"] = {
    "spec": {
        "__type__": "kotaemon.llms.chats.LCGeminiChat",
        "model_name": "gemini-1.5-flash",
        "api_key": GOOGLE_API_KEY,
    },
    "default": not IS_OPENAI_DEFAULT,
}
KH_LLMS["groq"] = {
    "spec": {
        "__type__": "kotaemon.llms.ChatOpenAI",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.1-8b-instant",
        "api_key": "your-key",
    },
    "default": False,
}
KH_LLMS["cohere"] = {
    "spec": {
        "__type__": "kotaemon.llms.chats.LCCohereChat",
        "model_name": "command-r-plus-08-2024",
        "api_key": config("COHERE_API_KEY", default="your-key"),
    },
    "default": False,
}
KH_LLMS["mistral"] = {
    "spec": {
        "__type__": "kotaemon.llms.ChatOpenAI",
        "base_url": "https://api.mistral.ai/v1",
        "model": "ministral-8b-latest",
        "api_key": config("MISTRAL_API_KEY", default="your-key"),
    },
    "default": False,
}

# additional embeddings configurations
KH_EMBEDDINGS["cohere"] = {
    "spec": {
        "__type__": "kotaemon.embeddings.LCCohereEmbeddings",
        "model": "embed-multilingual-v3.0",
        "cohere_api_key": config("COHERE_API_KEY", default="your-key"),
        "user_agent": "default",
    },
    "default": False,
}
KH_EMBEDDINGS["google"] = {
    "spec": {
        "__type__": "kotaemon.embeddings.LCGoogleEmbeddings",
        "model": "models/text-embedding-004",
        "google_api_key": GOOGLE_API_KEY,
    },
    "default": not IS_OPENAI_DEFAULT,
}
KH_EMBEDDINGS["mistral"] = {
    "spec": {
        "__type__": "kotaemon.embeddings.LCMistralEmbeddings",
        "model": "mistral-embed",
        "api_key": config("MISTRAL_API_KEY", default="your-key"),
    },
    "default": False,
}
# KH_EMBEDDINGS["huggingface"] = {
#     "spec": {
#         "__type__": "kotaemon.embeddings.LCHuggingFaceEmbeddings",
#         "model_name": "sentence-transformers/all-mpnet-base-v2",
#     },
#     "default": False,
# }

# default reranking models
KH_RERANKINGS["cohere"] = {
    "spec": {
        "__type__": "kotaemon.rerankings.CohereReranking",
        "model_name": "rerank-v4.0-fast",
        "cohere_api_key": config("COHERE_API_KEY", default=""),
    },
    "default": True,
}

# Local cross-encoder reranker (ONNX via fastembed, no torch / no API key).
# Model is cached under ktem_app_data/huggingface, same place as the embedding.
# Not the default: the retriever falls back to "cohere" unless an index pins
# `reranking` in its config or this one is explicitly marked default.
KH_RERANKINGS["bge-reranker-base"] = {
    "spec": {
        "__type__": "kotaemon.rerankings.FastEmbedReranking",
        "model_name": "BAAI/bge-reranker-base",
        "cache_dir": str(KH_APP_DATA_DIR / "huggingface"),
        # 模型已预下载；local_files_only 保证每次启动都读缓存，不去联网
        # （本机代理 127.0.0.1:7897 常常不在，联网会重试到失败）。
        "local_files_only": True,
    },
    "default": False,
}

KH_REASONINGS = [
    "ktem.reasoning.simple.FullQAPipeline",
    "ktem.reasoning.simple.FullDecomposeQAPipeline",
    "ktem.reasoning.react.ReactAgentPipeline",
    "ktem.reasoning.rewoo.RewooAgentPipeline",
]
KH_REASONINGS_USE_MULTIMODAL = config("USE_MULTIMODAL", default=False, cast=bool)
KH_VLM_ENDPOINT = "{0}/openai/deployments/{1}/chat/completions?api-version={2}".format(
    config("AZURE_OPENAI_ENDPOINT", default=""),
    config("OPENAI_VISION_DEPLOYMENT_NAME", default="gpt-4o"),
    config("OPENAI_API_VERSION", default=""),
)


SETTINGS_APP: dict[str, dict] = {}


SETTINGS_REASONING = {
    "use": {
        "name": "Reasoning options",
        "value": None,
        "choices": [],
        "component": "radio",
    },
    "lang": {
        "name": "Language",
        # 默认回答语言。上游是 "en"，本项目语料是中文，改成 "zh"。
        # 聊天页右上角那个下拉框读的就是这个 value，并且它会在提交时
        # 覆盖 Settings 表里的 reasoning.lang（见 pages/chat/__init__.py:1244），
        # 所以只能改这里，写进数据库没用。
        "value": "zh",
        "choices": [(lang, code) for code, lang in SUPPORTED_LANGUAGE_MAP.items()],
        "component": "dropdown",
    },
    "max_context_length": {
        "name": "Max context length (LLM)",
        "value": 32000,
        "component": "number",
    },
}

USE_GLOBAL_GRAPHRAG = config("USE_GLOBAL_GRAPHRAG", default=True, cast=bool)
USE_NANO_GRAPHRAG = config("USE_NANO_GRAPHRAG", default=False, cast=bool)
USE_LIGHTRAG = config("USE_LIGHTRAG", default=False, cast=bool)
USE_MS_GRAPHRAG = config("USE_MS_GRAPHRAG", default=False, cast=bool)

GRAPHRAG_INDEX_TYPES = []

if USE_MS_GRAPHRAG:
    GRAPHRAG_INDEX_TYPES.append("ktem.index.file.graph.GraphRAGIndex")
if USE_NANO_GRAPHRAG:
    GRAPHRAG_INDEX_TYPES.append("ktem.index.file.graph.NanoGraphRAGIndex")
if USE_LIGHTRAG:
    GRAPHRAG_INDEX_TYPES.append("ktem.index.file.graph.LightRAGIndex")

KH_INDEX_TYPES = [
    "ktem.index.file.FileIndex",
    *GRAPHRAG_INDEX_TYPES,
]

GRAPHRAG_INDICES = [
    {
        "name": graph_type.split(".")[-1].replace("Index", "")
        + " Collection",  # get last name
        "config": {
            "supported_file_types": (
                ".png, .jpeg, .jpg, .tiff, .tif, .pdf, .xls, .xlsx, .doc, .docx, "
                ".pptx, .csv, .html, .mhtml, .txt, .md, .zip"
            ),
            "private": True,
        },
        "index_type": graph_type,
    }
    for graph_type in GRAPHRAG_INDEX_TYPES
]

KH_INDICES = [
    {
        "name": "File Collection",
        "config": {
            "supported_file_types": (
                ".png, .jpeg, .jpg, .tiff, .tif, .pdf, .xls, .xlsx, .doc, .docx, "
                ".pptx, .csv, .html, .mhtml, .txt, .md, .zip"
            ),
            "private": True,
        },
        "index_type": "ktem.index.file.FileIndex",
    },
    *GRAPHRAG_INDICES,
]
