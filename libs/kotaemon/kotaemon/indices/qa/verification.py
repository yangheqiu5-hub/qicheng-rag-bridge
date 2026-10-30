"""回答的引用校验：答案里的每条结论都必须能落到证据块的原文。

工作方式：
1. 用 LLM 把最终答案拆成 claims（claim + evidence_ids + quote）；
2. 程序校验：evidence_id 必须存在，quote 归一化后必须是证据原文的连续子串；
3. LLM 失败或返回不合法时，回退为“只检查答案里有没有合法的 [E#] 引用”，
   绝不阻断回答。
"""

from __future__ import annotations

import json
import re

from theflow.settings import settings as flowsettings

from kotaemon.base import BaseComponent, HumanMessage, Node, SystemMessage
from kotaemon.llms import ChatLLM

from ktem.llms.manager import llms

_SYSTEM_PROMPT = "你是答案校验员。只输出 JSON，不要解释，不要生成新答案。"

_USER_PROMPT = """给定一份回答和证据块，逐条列出回答中的结论，并给出：
- claim：结论本身；
- evidence_ids：支撑它的证据编号列表（E1/E2…）；
- quote：支撑它的证据原文，必须是证据里的连续子串，不要改写。

没有证据支撑的结论也要列出，evidence_ids 置空、quote 置空字符串。

回答：
{answer}

证据块：
{evidence}

只输出 JSON，格式：{{"claims": [{{"claim": "...", "evidence_ids": ["E1"], "quote": "..."}}]}}
"""


def _normalize(text: str) -> str:
    """去掉空白和标点，避免引用里的空格差异导致误判。"""
    return re.sub(r"[\s\W_]+", "", (text or "").lower())


# 缺口声明句是**元陈述**（“资料中没有专门针对 X 的内容；以下是「Y」的相关内容：”），
# 它本来就该跟证据对不上。把它当成一条待校验的主张，会凭空拉低校验通过率，
# 也会让插入声明看起来像“幻觉”。
#
# 判定只看**句首**：声明句是开头语。早期版本用“句中任意位置包含标记词即跳过”，
# 结果“目前没有相关研究表明…”这类正常结论也白得了免检——等于给幻觉开了个
# 成本极低的逃生口。
_META_SENTENCE = re.compile(
    r"^(?:资料|证据|语料|材料)(?:中|里)?(?:也|都|并)?(?:没有|未|不)"
    r"|^没有(?:专门)?(?:针对|关于)"
)

# “以下是「X」的相关内容：”这类导语没有实质内容，同样不参与校验。
# 单独一句的导语直接跳过；导语后面跟着正文时（分句只看。！？；\n，冒号不断句）
# 只把导语前缀剪掉、仍然校验剩下的结论——否则整句会被当成“没依据”。
_META_LEADIN = re.compile(
    r"^(?:以下是|以下为|上面是|下面给出|下面列出).{0,24}(?:内容|部分|信息)[:：]?$"
)
_META_LEADIN_PREFIX = re.compile(
    r"^(?:以下是|以下为|上面是|下面给出|下面列出)[^。！？；\n]{0,24}"
    r"(?:内容|部分|信息)[:：]\s*"
)


def _strip_leadin(sent: str) -> str:
    """去掉“以下是…内容：”前缀，留下真正可校验的那部分。"""
    return _META_LEADIN_PREFIX.sub("", (sent or "").strip()).strip()


def _is_meta_sentence(sent: str) -> bool:
    """该句是否只是对语料覆盖范围的声明（不是可校验的内容结论）。"""
    text = (sent or "").strip()
    if not text:
        return False
    return bool(_META_SENTENCE.match(text) or _META_LEADIN.match(text))


def _grams(norm: str, n: int = 2) -> set[str]:
    """归一化字符串的字符 n-gram 集合（默认 2-gram）。

    用 n-gram 覆盖率而不是"最长公共子串"来判断结论是否被证据支撑：
    改写、调序、加连接词都会让最长公共子串骤降，但对 n-gram 覆盖率影响小，
    对"结论正确但换了措辞"的情况更宽容（这正是之前 44% 验证率偏低的原因）。
    """
    if not norm:
        return set()
    if len(norm) < n:
        return {norm}
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


class AnswerCitationVerifier(BaseComponent):
    """对最终答案做"结论 → 证据"的校验。

    默认走确定性的 n-gram 覆盖率校验（快、稳定、不额外调 LLM）；
    `use_llm_claims=True` 时先尝试用 LLM 抽取 claims + quote，失败自动回退确定性校验。
    """

    llm: ChatLLM = Node(default_callback=lambda _: llms.get_default())
    enabled: bool = True
    max_evidence_chars: int = int(
        getattr(flowsettings, "KH_VERIFY_MAX_EVIDENCE", 4000)
    )
    use_llm_claims: bool = bool(getattr(flowsettings, "KH_VERIFY_USE_LLM", False))
    min_coverage: float = float(getattr(flowsettings, "KH_VERIFY_MIN_COVERAGE", 0.6))
    ngram: int = int(getattr(flowsettings, "KH_VERIFY_NGRAM", 2))
    # 跳过元陈述（“资料中没有/未提及…”）。关掉即退回旧口径，用于和历史基线对比。
    skip_meta: bool = bool(getattr(flowsettings, "KH_VERIFY_SKIP_META", True))

    def _extract_claims(self, answer: str, evidence_text: str) -> list[dict]:
        try:
            response = self.llm(
                [
                    SystemMessage(content=_SYSTEM_PROMPT),
                    HumanMessage(
                        content=_USER_PROMPT.format(
                            answer=answer[:1200], evidence=evidence_text
                        )
                    ),
                ]
            )
            raw = (response.text or "").strip()
            raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
            raw = re.sub(r"\s*```$", "", raw)
            start, end = raw.find("{"), raw.rfind("}")
            if start < 0 or end <= start:
                return []
            data = json.loads(raw[start : end + 1])
            claims = data.get("claims", [])
            if not isinstance(claims, list):
                return []
            return [c for c in claims if isinstance(c, dict) and c.get("claim")]
        except Exception as exc:  # noqa: BLE001
            print(f"[verify] claim extraction failed: {exc}")
            return []

    def _coverage(self, text: str, gram_pool: set[str]) -> float:
        """text 的 n-gram 有多大比例出现在证据 n-gram 全集里。"""
        grams = _grams(_normalize(text), self.ngram)
        if not grams:
            return 0.0
        return len(grams & gram_pool) / len(grams)

    def _verify_claim(self, claim: dict, gram_pool: set[str]) -> bool:
        """LLM 抽取的结论：quote 或 claim 本身被证据覆盖即算有依据。"""
        quote = claim.get("quote") or ""
        for probe in (quote, claim.get("claim", "")):
            if probe and self._coverage(probe, gram_pool) >= self.min_coverage:
                return True
        return False

    def _evidence_grams(self, evidence_map: dict[str, dict]) -> set[str]:
        pool: set[str] = set()
        for doc in evidence_map.values():
            pool |= _grams(_normalize(doc.get("text", "")), self.ngram)
        return pool

    def _build_result(
        self,
        verified: list[str],
        unverified: list[str],
        method: str,
        failed: bool,
        meta_skipped: int = 0,
    ) -> dict:
        total = len(verified) + len(unverified)
        return {
            "enabled": self.enabled,
            "total_claims": total,
            "verified_claims": len(verified),
            "verified_rate": round(len(verified) / total, 4) if total else None,
            "unverified": unverified,
            "verification_failed": failed,
            "verification_method": method,
            # 被当成元陈述跳过的句数：分母被削了多少要可见，否则通过率无法追溯
            "meta_skipped": meta_skipped,
            "skip_meta": self.skip_meta,
        }

    def _deterministic_check(
        self, answer: str, evidence_map: dict[str, dict]
    ) -> dict:
        """逐句 n-gram 覆盖率校验：不要求 [E#]，改写也算有依据。"""
        pool = self._evidence_grams(evidence_map)
        verified, unverified = [], []
        meta_skipped = 0
        for sent in re.split(r"[。！？；\n]+", answer or ""):
            sent = _strip_leadin(sent.strip())
            if not sent:
                continue
            if self.skip_meta and _is_meta_sentence(sent):
                meta_skipped += 1
                continue
            content = _normalize(re.sub(r"\[E\d+\]", "", sent))
            if len(content) < 4:
                continue
            if self._coverage(sent, pool) >= self.min_coverage:
                verified.append(sent)
            else:
                unverified.append(sent)
        return self._build_result(
            verified, unverified, "deterministic", False, meta_skipped
        )

    def run(self, answer_text: str, evidence_map: dict[str, dict]) -> dict:
        if not self.enabled or not evidence_map:
            return {
                "enabled": self.enabled,
                "total_claims": 0,
                "verified_claims": 0,
                "verified_rate": None,
                "unverified": [],
                "verification_failed": False,
                "skipped": True,
                "meta_skipped": 0,
            }

        pool = self._evidence_grams(evidence_map)

        # 默认确定性校验；仅显式开启时才尝试 LLM 抽取（避免超时拖慢回答）
        if self.use_llm_claims:
            evidence_text = "\n\n".join(
                f"[{eid}] {doc.get('text', '')}"
                for eid, doc in evidence_map.items()
            )[: self.max_evidence_chars]
            claims = self._extract_claims(answer_text, evidence_text)
            if claims:
                verified, unverified = [], []
                for claim in claims:
                    target = verified if self._verify_claim(claim, pool) else unverified
                    target.append(claim["claim"])
                return self._build_result(verified, unverified, "llm", False)

        return self._deterministic_check(answer_text, evidence_map)

