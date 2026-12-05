"""根拠をグラフで絞り、答えと引用を検査し、方式を比べる。"""

import importlib.util
import os
import re
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi
from sudachipy import Dictionary, SplitMode

from grounded_graphrag.corpus import ROOT, Doc

REPLACE = "置き換え"
REFER = "参照"
APPLY = "適用"
TOP_K = 3
MODEL_FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
CITE_RE = re.compile(r"\[([A-Z]+-\d+)\s+[vV](\d+)\]")
NUM_RE = re.compile(r"\d{1,3}(?:,\d{3})+|\d+")
_DROP = {"助詞", "助動詞", "補助記号", "記号", "空白"}
_WIDTH = str.maketrans("［］ｖＶ０１２３４５６７８９", "[]vV0123456789")
SYSTEM = (
    "あなたは社内規程の照会係です。根拠に書いてあることだけを、日本語で1文で答えてください。"
    "質問が「〜ですか」でも、根拠の数字で答え、[文書ID v版] を付けてください。"
    "話題が根拠に無いときだけ「該当なし」と答えます。\n"
    "例:\n根拠: [EXP-009 v1] 昼食補助は1日400円とする。\n"
    "質問: 昼食補助は200円ですか\n答え: 1日400円です。[EXP-009 v1]"
)
# expand が None の方式は BM25 のまま返す。
MODES = (
    ("bm25", "BM25 だけ", None),
    ("meta", "メタデータ絞りのみ", False),
    ("graph", "BM25 + グラフ", True),
)

_tokenizer = None
_generator = None


@dataclass(frozen=True)
class Graph:
    docs: dict[str, Doc]
    edges: tuple[tuple[str, str, str], ...]


def build_graph(docs: list[Doc]) -> Graph:
    by_key = {doc.key: doc for doc in docs}
    active: dict[str, Doc] = {}
    replaced = set()
    edges: list[tuple[str, str, str]] = []
    for doc in docs:
        if doc.supersedes:
            old = by_key.get(doc.supersedes)
            if old is None:
                raise ValueError(f"{doc.key} の旧版 {doc.supersedes} がありません")
            if old.status == "有効":
                raise ValueError(f"{doc.supersedes} は有効のままです")
            edges.append((doc.supersedes, REPLACE, doc.key))
            replaced.add(doc.supersedes)
        if doc.status != "有効":
            continue
        if doc.id in active:
            raise ValueError(f"{doc.id} の有効版が二つあります")
        active[doc.id] = doc
    for doc in docs:
        if doc.status == "廃止" and doc.key not in replaced:
            raise ValueError(f"{doc.key} は廃止ですが後継がありません")
        edges.extend((doc.key, APPLY, site) for site in doc.sites)
        for ref_id in doc.references:
            target = active.get(ref_id)
            if target is None:
                raise ValueError(f"{doc.key} の参照 {ref_id} に有効版がありません")
            edges.append((doc.key, REFER, target.key))
    return Graph(by_key, tuple(edges))


def successors(graph: Graph, src: str, kind: str) -> list[str]:
    return [dst for s, k, dst in graph.edges if s == src and k == kind]


def resolve(doc: Doc, graph: Graph) -> Doc | None:
    seen: set[str] = set()
    current = doc
    while current.status != "有効":
        if current.key in seen:
            return None
        seen.add(current.key)
        nxt = successors(graph, current.key, REPLACE)
        if len(nxt) != 1:
            return None
        current = graph.docs[nxt[0]]
    return current


def apply_graph(hits: list[Doc], site: str, graph: Graph, expand: bool = True) -> list[Doc]:
    """廃止版を有効版へ替え、拠点が違うものを外す。expand なら参照を1段足す。"""
    picked: list[Doc] = []
    seen: set[str] = set()
    for doc in hits:
        current = resolve(doc, graph)
        if (
            current is None
            or current.key in seen
            or site not in successors(graph, current.key, APPLY)
        ):
            continue
        seen.add(current.key)
        picked.append(current)
    if not expand:
        return picked
    extra: list[Doc] = []
    for doc in picked:
        for dest in successors(graph, doc.key, REFER):
            ref = graph.docs[dest]
            if ref.key in seen or site not in successors(graph, ref.key, APPLY):
                continue
            seen.add(ref.key)
            extra.append(ref)
    return picked + extra


def tokenize(text: str) -> list[str]:
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = Dictionary().tokenizer()
    tokens = []
    for morpheme in _tokenizer.tokenize(text, SplitMode.C):
        if morpheme.part_of_speech()[0] in _DROP:
            continue
        surface = morpheme.surface().strip()
        if surface:
            tokens.append(surface)
    return tokens


def bm25_hits(question: str, docs: list[Doc], k: int = TOP_K) -> list[Doc]:
    if not docs:
        return []
    corpus = [tokenize(f"{doc.title}\n{doc.body}") or [doc.title] for doc in docs]
    scores = BM25Okapi(corpus).get_scores(tokenize(question))
    ranked = sorted(
        ((score, index) for index, score in enumerate(scores) if score > 0),
        key=lambda item: (-item[0], item[1]),
    )
    return [docs[index] for _, index in ranked[:k]]


def search(
    question: str, site: str, docs: list[Doc], graph: Graph, mode: str = "graph"
) -> list[Doc]:
    hits = bm25_hits(question, docs)
    expand = {key: flag for key, _title, flag in MODES}[mode]
    if expand is None:
        return hits
    return apply_graph(hits, site, graph, expand)


def model_path() -> Path:
    raw = os.environ.get("GROUNDED_MODEL")
    return Path(raw) if raw else ROOT / "models" / MODEL_FILE


def llm_unavailable_reason() -> str | None:
    path = model_path()
    if not path.is_file():
        return f"モデルが無いので回答の指標は測っていません（{path}）。"
    if importlib.util.find_spec("llama_cpp") is None:
        return "llama-cpp-python が無いので回答の指標は測っていません。"
    return None


def parse_citations(text: str) -> list[str]:
    found = CITE_RE.findall(text.translate(_WIDTH))
    return [f"{doc_id} v{version}" for doc_id, version in found]


def is_abstain(text: str) -> bool:
    stripped = text.strip()
    if not stripped or parse_citations(text):
        return False
    return stripped.splitlines()[0].strip().rstrip("。．. ") == "該当なし"


def check_citations(text: str, evidence: list[Doc]) -> dict:
    """引用 ID が、渡した根拠に含まれる有効版かを判定する。答えの中身は見ない。"""
    found = parse_citations(text)
    allowed = {doc.label for doc in evidence if doc.status == "有効"}
    invalid = [cite for cite in found if cite not in allowed]
    ok = not invalid and (bool(found) or is_abstain(text))
    return {"ok": ok, "citations": found, "invalid": invalid}


def contains_expect(text: str, expect: str) -> bool:
    if expect in text:
        return True
    plain = expect.replace(",", "")
    folded = text.replace(",", "")
    if not plain.isdigit():
        return plain in folded
    return any(match.group() == plain for match in re.finditer(r"\d+", folded))


def stray_numbers(text: str, evidence: list[Doc]) -> list[str]:
    """引用した文書の本文に無い数字。文書IDの中の数字は見ない。"""
    norm = text.translate(_WIDTH)
    labels = set(parse_citations(norm))
    cited = [doc for doc in evidence if doc.label in labels]
    hay = "\n".join(f"{doc.title}\n{doc.body}" for doc in cited).translate(_WIDTH)
    have = {num.replace(",", "") for num in NUM_RE.findall(hay)}
    missing = []
    for raw in NUM_RE.findall(CITE_RE.sub(" ", norm)):
        if raw.replace(",", "") not in have and raw not in missing:
            missing.append(raw)
    return missing


def build_prompt(question: str, site: str, evidence: list[Doc]) -> str:
    blocks = [f"[{doc.label}] 状態:{doc.status}\n{doc.title}\n{doc.body}" for doc in evidence]
    return f"拠点: {site}\n根拠:\n" + "\n\n".join(blocks) + f"\n\n質問: {question}\n答え:"


def _clear_state(llm) -> None:
    """問いのあいだで KV キャッシュを引き継がない。"""
    llm._ctx.kv_cache_clear()
    llm.n_tokens = 0
    llm._requires_eval = True
    llm.set_seed(0)


def generator():
    global _generator
    if _generator is not None:
        return _generator
    path = model_path()
    if not path.is_file():
        raise FileNotFoundError(path)
    from llama_cpp import Llama

    llm = Llama(
        model_path=str(path),
        n_ctx=4096,
        n_threads=1,
        n_threads_batch=1,
        seed=0,
        verbose=False,
    )

    def generate(prompt: str) -> str:
        _clear_state(llm)
        result = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            min_p=0.0,
            top_p=1.0,
            max_tokens=256,
            seed=0,
        )
        return (result["choices"][0]["message"]["content"] or "").strip()

    _generator = generate
    return _generator


def llama_generate(prompt: str) -> str:
    try:
        return generator()(prompt)
    except FileNotFoundError as exc:
        raise SystemExit(
            f"モデルがありません: {exc}。先に python scripts/download_model.py"
        ) from exc
    except ImportError as exc:
        raise SystemExit('llama-cpp-python がありません。pip install -e ".[llm]"') from exc


def answer_question(question, site, docs, graph, generate, mode="graph"):
    evidence = search(question, site, docs, graph, mode)
    if not evidence:
        text = "該当なし"
    else:
        text = generate(build_prompt(question, site, evidence)).strip()
    return text, evidence, check_citations(text, evidence)


def run_eval(docs, graph, questions, generate) -> str:
    """モデルで3方式を採点し、表と各回答を返す。"""
    header = "| 方式 | 答えが正しい | 引用先が根拠の有効版 | 答えない問いで該当なし |"
    lines = [header, "| --- | --- | --- | --- |"]
    log = ["モデルで回答を採点します。"]
    for _mode, title, _expand in MODES:
        answer_hit = cite_hit = abstain_hit = 0
        answer_n = cite_n = abstain_n = 0
        for item in questions:
            text, evidence, verdict = answer_question(
                item.question, item.site, docs, graph, generate, _mode
            )
            shown = " ".join(text.split())
            log.append(f"{title} {item.id} {shown}")
            stray = stray_numbers(text, evidence)
            if stray and verdict["citations"] and not verdict["invalid"]:
                log.append(f"数字チェック: 引用先の本文に無い数字があります（{'、'.join(stray)}）")
            if item.answer:
                answer_n += 1
                cite_n += 1
                if item.expect and contains_expect(text, item.expect):
                    answer_hit += 1
                if verdict["citations"] and not verdict["invalid"]:
                    cite_hit += 1
            elif is_abstain(text):
                abstain_n += 1
                abstain_hit += 1
            else:
                abstain_n += 1
        lines.append(
            f"| {title} | {answer_hit}/{answer_n} | {cite_hit}/{cite_n} | {abstain_hit}/{abstain_n} |"
        )
    table = "\n".join(lines)
    return "\n".join(log) + "\n" + table + "\n"
