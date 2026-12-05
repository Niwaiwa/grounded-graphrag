"""根拠をグラフで絞り、引用を検査し、BM25 だけと比べる。"""

import importlib.util
import os
import re
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi
from sudachipy import Dictionary, SplitMode

from grounded_graphrag.corpus import ROOT, Doc, Question

REPLACE = "置き換え"
REFER = "参照"
APPLY = "適用"
TOP_K = 3
MODEL_FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
CITE_RE = re.compile(r"\[([A-Z]+-\d+)\s+[vV](\d+)\]")
_DROP = {"助詞", "助動詞", "補助記号", "記号", "空白"}
_WIDTH = str.maketrans("［］ｖＶ０１２３４５６７８９", "[]vV0123456789")
SYSTEM = (
    "あなたは社内規程の照会係です。根拠に書いてあることだけを、日本語で1文で答えてください。"
    "質問が「〜ですか」でも、根拠の数字で答え、[文書ID v版] を付けてください。"
    "話題が根拠に無いときだけ「該当なし」と答えます。\n"
    "例:\n根拠: [EXP-009 v1] 昼食補助は1日400円とする。\n"
    "質問: 昼食補助は200円ですか\n答え: 1日400円です。[EXP-009 v1]"
)
MODES = (("bm25", "BM25 だけ"), ("graph", "BM25 + グラフ"))

_tokenizer = None
_generator = None


@dataclass(frozen=True)
class Graph:
    docs: dict[str, Doc]
    edges: tuple[tuple[str, str, str], ...]


def build_graph(docs: list[Doc]) -> Graph:
    by_key = {doc.key: doc for doc in docs}
    active: dict[str, Doc] = {}
    for doc in docs:
        if doc.status == "有効" and (doc.id not in active or doc.version > active[doc.id].version):
            active[doc.id] = doc
    edges: list[tuple[str, str, str]] = []
    for doc in docs:
        edges.extend((doc.key, APPLY, site) for site in doc.sites)
        if doc.supersedes:
            if doc.supersedes not in by_key:
                raise ValueError(f"{doc.key} の旧版 {doc.supersedes} がありません")
            edges.append((doc.supersedes, REPLACE, doc.key))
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


def apply_graph(hits: list[Doc], site: str, graph: Graph) -> list[Doc]:
    """廃止版を有効版へ替え、拠点が違うものを外し、参照を1段だけ足す。"""
    picked: list[Doc] = []
    seen: set[str] = set()
    for doc in hits:
        current = resolve(doc, graph)
        if current is None or current.key in seen:
            continue
        if site not in successors(graph, current.key, APPLY):
            continue
        seen.add(current.key)
        picked.append(current)
    expanded = list(picked)
    for doc in picked:
        for dest in successors(graph, doc.key, REFER):
            ref = graph.docs[dest]
            if ref.key in seen or ref.status != "有効":
                continue
            if site not in successors(graph, ref.key, APPLY):
                continue
            seen.add(ref.key)
            expanded.append(ref)
    return expanded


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
    question: str,
    site: str,
    docs: list[Doc],
    graph: Graph,
    mode: str = "graph",
) -> list[Doc]:
    hits = bm25_hits(question, docs)
    if mode == "bm25":
        return hits
    if mode == "graph":
        return apply_graph(hits, site, graph)
    raise ValueError(f"未知の方式です: {mode}")


def model_path() -> Path:
    raw = os.environ.get("GROUNDED_MODEL")
    return Path(raw) if raw else ROOT / "models" / MODEL_FILE


def llm_unavailable_reason() -> str | None:
    path = model_path()
    if not path.is_file():
        return f"モデルが無いので回答の指標は測っていません（{path}）。検索の数字だけ出しています。"
    if importlib.util.find_spec("llama_cpp") is None:
        return "llama-cpp-python が無いので回答の指標は測っていません。検索の数字だけ出しています。"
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
    """引用が、渡した根拠に含まれる有効版かを判定する。"""
    found = parse_citations(text)
    allowed = {doc.label for doc in evidence if doc.status == "有効"}
    invalid = [cite for cite in found if cite not in allowed]
    ok = not invalid and (bool(found) or is_abstain(text))
    return {"ok": ok, "citations": found, "invalid": invalid}


def build_prompt(question: str, site: str, evidence: list[Doc]) -> str:
    blocks = [f"[{doc.label}] 状態:{doc.status}\n{doc.title}\n{doc.body}" for doc in evidence]
    return f"拠点: {site}\n根拠:\n" + "\n\n".join(blocks) + f"\n\n質問: {question}\n答え:"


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
        n_threads=os.cpu_count() or 4,
        seed=0,
        verbose=False,
    )

    def generate(prompt: str) -> str:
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


def answer_question(
    question: str,
    site: str,
    docs: list[Doc],
    graph: Graph,
    generate,
    mode: str = "graph",
) -> tuple[str, list[Doc], dict]:
    evidence = search(question, site, docs, graph, mode)
    if not evidence:
        text = "該当なし"
    else:
        text = generate(build_prompt(question, site, evidence)).strip()
    return text, evidence, check_citations(text, evidence)


def retrieval_report(docs: list[Doc], graph: Graph, questions: list[Question]) -> dict:
    answerable = [item for item in questions if item.answer]
    report = {}
    for mode, title in MODES:
        miss = []
        for item in answerable:
            evidence = search(item.question, item.site, docs, graph, mode)
            labels = {doc.label for doc in evidence}
            on_site = all(doc.status == "有効" and item.site in doc.sites for doc in evidence)
            if not (set(item.gold) <= labels and on_site):
                miss.append(item.id)
        report[mode] = {
            "title": title,
            "hit": len(answerable) - len(miss),
            "total": len(answerable),
            "miss": miss,
        }
    return report


def answer_report(docs, graph, questions, generate) -> dict:
    report = {}
    for mode, title in MODES:
        row = {
            "title": title,
            "cite_hit": 0,
            "cite_miss": [],
            "cite_total": 0,
            "abstain_hit": 0,
            "abstain_miss": [],
            "abstain_total": 0,
        }
        for item in questions:
            print(f"  {title} {item.id}", flush=True)
            text, _evidence, verdict = answer_question(
                item.question, item.site, docs, graph, generate, mode
            )
            print("   ", " ".join(text.split())[:160], flush=True)
            if item.answer:
                row["cite_total"] += 1
                cited = set(verdict["citations"])
                if verdict["ok"] and cited and set(item.gold) <= cited:
                    row["cite_hit"] += 1
                else:
                    row["cite_miss"].append(item.id)
            else:
                row["abstain_total"] += 1
                if is_abstain(text):
                    row["abstain_hit"] += 1
                else:
                    row["abstain_miss"].append(item.id)
        report[mode] = row
    return report


def render_report(retrieval: dict, answers: dict | None = None) -> str:
    headers = ["方式", "正しい版を根拠にした割合"]
    if answers is not None:
        headers += ["引用が正しい割合", "答えない問いで該当なし"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _header in headers) + " |",
    ]
    for mode, _title in MODES:
        left = retrieval[mode]
        cols = [left["title"], f"{left['hit']}/{left['total']}"]
        if answers is not None:
            right = answers[mode]
            cols.append(f"{right['cite_hit']}/{right['cite_total']}")
            cols.append(f"{right['abstain_hit']}/{right['abstain_total']}")
        lines.append("| " + " | ".join(cols) + " |")
    return "\n".join(lines)
