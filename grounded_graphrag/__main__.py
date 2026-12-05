"""使い方は ask と eval の二つ。"""

import argparse

from grounded_graphrag.corpus import load_docs, load_questions
from grounded_graphrag.engine import (
    answer_question,
    answer_report,
    build_graph,
    is_abstain,
    llama_generate,
    llm_unavailable_reason,
    render_report,
    retrieval_report,
)


def _show(text: str, verdict: dict) -> None:
    print(text)
    if is_abstain(text):
        return
    if verdict["ok"]:
        print("引用チェック: 合格")
        return
    detail = "、".join(verdict["invalid"]) or "引用がない"
    print(f"引用チェック: 不合格（{detail}）")


def ask(question: str, site: str) -> None:
    docs = load_docs()
    text, _evidence, verdict = answer_question(
        question, site, docs, build_graph(docs), llama_generate
    )
    _show(text, verdict)


def evaluate() -> None:
    docs = load_docs()
    graph = build_graph(docs)
    questions = load_questions()
    retrieval = retrieval_report(docs, graph, questions)
    reason = llm_unavailable_reason()
    answers = None
    if reason is None:
        print("モデルで回答を採点します。", flush=True)
        answers = answer_report(docs, graph, questions, llama_generate)
    print(render_report(retrieval, answers))
    for mode in ("bm25", "graph"):
        missed = " ".join(retrieval[mode]["miss"]) or "なし"
        print(f"根拠を外した問い（{retrieval[mode]['title']}）: {missed}")
    if reason:
        print(reason)
        return
    for mode in ("bm25", "graph"):
        row = answers[mode]
        cite = " ".join(row["cite_miss"]) or "なし"
        abstain = " ".join(row["abstain_miss"]) or "なし"
        print(f"引用を外した問い（{row['title']}）: {cite}")
        print(f"該当なしを外せなかった問い（{row['title']}）: {abstain}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m grounded_graphrag")
    sub = parser.add_subparsers(dest="command", required=True)
    ask_cmd = sub.add_parser("ask")
    ask_cmd.add_argument("question")
    ask_cmd.add_argument("--site", required=True)
    sub.add_parser("eval")
    args = parser.parse_args(argv)
    if args.command == "ask":
        ask(args.question, args.site)
    else:
        evaluate()


if __name__ == "__main__":
    main()
