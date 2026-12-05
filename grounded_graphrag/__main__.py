"""使い方は ask と eval の二つ。"""

import argparse

from grounded_graphrag.corpus import load_docs, load_questions
from grounded_graphrag.engine import (
    answer_question,
    build_graph,
    is_abstain,
    llama_generate,
    llm_unavailable_reason,
    run_eval,
    stray_numbers,
)


def show(text: str, evidence, verdict: dict) -> None:
    print(text)
    if is_abstain(text):
        return
    if verdict["invalid"] or not verdict["citations"]:
        detail = "、".join(verdict["invalid"]) or "引用がない"
        print(f"引用チェック: 不合格（{detail}）")
        return
    print("引用チェック: 合格")
    stray = stray_numbers(text, evidence)
    if stray:
        print(f"数字チェック: 引用先の本文に無い数字があります（{'、'.join(stray)}）")


def ask(question: str, site: str) -> None:
    docs = load_docs()
    known = {name for doc in docs for name in doc.sites}
    if site not in known:
        raise SystemExit(f"拠点が規程にありません: {site}（{'、'.join(sorted(known))}）")
    text, evidence, verdict = answer_question(
        question, site, docs, build_graph(docs), llama_generate
    )
    show(text, evidence, verdict)


def evaluate() -> None:
    docs = load_docs()
    reason = llm_unavailable_reason()
    if reason:
        print(reason)
        return
    print(run_eval(docs, build_graph(docs), load_questions(), llama_generate), end="")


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
