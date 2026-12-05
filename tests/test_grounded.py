"""絞り込みと引用チェック。LLM はフェイクに差し替える。"""

from grounded_graphrag.__main__ import main
from grounded_graphrag.corpus import Doc, load_docs, load_questions
from grounded_graphrag.engine import (
    answer_question,
    apply_graph,
    build_graph,
    check_citations,
    is_abstain,
    retrieval_report,
    search,
)


def test_corpus_has_versions_and_sites():
    docs = load_docs()
    assert 12 <= len(docs) <= 20
    labels = {doc.label for doc in docs}
    assert {"EXP-001 v1", "EXP-001 v2", "TRV-001 v1", "TRV-001 v2"} <= labels
    assert {"WF-001 v1", "WF-001 v2", "WEL-001 v1", "WEL-001 v2"} <= labels
    assert any(doc.sites == ("大阪",) for doc in docs)
    assert any(doc.sites == ("名古屋",) for doc in docs)
    assert any(doc.sites == ("福岡",) for doc in docs)
    assert any(doc.status == "廃止" and doc.supersedes is None for doc in docs)
    assert any(doc.status == "有効" and doc.supersedes for doc in docs)


def test_questions_use_active_gold():
    by_label = {doc.label: doc for doc in load_docs()}
    questions = load_questions()
    assert 18 <= len(questions) <= 24
    assert sum(not item.answer for item in questions) >= 4
    for item in questions:
        if item.answer:
            assert item.gold
        else:
            assert item.gold == ()
        for gold in item.gold:
            doc = by_label[gold]
            assert doc.status == "有効"
            assert item.site in doc.sites


def test_edges_are_replace_refer_and_site():
    graph = build_graph(load_docs())
    kinds = {kind for _src, kind, _dst in graph.edges}
    assert kinds == {"置き換え", "参照", "適用"}
    assert ("EXP-001@1", "置き換え", "EXP-001@2") in graph.edges
    assert ("EXP-001@2", "置き換え", "EXP-001@1") not in graph.edges
    assert ("TRV-002@1", "参照", "TRV-001@2") in graph.edges
    assert ("TRV-001@2", "参照", "EXP-001@2") in graph.edges
    assert ("WF-002@1", "適用", "名古屋") in graph.edges
    assert ("WF-002@1", "適用", "東京") not in graph.edges


def test_old_version_resolves_and_adds_one_reference():
    docs = load_docs()
    graph = build_graph(docs)
    old = graph.docs["WF-001@1"]
    labels = [doc.label for doc in apply_graph([old], "東京", graph)]
    assert labels == ["WF-001 v2", "SEC-001 v1"]


def test_reference_stops_at_one_hop():
    docs = load_docs()
    graph = build_graph(docs)
    start = graph.docs["TRV-002@1"]
    labels = [doc.label for doc in apply_graph([start], "大阪", graph)]
    assert "TRV-002 v1" in labels
    assert "TRV-001 v2" in labels
    assert "EXP-001 v2" not in labels
    assert "TRV-001 v1" not in labels


def test_other_site_is_dropped():
    docs = load_docs()
    graph = build_graph(docs)
    hits = [graph.docs["WF-001@2"], graph.docs["WF-002@1"]]
    labels = [doc.label for doc in apply_graph(hits, "名古屋", graph)]
    assert labels == ["WF-002 v1"]


def test_fukuoka_drops_pc_rule_before_adding_its_reference():
    docs = load_docs()
    graph = build_graph(docs)
    assert apply_graph([graph.docs["SEC-002@1"]], "福岡", graph) == []


def test_bm25_keeps_abolished_version_and_graph_replaces_it():
    docs = load_docs()
    graph = build_graph(docs)
    question = "国内出張の日当は3,000円ですか"
    bm25 = search(question, "東京", docs, graph, "bm25")
    graphed = search(question, "東京", docs, graph, "graph")
    assert any(doc.label == "TRV-001 v1" and doc.status == "廃止" for doc in bm25)
    assert any(doc.label == "TRV-001 v2" for doc in graphed)
    assert all(doc.status == "有効" and "東京" in doc.sites for doc in graphed)


def test_graph_retrieval_beats_bm25_on_the_question_set():
    docs = load_docs()
    graph = build_graph(docs)
    report = retrieval_report(docs, graph, load_questions())
    assert report["graph"]["miss"] == [], report["graph"]["miss"]
    assert report["graph"]["hit"] > report["bm25"]["hit"]


def test_empty_evidence_skips_the_model(monkeypatch):
    monkeypatch.setattr("grounded_graphrag.engine.search", lambda *args, **kwargs: [])

    def boom(_prompt):
        raise AssertionError("LLMを呼んだ")

    text, evidence, verdict = answer_question("質問", "東京", [], build_graph([]), boom)
    assert text == "該当なし"
    assert evidence == []
    assert verdict["ok"]
    assert is_abstain(text)


def test_citation_checker_accepts_only_active_evidence():
    old = Doc("EXP-001", 1, "廃止", "2022-04-01", ("東京",), None, (), "経費精算規程", "5,000円")
    new = Doc(
        "EXP-001", 2, "有効", "2024-04-01", ("東京",), "EXP-001@1", (), "経費精算規程", "8,000円"
    )
    assert check_citations("上限は8,000円です。[EXP-001 v2]", [new])["ok"]
    assert check_citations("上限は8,000円です。［EXP-001 ｖ２］", [new])["citations"] == [
        "EXP-001 v2"
    ]
    rejected = check_citations("上限は5,000円です。[EXP-001 v1]", [old])
    assert not rejected["ok"]
    assert rejected["invalid"] == ["EXP-001 v1"]
    assert not check_citations("上限は8,000円です。[EXP-001 v2]", [old])["ok"]
    assert not check_citations("上限は8,000円です。", [new])["ok"]
    assert check_citations("該当なし", [new])["ok"]
    assert is_abstain("該当なし。")
    assert not is_abstain("該当なし。[EXP-001 v2]")


def test_ask_prints_a_passing_citation(capsys, monkeypatch):
    monkeypatch.setattr(
        "grounded_graphrag.__main__.llama_generate",
        lambda _prompt: "相手一人あたり8,000円です。[EXP-001 v2]",
    )
    main(["ask", "交際費の一人あたりの上限はいくらですか", "--site", "東京"])
    output = capsys.readouterr().out
    assert "[EXP-001 v2]" in output
    assert "引用チェック: 合格" in output


def test_ask_rejects_an_old_citation(capsys, monkeypatch):
    monkeypatch.setattr(
        "grounded_graphrag.__main__.llama_generate",
        lambda _prompt: "5,000円です。[EXP-001 v1]",
    )
    main(["ask", "交際費の一人あたりの上限はいくらですか", "--site", "東京"])
    output = capsys.readouterr().out
    assert "引用チェック: 不合格" in output


def test_eval_without_a_model_prints_retrieval_only(capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("GROUNDED_MODEL", str(tmp_path / "missing.gguf"))
    main(["eval"])
    output = capsys.readouterr().out
    assert "| BM25 だけ |" in output
    assert "| BM25 + グラフ |" in output
    assert "測っていません" in output
    assert "引用が正しい割合" not in output
