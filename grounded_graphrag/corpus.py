"""Markdown の front matter から規程と、評価用の質問を読む。"""

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Doc:
    id: str
    version: int
    status: str
    sites: tuple[str, ...]
    supersedes: str | None
    references: tuple[str, ...]
    title: str
    body: str

    @property
    def key(self) -> str:
        return f"{self.id}@{self.version}"

    @property
    def label(self) -> str:
        return f"{self.id} v{self.version}"


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    site: str
    answer: bool
    expect: str | None
    gold: tuple[str, ...]


def _parse_value(raw: str):
    text = raw.strip()
    if text.startswith("[") and text.endswith("]"):
        return [item.strip() for item in text[1:-1].split(",") if item.strip()]
    return text


def _as_tuple(value) -> tuple[str, ...]:
    if value is None or value == "":
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(value)


def _load_markdown(path: Path) -> Doc:
    raw = path.read_text(encoding="utf-8")
    if not raw.startswith("---"):
        raise ValueError(f"{path.name}: front matter がありません")
    header, body = raw.split("---", 2)[1:]
    meta = {}
    for line in header.strip().splitlines():
        if not line.strip():
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = _parse_value(value)
    for key in ("文書ID", "版", "状態", "対象拠点", "題名"):
        if key not in meta:
            raise ValueError(f"{path.name}: {key} がありません")
    if meta["状態"] not in ("有効", "廃止"):
        raise ValueError(f"{path.name}: 状態は有効か廃止です")
    return Doc(
        id=str(meta["文書ID"]),
        version=int(meta["版"]),
        status=meta["状態"],
        sites=_as_tuple(meta["対象拠点"]),
        supersedes=meta.get("旧版") or None,
        references=_as_tuple(meta.get("参照")),
        title=str(meta["題名"]),
        body=body.strip(),
    )


def load_docs(directory: Path | None = None) -> list[Doc]:
    directory = directory or ROOT / "data" / "docs"
    docs = [_load_markdown(path) for path in sorted(directory.glob("*.md"))]
    if not docs or any(not doc.body or not doc.sites for doc in docs):
        raise ValueError(f"規程の本文か対象拠点が足りません: {directory}")
    if len({doc.key for doc in docs}) != len(docs):
        raise ValueError("文書IDと版が重複しています")
    return docs


def load_questions(path: Path | None = None) -> list[Question]:
    path = path or ROOT / "data" / "questions.json"
    return [
        Question(
            id=item["id"],
            question=item["question"],
            site=item["site"],
            answer=bool(item["answer"]),
            expect=item.get("expect"),
            gold=tuple(item.get("gold", [])),
        )
        for item in json.loads(path.read_text(encoding="utf-8"))
    ]
