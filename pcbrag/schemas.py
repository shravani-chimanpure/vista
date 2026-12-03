from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class DefectRecord:
    defect_id: str
    image_id: str
    raw_class: str
    confidence: float
    bbox: Optional[list]
    defect_class: Optional[str]      # canonical key, None if unknown
    class_label: Optional[str]
    status: str                      # ok | unknown_class | invalid
    note: str = ""

    def to_dict(self):
        return asdict(self)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str                     # description | causes | checks | actions
    items: list
    defect_classes: list
    approved: bool
    reviewed_by: str
    source: str

    @property
    def text(self):
        return "\n".join(self.items)

    @property
    def index_text(self):
        return f"{self.title}. {self.section}. {self.text}"


@dataclass
class Hit:
    chunk: Chunk
    bm25: float
    dense: float
    rrf: float
    rank: int


@dataclass
class Verdict:
    chunk_id: str
    accepted: bool
    reasons: list = field(default_factory=list)
