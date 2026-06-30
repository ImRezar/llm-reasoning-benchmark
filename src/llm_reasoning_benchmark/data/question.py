@dataclass
class Question:
    id: str

    dataset: str

    task: str

    question: str

    answer: str

    metadata: dict[str, object] = field(default_factory=dict)

    split: str