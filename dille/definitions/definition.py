from dataclasses import dataclass


@dataclass
class Definition:
    id: str
    api: str
    endpoint: str
