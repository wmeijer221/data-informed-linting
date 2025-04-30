from dataclasses import dataclass


@dataclass
class Definition:
    id: str
    api: str
    endpoint: str
    # TODO: move `version` up to `Definition` instead of subclasses? 
