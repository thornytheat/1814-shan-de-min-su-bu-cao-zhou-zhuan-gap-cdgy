from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class linen_Receipt:
    revision: int
    fingerprint: str
    operator: str
    issued_at: str
    payload: dict
    supersedes: str | None

    def public(self):
        return {'revision': self.revision, 'fingerprint': self.fingerprint, 'operator': self.operator,
                'issued_at': self.issued_at, 'report': self.payload, 'supersedes': self.supersedes}

@dataclass(frozen=True, slots=True)
class linen_Export:
    contents: bytes
    filename: str
    sha256: str
    row_count: int


class linen_StalePlan(ValueError):
    pass


class linen_ReplayConflict(ValueError):
    pass
