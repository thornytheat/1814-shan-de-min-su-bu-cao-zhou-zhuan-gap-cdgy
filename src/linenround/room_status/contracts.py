from dataclasses import dataclass
from datetime import datetime
from ..linen_note.contracts import linen_Record

@dataclass(frozen=True, slots=True)
class linen_Window:
    position: str
    dates: tuple[datetime, datetime]
    booked: tuple[linen_Record, ...]
    excluded: tuple[tuple[str, str], ...]

    def count(self):
        return len(self.booked)

    def row_keys(self):
        return {linen_item.reference for linen_item in self.booked}

    def report(self):
        return {'name': self.position, 'from': self.dates[0].isoformat(),
                'through': self.dates[1].isoformat(), 'eligible': len(self.booked),
                'excluded': [{'reference': code, 'reason': linen_reason} for code, linen_reason in self.excluded]}

@dataclass(frozen=True, slots=True)
class linen_Clock:
    opened: datetime
    fit_end: datetime
    calibration_end: datetime
    scored: datetime
    embargo_hours: int

    def __post_init__(self):
        if any(t.utcoffset() is None for t in (self.opened, self.fit_end, self.calibration_end, self.scored)):
            raise ValueError('回放时间须带时区')
        if not self.opened < self.fit_end < self.calibration_end < self.scored:
            raise ValueError('回放时间必须递增')
        if not 0 <= self.embargo_hours <= 48:
            raise ValueError('隔离期间超限')

@dataclass(frozen=True, slots=True)
class linen_Replay:
    fit: linen_Window
    calibration: linen_Window
    audit: linen_Window
    live: tuple[linen_Record, ...]
    carried: tuple[str, ...]

    def sections(self):
        return [self.fit.report(), self.calibration.report(), self.audit.report()]
