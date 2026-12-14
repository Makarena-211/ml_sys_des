"""Отменяемая имитация онлайн-хранилища, инъекция задержки только в тестах."""
import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class MemoryFeatureStore:
    values: dict[str, int] = field(default_factory=dict)
    delay_s: float = 0.0
    unavailable: bool = False
    calls: int = 0
    cancelled: int = 0

    async def get(self, key: str) -> int | None:
        self.calls += 1
        try:
            await asyncio.sleep(self.delay_s)
            if self.unavailable:
                raise ConnectionError("synthetic feature-store outage")
            return self.values.get(key)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise

    @classmethod
    def from_json(cls, path: Path):
        return cls(json.loads(path.read_text()))
