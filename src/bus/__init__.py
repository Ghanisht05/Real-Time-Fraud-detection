"""Stream bus abstraction: Redpanda in Docker, in-process file bus locally.

The producer and consumer only know :class:`Bus`, so `make demo` works with or
without a broker and the code path under test is the same one that runs against
Redpanda.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Protocol

from core.config import DATA_DIR, get_settings
from core.logging_setup import get_logger

LOG = get_logger(__name__)


class Bus(Protocol):
    def publish(self, topic: str, key: str, value: dict[str, Any]) -> None: ...

    def consume(
        self, topic: str, group: str = "fraud-engine", timeout: float = 1.0
    ) -> Iterator[dict[str, Any]]: ...

    def flush(self) -> None: ...

    def close(self) -> None: ...


class FileBus:
    """Append-only JSONL topics on disk.

    Not a broker -- it is a deterministic stand-in with the same interface, so
    the demo runs on a laptop with no Docker and the replay is reproducible.
    """

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root or DATA_DIR / "bus")
        self.root.mkdir(parents=True, exist_ok=True)
        self._handles: dict[str, Any] = {}
        self._offsets: dict[tuple[str, str], int] = {}

    def _path(self, topic: str) -> Path:
        return self.root / f"{topic}.jsonl"

    def publish(self, topic: str, key: str, value: dict[str, Any]) -> None:
        handle = self._handles.get(topic)
        if handle is None:
            handle = self._path(topic).open("a", encoding="utf-8")
            self._handles[topic] = handle
        handle.write(json.dumps({"key": key, "value": value}, default=str) + "\n")

    def consume(
        self, topic: str, group: str = "fraud-engine", timeout: float = 1.0
    ) -> Iterator[dict[str, Any]]:
        path = self._path(topic)
        if not path.exists():
            return
        offset = self._offsets.get((topic, group), 0)
        with path.open("r", encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                if index < offset:
                    continue
                self._offsets[(topic, group)] = index + 1
                yield json.loads(line)["value"]

    def flush(self) -> None:
        for handle in self._handles.values():
            handle.flush()

    def close(self) -> None:
        self.flush()
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()


class KafkaBus:
    """Redpanda / Kafka via confluent-kafka."""

    def __init__(self, brokers: str, client_id: str = "fraud-engine") -> None:
        from confluent_kafka import Producer

        self.brokers = brokers
        self._producer = Producer(
            {
                "bootstrap.servers": brokers,
                "client.id": client_id,
                "linger.ms": 5,
                "compression.type": "lz4",
            }
        )
        self._consumers: dict[tuple[str, str], Any] = {}

    def publish(self, topic: str, key: str, value: dict[str, Any]) -> None:
        self._producer.produce(
            topic, key=key.encode(), value=json.dumps(value, default=str).encode()
        )
        self._producer.poll(0)

    def consume(
        self, topic: str, group: str = "fraud-engine", timeout: float = 1.0
    ) -> Iterator[dict[str, Any]]:
        from confluent_kafka import Consumer

        consumer = self._consumers.get((topic, group))
        if consumer is None:
            consumer = Consumer(
                {
                    "bootstrap.servers": self.brokers,
                    "group.id": group,
                    "auto.offset.reset": "earliest",
                    "enable.auto.commit": True,
                }
            )
            consumer.subscribe([topic])
            self._consumers[(topic, group)] = consumer
        while True:
            message = consumer.poll(timeout)
            if message is None:
                return
            if message.error():  # pragma: no cover
                LOG.warning("kafka_error", error=str(message.error()))
                continue
            payload = message.value()
            if payload is None:  # pragma: no cover - tombstone record
                continue
            yield json.loads(payload.decode())

    def flush(self) -> None:
        self._producer.flush(5)

    def close(self) -> None:
        self.flush()
        for consumer in self._consumers.values():
            consumer.close()
        self._consumers.clear()


def get_bus(backend: str | None = None) -> Bus:
    settings = get_settings()
    resolved = backend or settings.bus_backend
    if resolved == "kafka":
        return KafkaBus(settings.kafka_brokers)
    return FileBus()
