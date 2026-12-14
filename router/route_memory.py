from __future__ import annotations

import json
from pathlib import Path

from router.types import RouteErrorRecord, RouteTarget

DEFAULT_STORAGE_DIR = Path(__file__).resolve().parent / "router_error_info"
RECORDS_FILENAME = "records.json"


class RouteErrorMemory:
    """路由错误记忆：写入磁盘，启动时加载，供分类提示使用。"""

    def __init__(
        self,
        max_records: int = 20,
        storage_dir: Path | str | None = None,
    ) -> None:
        self._storage_dir = Path(storage_dir) if storage_dir else DEFAULT_STORAGE_DIR
        self._max_records = max_records
        self._prepare_storage_layout()
        self._storage_file = self._storage_dir / RECORDS_FILENAME
        self._records: list[RouteErrorRecord] = self._load()

    def add(
        self,
        question: str,
        wrong_target: RouteTarget,
        *,
        correct_target: RouteTarget | None = None,
        reason: str = "",
    ) -> RouteErrorRecord:
        record = RouteErrorRecord(
            question=question.strip(),
            wrong_target=wrong_target,
            correct_target=correct_target,
            reason=reason.strip(),
        )
        self._records.append(record)
        if len(self._records) > self._max_records:
            self._records = self._records[-self._max_records :]
        self._save()
        return record

    def list(self) -> list[RouteErrorRecord]:
        return list(self._records)

    def clear(self) -> None:
        self._records.clear()
        self._save()

    @property
    def storage_dir(self) -> Path:
        return self._storage_dir

    @property
    def storage_file(self) -> Path:
        return self._storage_file

    def _prepare_storage_layout(self) -> None:
        """确保存储路径是目录。若同名文件已存在（Windows 常见误操作），自动迁移后建目录。"""
        path = self._storage_dir
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
            return

        if path.is_dir():
            return

        legacy_records: list[dict] = []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                legacy_records = [item for item in raw if isinstance(item, dict)]
            elif isinstance(raw, dict):
                legacy_records = [raw]
        except (OSError, json.JSONDecodeError):
            pass

        backup = path.with_name(f"{path.name}.file.bak")
        if backup.exists():
            backup.unlink()
        path.rename(backup)

        path.mkdir(parents=True, exist_ok=True)
        records_file = path / RECORDS_FILENAME
        if legacy_records and not records_file.exists():
            records_file.write_text(
                json.dumps(legacy_records, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    def _load(self) -> list[RouteErrorRecord]:
        if not self._storage_file.is_file():
            return []

        try:
            raw = json.loads(self._storage_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []

        if not isinstance(raw, list):
            return []

        records: list[RouteErrorRecord] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            try:
                records.append(RouteErrorRecord.from_dict(item))
            except (KeyError, ValueError):
                continue

        if len(records) > self._max_records:
            records = records[-self._max_records :]
        return records

    def _save(self) -> None:
        self._prepare_storage_layout()
        payload = [record.to_dict() for record in self._records]
        self._storage_file.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def __bool__(self) -> bool:
        return bool(self._records)