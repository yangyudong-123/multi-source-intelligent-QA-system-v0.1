from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from typing import Any

from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.database import Database

from LongTermMemory.config import LongTermMemoryConfig
from LongTermMemory.types import MemoryRecord, MemoryNamespace


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_content_hash(content: str) -> str:
    normalized = " ".join((content or "").strip().lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class MongoLongTermStore:
    def __init__(self, config: LongTermMemoryConfig | None = None) -> None:
        self._config = config or LongTermMemoryConfig.from_env()
        self._client: MongoClient | None = None
        self._collection: Collection | None = None

    def _get_collection(self) -> Collection:
        if self._collection is not None:
            return self._collection

        self._client = MongoClient(self._config.mongo_url, serverSelectionTimeoutMS=3000)
        db: Database = self._client[self._config.mongo_db_name]
        self._collection = db[self._config.collection_name]
        self._ensure_indexes(self._collection)
        return self._collection

    @staticmethod
    def _ensure_indexes(collection: Collection) -> None:
        collection.create_index(
            [("user_id", ASCENDING), ("status", ASCENDING), ("updated_at", DESCENDING)],
            name="user_status_updated",
        )
        collection.create_index(
            [("user_id", ASCENDING), ("memory_id", ASCENDING)],
            unique=True,
            name="user_memory_id",
        )
        collection.create_index(
            [("user_id", ASCENDING), ("content_hash", ASCENDING)],
            name="user_content_hash",
        )

    def list_active(
        self,
        user_id: str,
        *,
        namespaces: list[MemoryNamespace] | None = None,
        limit: int = 20,
    ) -> list[MemoryRecord]:
        query: dict[str, Any] = {"user_id": user_id, "status": "active"}
        if namespaces:
            query["namespace"] = {"$in": namespaces}

        cursor = (
            self._get_collection()
            .find(query)
            .sort("updated_at", DESCENDING)
            .limit(limit)
        )
        return [MemoryRecord.from_mongo(doc) for doc in cursor]

    def find_by_content_hash(self, user_id: str, content_hash: str) -> MemoryRecord | None:
        doc = self._get_collection().find_one(
            {"user_id": user_id, "content_hash": content_hash, "status": "active"}
        )
        return MemoryRecord.from_mongo(doc) if doc else None

    def find_latest_active(self, user_id: str) -> MemoryRecord | None:
        doc = (
            self._get_collection()
            .find({"user_id": user_id, "status": "active"})
            .sort("updated_at", DESCENDING)
            .limit(1)
        )
        docs = list(doc)
        return MemoryRecord.from_mongo(docs[0]) if docs else None

    def get_by_id(self, user_id: str, memory_id: str) -> MemoryRecord | None:
        doc = self._get_collection().find_one(
            {"user_id": user_id, "memory_id": memory_id, "status": "active"}
        )
        return MemoryRecord.from_mongo(doc) if doc else None

    def create(self, record: MemoryRecord) -> MemoryRecord:
        now = _utc_now_iso()
        record.memory_id = record.memory_id or uuid.uuid4().hex
        record.content_hash = record.content_hash or normalize_content_hash(record.content)
        record.created_at = record.created_at or now
        record.updated_at = now
        record.status = "active"
        self._get_collection().insert_one(record.to_mongo())
        return record

    def update(self, user_id: str, memory_id: str, **fields: Any) -> MemoryRecord | None:
        fields = dict(fields)
        if "content" in fields:
            fields["content_hash"] = normalize_content_hash(str(fields["content"]))
        fields["updated_at"] = _utc_now_iso()

        doc = self._get_collection().find_one_and_update(
            {"user_id": user_id, "memory_id": memory_id, "status": "active"},
            {"$set": fields},
            return_document=True,
        )
        return MemoryRecord.from_mongo(doc) if doc else None

    def soft_delete(self, user_id: str, memory_id: str) -> bool:
        result = self._get_collection().update_one(
            {"user_id": user_id, "memory_id": memory_id, "status": "active"},
            {"$set": {"status": "deleted", "updated_at": _utc_now_iso()}},
        )
        return result.modified_count > 0

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
            self._collection = None