"""基于 MySQL 的 LangGraph BaseStore 实现。

复用 MySQLStorage 维护的 aiomysql 连接池，将 /memories/（用户长期记忆）和
/persisted-skills/（持久化技能）持久化到 agent_store 表，替代进程内 InMemoryStore。
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from datetime import date, datetime, timezone
import json
from typing import TYPE_CHECKING, Any

from langgraph.store.base import (
    BaseStore,
    GetOp,
    Item,
    ListNamespacesOp,
    MatchCondition,
    Op,
    PutOp,
    Result,
    SearchItem,
    SearchOp,
)

if TYPE_CHECKING:
    from agent.mysql_storage import MySQLStorage


def _json_default(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    raise TypeError(f"Unsupported store value type: {type(value).__name__}")


def _encode_segment(segment: str) -> str:
    return str(segment).replace("%", "%25").replace("/", "%2F")


def _decode_segment(segment: str) -> str:
    return segment.replace("%2F", "/").replace("%25", "%")


def _encode_namespace(namespace: tuple[str, ...]) -> str:
    if not namespace:
        return ""
    return "/".join(_encode_segment(seg) for seg in namespace)


def _decode_namespace(text: str) -> tuple[str, ...]:
    if not text:
        return ()
    return tuple(_decode_segment(seg) for seg in text.split("/"))


def _escape_like(text: str) -> str:
    return text.replace("|", "||").replace("%", "|%").replace("_", "|_")


def _parse_json_value(raw: Any) -> dict[str, Any]:
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8")
    if isinstance(raw, str):
        parsed = json.loads(raw)
    else:
        parsed = raw
    if not isinstance(parsed, dict):
        raise ValueError(f"agent_store.value 必须是 JSON 对象，实际得到: {type(parsed).__name__}")
    return parsed


def _to_utc_datetime(value: Any) -> datetime:
    if isinstance(value, str):
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    elif isinstance(value, datetime):
        dt = value
    else:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _matches_filter(value: dict[str, Any], filter_spec: dict[str, Any]) -> bool:
    for key, expected in filter_spec.items():
        actual = value.get(key)
        if isinstance(expected, dict):
            for op_name, target in expected.items():
                if op_name == "$eq":
                    if actual != target:
                        return False
                elif op_name == "$ne":
                    if actual == target:
                        return False
                elif op_name in {"$gt", "$gte", "$lt", "$lte"}:
                    if actual is None:
                        return False
                    try:
                        if op_name == "$gt" and not (actual > target):
                            return False
                        if op_name == "$gte" and not (actual >= target):
                            return False
                        if op_name == "$lt" and not (actual < target):
                            return False
                        if op_name == "$lte" and not (actual <= target):
                            return False
                    except TypeError:
                        return False
                else:
                    raise ValueError(f"不支持的过滤操作符: {op_name}")
        elif actual != expected:
            return False
    return True


def _matches_condition(namespace: tuple[str, ...], condition: MatchCondition) -> bool:
    path = tuple(condition.path)
    if len(namespace) < len(path):
        return False
    if condition.match_type == "prefix":
        segment_slice = namespace[: len(path)]
    elif condition.match_type == "suffix":
        segment_slice = namespace[len(namespace) - len(path) :]
    else:
        return False
    return all(p == "*" or p == n for p, n in zip(path, segment_slice))


class MySQLStore(BaseStore):
    """复用 MySQLStorage 连接池的持久化 LangGraph Store。

    同时支持异步原语（abatch / aget / aput / asearch / adelete / alist_namespaces）
    和在工作线程中触发的同步原语（例如 StoreBackend.aglob/agrep/aupload_files/adownload_files
    通过 asyncio.to_thread 调用同步 batch）。
    """

    def __init__(
        self,
        storage: MySQLStorage,
        *,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        self._storage = storage
        self._loop = loop

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        """在工作线程中安全桥接到事件循环执行异步批量操作。"""
        op_list = list(ops)
        loop = self._loop
        if loop is None or loop.is_closed():
            raise RuntimeError(
                "MySQLStore 未绑定运行中的事件循环，无法执行同步调用；"
                "请在异步上下文中使用 aget/aput/asearch 等异步方法。"
            )
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            raise RuntimeError(
                "MySQLStore 同步调用不能在当前事件循环线程中阻塞执行；"
                "请改用异步方法（aget/aput/asearch）。"
            )
        return asyncio.run_coroutine_threadsafe(self.abatch(op_list), loop).result()

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        """异步批量执行 GetOp / PutOp / SearchOp / ListNamespacesOp。"""
        self._loop = asyncio.get_running_loop()
        op_list = list(ops)
        results: list[Result] = []
        for op in op_list:
            if isinstance(op, GetOp):
                results.append(await self._handle_get(op))
            elif isinstance(op, PutOp):
                await self._handle_put(op)
                results.append(None)
            elif isinstance(op, SearchOp):
                results.append(await self._handle_search(op))
            elif isinstance(op, ListNamespacesOp):
                results.append(await self._handle_list_namespaces(op))
            else:
                raise TypeError(f"不支持的 Store 操作类型: {type(op).__name__}")
        return results

    async def _handle_get(self, op: GetOp) -> Item | None:
        ns_text = _encode_namespace(op.namespace)
        async with self._storage.cursor() as cur:
            await cur.execute(
                "SELECT value, created_at, updated_at FROM agent_store "
                "WHERE namespace = %s AND item_key = %s",
                (ns_text, op.key),
            )
            row = await cur.fetchone()
        if row is None:
            return None
        return Item(
            value=_parse_json_value(row["value"]),
            key=op.key,
            namespace=tuple(op.namespace),
            created_at=_to_utc_datetime(row["created_at"]),
            updated_at=_to_utc_datetime(row["updated_at"]),
        )

    async def _handle_put(self, op: PutOp) -> None:
        ns_text = _encode_namespace(op.namespace)
        async with self._storage.cursor() as cur:
            if op.value is None:
                await cur.execute(
                    "DELETE FROM agent_store WHERE namespace = %s AND item_key = %s",
                    (ns_text, op.key),
                )
                return
            now = datetime.now(timezone.utc).replace(tzinfo=None)
            payload = json.dumps(op.value, ensure_ascii=False, default=_json_default)
            await cur.execute(
                "INSERT INTO agent_store (namespace, item_key, value, created_at, updated_at) "
                "VALUES (%s, %s, %s, %s, %s) "
                "ON DUPLICATE KEY UPDATE value = %s, updated_at = %s",
                (ns_text, op.key, payload, now, now, payload, now),
            )

    async def _handle_search(self, op: SearchOp) -> list[SearchItem]:
        where_clauses: list[str] = []
        params: list[Any] = []
        if op.namespace_prefix:
            prefix_text = _encode_namespace(op.namespace_prefix)
            # 精确匹配当前命名空间或其子命名空间，避免 user="alice" 误匹配 "alice2" 或 "_" 通配符。
            where_clauses.append("(namespace = %s OR namespace LIKE %s ESCAPE '|')")
            params.extend([prefix_text, f"{_escape_like(prefix_text)}/%"])

        sql = "SELECT namespace, item_key, value, created_at, updated_at FROM agent_store"
        if where_clauses:
            sql += " WHERE " + " AND ".join(where_clauses)
        sql += " ORDER BY updated_at DESC, item_key ASC"

        # 无内存级过滤时直接在 SQL 层分页。
        sql_paginated = op.filter is None and not op.query
        if sql_paginated:
            sql += " LIMIT %s OFFSET %s"
            params.extend([op.limit, op.offset])

        async with self._storage.cursor() as cur:
            await cur.execute(sql, tuple(params))
            rows = await cur.fetchall()

        query_lower = op.query.lower() if op.query else None
        matched: list[SearchItem] = []
        for row in rows:
            value = _parse_json_value(row["value"])
            if op.filter and not _matches_filter(value, op.filter):
                continue
            if query_lower is not None:
                haystack = json.dumps(value, ensure_ascii=False).lower()
                if query_lower not in haystack and query_lower not in str(row["item_key"]).lower():
                    continue
            matched.append(
                SearchItem(
                    namespace=_decode_namespace(row["namespace"]),
                    key=row["item_key"],
                    value=value,
                    created_at=_to_utc_datetime(row["created_at"]),
                    updated_at=_to_utc_datetime(row["updated_at"]),
                )
            )

        if sql_paginated:
            return matched
        return matched[op.offset : op.offset + op.limit]

    async def _handle_list_namespaces(self, op: ListNamespacesOp) -> list[tuple[str, ...]]:
        async with self._storage.cursor() as cur:
            await cur.execute("SELECT DISTINCT namespace FROM agent_store")
            rows = await cur.fetchall()

        namespaces: set[tuple[str, ...]] = set()
        for row in rows:
            ns = _decode_namespace(row["namespace"])
            if op.match_conditions and not all(
                _matches_condition(ns, cond) for cond in op.match_conditions
            ):
                continue
            if op.max_depth is not None:
                ns = ns[: op.max_depth]
            namespaces.add(ns)

        ordered = sorted(namespaces)
        return ordered[op.offset : op.offset + op.limit]
