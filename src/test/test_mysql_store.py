"""MySQLStore 离线单元测试 + 可选真实 MySQL 集成测试。

离线测试模拟 MySQLStorage.cursor，完整验证：
1. namespace 编解码与前缀隔离（防止 alice 误匹配 alice2 / alice_1）
2. aput / aget / adelete / asearch（含 filter 与 query）/ alist_namespaces
3. 与 deepagents StoreBackend（含异步 aread/awrite/aedit/als 与线程桥接 aglob/agrep/aupload_files/adownload_files）的端到端协作
4. 与 UserSkillsRestoreMiddleware 的协作

若本地 MySQL 可达，可用 `--live` 参数或环境变量 `RUN_MYSQL_LIVE=1` 运行真实数据库测试（使用独立临时测试库并在结束后清理）。
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock
from uuid import uuid4

from deepagents.backends import StoreBackend

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.backends.mysql_store import (
    MySQLStore,
    _decode_namespace,
    _encode_namespace,
    _escape_like,
)
from agent.middlewares.user_skills_restore import UserSkillsRestoreMiddleware


def _like_to_regex(pattern: str, escape_char: str = "|") -> re.Pattern[str]:
    out = ["^"]
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == escape_char and i + 1 < len(pattern):
            out.append(re.escape(pattern[i + 1]))
            i += 2
            continue
        if ch == "%":
            out.append(".*")
        elif ch == "_":
            out.append(".")
        else:
            out.append(re.escape(ch))
        i += 1
    out.append("$")
    return re.compile("".join(out))


class FakeAgentStoreCursor:
    """按 agent_store SQL 语义执行的内存模拟游标，用于离线验证 SQL 与 StoreBackend 集成。"""

    def __init__(self, table: dict[tuple[str, str], dict]):
        self._table = table
        self._rows: list[dict] = []

    async def execute(self, sql: str, params=()):
        normalized = " ".join(sql.split())
        if normalized.startswith("SELECT value, created_at, updated_at FROM agent_store"):
            ns, key = params
            row = self._table.get((ns, key))
            self._rows = [dict(row)] if row else []
            return
        if normalized.startswith("DELETE FROM agent_store"):
            ns, key = params
            self._table.pop((ns, key), None)
            self._rows = []
            return
        if normalized.startswith("INSERT INTO agent_store"):
            ns, key, payload, created_at, updated_at, upd_payload, upd_at = params
            existing = self._table.get((ns, key))
            if existing is None:
                self._table[(ns, key)] = {
                    "namespace": ns,
                    "item_key": key,
                    "value": payload,
                    "created_at": created_at,
                    "updated_at": updated_at,
                }
            else:
                existing["value"] = upd_payload
                existing["updated_at"] = upd_at
            self._rows = []
            return
        if normalized.startswith("SELECT DISTINCT namespace FROM agent_store"):
            self._rows = [{"namespace": ns} for ns in sorted({k[0] for k in self._table})]
            return
        if normalized.startswith("SELECT namespace, item_key, value, created_at, updated_at FROM agent_store"):
            rows = list(self._table.values())
            param_idx = 0
            if "WHERE (namespace = %s OR namespace LIKE %s ESCAPE '|')" in normalized:
                exact_ns = params[param_idx]
                like_pat = _like_to_regex(params[param_idx + 1], "|")
                param_idx += 2
                rows = [
                    r for r in rows
                    if r["namespace"] == exact_ns or like_pat.match(r["namespace"])
                ]
            rows.sort(key=lambda r: (r["updated_at"], r["item_key"]))
            # ORDER BY updated_at DESC, item_key ASC
            rows.sort(key=lambda r: r["item_key"])
            rows.sort(key=lambda r: r["updated_at"], reverse=True)
            if "LIMIT %s OFFSET %s" in normalized:
                limit = params[param_idx]
                offset = params[param_idx + 1]
                rows = rows[offset : offset + limit]
            self._rows = [dict(r) for r in rows]
            return
        raise AssertionError(f"未处理的 SQL: {normalized}")

    async def fetchone(self):
        return self._rows[0] if self._rows else None

    async def fetchall(self):
        return list(self._rows)


class FakeMySQLStorage:
    def __init__(self):
        self.table: dict[tuple[str, str], dict] = {}

    @asynccontextmanager
    async def cursor(self, *, transaction=False):
        yield FakeAgentStoreCursor(self.table)


class MySQLStoreUnitTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.fake_storage = FakeMySQLStorage()
        self.store = MySQLStore(self.fake_storage, loop=asyncio.get_running_loop())

    def test_namespace_roundtrip_and_escaping(self):
        cases = [
            (),
            ("alice",),
            ("skills",),
            ("org", "team", "user_1"),
            ("a/b", "c%2Fd", "中文用户"),
        ]
        for ns in cases:
            self.assertEqual(_decode_namespace(_encode_namespace(ns)), ns)
        self.assertEqual(_escape_like("user_1%a|b"), "user|_1|%a||b")

    async def test_put_get_update_delete_and_namespace_isolation(self):
        await self.store.aput(("alice",), "/preferences.md", {"content": "表格优先", "priority": 1})
        await self.store.aput(("alice2",), "/preferences.md", {"content": "不要泄露", "priority": 2})
        await self.store.aput(("alice_1",), "/preferences.md", {"content": "下划线用户", "priority": 3})
        await self.store.aput(("alice", "sub"), "/note.md", {"content": "子空间笔记", "priority": 4})

        item = await self.store.aget(("alice",), "/preferences.md")
        self.assertIsNotNone(item)
        self.assertEqual(item.value["content"], "表格优先")
        self.assertEqual(item.created_at.tzinfo, timezone.utc)

        # 搜索 ("alice",) 只能看到 ("alice",) 和 ("alice", "sub")，绝不能泄露 alice2 / alice_1
        alice_items = await self.store.asearch(("alice",), limit=20)
        alice_namespaces = {it.namespace for it in alice_items}
        self.assertEqual(alice_namespaces, {("alice",), ("alice", "sub")})

        # 更新保留 created_at 并更新内容
        original_created = item.created_at
        await self.store.aput(("alice",), "/preferences.md", {"content": "图表优先", "priority": 5})
        updated = await self.store.aget(("alice",), "/preferences.md")
        self.assertEqual(updated.value["content"], "图表优先")
        self.assertEqual(updated.created_at, original_created)

        # filter 与 query
        filtered = await self.store.asearch(("alice",), filter={"priority": {"$gte": 5}})
        self.assertEqual([it.key for it in filtered], ["/preferences.md"])
        queried = await self.store.asearch(("alice",), query="子空间")
        self.assertEqual([it.key for it in queried], ["/note.md"])

        # list_namespaces
        namespaces = await self.store.alist_namespaces(prefix=("alice",))
        self.assertEqual(namespaces, [("alice",), ("alice", "sub")])
        truncated = await self.store.alist_namespaces(max_depth=1)
        self.assertEqual(truncated, [("alice",), ("alice2",), ("alice_1",)])

        # 删除
        await self.store.adelete(("alice",), "/preferences.md")
        self.assertIsNone(await self.store.aget(("alice",), "/preferences.md"))

    async def test_store_backend_async_and_thread_bridged_operations(self):
        alice_backend = StoreBackend(store=self.store, namespace=lambda _rt: ("alice",))
        bob_backend = StoreBackend(store=self.store, namespace=lambda _rt: ("bob",))

        write_res = await alice_backend.awrite("/alice/preferences.md", "偏好：表格输出\n币种：CNY")
        self.assertIsNone(write_res.error)

        read_res = await alice_backend.aread("/alice/preferences.md")
        self.assertIn("表格输出", read_res.file_data["content"])

        # bob 看不到 alice 的记忆
        bob_ls = await bob_backend.als("/")
        self.assertEqual(bob_ls.entries, [])

        # edit
        edit_res = await alice_backend.aedit("/alice/preferences.md", "表格输出", "柱状图输出")
        self.assertIsNone(edit_res.error)
        after_edit = await alice_backend.aread("/alice/preferences.md")
        self.assertIn("柱状图输出", after_edit.file_data["content"])

        # aglob / agrep / aupload_files / adownload_files 走 BackendProtocol 的 asyncio.to_thread -> sync batch
        glob_res = await alice_backend.aglob("*.md")
        self.assertEqual([m["path"] for m in glob_res.matches], ["/alice/preferences.md"])

        grep_res = await alice_backend.agrep("柱状图")
        self.assertEqual(len(grep_res.matches), 1)
        self.assertEqual(grep_res.matches[0]["path"], "/alice/preferences.md")

        upload_res = await alice_backend.aupload_files([("/alice/notes.txt", "备份笔记".encode("utf-8"))])
        self.assertIsNone(upload_res[0].error)

        download_res = await alice_backend.adownload_files(["/alice/notes.txt"])
        self.assertEqual(download_res[0].content.decode("utf-8"), "备份笔记")

    async def test_user_skills_restore_middleware_reads_from_mysql_store(self):
        await self.store.aput(
            ("skills",),
            "/procurement/custom-skill/SKILL.md",
            {"content": "# Custom Skill\n用于测试恢复", "encoding": "utf-8"},
        )
        sandbox = AsyncMock()
        middleware = UserSkillsRestoreMiddleware(sandbox, ("skills",))
        runtime = SimpleNamespace(store=self.store)

        await middleware.abefore_agent({}, runtime)
        sandbox.aupload_files.assert_awaited_once()
        uploaded = sandbox.aupload_files.call_args.args[0]
        self.assertEqual(
            uploaded,
            [("/skills/procurement/custom-skill/SKILL.md", "# Custom Skill\n用于测试恢复".encode("utf-8"))],
        )


@unittest.skipUnless(
    os.getenv("RUN_MYSQL_LIVE") == "1",
    "设置 RUN_MYSQL_LIVE=1 以运行真实 MySQL 集成测试",
)
class MySQLStoreLiveIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_live_mysql_persistence_across_restart(self):
        from dataclasses import replace
        import aiomysql
        from agent.mysql_storage import MySQLSettings, MySQLStorage

        base_settings = MySQLSettings.from_env()
        temp_db = f"agent_store_test_{uuid4().hex[:10]}"
        settings = replace(base_settings, database=temp_db, auto_create_database=True)

        storage1 = MySQLStorage(settings)
        try:
            await storage1.initialize()
            backend1 = StoreBackend(store=storage1.store, namespace=lambda _rt: ("live_user",))
            res = await backend1.awrite("/live_user/preferences.md", "持久化测试内容")
            self.assertIsNone(res.error)
            await storage1.close()

            # 模拟服务重启：使用全新 MySQLStorage 实例重新连接并读取
            storage2 = MySQLStorage(settings)
            try:
                await storage2.initialize()
                backend2 = StoreBackend(store=storage2.store, namespace=lambda _rt: ("live_user",))
                read_res = await backend2.aread("/live_user/preferences.md")
                self.assertIn("持久化测试内容", read_res.file_data["content"])

                grep_res = await backend2.agrep("持久化测试")
                self.assertEqual(len(grep_res.matches), 1)
            finally:
                await storage2.close()
        finally:
            await storage1.close()
            async with aiomysql.connect(**base_settings.connection_options()) as conn:
                async with conn.cursor() as cur:
                    await cur.execute(f"DROP DATABASE IF EXISTS `{temp_db}`")


if __name__ == "__main__":
    unittest.main()
