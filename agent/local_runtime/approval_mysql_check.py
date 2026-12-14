"""Opt-in workflow acceptance on a pre-provisioned, separate evaluation schema."""
import argparse
import hashlib
import json
import re
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path

import pymysql
from dotenv import dotenv_values

from agent.app.domain.user.models import UserContext
from agent.app.services.leave_service import LeaveApplicationService


def check(env_file, database):
    env = dotenv_values(env_file)
    source = env["MYSQL_DATABASE"]
    if not re.fullmatch(r"trainpilot_planning_eval_\d{8}", database) or source.lower() == database:
        raise ValueError("Separate evaluation database required")
    options = dict(host=env["MYSQL_HOST"], port=int(env.get("MYSQL_PORT", 3306)),
                   user=env["MYSQL_USER"], password=env["MYSQL_PASSWORD"], autocommit=True,
                   charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor, connect_timeout=5,
                   read_timeout=20, write_timeout=15)

    @contextmanager
    def connection():
        with pymysql.connect(database=database, **options) as conn:
            with conn.cursor() as cursor:
                cursor.execute("SELECT DATABASE() AS db")
                if cursor.fetchone()["db"] != database:
                    raise RuntimeError("Unexpected evaluation schema")
            yield conn

    @contextmanager
    def transaction():
        with connection() as conn:
            conn.begin()
            try:
                yield conn
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

    def fingerprint():
        digest = hashlib.sha256()
        with pymysql.connect(database=source, **options) as conn, conn.cursor() as cursor:
            for table in ("leave_applications", "approval_audit", "idempotency_keys"):
                cursor.execute(f"SELECT * FROM {table} ORDER BY 1")
                digest.update(json.dumps(cursor.fetchall(), sort_keys=True, default=str).encode())
        return digest.digest()

    results = []

    def verify(name, ok):
        if not ok:
            raise AssertionError(name)
        results.append(name)

    before = fingerprint()
    prefix = "synthetic_" + secrets.token_hex(6)
    service = LeaveApplicationService(connect=connection, transact=transaction)

    def user(role):
        return UserContext(user_id=prefix + role, name="合成用户", role=role, department="隔离测试",
                           manager_id=prefix + "manager" if role == "employee" else None)

    owner, manager, hr, admin = map(user, ["employee", "manager", "hr", "admin"])
    with transaction() as conn, conn.cursor() as cursor:
        for actor in (owner, manager, hr, admin):
            cursor.execute("INSERT INTO users(username,password,name,role,department,manager_id) "
                           "VALUES(%s,%s,%s,%s,%s,%s)", (actor.user_id, "no-login", actor.name,
                                                         actor.role, actor.department, actor.manager_id))

    start = date.today() + timedelta(days=14)
    start += timedelta(days=(-start.weekday()) % 7)

    def submit(week):
        day = start + timedelta(weeks=week)
        res = service.submit(owner, dict(leave_type="年假", start_date=day, end_date=day + timedelta(days=4),
                                         reason="合成验证"), idempotency_key=prefix + str(week))
        if not res.ok:
            raise AssertionError(res.code)
        return res.data["application"]["app_id"]

    def race(*operations):
        gate = threading.Barrier(len(operations))

        def run(op):
            gate.wait(timeout=10)
            return op()

        with ThreadPoolExecutor(max_workers=len(operations)) as pool:
            return list(pool.map(run, operations))

    initial = dict(expected_version=0, expected_step="manager")
    app = submit(0)
    verify("employee_and_manager_visibility", service.progress(owner, app).data["can_withdraw"]
           and service.progress(manager, app).data["can_approve"])
    verify("manager_queue", app in {i["app_id"] for i in service.pending(manager).data["items"]})
    verify("unrelated_employee_hidden", service.progress(user("finance"), app).code == "NOT_FOUND")

    def approve_once():
        return service.approve(manager, app, "通过", idempotency_key=prefix + "same", **initial)

    pair = race(approve_once, approve_once)
    verify("duplicate_approval_same_receipt", all(r.ok for r in pair) and pair[0].data == pair[1].data)
    mid = service.progress(hr, app).data
    verify("single_transition_to_hr", mid["can_approve"] and mid["application"]["version"] == 1
           and mid["application"]["approval_step"] == "hr" and len(mid["timeline"]) == 2)
    verify("stale_admin_preview_blocked", service.approve(admin, app, "通过", **initial).code == "CONFLICT")
    verify("stale_withdrawal_blocked", service.cancel(owner, app, **initial).code == "CONFLICT")
    verify("hr_approval", service.approve(hr, app, "通过", expected_version=1, expected_step="hr").ok)
    result = service.progress(owner, app).data
    verify("approved_with_ordered_history", result["application"]["status"] == "approved"
           and [e["role"] for e in result["timeline"]] == ["employee", "manager", "hr"])
    rejected = submit(1)
    verify("rejection_needs_reason", service.approve(manager, rejected, "驳回", **initial).code == "INVALID_ARGS")
    verify("rejection_persisted", service.approve(manager, rejected, "驳回", "请调整交接", **initial).ok
           and "请调整交接" in service.progress(owner, rejected).message)
    cancelled = submit(2)
    verify("withdrawal_persisted", service.cancel(owner, cancelled, **initial).ok
           and service.progress(owner, cancelled).data["application"]["status"] == "cancelled")
    contested = submit(3)
    pair = race(lambda: service.cancel(owner, contested, **initial),
                lambda: service.approve(manager, contested, "通过", **initial))
    final = service.progress(owner, contested).data
    verify("approve_withdraw_race_single_winner", sorted(r.code for r in pair) == ["CONFLICT", "OK"]
           and len(final["timeline"]) == 2 and final["application"]["version"] == 1)
    verify("demo_business_tables_unchanged", before == fingerprint())
    return {"checks": results, "passed": len(results), "model_calls": 0, "isolated_mysql": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=Path, required=True)
    parser.add_argument("--database", required=True)
    parsed = parser.parse_args()
    print(json.dumps(check(parsed.env, parsed.database)))
