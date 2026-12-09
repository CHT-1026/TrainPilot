"""Explicit offline fixture: real corpus tools and business SQL/validation over isolated SQLite."""
from contextlib import contextmanager
from pathlib import Path

from agent.app.capabilities.retrieval.corpus_tools import CorpusTools, build_snapshot
from agent.app.domain.common.results import ToolResult
from agent.app.domain.leave import repository
from agent.app.domain.leave.presenter import format_my_applications, serialize_application
from agent.local_runtime.business_eval_support import SQLiteSandbox
from .backend import RuntimeBackend


class FixtureIndex:
    def __init__(self, tools):
        self.tools = tools

    def run(self, name, args):
        data=self.tools.run(name,args)
        # Match the production index's verified document metadata. CorpusTools
        # stores titles separately; do not infer a heading from a model's text.
        for key in ("hits","segments"):
            if key in data:
                data[key]=[{**row,"title":self.tools.docs[row["doc_id"]]["title"]} for row in data[key]]
        return data

    def validate_citations(self, citations):
        rows = {(s["doc_id"], s["locator"]): s["text"] for s in self.tools.segments}
        for c in citations:
            if c["quote"] not in rows.get((c["doc_id"], c["locator"]), ""):
                raise ValueError("fixture_evidence_not_delivered")


class FixtureLeaveReader:
    """Explicit fixture connection, so leaving a test context cannot fall back to real MySQL."""
    def __init__(self, database):
        self.database = database

    def mine(self, actor, *, limit=10, offset=0):
        with self.database.connection() as conn:
            rows = repository.list_mine(conn, actor.user_id, limit=limit, offset=offset)
            total = repository.count_mine(conn, actor.user_id)
        data = {"items": [serialize_application(r) for r in rows], "total": total,
                "limit": limit, "offset": offset}
        return ToolResult.success(data=data, message=format_my_applications(data))


class PublicFixtureBackend(RuntimeBackend):
    data_scope = "public_synthetic"


@contextmanager
def sandbox_backend(workspace, actor):
    snapshot = Path(workspace) / "fixture_snapshot"
    if not snapshot.exists():
        build_snapshot(Path(__file__).parent / "fixtures", snapshot)
    index = FixtureIndex(CorpusTools(snapshot))
    db = SQLiteSandbox(":memory:")
    db.seed("leave_fixture_existing", owner=actor.user_id, start="2030-04-01", end="2030-04-02")
    from agent.app.services.leave_service import LeaveApplicationService
    try:
        yield PublicFixtureBackend(index_factory=lambda *a, **kw: index,
            service=LeaveApplicationService(connect=db.connection,transact=db.transaction), connect=db.connection), db
    finally:
        db.db.close()
