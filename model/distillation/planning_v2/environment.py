from contextlib import contextmanager
from pathlib import Path
import copy
from agent.app.capabilities.retrieval.corpus_tools import CorpusTools,build_snapshot
from agent.app.domain.common.results import ToolResult
from agent.app.planning.sandbox import PublicFixtureBackend,FixtureIndex
from agent.app.services.leave_service import LeaveApplicationService
from agent.local_runtime.business_eval_support import SQLiteSandbox

class TaskBackend(PublicFixtureBackend):
 def __init__(self,task,**kw):super().__init__(**kw);self.task=task;self.calls=[];self.injected_empty=False
 def execute(self,tool,args,actor,goal,input_revision):
  if self.task['family']=='empty' and tool=='search' and not self.injected_empty:
   self.injected_empty=True;result=ToolResult.failure('EMPTY_RESULT','查询没有命中，请改写查询或浏览目录',data={'hits':[]},retryable=True)
  else:result=super().execute(tool,args,actor,goal,input_revision)
  self.calls.append({'tool':tool,'arguments':copy.deepcopy(args),'ok':result.ok,'code':result.code})
  return result

@contextmanager
def environment(folder,task,actor):
 folder=Path(folder);corpus=folder/'corpus';corpus.mkdir(parents=True,exist_ok=True)
 for doc in task['documents']:(corpus/(doc['id']+'.md')).write_text('\n'.join(doc['lines']),encoding='utf-8')
 snapshot=folder/'snapshot';build_snapshot(corpus,snapshot);index=FixtureIndex(CorpusTools(snapshot))
 db=SQLiteSandbox(':memory:')
 db.db.execute('INSERT INTO users(username,name) VALUES (?,?)',(actor.user_id,actor.name))
 if task['family']=='conflict':db.seed('existing_conflict',owner=actor.user_id,start=task['goal']['inputs']['start_date'],end=task['goal']['inputs']['end_date'])
 service=LeaveApplicationService(connect=db.connection,transact=db.transaction)
 try:yield TaskBackend(task,index_factory=lambda *a,**kw:index,service=service,connect=db.connection),db
 finally:db.db.close()
