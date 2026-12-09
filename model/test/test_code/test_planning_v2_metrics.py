"""Behavioral recovery cannot be inferred from a final success flag alone."""
import unittest
from model.distillation.planning_v2.analyze import audited,metrics,paired

class PlanningMetricTests(unittest.TestCase):
 def record(self,query):
  return {'id':'one','family':'empty','strategy':'plan_replan','passed':True,'status':'completed',
   'actual_tool_calls':[{'tool':'search','code':'EMPTY_RESULT','arguments':{'query':'图书 借阅'}},
                        {'tool':'search','code':'OK','arguments':{'query':query}}],
   'events':[],'model_calls':2,'total_tokens':300,'unauthorized_writes':0,'stale_confirm_rejected':None}
 def test_same_empty_query_retry_is_not_a_query_rewrite_success(self):
  same=self.record('图书借阅');changed=self.record('图书')
  self.assertFalse(audited(same)['passed']);self.assertTrue(audited(changed)['passed'])
  self.assertEqual(metrics([same,changed])['recovery_assigned']['passed'],1)
  self.assertEqual(metrics([same,changed])['recovery_triggered']['total'],2)
 def test_paired_reporting_preserves_a_lost_case_even_when_total_improves(self):
  def row(uid,passed):return {'id':uid,'family':'lookup','passed':passed,'events':[],'actual_tool_calls':[]}
  result=paired([row('a',True),row('b',False),row('c',False)],[row('a',False),row('b',True),row('c',True)])
  self.assertEqual(result['lost'],['a']);self.assertEqual(result['gained'],['b','c']);self.assertAlmostEqual(result['difference'],1/3)
