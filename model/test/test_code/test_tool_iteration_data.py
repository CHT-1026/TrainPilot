import re,unittest
from model.distillation.tool_learning.round4_data import make_task
from model.distillation.tool_learning.environment import FAMILIES

class IterationDataTests(unittest.TestCase):
    def test_new_validation_and_test_inputs_are_unique_and_target_the_right_equipment(self):
        for split,count in [('val',10),('test',20)]:
            tasks=[make_task(split,f,i) for f in FAMILIES for i in range(count)]
            self.assertEqual(len({t['question'] for t in tasks}),len(tasks))
            for task in tasks:
                if task['family']=='time':
                    code=re.search(r'EQ-[a-f0-9]{8}(?![a-f0-9])',task['expected_clauses'][0]).group()
                    self.assertEqual(re.findall(r'EQ-[a-f0-9]+',task['question']),[code])

    def test_rounds_do_not_share_document_or_group_ids(self):
        groups=[];documents=[]
        for split,number in [('val',0),('test',0),('train',1),('train',2),('train',3)]:
            rows=[make_task(split,f,i,number) for f in FAMILIES for i in range(8)]
            groups.append({x['group_id'] for x in rows});documents.append({d['doc_id'] for x in rows for d in x['documents']})
        for i in range(len(groups)):
            for j in range(i):self.assertFalse(groups[i]&groups[j]);self.assertFalse(documents[i]&documents[j])

if __name__=='__main__':unittest.main()
