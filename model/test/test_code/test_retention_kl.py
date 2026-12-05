import unittest
from types import SimpleNamespace
import torch
from torch import nn
from model.trainer.retention_kl import token_kl_sum,FrozenReplayKL

class Reference(nn.Module):
    def __init__(self):
        super().__init__();self.table=nn.Embedding(7,7);self.calls=[]
    def forward(self,input_ids,attention_mask,**kwargs):
        self.calls.append(input_ids.shape)
        return SimpleNamespace(logits=self.table(input_ids))

class RetentionTests(unittest.TestCase):
    def test_kl_direction_and_reference_has_no_gradient(self):
        student=torch.tensor([[0.3,0.7]],requires_grad=True)
        reference=torch.tensor([[0.8,0.2]],requires_grad=True)
        value=token_kl_sum(student.log(),reference.log())
        expected=(reference.detach()*(reference.detach().log()-student.detach().log())).sum()
        self.assertAlmostEqual(value.item(),expected.item(),places=6)
        value.backward();self.assertIsNotNone(student.grad);self.assertIsNone(reference.grad)

    def test_equal_distributions_have_zero_kl(self):
        logits=torch.randn(3,7)
        self.assertAlmostEqual(token_kl_sum(logits,logits).item(),0.0,places=6)

    def test_only_old_assistant_targets_receive_kl_and_reference_is_trimmed(self):
        ref=Reference();penalty=FrozenReplayKL(ref)
        logits=torch.randn(2,5,7,requires_grad=True)
        labels=torch.tensor([[-100,-100,2,-100,-100],[-100,-100,-100,3,4]])
        ids=torch.tensor([[1,2,3,0,0],[1,2,3,4,5]])
        attention=torch.tensor([[1,1,1,0,0],[1,1,1,1,1]])
        value=penalty(logits,labels,ids,attention,{'retention_reference':torch.tensor([True,False])})
        expected=token_kl_sum(logits[0,1].unsqueeze(0),ref.table(ids[0,1]).unsqueeze(0))/3
        self.assertAlmostEqual(value.item(),expected.item(),places=6)
        value.backward()
        self.assertEqual(ref.calls,[torch.Size([1,3])]);self.assertFalse(ref.training)
        self.assertEqual(penalty.last['reference_tokens'],1);self.assertEqual(penalty.last['all_target_tokens'],3)
        self.assertGreater(logits.grad[0,1].abs().sum().item(),0)
        gradient=logits.grad.clone();gradient[0,1]=0;self.assertEqual(gradient.abs().sum().item(),0)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in ref.parameters()))

    def test_tool_only_batch_never_calls_old_reference(self):
        ref=Reference();penalty=FrozenReplayKL(ref)
        logits=torch.randn(1,3,7,requires_grad=True);labels=torch.tensor([[-100,1,2]])
        value=penalty(logits,labels,torch.tensor([[1,2,3]]),torch.ones(1,3,dtype=torch.long),{'retention_reference':torch.tensor([False])})
        self.assertEqual(value.item(),0.0);self.assertEqual(ref.calls,[])

    def test_missing_row_mask_is_rejected(self):
        penalty=FrozenReplayKL(Reference())
        with self.assertRaises(ValueError):penalty(torch.randn(1,3,7),torch.ones(1,3,dtype=torch.long),torch.ones(1,3,dtype=torch.long),torch.ones(1,3,dtype=torch.long),{})

if __name__=='__main__':unittest.main()
