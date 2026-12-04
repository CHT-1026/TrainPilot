"""Selective token training must preserve old LoRA and nonselected base rows."""
import copy
import tempfile
import unittest


class ToolTokenAdapterTest(unittest.TestCase):
    def test_token_upgrade_roundtrips_and_learns_through_the_tied_output_head(self):
        import torch
        from peft import LoraConfig,PeftModel,get_peft_model,get_peft_model_state_dict
        from transformers import Qwen3Config,Qwen3ForCausalLM
        from model.distillation.tool_learning.token_adapter import extend
        from model.trainer.qwen_full_sft import select_token_parameters
        torch.set_num_threads(2);torch.manual_seed(42)
        config=Qwen3Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
                           num_attention_heads=2,num_key_value_heads=1,head_dim=8,
                           max_position_embeddings=64,tie_word_embeddings=True)
        base=Qwen3ForCausalLM(config)
        with torch.no_grad():
            base.get_input_embeddings().weight[28:32].copy_(base.get_input_embeddings().weight[27].expand(4,-1))
        original=copy.deepcopy(base)
        lora=LoraConfig(r=2,lora_alpha=4,lora_dropout=0,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM')
        old=get_peft_model(copy.deepcopy(base),copy.deepcopy(lora)).eval()
        state={k:v.detach().clone() for k,v in get_peft_model_state_dict(old).items()}
        upgraded=extend(copy.deepcopy(base),copy.deepcopy(lora),state,[28,29,30,31]).eval()
        ids=torch.tensor([[1,2,3]])
        with torch.no_grad():torch.testing.assert_close(upgraded(ids).logits,old(ids).logits,rtol=0,atol=0)
        self.assertEqual(select_token_parameters(upgraded),4*16)
        optimizer=torch.optim.SGD([p for p in upgraded.parameters() if p.requires_grad],lr=0.1)
        upgraded.train();loss=upgraded(ids,labels=torch.tensor([[-100,-100,28]])).loss
        loss.backward()
        grads=[p.grad for p in upgraded.parameters() if p.requires_grad]
        self.assertTrue(all(g is not None and g.abs().sum()>0 for g in grads))
        optimizer.step();upgraded.eval()
        current=get_peft_model_state_dict(upgraded)
        for k,v in state.items():torch.testing.assert_close(current[k],v,rtol=0,atol=0)
        base_weight=upgraded.get_input_embeddings().token_adapter.base_layer.weight
        torch.testing.assert_close(base_weight,original.get_input_embeddings().weight,rtol=0,atol=0)
        with torch.no_grad():
            learned=upgraded(ids).logits
            self.assertFalse(torch.equal(learned[...,28],learned[...,29]))
        with tempfile.TemporaryDirectory() as folder:
            upgraded.save_pretrained(folder,save_embedding_layers=False)
            loaded=PeftModel.from_pretrained(copy.deepcopy(original),folder).eval()
            with torch.no_grad():torch.testing.assert_close(loaded(ids).logits,learned,rtol=0,atol=0)


if __name__=='__main__':unittest.main()
