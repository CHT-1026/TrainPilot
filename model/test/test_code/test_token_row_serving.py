"""Numerical parity and request isolation for selected-token inference materialization."""
import unittest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from model.serving.token_rows import materialized_token_rows


class TokenRowServingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        config=Qwen3Config(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=1,
                           num_attention_heads=4,num_key_value_heads=2,head_dim=8,tie_word_embeddings=True)
        lora=LoraConfig(r=2,lora_alpha=4,target_modules=["q_proj","v_proj"],trainable_token_indices=[60,61])
        self.model=get_peft_model(Qwen3ForCausalLM(config),lora)
        self.model.add_adapter("planning",lora)
        from peft.tuners.trainable_tokens.layer import TrainableTokensLayer
        for layer in self.model.modules():
            if isinstance(layer,TrainableTokensLayer) and not layer.tied_adapter:
                with torch.no_grad():
                    layer.trainable_tokens_delta["default"].add_(0.17)
                    layer.trainable_tokens_delta["planning"].sub_(0.23)
        self.model.eval();self.ids=torch.tensor([[1,60,7,61]])

    def test_two_adapters_keep_exact_logits_and_restore_base_rows(self):
        with torch.inference_mode():
            originals=self.model.get_base_model().model.embed_tokens.token_adapter.base_layer.weight.clone()
            for name in ("default","planning","default"):
                self.model.set_adapter(name)
                expected=self.model(self.ids).logits.clone()
                with materialized_token_rows(self.model,name):
                    actual=self.model(self.ids).logits.clone()
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                torch.testing.assert_close(self.model.get_base_model().model.embed_tokens.token_adapter.base_layer.weight,
                                           originals,rtol=0,atol=0)

    def test_generation_failure_restores_selected_rows(self):
        self.model.set_adapter("planning")
        with torch.inference_mode():
            expected=self.model(self.ids).logits.clone()
            with self.assertRaisesRegex(RuntimeError,"simulated_generation_failure"):
                with materialized_token_rows(self.model,"planning"):
                    raise RuntimeError("simulated_generation_failure")
            torch.testing.assert_close(self.model(self.ids).logits,expected,rtol=0,atol=0)

    def test_materialization_preserves_full_embedding_storage(self):
        self.model.set_adapter("planning")
        weight=self.model.get_base_model().model.embed_tokens.token_adapter.base_layer.weight
        pointer=weight.data_ptr()
        with materialized_token_rows(self.model,"planning"):
            self.assertEqual(weight.data_ptr(),pointer)
            self.assertEqual(self.model.get_base_model().model.embed_tokens.token_adapter.base_layer.weight.data_ptr(),pointer)
        self.assertEqual(weight.data_ptr(),pointer)

