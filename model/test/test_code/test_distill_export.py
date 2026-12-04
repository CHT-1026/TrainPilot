import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class DistillationExportTest(unittest.TestCase):
    def test_stream_export_preserves_bf16_weights_without_optimizer_or_duplicate_head(self):
        import torch
        from safetensors.torch import load_file
        from model.distillation.export_base import main
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); config = root / 'config'; config.mkdir()
            (config / 'config.json').write_text(json.dumps({'tie_word_embeddings': True}), encoding='utf-8')
            embedding = torch.randn(8, 4)
            weights = {'model.embed_tokens.weight': embedding, 'lm_head.weight': embedding,
                       'model.norm.weight': torch.ones(4)}
            torch.save({'weights': weights, 'optimizer': {'unused': torch.randn(100)}}, root / 'source.pt')
            output = root / 'export'
            with patch('sys.argv', ['export', '--checkpoint', str(root/'source.pt'), '--config-dir', str(config), '--output', str(output)]):
                main()
            index = json.loads((output/'model.safetensors.index.json').read_text())
            self.assertEqual(set(index['weight_map']), {'model.embed_tokens.weight', 'model.norm.weight'})
            saved = load_file(str(output / index['weight_map']['model.embed_tokens.weight']))
            torch.testing.assert_close(saved['model.embed_tokens.weight'], embedding.bfloat16(), rtol=0, atol=0)
            self.assertEqual(json.loads((output/'export_manifest.json').read_text())['unique_parameters'], 36)


if __name__ == '__main__': unittest.main()
