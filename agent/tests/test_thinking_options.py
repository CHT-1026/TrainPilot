import unittest
import io
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from agent.app.core.config import thinking_extra_body, completion_token_budget, llm_client_options


class ThinkingOptionsTest(unittest.TestCase):
    def test_glm_uses_required_reasoning_and_reserves_output_budget(self):
        self.assertEqual(thinking_extra_body('glm-5.3', value='true'),
                         {'thinking': {'type': 'enabled'}, 'reasoning_effort': 'low'})
        self.assertEqual(completion_token_budget('glm-5.3', 220), 2048)
        self.assertEqual(completion_token_budget('glm-5.3', 4096), 4096)
        self.assertEqual(completion_token_budget('trainpilot-lora', 220), 220)

    def test_explicit_direct_connection_is_used_for_sync_and_async(self):
        with patch('agent.app.core.config.get_settings', return_value=SimpleNamespace(llm_trust_env=False)), \
                patch('agent.app.core.config._direct_http_client', side_effect=['sync', 'async']):
            self.assertEqual(llm_client_options(include_async=True),
                             {'http_client': 'sync', 'http_async_client': 'async'})

    def test_deepseek_uses_documented_thinking_object(self):
        self.assertEqual(thinking_extra_body('deepseek-v4-flash',value='false'),{'thinking':{'type':'disabled'}})
        self.assertEqual(thinking_extra_body('deepseek-v4-flash',value='true'),{'thinking':{'type':'enabled'}})

    def test_qwen_keeps_its_own_parameter(self):
        self.assertEqual(thinking_extra_body('qwen-plus',value='false'),{'enable_thinking':False})

    def test_unspecified_flag_does_not_override_provider_default(self):
        for value in ('','auto'):
            self.assertIsNone(thinking_extra_body('deepseek-v4-flash',value=value))

    def test_routed_model_overrides_global_model_for_parameter_selection(self):
        with patch('agent.app.core.config.get_settings',return_value=SimpleNamespace(openai_model='qwen-plus',openai_enable_thinking='false')):
            self.assertEqual(thinking_extra_body('deepseek-v4-flash'),{'thinking':{'type':'disabled'}})

    def test_standalone_model_check_honors_file_proxy_and_deepseek_parameter(self):
        from agent.local_runtime import check_model
        values={'OPENAI_API_KEY':'fake','OPENAI_API_BASE':'https://gateway.example.invalid/v1',
                'OPENAI_MODEL':'deepseek-v4-flash','OPENAI_ENABLE_THINKING':'false',
                'NO_PROXY':'gateway.example.invalid'}
        opener=MagicMock()
        opener.open.return_value=io.BytesIO(json.dumps({'choices':[{'message':{'content':'OK'}}]}).encode())
        with tempfile.TemporaryDirectory() as folder,patch.object(check_model,'REPORT',Path(folder)/'report.json'), \
            patch.object(check_model,'dotenv_values',return_value=values), \
            patch('urllib.request.build_opener',return_value=opener), \
            patch('urllib.request.urlopen',side_effect=AssertionError('Proxy path must not be used')):
            self.assertTrue(check_model.check()['ok'])
        body=json.loads(opener.open.call_args.args[0].data)
        self.assertEqual(body['thinking'],{'type':'disabled'})
        self.assertNotIn('enable_thinking',body)
