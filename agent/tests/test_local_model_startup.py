"""Configured adapter identity, endpoint capabilities and process reuse."""
import io
import json
import unittest
from unittest.mock import patch

from agent.local_runtime import start_model


class LocalModelStartupChecks(unittest.TestCase):
    def setUp(self):
        self.config = {**start_model.load_config(), "model_backend": "local", "model_version": "V7",
                       "tool_calls": True, "strict_tool_protocol": False}
        self.config.pop("max_context_tokens", None)
        self.config.pop("inference_autocast", None)
        self.config.pop("inference_cache_token_rows", None)
        self.config.pop("min_generation_budget", None)
        self.config.pop("planner_adapter_dir", None)
        self.config.pop("planner_adapter_sha256", None)
        self.config.pop("planner_business_adapter_dir", None)
        self.config.pop("planner_business_adapter_sha256", None)
        self.config.pop("goal_adapter_dir",None)
        self.config.pop("goal_adapter_sha256",None)
        config_patch = patch.object(start_model, "load_config", return_value=self.config)
        config_patch.start()
        self.addCleanup(config_patch.stop)

    def test_rejects_other_adapter_in_existing_service(self):
        with patch.object(start_model.OPENER,"open",return_value=io.BytesIO(
                json.dumps({"adapter_sha256":"v6","tool_calls":True}).encode())):
            with self.assertRaisesRegex(RuntimeError,"固定 V7"):
                start_model.model_info()

    def test_external_api_does_not_probe_or_load_local_weights(self):
        self.config["model_backend"] = "external"
        with patch.object(start_model, "model_info") as info, patch.object(start_model.subprocess, "Popen") as popen:
            self.assertIsNone(start_model.ensure_model())
            info.assert_not_called()
            popen.assert_not_called()

    def test_ready_adapter_is_reused_without_another_gpu_process(self):
        with patch.object(start_model,"model_info",return_value={"tool_calls":True}), \
                patch.object(start_model.subprocess,"Popen") as popen:
            self.assertIsNone(start_model.ensure_model())
            popen.assert_not_called()

    def test_text_only_endpoint_is_not_accepted(self):
        fingerprint=start_model.load_config()["adapter_sha256"]
        with patch.object(start_model.OPENER,"open",return_value=io.BytesIO(
                json.dumps({"adapter_sha256":fingerprint}).encode())):
            with self.assertRaisesRegex(RuntimeError,"工具协议"):
                start_model.model_info()

    def test_v6_accepts_matching_text_only_service(self):
        self.config.update(model_version="V6", tool_calls=False)
        info = {"adapter_sha256": self.config["adapter_sha256"], "tool_calls": False}
        with patch.object(start_model.OPENER, "open", return_value=io.BytesIO(json.dumps(info).encode())):
            self.assertEqual(start_model.model_info(), info)

    def test_v6_rejects_tool_enabled_service_even_with_matching_weights(self):
        self.config.update(model_version="V6", tool_calls=False)
        info = {"adapter_sha256": self.config["adapter_sha256"], "tool_calls": True}
        with patch.object(start_model.OPENER, "open", return_value=io.BytesIO(json.dumps(info).encode())):
            with self.assertRaisesRegex(RuntimeError, "固定 V6"):
                start_model.model_info()

    def test_native_profile_rejects_compatibility_server_with_same_weights(self):
        self.config["strict_tool_protocol"] = True
        info = {"adapter_sha256": self.config["adapter_sha256"], "tool_calls": True,
                "tool_protocol": "qwen3-hermes+bare-json-v1"}
        with patch.object(start_model.OPENER,"open",return_value=io.BytesIO(json.dumps(info).encode())):
            with self.assertRaises(RuntimeError):
                start_model.model_info()

    def test_profile_rejects_different_context_limit(self):
        self.config["max_context_tokens"] = 4096
        info = {"adapter_sha256": self.config["adapter_sha256"], "tool_calls": True,
                "context_limit": 32768}
        with patch.object(start_model.OPENER,"open",return_value=io.BytesIO(json.dumps(info).encode())):
            with self.assertRaises(RuntimeError):
                start_model.model_info()

    def test_planning_profile_rejects_old_generation_budget(self):
        self.config["min_generation_budget"] = 1280
        info={"adapter_sha256":self.config["adapter_sha256"],"tool_calls":True,"max_new_tokens":512}
        with patch.object(start_model.OPENER,"open",return_value=io.BytesIO(json.dumps(info).encode())):
            with self.assertRaises(RuntimeError):start_model.model_info()
        info["max_new_tokens"]=1280
        with patch.object(start_model.OPENER,"open",return_value=io.BytesIO(json.dumps(info).encode())):
            self.assertEqual(start_model.model_info(),info)

    def test_planning_profile_checks_its_independent_adapter(self):
        self.config["planner_adapter_sha256"]="planning-sha"
        info={"adapter_sha256":self.config["adapter_sha256"],"tool_calls":True,"planner_adapter_sha256":"other"}
        with patch.object(start_model.OPENER,"open",return_value=io.BytesIO(json.dumps(info).encode())):
            with self.assertRaisesRegex(RuntimeError,"规划适配器"):start_model.model_info()
    def test_goal_profile_rejects_a_different_goal_adapter(self):
        self.config["goal_adapter_sha256"]="goal-sha"
        info={"adapter_sha256":self.config["adapter_sha256"],"tool_calls":True,"goal_adapter_sha256":"another-sha"}
        with patch.object(start_model.OPENER,"open",return_value=io.BytesIO(json.dumps(info).encode())):
            with self.assertRaisesRegex(RuntimeError,"目标解释适配器"):start_model.model_info()


if __name__ == "__main__":
    unittest.main()
