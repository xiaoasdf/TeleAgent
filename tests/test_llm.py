import os
import unittest
from unittest.mock import patch

from teleagent.llm import LLMClient


class LLMClientTest(unittest.TestCase):
    def test_deepseek_defaults_from_environment(self):
        with patch.dict(
            os.environ,
            {
                "DEEPSEEK_API_KEY": "test-key",
                "TELEAGENT_DEEPSEEK_MODEL": "deepseek-v4-flash",
                "TELEAGENT_DEEPSEEK_BASE_URL": "https://api.deepseek.com",
            },
            clear=False,
        ):
            client = LLMClient()
            self.assertEqual(client.api_key, "test-key")
            self.assertEqual(client.model, "deepseek-v4-flash")
            self.assertEqual(client.base_url, "https://api.deepseek.com")


if __name__ == "__main__":
    unittest.main()

