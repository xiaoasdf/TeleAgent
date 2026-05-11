import tempfile
import unittest
from pathlib import Path

from teleagent.models import PaperMetadata
from teleagent.storage import LocalStore


class LocalStoreConversationTest(unittest.TestCase):
    def test_conversations_can_be_saved_listed_loaded_and_deleted(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalStore(Path(tmp))
            store.save_conversation(
                {
                    "conversation_id": "old",
                    "title": "旧会话",
                    "created_at": "2026-05-10T10:00:00+00:00",
                    "updated_at": "2026-05-10T10:00:00+00:00",
                    "messages": [{"role": "user", "content": "旧问题"}],
                }
            )
            store.save_conversation(
                {
                    "conversation_id": "new",
                    "title": "新会话",
                    "created_at": "2026-05-10T11:00:00+00:00",
                    "updated_at": "2026-05-10T11:00:00+00:00",
                    "current_paper_id": "p1",
                    "messages": [{"role": "user", "content": "新问题"}],
                }
            )

            listed = store.list_conversations()
            self.assertEqual([item["conversation_id"] for item in listed], ["new", "old"])
            loaded = store.load_conversation("new")
            self.assertEqual(loaded["title"], "新会话")
            self.assertEqual(loaded["current_paper_id"], "p1")

            store.delete_conversation("new")
            self.assertIsNone(store.load_conversation("new"))
            self.assertEqual([item["conversation_id"] for item in store.list_conversations()], ["old"])

    def test_conversation_payload_is_json_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalStore(Path(tmp))
            store.save_conversation(
                {
                    "conversation_id": "c1",
                    "title": "论文会话",
                    "created_at": "2026-05-10T10:00:00+00:00",
                    "updated_at": "2026-05-10T10:00:00+00:00",
                    "messages": [
                        {
                            "role": "assistant",
                            "content": "已读取",
                            "payload": {
                                "metadata": PaperMetadata(paper_id="p1", title="A Paper"),
                                "path": Path(tmp) / "paper.pdf",
                            },
                        }
                    ],
                }
            )

            loaded = store.load_conversation("c1")
            payload = loaded["messages"][0]["payload"]
            self.assertEqual(payload["metadata"]["paper_id"], "p1")
            self.assertTrue(payload["path"].endswith("paper.pdf"))


if __name__ == "__main__":
    unittest.main()
