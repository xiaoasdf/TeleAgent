import unittest

from teleagent.conversations import generate_conversation_title


class ConversationTitleTest(unittest.TestCase):
    def test_llm_generates_topic_from_first_message(self):
        class TopicLLM:
            available = True

            def __init__(self):
                self.calls = []

            def complete(self, system, user):
                self.calls.append((system, user))
                return "“6G论文检索。”"

        llm = TopicLLM()
        title = generate_conversation_title(llm, "帮我搜索最近 6G 通信论文")

        self.assertEqual(title, "6G论文检索")
        self.assertEqual(len(llm.calls), 1)
        self.assertIn("第一条消息", llm.calls[0][1])
        self.assertIn("帮我搜索最近 6G 通信论文", llm.calls[0][1])

    def test_title_generation_falls_back_when_llm_fails(self):
        class BoomLLM:
            available = True

            def complete(self, *_args):
                raise RuntimeError("boom")

        title = generate_conversation_title(BoomLLM(), "这是一条很长的用户问题，用来验证失败时会截断为本地标题")

        self.assertEqual(title, "这是一条很长的用户问题，用来验证失败时会截断为本地标题")
        self.assertLessEqual(len(title), 30)

    def test_title_generation_falls_back_when_llm_unavailable(self):
        class MissingLLM:
            available = False

        title = generate_conversation_title(MissingLLM(), "复现这篇论文")

        self.assertEqual(title, "复现这篇论文")


if __name__ == "__main__":
    unittest.main()
