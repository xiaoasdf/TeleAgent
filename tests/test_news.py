import unittest
from pathlib import Path
from unittest.mock import patch

from teleagent.config import NEWS_SOURCES, NewsSource
from teleagent.models import NewsItem
from teleagent.news import CommunicationNewsClient


class FakeLLM:
    def __init__(self):
        self.last_user = ""
        self.calls = []

    @property
    def available(self):
        return True

    def complete(self, system, user):
        self.last_user = user
        self.calls.append(user)
        if "生成一句中文摘要" in user:
            return "DeepSeek 生成的一句话摘要。"
        return "- DeepSeek summary"


class FailingLLM:
    @property
    def available(self):
        return True

    def complete(self, system, user):
        raise RuntimeError("boom")


class NewsClientTest(unittest.TestCase):
    def _client(self, items, llm=None):
        client = CommunicationNewsClient(
            sources=[NewsSource("3GPP News", "https://example.test/news")],
            llm=llm or FailingLLM(),
        )
        patcher = patch.object(client, "_fetch_source", return_value=items)
        self.addCleanup(patcher.stop)
        patcher.start()
        return client

    def test_old_news_json_loads_without_content_fields(self):
        from teleagent.storage import LocalStore
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "news.json"
            path.write_text(
                json.dumps([{"news_id": "n1", "title": "Old News", "source": "IEEE ComSoc News"}]),
                encoding="utf-8",
            )
            item = LocalStore(Path(tmp)).list_news_items()[0]
            self.assertEqual(item.content, "")
            self.assertEqual(item.content_source, "")

    def test_default_news_sources_are_multi_source(self):
        names = {source.name for source in NEWS_SOURCES}
        self.assertEqual(len(NEWS_SOURCES), 5)
        self.assertIn("Telecoms Tech News", names)
        self.assertIn("Reuters Media & Telecom", names)
        self.assertIn("Telecoms.com", names)
        self.assertIn("Light Reading", names)
        self.assertIn("新浪新闻", names)

    def test_saved_news_json_keeps_compact_metadata_only(self):
        from teleagent.storage import LocalStore
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            store = LocalStore(Path(tmp))
            store.save_news_items(
                [
                    NewsItem(
                        news_id="n1",
                        title="6G RAN standardization update",
                        source="3GPP News",
                        published="2026-05-03",
                        url="https://example.test/news",
                        summary="DeepSeek 生成的一句话摘要。",
                        content="Original detail page text " * 20,
                        content_source="detail_page",
                        keywords=["6G", "RAN"],
                        tags=["standardization"],
                        relevance_score=8,
                        value_score=10,
                        value_reason="标准演进",
                    )
                ]
            )
            raw = json.loads((Path(tmp) / "news.json").read_text(encoding="utf-8"))
            self.assertEqual(
                set(raw[0]),
                {"news_id", "title", "source", "published", "url", "summary", "keywords", "fetched_at"},
            )
            self.assertNotIn("content", raw[0])
            self.assertNotIn("content_source", raw[0])
            self.assertNotIn("value_score", raw[0])
            self.assertEqual(raw[0]["summary"], "DeepSeek 生成的一句话摘要。")

    def test_recent_valuable_filters_to_seven_day_window_and_known_dates(self):
        long_content = "This article discusses 6G standardization and radio access network evolution. " * 5
        items = [
            NewsItem(
                news_id="end",
                title="3GPP Release 19 advances 6G standardization",
                source="3GPP News",
                published="2026-05-03",
                url="https://example.test/end",
                content=long_content,
                content_source="detail_page",
            ),
            NewsItem(
                news_id="start",
                title="ITU spectrum policy update for satellite communication",
                source="ITU Media Centre",
                published="2026-04-27",
                url="https://example.test/start",
                content=long_content,
                content_source="detail_page",
            ),
            NewsItem(
                news_id="old",
                title="3GPP Release 18 update",
                source="3GPP News",
                published="2026-04-26",
                url="https://example.test/old",
            ),
            NewsItem(
                news_id="unknown",
                title="3GPP Release news without date",
                source="3GPP News",
                published="",
                url="https://example.test/unknown",
            ),
        ]
        client = self._client(items)
        with patch.object(client, "_enrich_item_from_detail_page", side_effect=lambda item: item):
            results = client.search_recent_valuable(days=7, limit=5, end_date="2026-05-03")
        self.assertEqual({item.news_id for item in results}, {"end", "start"})

    def test_today_valuable_remains_compatible(self):
        long_content = "This article covers 6G standardization and communication network research. " * 5
        items = [
            NewsItem(
                news_id="today",
                title="3GPP Release 19 advances 6G standardization",
                source="3GPP News",
                published="2026-05-03",
                url="https://example.test/today",
                content=long_content,
                content_source="detail_page",
            ),
            NewsItem(
                news_id="yesterday",
                title="3GPP Release 18 update",
                source="3GPP News",
                published="2026-05-02",
                url="https://example.test/yesterday",
                content=long_content,
                content_source="detail_page",
            ),
        ]
        client = self._client(items)
        with patch.object(client, "_enrich_item_from_detail_page", side_effect=lambda item: item):
            results = client.search_today_valuable(limit=5, date="2026-05-03")
        self.assertEqual([item.news_id for item in results], ["today"])

    def test_research_value_ranks_above_weak_news(self):
        long_content = "This article covers 6G standardization, RAN evolution, and wireless network research. " * 5
        items = [
            NewsItem(
                news_id="weak",
                title="Wireless Communications Course Returns",
                source="IEEE ComSoc News",
                published="2026-05-03",
                url="https://example.test/course",
                content=long_content,
                content_source="detail_page",
            ),
            NewsItem(
                news_id="strong",
                title="3GPP Release 20 workshop targets 6G RAN standardization",
                source="3GPP News",
                published="2026-05-03",
                url="https://example.test/strong",
                content=long_content,
                content_source="detail_page",
            ),
        ]
        client = self._client(items)
        with patch.object(client, "_enrich_item_from_detail_page", side_effect=lambda item: item):
            results = client.search_recent_valuable(days=30, limit=5, end_date="2026-05-03")
        self.assertEqual(results[0].news_id, "strong")
        self.assertGreater(results[0].value_score, results[-1].value_score)

    def test_recent_valuable_limits_to_five(self):
        long_content = "This article covers 6G standardization and communication network research. " * 5
        items = [
            NewsItem(
                news_id=str(index),
                title=f"3GPP Release {index} 6G standardization update",
                source="3GPP News",
                published="2026-05-03",
                url=f"https://example.test/{index}",
                content=long_content,
                content_source="detail_page",
            )
            for index in range(8)
        ]
        client = self._client(items)
        with patch.object(client, "_enrich_item_from_detail_page", side_effect=lambda item: item):
            results = client.search_recent_valuable(days=30, limit=5, end_date="2026-05-03")
        self.assertEqual(len(results), 5)

    def test_recent_valuable_generates_one_sentence_summary_with_llm(self):
        long_content = "Original article content about 6G standardization and RAN research. " * 5
        item = NewsItem(
            news_id="today",
            title="3GPP Release 20 targets 6G standardization",
            source="3GPP News",
            published="2026-05-03",
            url="https://example.test/today",
            content=long_content,
            content_source="detail_page",
        )
        llm = FakeLLM()
        client = self._client([item], llm=llm)
        with patch.object(client, "_enrich_item_from_detail_page", side_effect=lambda value: value):
            results = client.search_recent_valuable(days=30, limit=5, end_date="2026-05-03")
        self.assertEqual(results[0].summary, "DeepSeek 生成的一句话摘要。")
        self.assertIn("Original article content", llm.last_user)

    def test_recent_valuable_falls_back_to_local_one_sentence_summary(self):
        long_content = "This article covers 6G standardization and RAN research in detail. " * 5
        item = NewsItem(
            news_id="today",
            title="3GPP Release 20 targets 6G standardization",
            source="3GPP News",
            published="2026-05-03",
            url="https://example.test/today",
            content=long_content,
            content_source="detail_page",
        )
        client = self._client([item], llm=FailingLLM())
        with patch.object(client, "_enrich_item_from_detail_page", side_effect=lambda value: value):
            results = client.search_recent_valuable(days=30, limit=5, end_date="2026-05-03")
        self.assertIn("This article covers 6G standardization", results[0].summary)

    def test_recent_valuable_requires_detail_page_content(self):
        items = [
            NewsItem(
                news_id="summary-only",
                title="3GPP Release 19 advances 6G standardization",
                source="3GPP News",
                published="2026-05-03",
                url="https://example.test/summary",
                summary="A list page summary with no detail content.",
            )
        ]
        client = self._client(items)
        with patch.object(client, "_enrich_item_from_detail_page", side_effect=lambda item: item):
            self.assertEqual(client.search_recent_valuable(days=30, limit=5, end_date="2026-05-03"), [])
        self.assertTrue(client.last_skip_reasons)
        self.assertIn("详情页正文不可访问", client.last_skip_reasons[0])

    def test_editorial_nomination_news_is_not_research_valuable(self):
        item = NewsItem(
            news_id="nomination",
            title="Call for Nominations Editor-in-Chief of the IEEE Internet of Things Magazine",
            source="IEEE ComSoc News",
            published="2026-04-23",
            url="https://example.test/nomination",
            content="The IEEE Communications Society invites nominations for the position of Editor-in-Chief. "
            * 5,
            content_source="detail_page",
        )
        client = self._client([item])
        with patch.object(client, "_enrich_item_from_detail_page", side_effect=lambda value: value):
            self.assertEqual(client.search_recent_valuable(days=30, limit=5, end_date="2026-05-03"), [])

    def test_cww_personnel_and_financial_news_are_not_research_valuable(self):
        long_content = "中国移动 中国联通 中国电信 6G 标准化 通信网络 运营商 " * 12
        items = [
            NewsItem(
                news_id="personnel",
                title="我国四名专家成功当选亚太电信标准化论坛全会副主席及工作组副主席",
                source="通信世界网",
                published="2026-04-29",
                url="https://www.cww.net.cn/article?id=personnel",
                content=long_content,
                content_source="detail_page",
            ),
            NewsItem(
                news_id="finance",
                title="运营商全年焦虑隐现：Q1利润承压显著",
                source="通信世界网",
                published="2026-04-27",
                url="https://www.cww.net.cn/article?id=finance",
                content=long_content,
                content_source="detail_page",
            ),
        ]
        client = self._client(items)
        with patch.object(client, "_enrich_item_from_detail_page", side_effect=lambda value: value):
            self.assertEqual(client.search_recent_valuable(days=7, limit=5, end_date="2026-05-03"), [])

    def test_summarize_recent_news_uses_llm_when_available(self):
        item = NewsItem(
            news_id="today",
            title="3GPP Release 20 targets 6G standardization",
            source="3GPP News",
            published="2026-05-03",
            url="https://example.test/today",
            content="Original article content about 6G standardization and RAN research. " * 4,
            content_source="detail_page",
        )
        llm = FakeLLM()
        summary = CommunicationNewsClient(llm=llm).summarize_recent_news([item], days=30)
        self.assertEqual(summary, "- DeepSeek summary")
        self.assertIn("Original article content", llm.last_user)

    def test_summarize_recent_news_falls_back_when_llm_fails(self):
        item = NewsItem(
            news_id="today",
            title="3GPP Release 20 targets 6G standardization",
            source="3GPP News",
            published="2026-05-03",
            url="https://example.test/today",
            value_score=10,
            value_reason="标准演进",
            content="Original article content about 6G standardization and radio access networks. " * 4,
            content_source="detail_page",
        )
        summary = CommunicationNewsClient(llm=FailingLLM()).summarize_recent_news([item], days=30)
        self.assertIn("近 30 天最有价值的通信新闻", summary)
        self.assertIn("3GPP Release 20", summary)
        self.assertIn("一句话摘要", summary)
        self.assertNotIn("科研启发", summary)
        self.assertNotIn("原文依据", summary)
        self.assertNotIn("原文摘录", summary)

    def test_summarize_today_news_remains_compatible(self):
        item = NewsItem(
            news_id="today",
            title="3GPP Release 20 targets 6G standardization",
            source="3GPP News",
            published="2026-05-03",
            url="https://example.test/today",
        )
        summary = CommunicationNewsClient(llm=FailingLLM()).summarize_today_news([item])
        self.assertIn("今天最有价值的通信新闻", summary)

    def test_cli_news_no_longer_exposes_days_or_limit(self):
        text = Path("scripts/teleagent_cli.py").read_text(encoding="utf-8")
        news_section = text.split('sub.add_parser("news"', 1)[1].split('list_papers =', 1)[0]
        self.assertNotIn("--days", news_section)
        self.assertNotIn("--limit", news_section)

    def test_streamlit_news_is_triggered_from_chat(self):
        text = Path("app/main.py").read_text(encoding="utf-8")
        self.assertNotIn("news_days", text)
        self.assertNotIn("news_limit", text)
        self.assertNotIn("今日通信新闻精选", text)
        self.assertNotIn("近一个月", text)
        self.assertIn("搜索最近通信新闻", text)
        self.assertIn("handle_message", text)
        self.assertNotIn('if active_page == "通信新闻":', text)

    def test_streamlit_uses_single_chat_with_conversation_history(self):
        text = Path("app/main.py").read_text(encoding="utf-8")
        self.assertNotIn("st.tabs(", text)
        self.assertNotIn('key="active_page"', text)
        self.assertNotIn("st.radio(\"页面\"", text)
        self.assertIn("st.chat_input", text)
        self.assertIn("st.chat_message", text)
        self.assertIn("save_conversation", text)
        self.assertIn("load_conversation", text)
        self.assertIn("generate_conversation_title", text)
        self.assertIn("历史对话", text)
        self.assertNotIn("monthly_news_summary", text)
        self.assertNotIn("monthly_news_items", text)
        self.assertNotIn("weekly_news_summary", text)
        self.assertNotIn("weekly_news_items", text)
        self.assertIn("一句话摘要", text)
        self.assertNotIn("原文摘录", text)
        self.assertNotIn("科研价值分", text)
        self.assertNotIn("入选理由", text)

    def test_cli_news_uses_seven_day_defaults(self):
        text = Path("scripts/teleagent_cli.py").read_text(encoding="utf-8")
        news_section = text.split('if args.command == "news":', 1)[1].split('return 0', 1)[0]
        self.assertIn("days=7", news_section)
        self.assertIn("limit=5", news_section)
        self.assertIn("days=7", text.split("summarize_recent_news", 1)[1])

    def test_cww_homepage_article_links_are_parsed_and_deduplicated(self):
        html = """
        <dd><a href="/article?id=609313" target="_blank">
          IMT-2030(6G)推进组与韩国6G论坛举办研讨会，探讨 AI 原生网络与 6G 应用新方向
        </a></dd>
        <dd><a href="/article?id=609313" target="_blank">重复标题</a></dd>
        <dd><a href="/article?id=609314" target="_blank"><img src="cover.jpg" /></a></dd>
        <dd><a href="/article?id=609314" target="_blank">
          专访联通软件研究院赵亚晖：以工业数据集联盟破局新型工业化核心瓶颈
        </a></dd>
        """
        client = CommunicationNewsClient()
        items = client._parse_html(NewsSource("通信世界网", "https://www.cww.net.cn/index.jsp"), html)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0].url, "https://www.cww.net.cn/article?id=609313")
        self.assertIn("AI 原生网络", items[0].title)
        self.assertIn("工业数据集联盟", items[1].title)

    def test_cww_detail_page_enriches_title_date_keywords_and_content(self):
        detail = """
        <html><head>
          <title>旧标题_通信世界网</title>
          <meta name ="keywords" content="6G,AI原生网络">
          <meta name="description" content="4 月 28 日，双方围绕6G AI 原生网络与典型应用主题展开研讨。">
        </head><body>
          <h1><!-- <script>var articleTitle='bad';</script> -->
            IMT-2030(6G)推进组与韩国6G论坛举办研讨会，探讨 AI 原生网络与 6G 应用新方向
          </h1>
          <span class="introtit_fl">责任编辑：朱文凤</span>
          <span class="introtit_fl">2026.05.01 18:21</span>
          <div class="newsbq fl"><div><a href="javascript:void(0);">6G</a></div></div>
          <div class="cl320"></div>
          <div id="divContentDiv" class="text">
            <p style="text-align:center"><img src="x.png" /></p>
            <p style="text-indent:2em;">2026 年 4 月 28 日，IMT-2030(6G)推进组与韩国6G论坛共同举办线上研讨会，围绕6G AI 原生网络与典型应用主题展开交流。</p>
            <p style="text-indent:2em;">双方聚焦3GPP协同机制、运营商6G商业化机遇、AI 与 6G 融合路径、标准成果等方向开展研讨。</p>
            <p style="text-indent:2em;">本次研讨会将推动全球统一的6G标准及产业生态建设。</p>
            <p style="text-indent:2em;">与会专家进一步讨论了网络架构、频谱协同、核心网智能化以及跨国标准组织协作方式，为后续6G技术研究和产业验证提供了更加明确的方向。</p>
          </div>
        </body></html>
        """
        item = NewsItem(
            news_id="n1",
            title="列表标题",
            source="通信世界网",
            url="https://www.cww.net.cn/article?id=609313",
        )
        client = CommunicationNewsClient()
        with patch.object(client, "_download", return_value=detail):
            client._enrich_item_from_detail_page(item)
        self.assertEqual(item.published, "2026-05-01")
        self.assertIn("AI 原生网络", item.title)
        self.assertIn("6G", item.keywords)
        self.assertIn("AI原生网络", item.keywords)
        self.assertEqual(item.content_source, "detail_page")
        self.assertIn("运营商6G商业化机遇", item.content)

    def test_cww_recent_valuable_uses_detail_dates_for_seven_day_window(self):
        source = NewsSource("通信世界网", "https://www.cww.net.cn/index.jsp")
        homepage = """
        <a href="/article?id=valuable">IMT-2030(6G)推进组探讨 AI 原生网络与 6G 应用新方向</a>
        <a href="/article?id=start">中国联通打造5G-A智算网络保障新范式</a>
        <a href="/article?id=old">全球首个商用U6GHz启航，5G-A与6G演进迎来战略拐点</a>
        <a href="/article?id=empty">中国移动发布智能服务体系</a>
        """
        details = {
            "valuable": """
              <h1>IMT-2030(6G)推进组探讨 AI 原生网络与 6G 应用新方向</h1>
              <span>2026.05.01 18:21</span>
              <div id="divContentDiv" class="text">
                <p>IMT-2030(6G)推进组围绕6G AI原生网络、3GPP协同机制和标准化路径开展研讨。</p>
                <p>会议关注运营商6G商业化机遇、AI与6G融合路径以及全球统一6G标准生态。</p>
                <p>相关成果将为6G网络架构与标准化研究提供参考。</p>
                <p>与会代表还讨论了频谱协同、核心网智能化、跨国标准组织协作和典型应用验证等议题。</p>
                <p>报道进一步提到，相关合作将围绕6G技术研究、应用、标准化、商用化、频谱及生态建设持续推进。</p>
                <p>这些内容能够帮助通信科研人员跟踪国际6G标准协同、AI原生网络设计和典型业务场景验证进展。</p>
              </div>
            """,
            "start": """
              <h1>中国联通打造5G-A智算网络保障新范式</h1>
              <span>2026.04.27 08:00</span>
              <div id="divContentDiv" class="text">
                <p>中国联通在大型赛事中应用5G-A、智算和通信网络保障能力，提升大容量场景下的网络体验。</p>
                <p>方案结合运营商网络调度、边缘算力和无线优化能力，验证5G-A面向行业场景的支撑价值。</p>
                <p>该实践为低时延、高容量通信网络演进提供了应用样本。</p>
                <p>相关部署体现了5G-A网络切片、智能运维和算网协同在复杂场景中的工程化价值。</p>
                <p>报道还说明，面向高并发用户和复杂无线环境的保障方案，需要结合基站容量、频谱资源、边缘算力和业务感知能力。</p>
                <p>这些工程经验可用于评估5G-A在大型活动、低空经济和城市级智算网络中的后续演进方向。</p>
              </div>
            """,
            "old": """
              <h1>全球首个商用U6GHz启航，5G-A与6G演进迎来战略拐点</h1>
              <span>2026.04.26 11:27</span>
              <div id="divContentDiv" class="text">
                <p>U6GHz频谱用于5G-A和6G演进，涉及无线通信网络容量与频谱规划。</p>
                <p>这是一篇超过七天窗口的旧新闻，不应入选本次结果。</p>
                <p>旧新闻正文仍然足够长，但日期应被过滤。</p>
              </div>
            """,
            "empty": """
              <h1>中国移动发布智能服务体系</h1>
              <span>2026.05.01 09:00</span>
              <div>没有正文段落。</div>
            """,
        }

        def download(url):
            if url == source.url:
                return homepage
            article_id = url.split("id=", 1)[1]
            return details[article_id]

        client = CommunicationNewsClient(sources=[source], llm=FailingLLM())
        with patch.object(client, "_download", side_effect=download):
            results = client.search_recent_valuable(days=7, limit=5, end_date="2026-05-03")
        self.assertEqual(len(results), 2)
        self.assertEqual({item.title for item in results}, {
            "IMT-2030(6G)推进组探讨 AI 原生网络与 6G 应用新方向",
            "中国联通打造5G-A智算网络保障新范式",
        })
        self.assertTrue(all(item.source == "通信世界网" for item in results))

    def test_comsoc_list_date_parsing(self):
        html = """
        <div class="card">
          <h4 class="card__title">
            <a class="card__title-link" href="/about/news/ieee-communications-technology-news-april-2026-issue">
              <span>IEEE Communications Technology News - April 2026 Issue</span>
            </a>
          </h4>
          <span class="card__body"><div class="date">15 April 2026</div></span>
        </div>
        """
        client = CommunicationNewsClient()
        with patch.object(client, "_download", return_value=""):
            items = client._parse_html(NewsSource("IEEE ComSoc News", "https://www.comsoc.org/about/news"), html)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].published, "2026-04-15")

    def test_comsoc_detail_posted_on_date_enriches_missing_date(self):
        html = """
        <div class="card">
          <h4><a class="card__title-link" href="/about/news/personal-message">
            <span>A Personal Message from Nelson Fonseca</span>
          </a></h4>
        </div>
        """
        detail = """
        <html><head><meta name="description" content="A note to the communications research community." /></head>
        <body><div>Posted On: 25 Feb 2026</div></body></html>
        """
        client = CommunicationNewsClient()
        with patch.object(client, "_download", return_value=detail):
            items = client._parse_html(NewsSource("IEEE ComSoc News", "https://www.comsoc.org/about/news"), html)
        self.assertEqual(items[0].published, "2026-02-25")
        self.assertIn("communications research community", items[0].summary)

    def test_detail_article_content_is_extracted(self):
        detail = """
        <article>
          <p>This article explains 6G radio access network standardization and future wireless systems in detail.</p>
          <p>Researchers can use the described architecture trends to identify open problems in sensing, AI-native control, and NTN integration.</p>
          <p>The original report provides enough detail for a research-oriented summary and technical tracking.</p>
        </article>
        """
        item = NewsItem(
            news_id="n1",
            title="6G RAN standardization update",
            source="IEEE ComSoc News",
            published="2026-05-03",
            url="https://example.test/news",
        )
        client = CommunicationNewsClient()
        with patch.object(client, "_download", return_value=detail):
            client._enrich_item_from_detail_page(item)
        self.assertEqual(item.content_source, "detail_page")
        self.assertIn("6G radio access network", item.content)

    def test_detail_meta_description_is_not_original_content(self):
        detail = """
        <html><head><meta name="description" content="Short page description about 6G." /></head>
        <body><h1>6G Update</h1></body></html>
        """
        item = NewsItem(
            news_id="n1",
            title="6G update",
            source="IEEE ComSoc News",
            published="2026-05-03",
            url="https://example.test/news",
        )
        client = CommunicationNewsClient()
        with patch.object(client, "_download", return_value=detail):
            client._enrich_item_from_detail_page(item)
        self.assertEqual(item.summary, "Short page description about 6G.")
        self.assertEqual(item.content_source, "")

    def test_full_page_without_paragraphs_is_not_original_content(self):
        detail = """
        <html><body>
          <nav>Home News Standards Contact Privacy Cookies</nav>
          <section>Telecommunication wireless radio spectrum 6G RAN AI NTN standardization updates repeated many times for navigation and page chrome only.</section>
          <footer>Copyright 2026 All rights reserved. Subscribe Sign in.</footer>
        </body></html>
        """
        item = NewsItem(
            news_id="n1",
            title="6G update",
            source="IEEE ComSoc News",
            published="2026-05-03",
            url="https://example.test/news",
        )
        client = CommunicationNewsClient()
        with patch.object(client, "_download", return_value=detail):
            client._enrich_item_from_detail_page(item)
        self.assertEqual(item.content_source, "")

    def test_itu_press_release_list_parsing(self):
        html = """
        <a href="/en">--> --> Committed to connecting the world --> Connecting the world and beyond</a>
        <a href="https://www.itu.int/en/mediacentre/Pages/PR-2026-03-25-AI-for-Good-Global-Summit.aspx">
          Geneva becomes world’s capital of AI in July for ITU’s AI for Good Global Summit
        </a><strong><br/>25 March 2026</strong> - Flagship summit to showcase AI breakthroughs
        <hr/>
        """
        client = CommunicationNewsClient()
        items = client._parse_html(
            NewsSource("ITU Press Releases", "https://www.itu.int/en/mediacentre/Pages/all-pr.aspx"),
            html,
        )
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].published, "2026-03-25")
        self.assertIn("AI for Good", items[0].title)
        self.assertNotIn("Committed to connecting", items[0].title)

    def test_detail_fetch_failure_keeps_list_item(self):
        html = """
        <div class="card">
          <h4><a class="card__title-link" href="/about/news/no-date">
            <span>O-RAN Unveiled: A Deep Dive into Open Radio Access Network Technology</span>
          </a></h4>
        </div>
        """
        client = CommunicationNewsClient()
        with patch.object(client, "_download", side_effect=RuntimeError("network")):
            items = client._parse_html(NewsSource("IEEE ComSoc News", "https://www.comsoc.org/about/news"), html)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].published, "")


if __name__ == "__main__":
    unittest.main()
