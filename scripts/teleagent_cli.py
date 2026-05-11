from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from teleagent.agent import TeleAgent
from teleagent.storage import LocalStore


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="TeleAgent CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Parse and add a PDF to the knowledge base")
    ingest.add_argument("--pdf", required=True, help="Path to PDF")

    ask = sub.add_parser("ask", help="Ask the local knowledge base")
    ask.add_argument("question")
    ask.add_argument("--limit", type=int, default=5)

    recent = sub.add_parser("recent-papers", help="Search recent IEEE or arXiv communication papers")
    recent.add_argument("--days", type=int, default=30)
    recent.add_argument("--limit", type=int, default=10)
    recent.add_argument("--source", choices=["ieee", "arxiv"], default="ieee")

    sub.add_parser("news", help="Summarize 5 valuable communication news items from the last 7 days")

    sub.add_parser("reindex", help="Rebuild the vector index from all locally stored papers")

    list_papers = sub.add_parser("list-papers", help="List local papers")
    list_papers.add_argument("--json", action="store_true")

    args = parser.parse_args()
    agent = TeleAgent()

    if args.command == "ingest":
        record = agent.ingest_pdf(Path(args.pdf))
        print(json.dumps(record.summary, ensure_ascii=False, indent=2))
        print(f"\nPaper ID: {record.metadata.paper_id}")
        print(f"Primary topic: {record.metadata.primary_topic}")
        print(f"Tags: {', '.join(record.metadata.tags)}")
        return 0

    if args.command == "ask":
        answer = agent.ask(args.question, limit=args.limit)
        print(answer["answer"])
        return 0

    if args.command == "recent-papers":
        if args.source == "ieee":
            papers = agent.search_recent_ieee_papers(days=args.days, limit=args.limit)
        else:
            papers = agent.search_recent_papers(days=args.days, limit=args.limit)
        if not papers:
            if args.source == "ieee" and agent.ieee.last_error:
                print(agent.ieee.last_error)
            else:
                print(f"No recent {args.source} papers found.")
            return 0
        for paper in papers:
            brief = agent.brief_paper(paper)
            print(f"[{brief['published']}] {brief['title']}")
            if args.source == "ieee":
                print(f"  Publication: {brief.get('publication', '')}")
                print(f"  中文摘要: {brief.get('abstract_zh', '')}")
                print(f"  一句话总结: {brief.get('one_sentence', '')}")
            else:
                print(f"  {brief['one_sentence']}")
            print(f"  {brief['url']}\n")
        return 0

    if args.command == "news":
        items = agent.search_recent_valuable_news(days=7, limit=5)
        print(agent.summarize_recent_news(items, days=7))
        return 0

    if args.command == "reindex":
        if not agent.kb.vector_index.available:
            print("向量索引不可用：请检查 DASHSCOPE_API_KEY 和 chromadb 安装。")
            return 1
        records = LocalStore().list_papers()
        if not records:
            print("本地知识库为空。")
            return 0
        for record in records:
            try:
                agent.kb.add_paper(record)
            except Exception as exc:
                print(f"重建失败 {record.metadata.paper_id}: {exc}")
                continue
            print(f"已重建：{record.metadata.paper_id} {record.metadata.title}")
        print(f"完成，共处理 {len(records)} 篇论文。")
        return 0

    if args.command == "list-papers":
        papers = LocalStore().list_papers()
        if args.json:
            print(json.dumps([paper.metadata.__dict__ for paper in papers], ensure_ascii=False, indent=2))
        else:
            for paper in papers:
                print(f"{paper.metadata.paper_id}\t{paper.metadata.title}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
