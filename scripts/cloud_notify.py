"""CLI entrypoint for AJstock GitHub Actions cloud A-share reminders."""

from __future__ import annotations

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from positive_bias.services.cloud_notify import run_cloud_reminder
from positive_bias.services.config import load_config, with_runtime_overrides


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run AJstock A-share reminder and send Gmail/SMTP email."
    )
    parser.add_argument("--config", help="Path to config.json")
    parser.add_argument(
        "--session",
        choices=("auto", "pre_open", "pre_close"),
        default="auto",
        help="Reminder window (auto chooses pre_open before 12:00 CST, else pre_close).",
    )
    parser.add_argument(
        "--watchlist",
        default=os.path.join(PROJECT_ROOT, "watchlist.txt"),
        help="Path to watchlist.txt",
    )
    parser.add_argument("--workers", type=int, default=12, help="Scanner concurrency")
    parser.add_argument("--limit", type=int, help="Limit universe scan to N stocks")
    parser.add_argument(
        "--skip-full-scan",
        action="store_true",
        help="Skip full-market scan and only evaluate watchlist.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Run even if today is not an A-share trading day.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate reports without sending email.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    cfg = with_runtime_overrides(cfg, max_workers=args.workers)
    stock_list_env = (os.environ.get("STOCK_LIST") or "").strip()
    result = run_cloud_reminder(
        cfg,
        session=args.session,
        watchlist_path=None if stock_list_env else args.watchlist,
        watchlist_raw=stock_list_env or None,
        force=args.force,
        dry_run=args.dry_run,
        skip_full_scan=args.skip_full_scan,
        scan_limit=args.limit,
    )
    if result.get("skipped"):
        print(result["reason"])
        return 0
    print(f"Subject: {result['subject']}")
    print(
        f"Mode={result['session_mode']} | Watchlist={result['watchlist_count']} | "
        f"Candidates={result['candidates_count']} | LLM={result['llm_used']} | "
        f"EmailSent={result['email_sent']}"
    )
    if result.get("llm_error"):
        print(f"LLM Warning: {result['llm_error']}", file=sys.stderr)
    print(f"Markdown: {result['md_path']}")
    print(f"HTML: {result['html_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
