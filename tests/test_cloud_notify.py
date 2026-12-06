"""Unit tests for AJstock cloud reminder, watchlist parsing, and SMTP helper."""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

from positive_bias.core.models import Bar, Stock
from positive_bias.services.cloud_notify import (
    apply_deepseek_env,
    build_reminder_report,
    evaluate_watchlist,
    infer_smtp_settings,
    normalize_a_share_code,
    parse_watchlist,
    resolve_session_mode,
    run_cloud_reminder,
    send_email_smtp,
)
from positive_bias.services.config import load_config


class CloudNotifyTests(unittest.TestCase):
    def test_normalize_and_parse_watchlist_dedupes_and_enriches_names(self) -> None:
        self.assertEqual(normalize_a_share_code("600519"), "sh600519")
        self.assertEqual(normalize_a_share_code("300750.SZ"), "sz300750")
        self.assertEqual(normalize_a_share_code("002594"), "sz002594")
        self.assertEqual(normalize_a_share_code("830799"), "bj830799")
        self.assertIsNone(normalize_a_share_code("invalid"))

        universe = [
            Stock(code="sh600519", name="贵州茅台"),
            Stock(code="sz300750", name="宁德时代"),
        ]
        raw = """
        # 我的自选股
        600519, 300750
        sh600519  # 重复应去重
        002465  # 海格通信
        """
        parsed = parse_watchlist(raw_text=raw, universe_stocks=universe)
        self.assertEqual([s.code for s in parsed], ["sh600519", "sz300750", "sz002465"])
        self.assertEqual(parsed[0].name, "贵州茅台")
        self.assertEqual(parsed[1].name, "宁德时代")
        self.assertEqual(parsed[2].name, "海格通信")

    def test_resolve_session_mode(self) -> None:
        tz = ZoneInfo("Asia/Shanghai")
        self.assertEqual(
            resolve_session_mode("auto", datetime(2026, 12, 7, 8, 50, tzinfo=tz)),
            "pre_open",
        )
        self.assertEqual(
            resolve_session_mode("auto", datetime(2026, 12, 7, 14, 20, tzinfo=tz)),
            "pre_close",
        )
        self.assertEqual(
            resolve_session_mode("pre_open", datetime(2026, 12, 7, 14, 20, tzinfo=tz)),
            "pre_open",
        )

    def test_apply_deepseek_env(self) -> None:
        cfg = load_config()
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "sk-test-ds"}, clear=False):
            updated, enabled = apply_deepseek_env(cfg)
        self.assertTrue(enabled)
        self.assertEqual(updated["llm"]["active_provider"], "third_party")
        self.assertEqual(
            updated["llm"]["third_party"]["base_url"], "https://api.deepseek.com/v1"
        )
        self.assertEqual(updated["llm"]["third_party"]["model"], "deepseek-chat")
        self.assertEqual(updated["llm"]["third_party"]["api_key_env"], "DEEPSEEK_API_KEY")

    def test_infer_smtp_settings_gmail_and_send(self) -> None:
        host, port, ssl_flag = infer_smtp_settings("user@gmail.com")
        self.assertEqual((host, port, ssl_flag), ("smtp.gmail.com", 587, False))

        smtp_instance = MagicMock()
        smtp_cm = MagicMock()
        smtp_cm.__enter__.return_value = smtp_instance
        with patch("smtplib.SMTP", return_value=smtp_cm) as smtp_cls:
            send_email_smtp(
                sender="user@gmail.com",
                password="app-password",
                receivers=["123456@qq.com"],
                subject="测试主题",
                text_body="纯文本",
                html_body="<p>HTML</p>",
            )
        smtp_cls.assert_called_once_with("smtp.gmail.com", 587, timeout=30.0)
        smtp_instance.starttls.assert_called_once()
        smtp_instance.login.assert_called_once_with("user@gmail.com", "app-password")
        smtp_instance.sendmail.assert_called_once()

    def test_evaluate_watchlist_and_render_report(self) -> None:
        cfg = load_config()
        bars = [
            Bar(
                date=f"2026-10-{(i % 28) + 1:02d}",
                open=10.0,
                high=10.5,
                low=9.8,
                close=10.2,
                volume=100000,
                amount=2e8,
            )
            for i in range(65)
        ]
        market_provider = MagicMock()
        market_provider.fetch_bars.return_value = bars
        event_provider = MagicMock()
        rows = evaluate_watchlist(
            cfg,
            [Stock(code="sh600519", name="贵州茅台")],
            market_provider,
            event_provider,
            {},
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["code"], "sh600519")
        self.assertIsNotNone(rows[0]["max_entry_price"])

        tz = ZoneInfo("Asia/Shanghai")
        subject, md_body, html_body = build_reminder_report(
            cfg,
            session_mode="pre_close",
            market_now=datetime(2026, 12, 7, 14, 20, tzinfo=tz),
            watchlist_rows=rows,
            scan_result={"data_date": "2026-12-07", "summary": {"universe": 10}, "candidates": []},
            buy_plan={"plans": []},
            llm_result={"model_used": "deepseek-chat", "analysis": {"market_regime": "neutral", "summary": "大盘震荡"}},
        )
        self.assertIn("收盘前30分参考", subject)
        self.assertIn("贵州茅台", md_body)
        self.assertIn("大盘震荡", html_body)

    def test_run_cloud_reminder_skips_non_trading_day(self) -> None:
        cfg = load_config()
        # 2026-12-06 is Sunday (non-trading day)
        with patch("positive_bias.services.cloud_notify.datetime") as dt_mock:
            dt_mock.now.return_value = datetime(2026, 12, 6, 9, 0, tzinfo=ZoneInfo("Asia/Shanghai"))
            res = run_cloud_reminder(cfg, session="auto", force=False, dry_run=True)
        self.assertTrue(res["skipped"])

    def test_run_cloud_reminder_dry_run_with_force(self) -> None:
        cfg = load_config()
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg.setdefault("data", {})["data_dir"] = tmpdir
            with patch("positive_bias.services.cloud_notify.build_market_provider") as mp_fn, \
                 patch("positive_bias.services.cloud_notify.build_event_provider"):
                mp = MagicMock()
                mp.fetch_bars.return_value = []
                mp_fn.return_value = mp
                res = run_cloud_reminder(
                    cfg,
                    session="pre_open",
                    watchlist_raw="600519",
                    force=True,
                    dry_run=True,
                    skip_full_scan=True,
                )
            self.assertFalse(res["skipped"])
            self.assertFalse(res["email_sent"])
            self.assertTrue(os.path.exists(res["md_path"]))
            self.assertTrue(os.path.exists(res["html_path"]))


if __name__ == "__main__":
    unittest.main()
