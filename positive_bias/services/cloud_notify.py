"""Cloud scheduled runner, watchlist evaluator, and Gmail/SMTP email delivery."""

from __future__ import annotations

import copy
import html
import os
import re
import smtplib
from datetime import datetime
from email.header import Header
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr
from typing import Any
from zoneinfo import ZoneInfo

from positive_bias.core.calendar import is_trading_day
from positive_bias.core.filter_rules import evaluate_filters
from positive_bias.core.models import Stock
from positive_bias.core.signal_rules import evaluate_signal
from positive_bias.data.universe import load_universe
from positive_bias.services.concepts import load_concept_counts
from positive_bias.services.config import resolve_path
from positive_bias.services.llm import analyze as run_llm_analyze
from positive_bias.services.paper import account_equity, load_account
from positive_bias.services.planner import plan_buys
from positive_bias.services.scanner import (
    build_event_provider,
    build_market_provider,
    run_scan,
)
from positive_bias.services.storage import data_dir, write_json_artifact


SMTP_PRESETS: dict[str, tuple[str, int, bool]] = {
    "gmail.com": ("smtp.gmail.com", 587, False),
    "googlemail.com": ("smtp.gmail.com", 587, False),
    "qq.com": ("smtp.qq.com", 465, True),
    "foxmail.com": ("smtp.qq.com", 465, True),
    "163.com": ("smtp.163.com", 465, True),
    "126.com": ("smtp.126.com", 465, True),
    "outlook.com": ("smtp-mail.outlook.com", 587, False),
    "hotmail.com": ("smtp-mail.outlook.com", 587, False),
}

SESSION_LABELS = {
    "pre_open": "开盘前参考",
    "pre_close": "收盘前30分参考",
}


def normalize_a_share_code(raw: str) -> str | None:
    """Normalize a 6-digit or prefixed A-share stock code into sh/sz/bj + 6 digits."""
    cleaned = re.sub(r"\.(SH|SZ|BJ)$", "", str(raw or "").strip(), flags=re.IGNORECASE)
    lower = cleaned.lower()
    if lower.startswith(("sh", "sz", "bj")) and len(lower) == 8 and lower[2:].isdigit():
        return lower
    if len(lower) == 6 and lower.isdigit():
        if lower.startswith(("5", "6", "9")):
            return f"sh{lower}"
        if lower.startswith(("8", "4", "92")):
            return f"bj{lower}"
        return f"sz{lower}"
    return None


def parse_watchlist(
    *,
    path: str | None = None,
    raw_text: str | None = None,
    universe_stocks: list[Stock] | None = None,
) -> list[Stock]:
    """Parse watchlist codes from raw text or a file, enriching names from universe."""
    text = raw_text
    if text is None and path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
    if not text:
        return []

    name_by_code: dict[str, str] = {}
    for stock in universe_stocks or []:
        name_by_code[stock.code.lower()] = stock.name
        name_by_code[stock.code6] = stock.name

    seen: set[str] = set()
    stocks: list[Stock] = []
    for line in text.splitlines():
        code_part, _, comment_part = line.partition("#")
        stripped = code_part.strip()
        if not stripped:
            continue
        tokens = [tok for tok in re.split(r"[\s,;，；]+", stripped) if tok]
        fallback_name = comment_part.strip() if len(tokens) == 1 else ""
        for token in tokens:
            code = normalize_a_share_code(token)
            if not code or code in seen:
                continue
            seen.add(code)
            name = name_by_code.get(code) or name_by_code.get(code[2:]) or fallback_name
            stocks.append(Stock(code=code, name=name))
    return stocks


def resolve_session_mode(session: str, now_dt: datetime) -> str:
    """Resolve 'auto' into 'pre_open' or 'pre_close' based on market local hour."""
    if session in SESSION_LABELS:
        return session
    if session != "auto":
        raise ValueError(f"Unsupported session mode: {session}")
    return "pre_open" if now_dt.hour < 12 else "pre_close"


def apply_deepseek_env(cfg: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Configure cfg to use DeepSeek (OpenAI-compatible) if API key is in env."""
    out = copy.deepcopy(cfg)
    deepseek_key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    openai_key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    if deepseek_key:
        api_key_env = "DEEPSEEK_API_KEY"
        default_base = "https://api.deepseek.com/v1"
        default_model = "deepseek-chat"
    elif openai_key:
        api_key_env = "OPENAI_API_KEY"
        default_base = "https://api.openai.com/v1"
        default_model = "gpt-4o-mini"
    else:
        return out, False

    base_url = (
        os.environ.get("DEEPSEEK_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or default_base
    ).strip()
    model = (
        os.environ.get("DEEPSEEK_MODEL")
        or os.environ.get("OPENAI_MODEL")
        or default_model
    ).strip()
    fallback_model = (os.environ.get("DEEPSEEK_FALLBACK_MODEL") or "").strip()

    llm_cfg = out.setdefault("llm", {})
    llm_cfg["enabled"] = True
    llm_cfg["active_provider"] = "third_party"
    llm_cfg["provider"] = "third_party"
    third_party = llm_cfg.setdefault("third_party", {})
    third_party["base_url"] = base_url
    third_party["model"] = model
    third_party["fallback_model"] = fallback_model
    third_party["api_key_env"] = api_key_env
    return out, True


def evaluate_watchlist(
    cfg: dict[str, Any],
    stocks: list[Stock],
    market_provider: Any,
    event_provider: Any,
    concept_counts: dict[str, int],
) -> list[dict[str, Any]]:
    """Evaluate positive-bias metrics and filter status for user watchlist stocks."""
    if not stocks:
        return []
    kline_count = int(cfg.get("data", {}).get("kline_count", 90))
    max_chase = float(cfg.get("entry", {}).get("max_chase_pct", 2.0))
    rows: list[dict[str, Any]] = []
    for stock in stocks:
        try:
            bars = market_provider.fetch_bars(stock, kline_count)
            signal = evaluate_signal(stock, bars, cfg)
            failed_checks = [
                check.reason or check.name
                for check in signal.checks
                if not check.passed
            ]
            filter_passed = None
            filter_reasons: list[str] = []
            if signal.passed:
                events = event_provider.fetch_events(stock, signal.signal_date)
                filt = evaluate_filters(
                    stock,
                    bars,
                    events,
                    cfg,
                    concept_counts.get(stock.code6),
                )
                filter_passed = filt.passed
                filter_reasons = [
                    check.reason or check.name
                    for check in filt.checks
                    if not check.passed
                ]
            metrics = dict(signal.metrics or {})
            close_price = float(metrics.get("close") or 0.0)
            rows.append(
                {
                    "code": stock.code,
                    "name": stock.name,
                    "bar_date": metrics.get("bar_date") or "",
                    "close": close_price,
                    "ma20_bias_pct": metrics.get("ma20_bias_pct"),
                    "ma60_bias_pct": metrics.get("ma60_bias_pct"),
                    "amount_ratio": metrics.get("amount_ratio"),
                    "avg_amount_20d_yi": metrics.get("avg_amount_20d_yi"),
                    "signal_passed": signal.passed,
                    "filter_passed": filter_passed,
                    "max_entry_price": round(close_price * (1 + max_chase / 100.0), 2)
                    if close_price > 0
                    else None,
                    "reasons": filter_reasons if signal.passed else failed_checks,
                    "error": "",
                }
            )
        except Exception as exc:  # noqa: BLE001 - isolate single-stock fetch errors
            rows.append(
                {
                    "code": stock.code,
                    "name": stock.name,
                    "bar_date": "",
                    "close": None,
                    "ma20_bias_pct": None,
                    "ma60_bias_pct": None,
                    "amount_ratio": None,
                    "avg_amount_20d_yi": None,
                    "signal_passed": False,
                    "filter_passed": None,
                    "max_entry_price": None,
                    "reasons": [],
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return rows


def _fmt_num(value: Any, fmt: str, suffix: str = "") -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):{fmt}}{suffix}"
    except (TypeError, ValueError):
        return "-"


def build_reminder_report(
    cfg: dict[str, Any],
    *,
    session_mode: str,
    market_now: datetime,
    watchlist_rows: list[dict[str, Any]],
    scan_result: dict[str, Any] | None,
    buy_plan: dict[str, Any] | None,
    llm_result: dict[str, Any] | None = None,
    llm_error: str | None = None,
) -> tuple[str, str, str]:
    """Render subject, Markdown body, and HTML body for Gmail/QQ email notification."""
    label = SESSION_LABELS.get(session_mode, session_mode)
    date_str = market_now.strftime("%Y-%m-%d")
    time_str = market_now.strftime("%Y-%m-%d %H:%M")
    candidates = (scan_result or {}).get("candidates") or []
    plans = (buy_plan or {}).get("plans") or []
    summary = (scan_result or {}).get("summary") or {}
    data_date = (scan_result or {}).get("data_date") or (
        watchlist_rows[0].get("bar_date") if watchlist_rows else ""
    ) or "未知"

    subject = (
        f"[AJstock {label}] {date_str} · 正乖离候选 {len(candidates)} 只 · 自选 {len(watchlist_rows)} 只"
    )

    intro = (
        "开盘前参考：以下基于最新已完成交易日行情生成今日开盘限价买入参考（开盘前30分钟内，追价上限为信号收盘价 +2%）及自选股状态。"
        if session_mode == "pre_open"
        else "收盘前半小时参考：以下基于盘中最新行情预览正乖离信号候选、尾盘追价上限及自选股状态，供 15:00 收盘前决策参考。"
    )

    md_lines = [
        f"# AJstock {label} · {date_str}",
        "",
        f"- 生成时间：`{time_str}` (Asia/Shanghai)",
        f"- 主数据日：`{data_date}`",
        f"- 全市场扫描：Universe {summary.get('universe', 0)} 只 / 信号通过 {summary.get('signal_passed', 0)} 只 / 最终候选 {len(candidates)} 只",
        "",
        f"> {intro}",
        "",
        "## 一、自选股正乖离状态",
        "",
    ]

    if not watchlist_rows:
        md_lines.append("暂未配置自选股（请编辑 `watchlist.txt`）。")
    else:
        md_lines.extend(
            [
                "| 代码 | 名称 | 最新价 | MA20乖离 | MA60乖离 | 成交额量比 | 信号/过滤 | 追价上限 | 说明 |",
                "|---|---|---:|---:|---:|---:|---|---:|---|",
            ]
        )
        for row in watchlist_rows:
            if row.get("error"):
                status = "取数失败"
                note = row["error"]
            elif row.get("signal_passed") and row.get("filter_passed"):
                status = "通过"
                note = "符合正乖离与事件过滤"
            elif row.get("signal_passed"):
                status = "信号过/过滤否"
                note = "；".join(row.get("reasons") or [])
            else:
                status = "未触发"
                note = "；".join((row.get("reasons") or [])[:3])
            md_lines.append(
                "| {code} | {name} | {close} | {d20} | {d60} | {ratio} | {status} | {cap} | {note} |".format(
                    code=row.get("code", ""),
                    name=row.get("name") or "-",
                    close=_fmt_num(row.get("close"), ".2f"),
                    d20=_fmt_num(row.get("ma20_bias_pct"), "+.2f", "%"),
                    d60=_fmt_num(row.get("ma60_bias_pct"), "+.2f", "%"),
                    ratio=_fmt_num(row.get("amount_ratio"), ".2f"),
                    status=status,
                    cap=_fmt_num(row.get("max_entry_price"), ".2f"),
                    note=note.replace("|", "/"),
                )
            )

    md_lines.extend(["", "## 二、全市场正乖离候选（Top 15）", ""])
    if not candidates:
        md_lines.append("当前无通过正乖离信号与事件过滤的候选标的。")
    else:
        md_lines.extend(
            [
                "| 代码 | 名称 | 最新价 | MA20乖离 | MA60乖离 | 成交额量比 | 追价上限 |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for item in candidates[:15]:
            metrics = (item.get("signal") or {}).get("metrics") or {}
            md_lines.append(
                "| {code} | {name} | {close} | {d20} | {d60} | {ratio} | {cap} |".format(
                    code=item.get("code", ""),
                    name=item.get("name", ""),
                    close=_fmt_num(metrics.get("close"), ".2f"),
                    d20=_fmt_num(metrics.get("ma20_bias_pct"), "+.2f", "%"),
                    d60=_fmt_num(metrics.get("ma60_bias_pct"), "+.2f", "%"),
                    ratio=_fmt_num(metrics.get("amount_ratio"), ".2f"),
                    cap=_fmt_num(item.get("max_entry_price"), ".2f"),
                )
            )

    if plans:
        md_lines.extend(["", "## 三、限价买入计划参考", ""])
        for plan in plans[:10]:
            md_lines.append(
                f"- `{plan['code']}` {plan.get('name', '')}: 建议数量 `{plan['quantity']}` 股，"
                f"限价 `<= {plan['max_entry_price']:.2f}` 元，窗口 `{plan['buy_window_minutes']}` 分钟"
            )

    md_lines.extend(["", "## 四、DeepSeek 智能研判", ""])
    if llm_result and isinstance(llm_result.get("analysis"), dict):
        analysis = llm_result["analysis"]
        md_lines.append(f"- 使用模型：`{llm_result.get('model_used', '')}`")
        md_lines.append(f"- 市场状态：`{analysis.get('market_regime', 'unknown')}`")
        if analysis.get("summary"):
            md_lines.append(f"- 综合摘要：{analysis['summary']}")
        for item in (analysis.get("trade_advice") or [])[:10]:
            md_lines.append(
                f"  - `{item.get('code', '')}` {item.get('name', '')}: "
                f"**{item.get('action', '')}**（建议比例 {item.get('buy_ratio_pct', '-')}%）— {item.get('reason', '')}"
            )
    elif llm_error:
        md_lines.append(f"- DeepSeek 分析未完成：{llm_error}")
    else:
        md_lines.append("- 未配置 `DEEPSEEK_API_KEY`，本次仅输出量化规则参考。")

    md_lines.extend(
        [
            "",
            "---",
            "*注：本邮件由 GitHub Actions 自动生成，仅作策略研究与交易参考，不构成投资建议，系统不会自动提交真实券商订单。*",
        ]
    )
    md_body = "\n".join(md_lines) + "\n"

    # Build clean HTML email body
    wl_html_rows = []
    for row in watchlist_rows:
        if row.get("error"):
            status = "取数失败"
            note = row["error"]
        elif row.get("signal_passed") and row.get("filter_passed"):
            status = '<span style="color:#15803d;font-weight:bold;">通过</span>'
            note = "符合正乖离与事件过滤"
        elif row.get("signal_passed"):
            status = '<span style="color:#b45309;font-weight:bold;">过滤否决</span>'
            note = "；".join(row.get("reasons") or [])
        else:
            status = "未触发"
            note = "；".join((row.get("reasons") or [])[:3])
        wl_html_rows.append(
            "<tr>"
            f"<td>{html.escape(str(row.get('code', '')))}</td>"
            f"<td>{html.escape(str(row.get('name') or '-'))}</td>"
            f"<td style='text-align:right'>{_fmt_num(row.get('close'), '.2f')}</td>"
            f"<td style='text-align:right'>{_fmt_num(row.get('ma20_bias_pct'), '+.2f', '%')}</td>"
            f"<td style='text-align:right'>{_fmt_num(row.get('ma60_bias_pct'), '+.2f', '%')}</td>"
            f"<td style='text-align:right'>{_fmt_num(row.get('amount_ratio'), '.2f')}</td>"
            f"<td>{status}</td>"
            f"<td style='text-align:right'>{_fmt_num(row.get('max_entry_price'), '.2f')}</td>"
            f"<td>{html.escape(str(note))}</td>"
            "</tr>"
        )

    cand_html_rows = []
    for item in candidates[:15]:
        metrics = (item.get("signal") or {}).get("metrics") or {}
        cand_html_rows.append(
            "<tr>"
            f"<td>{html.escape(str(item.get('code', '')))}</td>"
            f"<td>{html.escape(str(item.get('name', '')))}</td>"
            f"<td style='text-align:right'>{_fmt_num(metrics.get('close'), '.2f')}</td>"
            f"<td style='text-align:right'>{_fmt_num(metrics.get('ma20_bias_pct'), '+.2f', '%')}</td>"
            f"<td style='text-align:right'>{_fmt_num(metrics.get('ma60_bias_pct'), '+.2f', '%')}</td>"
            f"<td style='text-align:right'>{_fmt_num(metrics.get('amount_ratio'), '.2f')}</td>"
            f"<td style='text-align:right'>{_fmt_num(item.get('max_entry_price'), '.2f')}</td>"
            "</tr>"
        )

    plan_html = ""
    if plans:
        items_li = "".join(
            f"<li><code>{html.escape(str(p['code']))}</code> {html.escape(str(p.get('name', '')))}: "
            f"建议 <b>{p['quantity']}</b> 股，限价 &le; <b>{p['max_entry_price']:.2f}</b> 元，"
            f"窗口 {p['buy_window_minutes']} 分钟</li>"
            for p in plans[:10]
        )
        plan_html = f"<h3>三、限价买入计划参考</h3><ul>{items_li}</ul>"

    if llm_result and isinstance(llm_result.get("analysis"), dict):
        analysis = llm_result["analysis"]
        advice_li = "".join(
            f"<li><code>{html.escape(str(a.get('code', '')))}</code> "
            f"{html.escape(str(a.get('name', '')))}: "
            f"<b>{html.escape(str(a.get('action', '')))}</b>"
            f"（比例 {html.escape(str(a.get('buy_ratio_pct', '-')))}%）— "
            f"{html.escape(str(a.get('reason', '')))}</li>"
            for a in (analysis.get("trade_advice") or [])[:10]
        )
        llm_html = (
            f"<p><b>模型：</b>{html.escape(str(llm_result.get('model_used', '')))} · "
            f"<b>市场状态：</b>{html.escape(str(analysis.get('market_regime', 'unknown')))}</p>"
            f"<p>{html.escape(str(analysis.get('summary') or ''))}</p>"
            + (f"<ul>{advice_li}</ul>" if advice_li else "")
        )
    elif llm_error:
        llm_html = f"<p style='color:#b45309'>DeepSeek 分析未完成：{html.escape(llm_error)}</p>"
    else:
        llm_html = "<p style='color:#6b7280'>未配置 DEEPSEEK_API_KEY，本次仅输出量化规则参考。</p>"

    html_body = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#171717;line-height:1.55;margin:0;padding:16px;background:#f8fafc}}
.box{{max-width:920px;margin:0 auto;background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:20px}}
h2{{margin:0 0 8px;border-bottom:2px solid #dc2626;padding-bottom:8px}}
h3{{margin:20px 0 8px;font-size:16px}}
.meta{{color:#4b5563;font-size:13px;margin-bottom:12px}}
.note{{background:#fff7ed;border-left:4px solid #ea580c;padding:10px 12px;font-size:13px;margin:12px 0}}
table{{width:100%;border-collapse:collapse;font-size:13px;margin-top:6px}}
th,td{{border:1px solid #e5e7eb;padding:6px 8px;text-align:left}}
th{{background:#f9fafb;font-weight:600}}
.foot{{margin-top:20px;font-size:12px;color:#6b7280;border-top:1px solid #e5e7eb;padding-top:10px}}
</style></head><body><div class="box">
<h2>AJstock {html.escape(label)} · {html.escape(date_str)}</h2>
<div class="meta">生成时间：{html.escape(time_str)} (Asia/Shanghai) ｜ 主数据日：{html.escape(str(data_date))} ｜ Universe {summary.get('universe', 0)} 只 / 信号 {summary.get('signal_passed', 0)} 只 / 候选 {len(candidates)} 只</div>
<div class="note">{html.escape(intro)}</div>
<h3>一、自选股正乖离状态</h3>
<table><thead><tr><th>代码</th><th>名称</th><th>最新价</th><th>MA20乖离</th><th>MA60乖离</th><th>量比</th><th>状态</th><th>追价上限</th><th>说明</th></tr></thead>
<tbody>{''.join(wl_html_rows) or '<tr><td colspan="9">暂未配置自选股</td></tr>'}</tbody></table>
<h3>二、全市场正乖离候选（Top 15）</h3>
<table><thead><tr><th>代码</th><th>名称</th><th>最新价</th><th>MA20乖离</th><th>MA60乖离</th><th>量比</th><th>追价上限</th></tr></thead>
<tbody>{''.join(cand_html_rows) or '<tr><td colspan="7">当前无候选标的</td></tr>'}</tbody></table>
{plan_html}
<h3>四、DeepSeek 智能研判</h3>
{llm_html}
<div class="foot">由 GitHub Actions 自动生成，仅作策略研究与参考依据，不构成投资建议。</div>
</div></body></html>"""

    return subject, md_body, html_body


def infer_smtp_settings(
    sender: str,
    *,
    smtp_host: str | None = None,
    smtp_port: int | None = None,
    use_ssl: bool | None = None,
) -> tuple[str, int, bool]:
    domain = sender.rsplit("@", 1)[-1].lower().strip() if "@" in sender else ""
    preset = SMTP_PRESETS.get(domain, ("smtp.gmail.com", 587, False))
    host = (smtp_host or "").strip() or preset[0]
    port = int(smtp_port) if smtp_port else preset[1]
    ssl_flag = preset[2] if use_ssl is None else bool(use_ssl)
    return host, port, ssl_flag


def send_email_smtp(
    *,
    sender: str,
    password: str,
    receivers: list[str],
    subject: str,
    text_body: str,
    html_body: str,
    sender_name: str = "AJstock 量化助手",
    smtp_host: str | None = None,
    smtp_port: int | None = None,
    use_ssl: bool | None = None,
    timeout: float = 30.0,
) -> None:
    """Send an HTML + plain-text email via SMTP (supports Gmail STARTTLS & SSL)."""
    if not sender or not password:
        raise ValueError("EMAIL_SENDER and EMAIL_PASSWORD must both be configured")
    targets = [addr.strip() for addr in receivers if addr.strip()] or [sender]
    host, port, ssl_flag = infer_smtp_settings(
        sender,
        smtp_host=smtp_host,
        smtp_port=smtp_port,
        use_ssl=use_ssl,
    )

    msg = MIMEMultipart("alternative")
    msg["From"] = formataddr((str(Header(sender_name, "utf-8")), sender))
    msg["To"] = ", ".join(targets)
    msg["Subject"] = str(Header(subject, "utf-8"))
    msg.attach(MIMEText(text_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    if ssl_flag:
        with smtplib.SMTP_SSL(host, port, timeout=timeout) as server:
            server.login(sender, password)
            server.sendmail(sender, targets, msg.as_string())
    else:
        with smtplib.SMTP(host, port, timeout=timeout) as server:
            server.ehlo()
            server.starttls()
            server.ehlo()
            server.login(sender, password)
            server.sendmail(sender, targets, msg.as_string())


def run_cloud_reminder(
    cfg: dict[str, Any],
    *,
    session: str = "auto",
    watchlist_path: str | None = None,
    watchlist_raw: str | None = None,
    force: bool = False,
    dry_run: bool = False,
    skip_full_scan: bool = False,
    scan_limit: int | None = None,
) -> dict[str, Any]:
    """Execute trading-day check, scan, watchlist evaluation, LLM review, and email."""
    tz = ZoneInfo(str(cfg.get("timezone", "Asia/Shanghai")))
    market_now = datetime.now(tz)
    if not force and not is_trading_day(market_now.date(), cfg):
        return {
            "skipped": True,
            "reason": f"{market_now.date().isoformat()} 非 A 股交易日，已跳过",
            "market_now": market_now.isoformat(timespec="seconds"),
        }

    session_mode = resolve_session_mode(session, market_now)
    cfg_runtime, has_llm_key = apply_deepseek_env(cfg)

    universe_path = resolve_path(
        cfg_runtime.get("universe", {}).get("path", "data/universe_hs.json")
    )
    universe_stocks = (
        load_universe(universe_path, cfg_runtime)
        if universe_path and os.path.exists(universe_path)
        else []
    )
    watchlist_stocks = parse_watchlist(
        path=watchlist_path,
        raw_text=watchlist_raw,
        universe_stocks=universe_stocks,
    )

    scan_result = None
    buy_plan = None
    if not skip_full_scan:
        scan_result = run_scan(
            cfg_runtime,
            limit=scan_limit,
            force_stale=True,
        )
        pending = {
            "data_date": scan_result.get("data_date"),
            "items": scan_result.get("candidates") or [],
        }
        account_path = os.path.join(data_dir(cfg_runtime), "paper_account.json")
        positions: list[dict[str, Any]] = []
        capital = float(cfg_runtime.get("paper", {}).get("initial_cash", 1_000_000))
        if os.path.exists(account_path):
            account = load_account(cfg_runtime)
            positions = [
                dict(v, code=k)
                for k, v in (account.get("positions") or {}).items()
                if isinstance(v, dict)
            ]
            eq = account_equity(account)
            if eq > 0:
                capital = eq
        buy_plan = plan_buys(
            pending,
            cfg_runtime,
            capital=capital,
            existing_positions=positions,
        )
        write_json_artifact(cfg_runtime, "buy_plan_latest.json", buy_plan)

    market_provider = build_market_provider(cfg_runtime)
    event_provider = build_event_provider(cfg_runtime)
    concept_counts = load_concept_counts(cfg_runtime.get("concept", {}).get("json_path"))
    watchlist_rows = evaluate_watchlist(
        cfg_runtime,
        watchlist_stocks,
        market_provider,
        event_provider,
        concept_counts,
    )

    llm_result = None
    llm_error = None
    if has_llm_key:
        try:
            focus = "trade" if session_mode == "pre_open" else "all"
            llm_result = run_llm_analyze(cfg_runtime, focus=focus)
        except Exception as exc:  # noqa: BLE001 - degrade gracefully to quant email
            llm_error = f"{type(exc).__name__}: {exc}"

    subject, md_body, html_body = build_reminder_report(
        cfg_runtime,
        session_mode=session_mode,
        market_now=market_now,
        watchlist_rows=watchlist_rows,
        scan_result=scan_result,
        buy_plan=buy_plan,
        llm_result=llm_result,
        llm_error=llm_error,
    )

    out_dir = data_dir(cfg_runtime)
    os.makedirs(out_dir, exist_ok=True)
    md_path = os.path.join(out_dir, "cloud_reminder_latest.md")
    html_path = os.path.join(out_dir, "cloud_reminder_latest.html")
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write(md_body)
    with open(html_path, "w", encoding="utf-8") as handle:
        handle.write(html_body)

    email_sent = False
    if not dry_run:
        sender = (os.environ.get("EMAIL_SENDER") or "").strip()
        password = (os.environ.get("EMAIL_PASSWORD") or "").strip()
        receivers_raw = (os.environ.get("EMAIL_RECEIVERS") or "").strip()
        receivers = [r.strip() for r in receivers_raw.split(",") if r.strip()]
        if sender and password:
            smtp_port_env = (os.environ.get("SMTP_PORT") or "").strip()
            send_email_smtp(
                sender=sender,
                password=password,
                receivers=receivers or [sender],
                subject=subject,
                text_body=md_body,
                html_body=html_body,
                smtp_host=os.environ.get("SMTP_HOST"),
                smtp_port=int(smtp_port_env) if smtp_port_env else None,
            )
            email_sent = True

    return {
        "skipped": False,
        "session_mode": session_mode,
        "subject": subject,
        "watchlist_count": len(watchlist_rows),
        "candidates_count": len((scan_result or {}).get("candidates") or []),
        "llm_used": bool(llm_result),
        "llm_error": llm_error,
        "email_sent": email_sent,
        "md_path": md_path,
        "html_path": html_path,
    }
