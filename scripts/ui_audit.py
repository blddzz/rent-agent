"""Legacy V1 UI/UX audit. Start the V1 backend with start.ps1 -LegacyV1.

Usage:
    uv run --with playwright python scripts/ui_audit.py
    uv run --with playwright python scripts/ui_audit.py --base-url http://127.0.0.1:4173 --api-url http://127.0.0.1:8081

Creates a temporary workspace for populated-state screenshots and deletes it on exit,
so existing user workspaces stay untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from playwright.sync_api import Page, sync_playwright

DOM_AUDIT_JS = r"""
() => {
  function parseRgba(str) {
    if (!str) return null;
    const m = str.match(/rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)/);
    if (!m) return null;
    return [Number(m[1]), Number(m[2]), Number(m[3]), m[4] === undefined ? 1 : Number(m[4])];
  }

  function composite(fg, bg) {
    const a = fg[3];
    return [
      fg[0] * a + bg[0] * (1 - a),
      fg[1] * a + bg[1] * (1 - a),
      fg[2] * a + bg[2] * (1 - a),
      1,
    ];
  }

  function effectiveBg(el) {
    const chain = [];
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const cs = getComputedStyle(cur);
      const rgba = parseRgba(cs.backgroundColor);
      if (rgba && rgba[3] > 0) chain.push(rgba);
      cur = cur.parentElement;
    }
    const isDark =
      document.documentElement.getAttribute('data-theme') === 'dark' ||
      (document.documentElement.getAttribute('data-theme') !== 'light' &&
        window.matchMedia('(prefers-color-scheme: dark)').matches);
    let base = isDark ? [0, 0, 0, 1] : [245, 245, 247, 1];
    for (let i = chain.length - 1; i >= 0; i--) {
      base = composite(chain[i], base);
    }
    return base;
  }

  function relLum(rgb) {
    const c = rgb.slice(0, 3).map((v) => {
      const s = v / 255;
      return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  }

  function contrastRatio(c1, c2) {
    const l1 = relLum(c1);
    const l2 = relLum(c2);
    return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
  }

  function isVisible(el) {
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden' || Number(cs.opacity) < 0.05) return false;
    const r = el.getBoundingClientRect();
    return r.width > 1 && r.height > 1;
  }

  function describeEl(el) {
    const tag = el.tagName.toLowerCase();
    const cls = typeof el.className === 'string'
      ? el.className.trim().split(/\s+/).filter(Boolean).slice(0, 3).join('.')
      : '';
    const txt = (el.innerText || el.getAttribute('aria-label') || '').trim().replace(/\s+/g, ' ').slice(0, 36);
    return `${tag}${cls ? '.' + cls : ''}${txt ? `("${txt}")` : ''}`;
  }

  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const horizontalOverflowPx = Math.max(0, Math.round(document.documentElement.scrollWidth - vw));

  const contrastIssues = [];
  const touchTargetIssues = [];
  const clippingIssues = [];
  const brokenImages = [];
  const radiusSet = new Set();
  const fontSizeSet = new Set();
  const primaryBlueButtons = [];

  const all = document.querySelectorAll('body *');
  for (const el of all) {
    if (!isVisible(el)) continue;
    const cs = getComputedStyle(el);
    const rect = el.getBoundingClientRect();

    // Collect design token spread on major UI elements
    if (['BUTTON', 'A', 'INPUT', 'SELECT', 'SECTION', 'ARTICLE', 'LI'].includes(el.tagName)) {
      if (cs.borderRadius && cs.borderRadius !== '0px') radiusSet.add(cs.borderRadius);
      fontSizeSet.add(cs.fontSize);
    }

    // Broken images
    if (el.tagName === 'IMG' && el.complete && el.naturalWidth === 0) {
      brokenImages.push({ src: el.src, alt: el.alt });
    }

    // Check interactive elements
    const isInteractive = ['BUTTON', 'A', 'INPUT', 'SELECT', 'TEXTAREA'].includes(el.tagName);
    const isDisabled = Boolean(el.disabled || el.getAttribute('aria-disabled') === 'true');

    // Count bright solid brand-blue primary buttons in viewport
    if ((el.tagName === 'BUTTON' || el.classList.contains('button-link')) && !isDisabled) {
      const bg = parseRgba(cs.backgroundColor);
      if (bg && bg[3] > 0.7 && bg[2] > 170 && bg[0] < 60 && rect.top < vh && rect.bottom > 0) {
        primaryBlueButtons.push(describeEl(el));
      }
    }

    // Touch targets on mobile
    if (
      vw <= 480 &&
      isInteractive &&
      !isDisabled &&
      !el.classList.contains('visually-hidden') &&
      !el.classList.contains('skip-link')
    ) {
      const isInlineLink = el.tagName === 'A' && cs.display === 'inline';
      if (!isInlineLink && (rect.height < 34 || rect.width < 34)) {
        touchTargetIssues.push({
          el: describeEl(el),
          w: Math.round(rect.width),
          h: Math.round(rect.height),
        });
      }
    }

    // Overflow / clipping outside viewport horizontally
    if (rect.right > vw + 4 && rect.left < vw && cs.position !== 'fixed') {
      const parentCs = el.parentElement ? getComputedStyle(el.parentElement) : null;
      const inScrollable = parentCs && ['auto', 'scroll'].includes(parentCs.overflowX);
      if (!inScrollable && el.tagName !== 'HTML' && el.tagName !== 'BODY') {
        clippingIssues.push({
          el: describeEl(el),
          right: Math.round(rect.right),
          vw,
        });
      }
    }

    // WCAG contrast check for direct text nodes
    let directText = '';
    for (const node of el.childNodes) {
      if (node.nodeType === 3) directText += node.nodeValue || '';
    }
    directText = directText.trim();
    if (!directText || isDisabled) continue;
    if (el.classList.contains('visually-hidden') || el.classList.contains('skip-link')) continue;

    const fgRaw = parseRgba(cs.color);
    if (!fgRaw || fgRaw[3] < 0.05) continue;
    const bg = effectiveBg(el);
    const fg = fgRaw[3] < 1 ? composite(fgRaw, bg) : fgRaw;
    const ratio = contrastRatio(fg, bg);
    const fontSize = parseFloat(cs.fontSize) || 14;
    const fontWeight = parseInt(cs.fontWeight, 10) || 400;
    const isLarge = fontSize >= 24 || (fontSize >= 18.66 && fontWeight >= 700);
    const threshold = isLarge ? 3.0 : 4.5;

    if (ratio < threshold) {
      contrastIssues.push({
        el: describeEl(el),
        ratio: Number(ratio.toFixed(2)),
        threshold,
        severity: ratio < 3.0 ? 'P0' : 'P1',
        fg: `rgb(${Math.round(fg[0])},${Math.round(fg[1])},${Math.round(fg[2])})`,
        bg: `rgb(${Math.round(bg[0])},${Math.round(bg[1])},${Math.round(bg[2])})`,
        fontSize: Math.round(fontSize),
      });
    }
  }

  return {
    viewport: { vw, vh },
    horizontalOverflowPx,
    contrastIssues: contrastIssues.slice(0, 25),
    contrastTotal: contrastIssues.length,
    p0ContrastCount: contrastIssues.filter((i) => i.severity === 'P0').length,
    touchTargetIssues: touchTargetIssues.slice(0, 15),
    touchTargetTotal: touchTargetIssues.length,
    clippingIssues: clippingIssues.slice(0, 10),
    brokenImages,
    primaryBlueButtonsInFold: primaryBlueButtons,
    distinctRadiiCount: radiusSet.size,
    distinctFontSizesCount: fontSizeSet.size,
  };
}
"""


def api_request(api_url: str, path: str, method: str = "GET", body: dict | None = None) -> Any:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(f"{api_url}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def audit_page(
    page: Page,
    *,
    base_url: str,
    hash_route: str,
    label: str,
    theme: str,
    out_dir: Path,
    workspace_id: str | None = None,
    comparison_ids: list[str] | None = None,
    full_page: bool = False,
) -> dict[str, Any]:
    console_errors: list[str] = []
    page_errors: list[str] = []
    failed_requests: list[str] = []

    def on_console(msg):
        if msg.type == "error":
            console_errors.append(msg.text[:160])

    def on_pageerror(err):
        page_errors.append(str(err)[:160])

    def on_response(resp):
        if resp.status >= 400 and "/api/" in resp.url:
            failed_requests.append(f"{resp.status} {resp.url}")

    page.on("console", on_console)
    page.on("pageerror", on_pageerror)
    page.on("response", on_response)

    try:
        # Keep audit 100% silent: rewrite external search stream to guanyu-only
        # so Anjuke/Beike visible auth/search Chrome windows never pop up on screen.
        def _force_guanyu(route):
            url = route.request.url
            if "providers=" not in url:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}providers=guanyu"
            route.continue_(url=url)

        page.route("**/api/listings/external/search/stream*", _force_guanyu)

        # Set theme & workspace in localStorage cleanly before navigating
        page.goto(f"{base_url}/v1.html", wait_until="domcontentloaded")
        page.evaluate(
            """([theme, wsId, cmpIds]) => {
                localStorage.setItem('rent-agent-theme', theme);
                document.documentElement.setAttribute('data-theme', theme);
                if (wsId) localStorage.setItem('rent-agent-workspace-id', wsId);
                if (cmpIds) localStorage.setItem('rent-agent-comparison', JSON.stringify(cmpIds));
                else localStorage.removeItem('rent-agent-comparison');
            }""",
            [theme, workspace_id, comparison_ids],
        )
        page.goto(f"{base_url}/v1.html{hash_route}", wait_until="networkidle")
        page.wait_for_timeout(650)

        metrics = page.evaluate(DOM_AUDIT_JS)
        shot_path = out_dir / f"{label}.png"
        page.screenshot(path=str(shot_path), full_page=full_page)
        metrics["label"] = label
        metrics["route"] = hash_route
        metrics["theme"] = theme
        metrics["screenshot"] = str(shot_path)
        metrics["consoleErrors"] = console_errors
        metrics["pageErrors"] = page_errors
        metrics["failedRequests"] = failed_requests
        return metrics
    finally:
        page.remove_listener("console", on_console)
        page.remove_listener("pageerror", on_pageerror)
        page.remove_listener("response", on_response)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full-site UI/UX & WCAG audit.")
    parser.add_argument("--base-url", default="http://127.0.0.1:4173")
    parser.add_argument("--api-url", default="http://127.0.0.1:8081")
    parser.add_argument(
        "--out-dir",
        default=str(Path(tempfile.gettempdir()) / "rent-agent-ui-audit"),
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Create temporary isolated workspace for populated-state screenshots
    temp_ws = api_request(
        args.api_url,
        "/api/workspaces",
        method="POST",
        body={
            "name": "UI体检临时区",
            "city": "杭州",
            "max_monthly_rent_cny": 4500,
            "lease_months": 6,
            "destination_address": "杭州东站",
        },
    )
    temp_ws_id = temp_ws["id"]
    seeded = api_request(
        args.api_url, f"/api/listings/demo/seed?workspace_id={temp_ws_id}", method="POST"
    )
    compare_ids = [item["id"] for item in seeded[:2]]

    results: list[dict[str, Any]] = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, channel="chrome")

            # 1. Desktop Light (1440x900) — All 6 pages (populated + empty candidates)
            d_ctx = browser.new_context(viewport={"width": 1440, "height": 900})
            d_page = d_ctx.new_page()
            desktop_specs = [
                ("#find", "desktop_light_find", "light", temp_ws_id, None, False),
                ("#candidates", "desktop_light_candidates_empty", "light", "default", None, False),
                ("#candidates", "desktop_light_candidates_filled", "light", temp_ws_id, compare_ids, False),
                ("#compare", "desktop_light_compare", "light", temp_ws_id, compare_ids, False),
                ("#viewings", "desktop_light_viewings", "light", temp_ws_id, None, False),
                ("#agent", "desktop_light_agent", "light", temp_ws_id, None, False),
                ("#evaluation", "desktop_light_evaluation", "light", temp_ws_id, None, False),
                # Desktop Dark key pages
                ("#find", "desktop_dark_find", "dark", temp_ws_id, None, False),
                ("#candidates", "desktop_dark_candidates_filled", "dark", temp_ws_id, compare_ids, False),
                ("#agent", "desktop_dark_agent", "dark", temp_ws_id, None, False),
                ("#viewings", "desktop_dark_viewings", "dark", temp_ws_id, None, False),
            ]
            for route, label, theme, ws_id, cmp_ids, full in desktop_specs:
                results.append(
                    audit_page(
                        d_page,
                        base_url=args.base_url,
                        hash_route=route,
                        label=label,
                        theme=theme,
                        out_dir=out_dir,
                        workspace_id=ws_id,
                        comparison_ids=cmp_ids,
                        full_page=full,
                    )
                )
            d_ctx.close()

            # 2. Mobile Light & Dark (390x844)
            m_ctx = browser.new_context(viewport={"width": 390, "height": 844})
            m_page = m_ctx.new_page()
            mobile_specs = [
                ("#find", "mobile_light_find", "light", temp_ws_id, None),
                ("#candidates", "mobile_light_candidates_filled", "light", temp_ws_id, compare_ids),
                ("#agent", "mobile_light_agent", "light", temp_ws_id, None),
                ("#viewings", "mobile_light_viewings", "light", temp_ws_id, None),
                ("#compare", "mobile_light_compare", "light", temp_ws_id, compare_ids),
                ("#agent", "mobile_dark_agent", "dark", temp_ws_id, None),
            ]
            for route, label, theme, ws_id, cmp_ids in mobile_specs:
                results.append(
                    audit_page(
                        m_page,
                        base_url=args.base_url,
                        hash_route=route,
                        label=label,
                        theme=theme,
                        out_dir=out_dir,
                        workspace_id=ws_id,
                        comparison_ids=cmp_ids,
                    )
                )
            m_ctx.close()
            browser.close()
    finally:
        # Always remove temporary workspace
        try:
            api_request(args.api_url, f"/api/workspaces/{temp_ws_id}", method="DELETE")
        except urllib.error.URLError:
            pass

    report_path = out_dir / "audit_report.json"
    report_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"UI Audit Report written to: {report_path}")
    print(f"{'VIEW':<34} {'OVF':>4} {'P0-C':>4} {'ALL-C':>5} {'TOUCH':>5} {'BLUE':>4} {'RAD':>3} {'FSZ':>3} {'ERR':>3}")
    print("-" * 76)
    total_p0 = 0
    for r in results:
        err_cnt = len(r["consoleErrors"]) + len(r["pageErrors"]) + len(r["failedRequests"])
        total_p0 += r["p0ContrastCount"] + (1 if r["horizontalOverflowPx"] > 0 else 0) + err_cnt
        print(
            f"{r['label']:<34} "
            f"{r['horizontalOverflowPx']:>4} "
            f"{r['p0ContrastCount']:>4} "
            f"{r['contrastTotal']:>5} "
            f"{r['touchTargetTotal']:>5} "
            f"{len(r['primaryBlueButtonsInFold']):>4} "
            f"{r['distinctRadiiCount']:>3} "
            f"{r['distinctFontSizesCount']:>3} "
            f"{err_cnt:>3}"
        )
    print("-" * 76)
    print(f"Total critical automated flags: {total_p0}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
