"""Browser smoke tests for the interactive Three.js replay."""
from __future__ import annotations

import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright

from visualization.renderer_3d import render_recording_html


def test_three_js_replay_renders_and_playback_controls_work(tmp_path: Path):
    recording = {
        "snapshots": [
            {"sim_time": 0, "stacks": [[{"id": "ITEM_A", "priority": 2}]],
             "temp_storage": [], "incoming_item": None},
            {"sim_time": 1, "stacks": [[]],
             "temp_storage": [{"id": "ITEM_A", "priority": 2}], "incoming_item": None},
        ],
        "events": [
            {"sequence": 1, "event_type": "blocker_moved_to_temp", "sim_time": 1,
             "item_id": "ITEM_A", "source": 0, "destination": "temp",
             "item": {"id": "ITEM_A", "priority": 2}}
        ],
    }
    (tmp_path / "replay.html").write_text(render_recording_html(recording), encoding="utf-8")

    class QuietHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(tmp_path), **kwargs)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    page_errors = []
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--enable-webgl", "--use-gl=angle",
                      "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
            )
            try:
                page = browser.new_page()
                page.on("pageerror", lambda error: page_errors.append(str(error)))
                page.goto(f"http://127.0.0.1:{server.server_port}/replay.html",
                          wait_until="domcontentloaded", timeout=30000)
                page.wait_for_selector("#scene canvas", timeout=45000)
                canvas = page.locator("#scene canvas")
                assert canvas.count() == 1
                assert page.locator("#capacity").inner_text()
                assert page.locator("#queue").count() == 1
                page.locator("#frame").fill("1")
                page.locator("#viewMode").select_option("2d")
                assert page.locator("#view2d").is_visible()
                assert "Stack 0" in page.locator("#view2d").inner_text()
                assert "ITEM_A" in page.locator("#view2d").inner_text()
                page.locator("#viewMode").select_option("3d")
                assert page.locator("#scene").is_visible()
                bounds = canvas.bounding_box()
                assert bounds and bounds["width"] > 0 and bounds["height"] > 0
                page.locator("#play").click()
                page.wait_for_function(
                    "() => document.querySelector('#counter').textContent.includes('Frame 1 / 1')",
                    timeout=10000,
                )
                assert not page_errors, "Browser JavaScript errors: " + "; ".join(page_errors)

                live_recording = {
                    "snapshots": [
                        {"sim_time": 0, "stacks": [[]], "temp_storage": [], "incoming_item": None},
                        {"sim_time": 1, "stacks": [[{"id": "ITEM_B", "priority": 3}]],
                         "temp_storage": [], "incoming_item": None},
                        {"sim_time": 2, "stacks": [[{"id": "ITEM_B", "priority": 3}]],
                         "temp_storage": [{"id": "ITEM_C", "priority": 1}],
                         "incoming_item": None},
                    ],
                    "events": [
                        {"sequence": 1, "event_type": "item_placed", "sim_time": 1,
                         "item_id": "ITEM_B", "source": "incoming", "destination": 0,
                         "item": {"id": "ITEM_B", "priority": 3}},
                        {"sequence": 2, "event_type": "blocker_moved_to_temp", "sim_time": 2,
                         "item_id": "ITEM_C", "source": 0, "destination": "temp",
                         "item": {"id": "ITEM_C", "priority": 1}},
                    ],
                }
                page.evaluate(
                    "recording => window.postMessage({type:'warehouse-recording',recording}, '*')",
                    live_recording,
                )
                page.wait_for_function(
                    "() => document.querySelector('#counter').textContent === 'Frame 2 / 2'"
                )
                page.locator("#viewMode").select_option("2d")
                assert "ITEM_B" in page.locator("#view2d").inner_text()
                assert "ITEM_C" in page.locator("#view2d").inner_text()
                assert "Temporary storage (1/0)" in page.locator("#view2d").inner_text()
                assert not page_errors, "Browser JavaScript errors after live update: " + "; ".join(page_errors)
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
