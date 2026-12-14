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
                page.locator("#forward").click()
                page.locator("#viewMode").select_option("2d")
                assert page.locator("#view2d").is_visible()
                assert "Temporary storage (1/0)" in page.locator("#view2d").inner_text()
                assert "ITEM_A" in page.locator("#view2d").inner_text()
                page.get_by_role("button", name="ITEM_A · P2").click()
                assert "ID: ITEM_A" in page.locator("#selected").inner_text()
                assert "Location: Temporary storage" in page.locator("#selected").inner_text()
                page.locator("#viewMode").select_option("3d")
                assert page.locator("#scene").is_visible()
                bounds = canvas.bounding_box()
                assert bounds and bounds["width"] > 0 and bounds["height"] > 0
                item_point = page.evaluate(
                    "() => window.warehouseViewer.itemScreenPosition('ITEM_A')"
                )
                assert item_point is not None
                page.mouse.click(bounds["x"] + item_point["x"], bounds["y"] + item_point["y"])
                assert "ID: ITEM_A" in page.locator("#selected").inner_text()
                assert "Location: Temporary storage" in page.locator("#selected").inner_text()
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
                page.get_by_role("button", name="ITEM_C · P1").click()
                assert "ID: ITEM_C" in page.locator("#selected").inner_text()
                assert "Location: Temporary storage" in page.locator("#selected").inner_text()
                assert not page_errors, "Browser JavaScript errors after live update: " + "; ".join(page_errors)
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_real_gradio_app_streams_live_viewer_updates():
    """Exercise the actual Gradio Blocks app, not only a standalone replay page."""
    import app as warehouse_app
    from playwright.sync_api import expect

    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server_port = sock.getsockname()[1]
    launch_result = warehouse_app.demo.launch(
        server_name="127.0.0.1",
        server_port=server_port,
        prevent_thread_lock=True,
        quiet=True,
    )
    local_url = launch_result[1]
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--enable-webgl", "--use-gl=angle",
                      "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
            )
            try:
                page = browser.new_page()
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(local_url, wait_until="domcontentloaded", timeout=60000)

                viewer = page.frame_locator('iframe[title="Live 3D warehouse viewer"]')
                expect(viewer.locator("#scene canvas")).to_have_count(1, timeout=60000)
                expect(viewer.locator("#counter")).to_have_text("Frame 0 / 0")

                page.get_by_role("button", name="Run episode").click()
                page.wait_for_function("""
                    () => {
                      const frame = document.querySelector(
                        'iframe[title="Live 3D warehouse viewer"]'
                      );
                      const counter = frame?.contentDocument?.querySelector("#counter");
                      if (!counter) return false;
                      const match = counter.textContent.match(/Frame (\\d+) \\/ (\\d+)/);
                      return Boolean(match && Number(match[2]) > 0 &&
                        Number(match[1]) === Number(match[2]));
                    }
                """, timeout=60000)

                page.wait_for_function("""
                    () => {
                      const frame = document.querySelector(
                        'iframe[title="Live 3D warehouse viewer"]'
                      );
                      const metrics = frame?.contentDocument?.querySelector("#metrics");
                      return Boolean(metrics && metrics.textContent.includes("retrieved"));
                    }
                """, timeout=60000)

                expect(viewer.locator("#scene canvas")).to_have_count(1)
                expect(viewer.locator("#scene")).to_have_attribute("data-rack-count", "11")
                expect(viewer.locator("#scene")).to_have_attribute("data-rack-structure", "shelved-frame")
                viewer.locator("#viewMode").select_option("2d")
                expect(viewer.locator("#view2d")).to_be_visible()
                expect(viewer.locator("#view2d")).to_contain_text("Stack 0")
                viewer.locator("#viewMode").select_option("3d")
                expect(viewer.locator("#scene canvas")).to_have_count(1)

                # Run a second episode with a different physical warehouse layout.
                expect(page.get_by_text("Algorithm Arena")).to_be_visible()
                expect(page.get_by_role("button", name="Compare policies")).to_be_visible()
                ranges = page.locator('input[type="range"]')
                expect(ranges).to_have_count(8)
                # The first four sliders belong to the original live episode controls.
                ranges.nth(0).press("Home")  # 10 items
                ranges.nth(1).press("Home")  # 4 stacks
                ranges.nth(1).press("ArrowRight")
                ranges.nth(1).press("ArrowRight")  # 6 stacks
                ranges.nth(2).press("Home")
                ranges.nth(2).press("ArrowRight")  # stack height 4
                ranges.nth(3).press("Home")
                for _ in range(8):
                    ranges.nth(3).press("ArrowRight")  # temporary capacity 8
                page.get_by_role("button", name="Run episode").click()
                page.wait_for_function("""
                    () => {
                      const frame = document.querySelector(
                        'iframe[title="Live 3D warehouse viewer"]'
                      );
                      const counter = frame?.contentDocument?.querySelector("#counter");
                      if (!counter) return false;
                      const match = counter.textContent.match(/Frame (\\d+) \\/ (\\d+)/);
                      return Boolean(match && Number(match[2]) > 0 &&
                        Number(match[1]) === Number(match[2]));
                    }
                """, timeout=60000)
                expect(viewer.locator("#scene")).to_have_attribute("data-rack-count", "7")
                expect(viewer.locator("#capacity")).to_contain_text("Stack 0: 0/4")
                expect(viewer.locator("#capacity")).to_contain_text("Temporary: 0/8")
                assert not errors, "Gradio browser errors: " + "; ".join(errors)
            finally:
                browser.close()
    finally:
        warehouse_app.demo.close()
