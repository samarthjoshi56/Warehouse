"""Side-by-side HTML playback for two warehouse policy recordings."""
from __future__ import annotations

import html
import json
from typing import Any, Mapping

from visualization.renderer_3d import render_recording_html, render_viewer_shell


def _script_json(value: Any) -> str:
    """Encode JSON for an inline script without allowing a script-close sequence."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True).replace("<", "\\u003c")


def render_comparison_html(
    recording_a: Mapping[str, Any],
    recording_b: Mapping[str, Any],
    *,
    label_a: str = "Policy A",
    label_b: str = "Policy B",
) -> str:
    """Build a responsive two-pane comparison with independent playback controls."""
    # Reuse the existing validator so both recordings obey the same schema.
    render_recording_html(recording_a)
    render_recording_html(recording_b)
    shell = render_viewer_shell()
    shell_json = _script_json(shell)
    recording_a_json = _script_json(recording_a)
    recording_b_json = _script_json(recording_b)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Warehouse Algorithm Arena</title>
<style>
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:16px; color:#172033; background:#f3f6fa; font:14px system-ui,sans-serif; }}
  header {{ margin:0 auto 14px; max-width:1800px; }}
  h1 {{ margin:0 0 5px; font-size:22px; }}
  p {{ margin:0; color:#475569; }}
  main {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px; max-width:1800px; margin:auto; }}
  section {{ min-width:0; background:white; border:1px solid #d9e1ec; border-radius:12px; padding:10px; }}
  h2 {{ margin:2px 4px 9px; font-size:16px; }}
  iframe {{ display:block; width:100%; height:760px; border:0; border-radius:8px; background:#f3f6fa; }}
  @media(max-width:1050px) {{ main {{ grid-template-columns:1fr; }} iframe {{ height:720px; }} }}
</style>
</head>
<body>
<header>
  <h1>Warehouse Algorithm Arena</h1>
  <p>Both policies start from the same scenario, warehouse configuration, and episode seed. Each viewer has independent playback controls.</p>
</header>
<main>
  <section><h2>{html.escape(str(label_a))}</h2><iframe id="policy-a" title="{html.escape(str(label_a))} warehouse playback"></iframe></section>
  <section><h2>{html.escape(str(label_b))}</h2><iframe id="policy-b" title="{html.escape(str(label_b))} warehouse playback"></iframe></section>
</main>
<script>
const viewerShell = {shell_json};
const recordings = [{recording_a_json}, {recording_b_json}];
function mountViewer(id, recording) {{
  const frame = document.getElementById(id);
  frame.addEventListener("load", () => {{
    frame.contentWindow.postMessage({{type:"warehouse-recording", recording}}, "*");
  }}, {{once:true}});
  frame.srcdoc = viewerShell;
}}
mountViewer("policy-a", recordings[0]);
mountViewer("policy-b", recordings[1]);
</script>
</body>
</html>
"""
