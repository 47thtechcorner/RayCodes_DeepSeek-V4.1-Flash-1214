import base64, concurrent.futures, html, json, os, shutil, time
from pathlib import Path
import pandas as pd  # pyright: ignore
from dotenv import load_dotenv  # pyright: ignore
from openai import OpenAI  # pyright: ignore

ROOT = Path(__file__).parent
INPUTS, OUTPUTS, TEMPLATES = ROOT / "inputs", ROOT / "outputs", ROOT / "templates"


def get_client() -> tuple[OpenAI, str, str]:
    env_file, ex_file = ROOT / ".env", ROOT / ".env.example"
    if not env_file.exists() and ex_file.exists():
        shutil.copyfile(ex_file, env_file)
    load_dotenv(env_file)
    key = os.getenv("KADO_API_KEY", "").strip()
    if not key or key == "your_kado_api_key_here":
        raise RuntimeError("Missing KADO_API_KEY in .env (copied from .env.example).")
    return OpenAI(api_key=key, base_url=os.getenv("KADO_BASE_URL", "https://api.kado.so/v1")), os.getenv("KADO_MODEL", "kado"), os.getenv("SAFETY_IDENTIFIER", "ray-ai-lab-001")


def strip_fence(raw: str) -> str:
    txt = raw.strip()
    if "```" in txt:
        txt = txt.split("```")[1].split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    return txt


def task_1_ui_bug_audit(client: OpenAI, model: str, sid: str) -> tuple[str, int, float]:
    img = INPUTS / "1_ui_bug_audit.png"
    b64 = base64.b64encode(img.read_bytes()).decode("ascii")
    t0 = time.perf_counter()
    r = client.chat.completions.create(model=model, max_tokens=1200, extra_body={"safety_identifier": sid}, messages=[{"role": "user", "content": [
        {"type": "text", "text": "Inspect this UI screenshot for clipping, unrendered markup, or alignment bugs. Return ONLY a JSON array of up to 5 objects: {issue, severity, location, evidence, fix, x, y} where x,y are normalized 0-1000 center coordinates."},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
    ]}])
    findings = json.loads(strip_fence(r.choices[0].message.content or "[]"))[:5]
    cards = [f'<div class="bug-card"><div class="bug-head"><span class="bug-title">{i+1}. {html.escape(x["issue"])}</span><span class="sev sev-{x["severity"].lower()}">{html.escape(x["severity"])}</span></div><div class="bug-loc">[{x.get("x",500)}, {x.get("y",500)}] · {html.escape(x["location"])}</div><div class="bug-desc">{html.escape(x["evidence"])}</div><div class="bug-fix">{html.escape(x["fix"])}</div></div>' for i, x in enumerate(findings)]
    markers = "".join(f'<g><circle cx="{x.get("x",500)}" cy="{x.get("y",500)}" r="26" fill="rgba(239,68,68,0.22)" stroke="#EF4444" stroke-width="5"/><text x="{x.get("x",500)}" y="{int(x.get("y",500))+8}" text-anchor="middle" fill="#FFFFFF" font-size="24" font-weight="800">{i+1}</text></g>' for i, x in enumerate(findings))
    tpl = (TEMPLATES / "1_ui_bug_audit_template.html").read_text(encoding="utf-8")
    hi = sum(1 for x in findings if x["severity"].lower() == "high")
    md = sum(1 for x in findings if x["severity"].lower() == "medium")
    out = OUTPUTS / "1_ui_bug_audit.html"
    out.write_text(tpl.replace("{{image_name}}", img.name).replace("{{model_name}}", model).replace("{{bug_count}}", str(len(cards))).replace("{{high_count}}", str(hi)).replace("{{med_count}}", str(md)).replace("{{markers_svg}}", markers).replace("{{bug_cards}}", "\n".join(cards)), encoding="utf-8")
    return out.name, getattr(r.usage, "completion_tokens", 0) or 0, time.perf_counter() - t0


def task_2_csv_data_scientist(client: OpenAI, model: str, sid: str) -> tuple[str, int, float]:
    df = pd.read_csv(INPUTS / "2_csv_data_scientist.csv")
    stats = {"rows": len(df), "means": df.groupby("cut")[["carat", "price"]].mean().round(2).to_dict(), "corr": df[["carat", "depth", "table", "price"]].corr().round(2).to_dict()}
    outliers = df.nlargest(600, "price").to_csv(index=False)
    out = OUTPUTS / "2_csv_data_scientist.png"
    t0 = time.perf_counter()
    r = client.chat.completions.create(model=model, max_tokens=1600, extra_body={"safety_identifier": sid}, messages=[{"role": "user", "content": (
        f"Ingest this 53,940-row dataset summary {json.dumps(stats)} plus 600 top-price outlier rows:\n{outliers}\n"
        f"Write ONLY executable Python matplotlib code creating a dark 2x2 dashboard (scatter, correlation heatmap, bar chart, and long-context anomaly/hypothesis text) saved to '{out.as_posix()}'."
    )}])
    exec(strip_fence(r.choices[0].message.content or ""), {"__builtins__": __builtins__})
    return out.name, getattr(r.usage, "completion_tokens", 0) or 0, time.perf_counter() - t0


def ask_specialist(client: OpenAI, model: str, sid: str, role: str, focus: str) -> str:
    r = client.chat.completions.create(model=model, max_tokens=220, extra_body={"safety_identifier": sid}, messages=[{"role": "user", "content": f"As {role}, give a 2-sentence engineering recommendation for: {focus}"}])
    return r.choices[0].message.content or ""


def task_3_parallel_orchestrator(client: OpenAI, model: str, sid: str) -> tuple[str, int, float]:
    brief = (INPUTS / "3_parallel_orchestrator.txt").read_text(encoding="utf-8")
    tools = [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": {"focus": {"type": "string"}}, "required": ["focus"]}}} for n, d in [("researcher", "Storage & indexing"), ("developer", "Python architecture"), ("tester", "Pytest edge cases")]]
    msgs = [{"role": "user", "content": f"Call all 3 specialist tools in parallel for:\n{brief}"}]
    t0 = time.perf_counter()
    first = client.chat.completions.create(model=model, messages=msgs, tools=tools, extra_body={"safety_identifier": sid})
    tcs = first.choices[0].message.tool_calls or []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futs = {tc.id: pool.submit(ask_specialist, client, model, sid, tc.function.name, json.loads(tc.function.arguments or "{}").get("focus", brief)) for tc in tcs}
        msgs.extend([first.choices[0].message, *[{"role": "tool", "tool_call_id": tid, "content": f.result()} for tid, f in futs.items()]])
    msgs.append({"role": "user", "content": "Synthesize all tool outputs into ONE detailed dark-themed <svg viewBox='0 0 1200 680'> blueprint with 4 stages: Header Telemetry, Dispatch Brief, 3 Concurrent Swimlanes with timing bars, Conflict Resolution, and Pytest Checklist. Return ONLY valid SVG."})
    final = client.chat.completions.create(model=model, messages=msgs, max_tokens=2000, extra_body={"safety_identifier": sid})
    out = OUTPUTS / "3_parallel_orchestrator.svg"
    out.write_text(strip_fence(final.choices[0].message.content or ""), encoding="utf-8")
    tok = (getattr(first.usage, "completion_tokens", 0) or 0) + (getattr(final.usage, "completion_tokens", 0) or 0)
    return out.name, tok, time.perf_counter() - t0


TASKS = [("Screen Bug Hunter", task_1_ui_bug_audit), ("Spreadsheet Anomaly Detective", task_2_csv_data_scientist), ("Parallel Team Coordinator", task_3_parallel_orchestrator)]


def main() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    client, model, sid = get_client()
    rows = []
    for name, fn in TASKS:
        deliv, tok, sec = fn(client, model, sid)
        rows.append(f"| {name} | {deliv} | {tok} | {sec:.2f} | {(tok / sec if sec else 0):.1f} | 0 GB Local (Cloud API) |")
    hdr = "# Generation Benchmark Report\n\n| Task | Deliverable | Tokens Generated | Time (sec) | Speed (tok/s) | Model Memory Footprint |\n| :--- | :--- | ---: | ---: | ---: | :--- |\n"
    (OUTPUTS / "generation_benchmark_report.md").write_text(hdr + "\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
