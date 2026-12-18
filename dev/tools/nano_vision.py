"""Exercise a local Splash Nano server and compare its image and text routes.

Use identical CLI flags on both upstream and candidate servers. Optional
--baseline checks each greedy reply against the matching baseline trial.
"""

import argparse
import base64
import hashlib
import http.client
import io
import json
import re
import statistics
import struct
import time
import zlib
from pathlib import Path

CODE = """type Point = { x: number; y: number };

function boundingBox(points: Point[]) {
  if (points.length === 0) return null;
  let minX = Infinity, minY = Infinity;
  let maxX = -Infinity, maxY = -Infinity;
  for (const point of points) {
    minX = Math.min(minX, point.x);
    minY = Math.min(minY, point.y);
    maxX = Math.max(maxX, point.x);
    maxY = Math.max(maxY, point.y);
  }
  return { minX, minY, maxX, maxY };
}"""
TASKS = {
    "copy": "Copy the following TypeScript exactly, starting on line two. Do not use Markdown fences.\n\n"
    + CODE,
    "code": "Write a complete TypeScript implementation of a generic LRU cache with O(1) lookup, insertion, and eviction. Include examples and explain its complexity.",
    "ui": "Write SwiftUI code that reproduces this dashboard, including all text, colors, and a functional progress bar.",
    "label": "Stop after the label.",
}
CASES = {
    "text": (),
    "red": ("RED",),
    "blue": ("BLUE",),
    "pair": ("RED", "BLUE"),
    "swap": ("BLUE", "RED"),
}


def image(color, side):
    def chunk(name, data):
        return (
            struct.pack(">I", len(data))
            + name
            + data
            + struct.pack(">I", zlib.crc32(name + data))
        )

    rgb = b"\xff\0\0" if color == "RED" else b"\0\0\xff"
    header = struct.pack(">2I5B", side, side, 8, 2, 0, 0, 0)
    pixels = (b"\0" + rgb * side) * side
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(pixels))
        + chunk(b"IEND", b"")
    )
    url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    return {"type": "image_url", "image_url": {"url": url}}


def dashboard():
    """Synthetic UI. The label and values are only visible in the image."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (1008, 616), "#e9edf4")
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((60, 55, 948, 561), 30, fill="white")
    for y, size, label in [
        (101, 36, "Build queue"),
        (185, 62, "Orbit 728"),
        (313, 34, "Processing assets"),
        (452, 32, "61% complete"),
    ]:
        draw.text(
            (108, y), label, font=ImageFont.load_default(size=size), fill="#161b37"
        )
    draw.rounded_rectangle((108, 390, 900, 414), 12, fill="#dddfea")
    draw.rounded_rectangle((108, 390, 591, 414), 12, fill="#465fd5")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": url}}


def request(args, model, case, task):
    colors = CASES.get(case, ())
    label = " ".join(colors) or "NONE"
    prompt = (
        "On line one write the solid color of each attached image, in order, "
        "in uppercase, separated by spaces. If there are no images, write NONE. "
        + TASKS[task]
    )
    parts = [image(color, args.side) for color in colors]
    if task == "ui":
        parts = [dashboard()]
        label = "ORBIT 728"
        prompt = (
            "Read the project name in the largest font and write it in uppercase alone on the first line. "
            + TASKS[task]
        )
    parts.append({"type": "text", "text": prompt})
    payload = dict(
        model=model,
        messages=[dict(role="user", content=parts)],
        temperature=args.temperature,
        seed=42,
        reasoning_effort=args.effort,
        stream=True,
        stream_options={"include_usage": True},
        max_tokens=args.tokens,
    )
    body = json.dumps(payload).encode()
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=240)
    words, timings, metrics, usage = [], {}, {}, {}
    first = finish = None
    start = time.monotonic()
    try:
        conn.request(
            "POST", "/v1/chat/completions", body, {"Content-Type": "application/json"}
        )
        result = conn.getresponse()
        if result.status != 200:
            raise RuntimeError((result.status, result.read(512)))
        for line in result:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            event = json.loads(line[5:])
            if "error" in event:
                raise RuntimeError(event["error"])
            timings.update(event.get("timings") or {})
            metrics.update(event.get("metrics") or {})
            usage.update(event.get("usage") or {})
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                if first is None and (
                    delta.get("content") or delta.get("reasoning_content")
                ):
                    first = time.monotonic()
                words.append(delta.get("content") or "")
                finish = choice.get("finish_reason") or finish
        else:
            raise RuntimeError("Incomplete event stream")
        end = time.monotonic()
    finally:
        conn.close()
    if (
        first is None
        or not finish
        or usage.get("completion_tokens") != timings["predicted_n"]
    ):
        raise RuntimeError((finish, usage, timings))
    # Native rate excludes all tokens in the first speculative emission.
    spec = metrics.get("speculation", {})
    drafted, accepted = timings.get("draft_n", 0), timings.get("draft_n_accepted", 0)
    if (drafted, accepted) != (
        spec.get("drafted_tokens", 0),
        spec.get("accepted_draft_tokens", 0),
    ):
        raise RuntimeError(("Speculation telemetry mismatch", timings, spec))
    text = "".join(words)
    lines = text.strip().splitlines()
    got = " ".join(re.findall(r"[A-Z0-9]+", lines[0].upper())) if lines else ""
    prefix = "\n".join(lines[1:]).strip()
    return dict(
        task=task,
        case=case,
        image_size=[1008, 616]
        if task == "ui"
        else ([args.side, args.side] if colors else None),
        model=model,
        request_id=hashlib.sha256(body).hexdigest(),
        temperature=args.temperature,
        effort=args.effort,
        expected=label,
        got=got,
        label_ok=got == label,
        copy_ok=(bool(prefix) and CODE.startswith(prefix)) if task == "copy" else None,
        prompt=timings["prompt_n"],
        tokens=timings["predicted_n"],
        tok_s=round(timings["predicted_per_second"], 2),
        ttft_ms=round((first - start) * 1000, 2),
        wall_ms=round((end - start) * 1000, 2),
        drafted=drafted,
        accepted=accepted,
        cycles=spec.get("cycles", 0),
        accept_pct=round(100 * accepted / drafted, 1) if drafted else None,
        finish=finish,
        text=text,
        usage=usage,
        metrics=metrics,
        timings=timings,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=8000)
    cli.add_argument("--tokens", type=int, default=128)
    cli.add_argument("--side", type=int, default=224)
    cli.add_argument("--temperature", type=float, default=0.0)
    cli.add_argument("--effort", default="none", choices=["none", "low", "high", "max"])
    cli.add_argument(
        "--cases", nargs="+", default=["text", "red", "blue"], choices=CASES
    )
    cli.add_argument("--tasks", nargs="+", default=["copy", "code"], choices=TASKS)
    cli.add_argument("--runs", type=int, default=3)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--baseline", type=Path)
    cli.add_argument("--expect-image-mtp", choices=["on", "off"])
    args = cli.parse_args()
    if not (1 <= args.side <= 1540 and args.runs >= 1 and args.tokens >= 2):
        cli.error("Expected side 1–1540, runs >= 1 and tokens >= 2")
    baseline = {}
    if args.baseline:
        if args.baseline.resolve() == args.out.resolve():
            cli.error("Baseline must differ from output path")
        for line in args.baseline.read_text().splitlines():
            prev = json.loads(line)
            baseline[prev["request_id"], prev["run"]] = prev
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=15)
    conn.request("GET", "/v1/models")
    model = json.load(conn.getresponse())["data"][0]["id"]
    conn.close()
    rates = {}
    errors = 0
    with args.out.open("w") as out:
        for run in range(args.runs):
            for task in args.tasks:
                cases = ["dashboard"] if task == "ui" else args.cases
                for case in cases[run % len(cases) :] + cases[: run % len(cases)]:
                    row = request(args, model, case, task)
                    row["run"] = run
                    if args.baseline:
                        prev = baseline[row["request_id"], run]
                        row["equal"] = row["text"] == prev["text"]
                    if args.expect_image_mtp and case != "text":
                        row["mtp_ok"] = (row["drafted"] > 0) == (
                            args.expect_image_mtp == "on"
                        )
                    # No-image controls are for speed only. Keep their exact
                    # formatting result in the report for both builds.
                    if (
                        (case != "text" and not row["label_ok"])
                        or not row.get("mtp_ok", True)
                        or row["copy_ok"] is False
                    ):
                        errors += 1
                    print(json.dumps(row), file=out, flush=True)
                    print(
                        " ".join(
                            f"{k}={row[k]}"
                            for k in (
                                "run",
                                "task",
                                "case",
                                "prompt",
                                "tokens",
                                "tok_s",
                                "ttft_ms",
                                "accepted",
                                "drafted",
                                "cycles",
                                "got",
                                "label_ok",
                                "copy_ok",
                                "equal",
                                "mtp_ok",
                            )
                            if k in row
                        ),
                        flush=True,
                    )
                    rates.setdefault((task, case), []).append(row["tok_s"])
    for key, samples in rates.items():
        print(*key, "median tok/s", round(statistics.median(samples), 2))
    if errors:
        raise SystemExit(f"{errors} failed image label, text copy or MTP checks")


if __name__ == "__main__":
    main()
