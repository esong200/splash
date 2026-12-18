"""Check Nano prompt reuse on an isolated local Splash server.

    python dev/tools/nano_prefix.py --port 18134 --prompt-tokens 8192

Compares warm greedy replies to cold controls. Run without concurrent clients
so the engine-wide target prefill counter measures exactly one request.
Chat does not return raw generated IDs, so the IDs compared here are those
of the decoded reply as re-tokenized by the same server.
"""

import argparse
import hashlib
import http.client
import json
import os
import random
import secrets
import time
from contextlib import closing, nullcontext
from pathlib import Path

if __package__:
    from .nano_vision import CODE, image
else:
    from nano_vision import CODE, image

CHAT = "/v1/chat/completions"


def request(port, path, payload=None):
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("SPLASH_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    body = json.dumps(payload).encode() if payload is not None else None
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=1800)) as conn:
        conn.request("POST" if body else "GET", path, body, headers)
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError((path, response.status, response.read(512)))
        return json.load(response)


def prompt(args, model, color):
    # Keep the image in the first page. Changing only its pixels must
    # invalidate even the first cached page, despite identical token IDs.
    parts = [image(color, 224)] if color else []
    label = "the solid color of the attached image in uppercase" if color else "ORBIT"
    instruction = (
        f"\nWrite {label} alone on line one. On line two begin copying "
        f"this TypeScript exactly, without Markdown fences.\n\n{CODE}"
    )
    lines = (
        " The river winds through the valley.",
        " Thin clouds pass above the lake.",
        " Soft rain falls across the fields.",
    )
    context = "".join(
        random.Random(42).choices(lines, k=(args.prompt_tokens - 512) // 7)
    )
    padding = 1
    for _ in range(3):
        text = context + " water" * padding + instruction
        content = parts + [{"type": "text", "text": text}]
        body = dict(
            model=model,
            messages=[dict(role="user", content=content)],
            reasoning_effort="none",
        )
        size = request(args.port, CHAT + "/count_tokens", body)["input_tokens"]
        if size == args.prompt_tokens:
            return body
        padding += args.prompt_tokens - size
        if padding < 0:
            break
    raise ValueError(f"Could not construct the requested prompt length (got {size})")


def prefill_rows(port):
    status = request(port, "/status")
    if status["transport"]["status_stale"] or status["active_requests"]:
        raise RuntimeError("Use an idle, isolated server for row counts")
    return status["draft_context"]["target_prefill_rows"]


def run(args, model, color, out):
    salt = secrets.token_hex(16)

    def trial(case, body, *, hit=False, fresh=False):
        before = prefill_rows(args.port)
        start = time.monotonic()
        response = request(
            args.port,
            CHAT,
            dict(
                body,
                max_tokens=args.tokens,
                temperature=0,
                seed=42,
                cache_salt=secrets.token_hex(16) if fresh else salt,
            ),
        )
        elapsed = time.monotonic() - start
        rows = prefill_rows(args.port) - before
        choice = response["choices"][0]
        text = choice["message"].get("content") or ""
        ids = request(args.port, "/tokenize", {"content": text})["tokens"]
        timing = response["timings"]
        usage = response["usage"]
        details = usage["prompt_tokens_details"]
        cached = details["cached_tokens"]
        total = usage["prompt_tokens"]
        name = ("image" if color else "text") + "-" + case
        record = dict(
            case=name,
            model=model,
            prompt=total,
            cached=cached,
            prefilled=rows,
            prefix=details["prefix_tokens"],
            state=details["state_source"],
            ttft_ms=round(timing["prompt_ms"], 2),
            wall_ms=round(elapsed * 1000, 2),
            tokens=usage["completion_tokens"],
            tok_s=round(timing["predicted_per_second"], 2),
            drafted=timing.get("draft_n", 0),
            accepted=timing.get("draft_n_accepted", 0),
            finish=choice["finish_reason"],
            text_sha256=hashlib.sha256(text.encode()).hexdigest(),
            retokenized_ids=ids,
        )
        if out:
            print(json.dumps(record), file=out, flush=True)
        print(
            " ".join(
                f"{k}={v}"
                for k, v in record.items()
                if k not in {"model", "text_sha256", "retokenized_ids"}
            ),
            flush=True,
        )
        if not text or not ids or not record["drafted"]:
            raise AssertionError(f"{name}: missing visible answer or MTP proposals")
        if not (
            cached == timing["cache_n"]
            and rows == total - cached
            and 0 <= cached < total
        ):
            raise AssertionError(
                f"{name}: inconsistent skipped and computed row counts"
            )
        if hit:
            if cached <= 0 or not details["state_source"]:
                raise AssertionError(f"{name}: no prompt reuse")
        elif cached or details["prefix_tokens"]:
            raise AssertionError(f"{name}: unexpected prefix hit")
        return text, ids, record["tokens"], record["finish"]

    first = prompt(args, model, color)
    initial = trial("cold", first)
    if trial("repeat", first, hit=True) != initial:
        raise AssertionError("Warm repeat differs from the cold greedy result")
    follow = dict(
        first,
        messages=[
            *first["messages"],
            dict(role="assistant", content=initial[0]),
            dict(
                role="user",
                content="Repeat your previous answer exactly, starting with line one.",
            ),
        ],
    )
    warm = trial("follow", follow, hit=True)
    if warm != trial("follow-control", follow, fresh=True):
        raise AssertionError("Warm follow-up differs from the cold greedy result")
    if color:
        blue = prompt(args, model, "BLUE")
        changed = trial("changed", blue)
        if changed != trial("changed-control", blue, fresh=True):
            raise AssertionError("Changed pixels differ from the cold greedy result")
        if not initial[0].strip().upper().startswith("RED") or not changed[
            0
        ].strip().upper().startswith("BLUE"):
            raise AssertionError("Image controls did not identify both colors")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=8000)
    cli.add_argument("--prompt-tokens", type=int, default=8192)
    cli.add_argument("--tokens", type=int, default=64)
    cli.add_argument("--out", type=Path)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--text-only", action="store_true")
    group.add_argument("--image-only", action="store_true")
    args = cli.parse_args()
    model = request(args.port, "/v1/models")["data"][0]
    limit = model["max_model_len"]
    print(f"model={model['id']} context={limit}", flush=True)
    if args.tokens < 4 or not 512 <= args.prompt_tokens <= limit - 2 * args.tokens - 64:
        cli.error(
            "Allow at least 512 prompt tokens, 4 output tokens and room for the follow-up"
        )
    with args.out.open("w") if args.out else nullcontext() as out:
        if not args.image_only:
            run(args, model["id"], None, out)
        if not args.text_only:
            run(args, model["id"], "RED", out)
    print("PASS")


if __name__ == "__main__":
    main()
