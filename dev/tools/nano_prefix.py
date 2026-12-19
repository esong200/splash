"""Check Nano prompt reuse on an isolated local Splash server.

    python dev/tools/nano_prefix.py --port 18134 --prompt-tokens 8192
    python dev/tools/nano_prefix.py --port 18134 --tools-only --prompt-tokens 1120 --idle-cycles 3 --wait-for-idle 30

For the SSD test, enable persistent caching and run these commands on the
same model and cache directory, stopping the server cleanly between them.

    python dev/tools/nano_prefix.py --port 18134 --seed-disk build/seed.json
    python dev/tools/nano_prefix.py --port 18134 --check-disk build/seed.json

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


TOOL_NAMES = (
    "inspect_grid",
    "locate_tile",
    "scan_path",
    "list_levels",
    "place_flag",
    "move_cursor",
    "draw_arrow",
    "read_score",
)


def prompt(args, model, color):
    # Keep the image in the first page. Changing only its pixels must
    # invalidate even the first cached page, despite identical token IDs.
    parts = [image(color, 224)] if color else []
    label = "the solid color of the attached image in uppercase" if color else "ORBIT"
    instruction = (
        f"\nWrite {label} alone on line one. On line two begin copying "
        f"this TypeScript exactly, without Markdown fences.\n\n{CODE}"
    )
    if args.tools_only:
        instruction = (
            "\nList all eight available function names, one per line, in their "
            "original order. Return only the names. Do not call any functions."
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
        if args.tools_only:
            body["tools"] = [
                dict(
                    type="function",
                    function=dict(
                        name=name,
                        description=name.replace("_", " "),
                        parameters=dict(type="object", properties={}),
                    ),
                )
                for name in TOOL_NAMES
            ]
        size = request(args.port, CHAT + "/count_tokens", body)["input_tokens"]
        if size == args.prompt_tokens:
            return body
        padding += args.prompt_tokens - size
        if padding < 0:
            break
    raise ValueError(f"Could not construct the requested prompt length (got {size})")


def idle_status(port):
    # The engine can briefly publish stale telemetry while releasing weights.
    # Never compare a pre-release snapshot to a later request.
    deadline = time.monotonic() + 5
    status = request(port, "/status")
    while status["transport"]["status_stale"] and time.monotonic() < deadline:
        time.sleep(0.1)
        status = request(port, "/status")
    if status["transport"]["status_stale"] or status["active_requests"]:
        raise RuntimeError("Use an idle, isolated server for row counts")
    return status


def prefill_rows(port):
    return idle_status(port)["draft_context"]["target_prefill_rows"]


def run(args, model, color, out, seed=None):
    salt = seed["salt"] if seed else secrets.token_hex(16)

    def trial(case, body, *, hit=False, fresh=False, source=None):
        before = idle_status(args.port)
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
        after = idle_status(args.port)
        rows = (
            after["draft_context"]["target_prefill_rows"]
            - before["draft_context"]["target_prefill_rows"]
        )
        disk_tokens = (
            after["cache"]["reused_disk_tokens"] - before["cache"]["reused_disk_tokens"]
        )
        choice = response["choices"][0]
        text = choice["message"].get("content") or ""
        ids = request(args.port, "/tokenize", {"content": text})["tokens"]
        timing = response["timings"]
        usage = response["usage"]
        details = usage["prompt_tokens_details"]
        cached = details["cached_tokens"]
        total = usage["prompt_tokens"]
        kind = "tools" if args.tools_only else "image" if color else "text"
        name = kind + "-" + case
        record = dict(
            case=name,
            model=model,
            prompt=total,
            cached=cached,
            prefilled=rows,
            disk_tokens=disk_tokens,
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
        if args.tools_only and not all(name in text for name in TOOL_NAMES):
            raise AssertionError(f"{name}: missing tool names")
        if not text or not ids or (not args.tools_only and not record["drafted"]):
            raise AssertionError(f"{name}: missing visible answer or MTP proposals")
        if not (
            cached == timing["cache_n"]
            and rows == total - cached
            and 0 <= cached < total
        ):
            raise AssertionError(
                f"{name}: inconsistent skipped and computed row counts"
            )
        if hit or source:
            if cached <= 0 or not details["state_source"]:
                raise AssertionError(f"{name}: no prompt reuse")
        elif cached or details["prefix_tokens"]:
            raise AssertionError(f"{name}: unexpected prefix hit")
        if source:
            # Non-thinking Tekken requests append two delimiters. A replay
            # can resume at the last complete 32-token page preceding them.
            boundary = (total - 2) // 32 * 32
            if cached != boundary:
                raise AssertionError(f"{name}: cached {cached}, expected {boundary}")
            expected_disk = cached if source == "disk" else 0
            if record["state"] != source or disk_tokens != expected_disk:
                raise AssertionError(
                    f"{name}: expected {source} state and {expected_disk} disk tokens"
                )
        if args.seed_disk or args.check_disk:
            if total != args.prompt_tokens:
                raise AssertionError(f"{name}: prompt length changed")
            # Compare generated text, re-tokenization, finish reason and MTP
            # counters across the cold run, disk restoration and promotion.
            return {
                k: record[k]
                for k in (
                    "tokens",
                    "finish",
                    "text_sha256",
                    "retokenized_ids",
                    "drafted",
                    "accepted",
                )
            }
        return text, ids, record["tokens"], record["finish"]

    first = prompt(args, model, color)
    if args.seed_disk or args.check_disk:
        digest = hashlib.sha256(json.dumps(first, sort_keys=True).encode()).hexdigest()
        if seed:
            if seed["prompt_sha256"] != digest:
                raise AssertionError("Prompt changed since the seed run")
            expected = seed["result"]
            if trial("restore", first, source="disk") != expected:
                raise AssertionError("SSD restore differs from the cold greedy result")
        else:
            expected = trial("seed", first)
        if not args.disk_only and trial("warm", first, source="memory") != expected:
            raise AssertionError("RAM replay differs from the cold greedy result")
        return dict(salt=salt, prompt_sha256=digest, result=expected)

    initial = trial("cold", first)
    if trial("repeat", first, hit=True) != initial:
        raise AssertionError("Warm repeat differs from the cold greedy result")
    for cycle in range(1, args.idle_cycles + 1):
        if args.wait_for_idle:
            deadline = time.monotonic() + args.wait_for_idle
            while not idle_status(args.port)["weights"]["released"]:
                if time.monotonic() >= deadline:
                    raise AssertionError("Idle timer did not release weights")
                time.sleep(0.25)
        else:
            request(args.port, "/v1/memory/release", {})
        status = idle_status(args.port)["weights"]
        if not status["released"] or status["restoring"]:
            raise AssertionError("Could not confirm weight release")
        if trial(f"wake-{cycle}", first, hit=True) != initial:
            raise AssertionError("Cached reply changed after idle weight release")
        awake = idle_status(args.port)["weights"]
        if awake["released"] or awake["restores"] <= status["restores"]:
            raise AssertionError("Cached replay did not restore the weights")
    if args.tools_only:
        return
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
    cli.add_argument(
        "--idle-cycles",
        type=int,
        default=0,
        help="Release and restore the isolated server's weights between replays",
    )
    cli.add_argument(
        "--wait-for-idle",
        type=int,
        default=0,
        help="Wait this many seconds for the idle timer instead of forcing release",
    )
    cli.add_argument("--out", type=Path)
    disk = cli.add_mutually_exclusive_group()
    disk.add_argument(
        "--seed-disk", type=Path, help="Write a synthetic restart manifest"
    )
    disk.add_argument(
        "--check-disk", type=Path, help="Replay a manifest after a clean restart"
    )
    cli.add_argument(
        "--disk-only",
        action="store_true",
        help="Skip RAM checks when testing a small RAM budget",
    )
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--text-only", action="store_true")
    group.add_argument(
        "--tools-only",
        action="store_true",
        help="Replay the eight-tool idle regression",
    )
    group.add_argument("--image-only", action="store_true")
    args = cli.parse_args()
    if args.idle_cycles < 0 or args.wait_for_idle < 0:
        cli.error("Idle cycles and timeout must be nonnegative")
    if args.wait_for_idle and not args.idle_cycles:
        cli.error("--wait-for-idle requires --idle-cycles")
    if args.idle_cycles and (args.seed_disk or args.check_disk):
        cli.error("Run idle cycles separately from restart checks")
    model = request(args.port, "/v1/models")["data"][0]
    limit = model["max_model_len"]
    print(f"model={model['id']} context={limit}", flush=True)
    path = args.seed_disk or args.check_disk
    if args.disk_only and not path:
        cli.error("--disk-only requires --seed-disk or --check-disk")
    cases = {"text": None, "image": "RED"}
    if args.image_only:
        del cases["text"]
    if args.text_only or args.tools_only:
        del cases["image"]
    if args.tools_only and path:
        cli.error("Use text and image prompts for the restart test")
    seed = None
    if path:
        if args.out and args.out.resolve() == path.resolve():
            cli.error("Use separate paths for the manifest and --out")
        status = idle_status(args.port)
        if not status["disk"]["persistent"]:
            cli.error("Start an isolated server with persistent SSD caching enabled")
        instance = status["instance"]["id"]
        if args.check_disk:
            seed = json.loads(path.read_text())
            if seed["instance"] == instance:
                cli.error("Stop and restart the server before checking the disk cache")
            if seed["model"] != model["id"]:
                cli.error("Restart with the model used to seed the disk cache")
            args.prompt_tokens, args.tokens = seed["prompt_tokens"], seed["tokens"]
            cases = {name: cases[name] for name in seed["cases"] if name in cases}
            if not cases:
                cli.error("No requested cases in this manifest")
        if args.prompt_tokens < 2050:
            cli.error(
                "Use at least 2,050 tokens so the replay point reaches the SSD write threshold"
            )
    if args.tokens < 4 or not 512 <= args.prompt_tokens <= limit - 2 * args.tokens - 64:
        cli.error(
            "Allow at least 512 prompt tokens, 4 output tokens and room for the follow-up"
        )
    with args.out.open("w") if args.out else nullcontext() as out:
        results = {}
        for name, color in cases.items():
            results[name] = run(
                args, model["id"], color, out, seed["cases"][name] if seed else None
            )
    if args.seed_disk:
        manifest = dict(
            instance=instance,
            model=model["id"],
            prompt_tokens=args.prompt_tokens,
            tokens=args.tokens,
            cases=results,
        )
        path.write_text(json.dumps(manifest, indent=2) + "\n")
    print("PASS")


if __name__ == "__main__":
    main()
