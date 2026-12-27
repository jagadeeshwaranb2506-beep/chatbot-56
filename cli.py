"""Interactive and single-shot command-line interface for Nova Chatbot."""

from __future__ import annotations

import argparse
import sys
from typing import Callable

from chatbot.engine import ChatbotEngine


def _supports_color(no_color: bool) -> bool:
    if no_color:
        return False
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def _paint(text: str, code: str, use_color: bool) -> str:
    if not use_color:
        return text
    return f"\033[{code}m{text}\033[0m"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Nova Chatbot CLI")
    parser.add_argument(
        "-m",
        "--message",
        help="Send a single message and exit instead of entering interactive mode.",
    )
    parser.add_argument(
        "-s",
        "--session",
        default="cli-default",
        help="Session identifier to preserve memory across turns (default: cli-default).",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI colors in terminal output.",
    )
    return parser


def run_cli(
    argv: list[str] | None = None,
    engine: ChatbotEngine | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    """Run either single-shot or interactive CLI chat."""
    args = build_parser().parse_args(argv)
    bot_engine = engine if engine is not None else ChatbotEngine()
    use_color = _supports_color(args.no_color)

    if args.message is not None:
        resp = bot_engine.respond(args.message, session_id=args.session)
        output_fn(resp.reply)
        return 0

    banner = _paint(
        f"Nova Chatbot CLI ({bot_engine.mode_label}) — type /help for commands or /quit to exit.",
        "1;36",
        use_color,
    )
    output_fn(banner)

    while True:
        try:
            prompt = _paint("You> ", "1;32", use_color)
            user_input = input_fn(prompt)
        except (EOFError, KeyboardInterrupt):
            output_fn("\nGoodbye!")
            return 0

        cleaned = user_input.strip()
        if not cleaned:
            continue
        if cleaned.lower() in {"/quit", "/exit", "quit", "exit"}:
            output_fn("Goodbye!")
            return 0

        response = bot_engine.respond(cleaned, session_id=args.session)
        bot_prefix = _paint("Nova> ", "1;34", use_color)
        meta = _paint(f"[{response.source} | {int(response.confidence * 100)}%]", "2", use_color)
        output_fn(f"{bot_prefix}{response.reply} {meta}")


if __name__ == "__main__":
    raise SystemExit(run_cli())
