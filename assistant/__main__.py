"""CLI runner for the HR assistant: `python -m assistant "Your question"` or interactive mode."""
from __future__ import annotations

import sys

from .qa import answer


def format_result(result: dict) -> str:
    """Format an assistant result dict for human-readable terminal output."""
    lines = [f"Answer: {result['answer']}"]
    if result.get("section"):
        lines.append(f"Section: {result['section']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args:
        question = " ".join(args).strip()
        print(format_result(answer(question)))
        return 0

    print("HR Policy Assistant (type 'exit' or 'quit' to stop)")
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question or question.lower() in {"exit", "quit", "q"}:
            break
        print(format_result(answer(question)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
