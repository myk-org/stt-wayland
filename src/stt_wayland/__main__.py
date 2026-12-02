"""Entry point for stt-daemon command."""

import argparse

from .daemon import run


def main() -> None:
    """Run the STT daemon."""
    parser = argparse.ArgumentParser(
        description="Speech-to-Text daemon for Wayland",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--refine",
        action="store_true",
        default=False,
        help="Enable AI-based typo and grammar correction on transcribed text (default: disabled)",
    )
    parser.add_argument(
        "--format",
        action="store_true",
        default=False,
        help="Enable plain-text formatting of refined output (requires --refine)",
    )
    parser.add_argument(
        "--instruction-keyword",
        type=str,
        default=None,
        help="Keyword to separate content from AI instructions (e.g., 'boom'). If not set, feature is disabled.",
    )
    parser.add_argument(
        "--ask-keyword",
        type=str,
        default=None,
        help="Keyword at start of speech triggers AI query mode - AI's answer is typed instead of transcription",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        default=False,
        help="Enable live streaming STT mode using Gemini Live API (types text incrementally while speaking)",
    )
    args = parser.parse_args()

    if args.format and not args.refine:
        parser.error("--format requires --refine")

    if args.live and any((args.refine, args.format, args.instruction_keyword, args.ask_keyword)):
        parser.error("--live cannot be combined with --refine, --format, --instruction-keyword, or --ask-keyword")

    run(
        refine=args.refine,
        format_output=args.format,
        instruction_keyword=args.instruction_keyword,
        ask_keyword=args.ask_keyword,
        live=args.live,
    )


if __name__ == "__main__":
    main()
