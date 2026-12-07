#!/usr/bin/env python
"""
AI Financial Researcher Agent – CLI entry point
================================================
Usage
-----
  python main.py --url https://arxiv.org --max-papers 5
  python main.py --url https://papers.ssrn.com --max-papers 3
  python main.py --url https://arxiv.org  # defaults to 5 papers
"""

import argparse
import logging
import sys
import os
import io

if sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', write_through=True)

# Ensure the project root is on the path
sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv()

from graph import run_pipeline

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.WARNING,         # suppress library noise
    format="%(levelname)s | %(name)s | %(message)s",
)
logging.getLogger("nodes").setLevel(logging.INFO)


def main():
    parser = argparse.ArgumentParser(
        description="AI Financial Researcher Agent – extracts trading strategies "
                    "from research papers using LangGraph + Claude Haiku.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --url https://arxiv.org --max-papers 5
  python main.py --url https://papers.ssrn.com --max-papers 3
        """,
    )

    parser.add_argument(
        "--url",
        required=False,
        default="https://scholar.google.com",
        help="Base URL (used for state tracking; search uses APIs automatically)",
    )
    parser.add_argument(
        "--max-papers",
        type=int,
        default=100,
        help="Maximum number of papers to process (default: 5)",
    )
    parser.add_argument(
        "--output-dir",
        default="./db",
        help="Directory for the JSON database (default: ./db)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Override output directory via env var (json_database_node reads this)
    os.environ["OUTPUT_DIR"] = args.output_dir

    # Validate API key
    api_key = os.getenv("ANTHROPIC_API_KEY", "") or os.getenv("CLAUDE_API_KEY", "")
    if not api_key or api_key == "your_anthropic_api_key_here":
        print("\n⚠️  WARNING: ANTHROPIC_API_KEY is not set.")
        print("   Set it in a .env file (copy .env.example → .env) or as an env var.")
        print("   The pipeline will run but Research Extraction will be skipped.\n")

    try:
        final_state = run_pipeline(
            website_url=args.url,
            max_papers=args.max_papers,
        )
        saved = final_state.get("papers_saved", 0)
        print(f"\n✅ Done. {saved} paper(s) saved to: {os.path.abspath(args.output_dir)}")
    except KeyboardInterrupt:
        print("\n\n⛔ Interrupted by user.")
        sys.exit(0)
    except Exception as exc:
        print(f"\n❌ Fatal error: {exc}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
 