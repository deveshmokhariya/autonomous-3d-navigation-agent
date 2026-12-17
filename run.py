"""CLI entrypoint for the Autonomous 3D Navigation AI Agent."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from navagent.agent import run_agent
from navagent.config import load_dotenv
from navagent.models import ErrorInfo
from navagent.result import build_error_result, write_result_atomic


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Autonomous 3D Navigation AI Agent",
    )
    parser.add_argument(
        "--scene",
        required=True,
        help="Path to the scene JSON file.",
    )
    parser.add_argument(
        "--request",
        required=True,
        help="Natural-language navigation request.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output path for the result JSON file.",
    )
    parser.add_argument(
        "--session",
        default=None,
        help="Optional session JSON file for multi-turn state.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the navigation agent once and write a schema-validated result JSON file."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    load_dotenv(PROJECT_ROOT / ".env")
    scene_path = Path(args.scene)
    out_path = Path(args.out)
    session_path = Path(args.session) if args.session is not None else None
    raw_request: str = args.request

    try:
        result_payload = run_agent(
            scene_path=scene_path,
            request=raw_request,
            session_path=session_path,
        )
    except Exception as exc:
        result_payload = build_error_result(
            scene_id=scene_path.stem or "unknown",
            request=raw_request,
            error=ErrorInfo(
                code="OTHER",
                message=f"Unexpected runtime failure ({type(exc).__name__}): {exc}",
            ),
            attempts=0,
        )

    write_result_atomic(out_path, result_payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
