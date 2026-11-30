"""
Client node runner — entrypoint for each bank node.

Usage
-----
    python -m trustfed.client.run_client --client-id bank_A --client-idx 0 --name "Alpha Bank"
    python -m trustfed.client.run_client --client-id bank_B --client-idx 1 --name "Beta Bank"
    python -m trustfed.client.run_client --client-id bank_C --client-idx 2 --name "Gamma Bank"
"""
from __future__ import annotations

import argparse
import logging

from trustfed.client.node import ClientNode
from trustfed.config import FL_CONFIG

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TrustFed Client Node")
    parser.add_argument(
        "--client-id",
        type=str,
        required=True,
        help="Unique client identifier (e.g., bank_A)",
    )
    parser.add_argument(
        "--client-idx",
        type=int,
        required=True,
        help="Partition index (0-based) for local data shard",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Human-readable name for this node",
    )
    parser.add_argument(
        "--num-rounds",
        type=int,
        default=None,
        help=f"Number of FL rounds (default: {FL_CONFIG.num_rounds} from config)",
    )
    parser.add_argument(
        "--drop-after-round",
        type=int,
        default=None,
        help="Optional: simulate node crash/dropout after completing N rounds.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    node = ClientNode(
        client_id=args.client_id,
        client_idx=args.client_idx,
        name=args.name,
    )
    node.run(num_rounds=args.num_rounds, drop_after_round=args.drop_after_round)


if __name__ == "__main__":
    main()
