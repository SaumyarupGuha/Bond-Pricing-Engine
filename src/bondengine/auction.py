"""Uniform-price (Dutch) auction clearing for a new bond issue.

Investors bid (yield, amount).  The issuer wants to raise ``target`` lots as
cheaply as possible, so it accepts the LOWEST yields first:

1. sort bids by yield (ties keep submission order - deterministic);
2. accept whole bids until the next yield level would overshoot the target;
3. the yield of that marginal level is the CUT-OFF yield - every winner is
   allotted at this single yield (uniform price);
4. bids exactly at the cut-off share what is left PRO-RATA, in whole lots,
   using largest-remainder rounding so the total is exact.

Invariants (property-tested):
* total allotted == min(target, total bid)         - never over/under-allot
* 0 <= allotment <= bid amount, integers           - no double allocation
* yield < cut-off -> fully filled; > cut-off -> zero
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .errors import AuctionError


@dataclass(frozen=True, slots=True)
class Bid:
    bidder: str
    yield_: float
    amount: int  # lots


@dataclass(frozen=True, slots=True)
class AuctionResult:
    cutoff_yield: float
    allotments: tuple[int, ...]  # aligned with the input bid order
    total_allotted: int
    target: int
    total_bid: int
    pro_rata_fraction: float  # share filled at the cut-off level (1.0 = full)

    @property
    def undersubscribed(self) -> bool:
        return self.total_bid < self.target


def clear_uniform_price(bids: list[Bid], target: int) -> AuctionResult:
    if not isinstance(target, int) or target <= 0:
        raise AuctionError("target must be a positive integer number of lots")
    if not bids:
        raise AuctionError("no bids")
    for b in bids:
        if not isinstance(b.amount, int) or isinstance(b.amount, bool) or b.amount <= 0:
            raise AuctionError(f"bid by {b.bidder}: amount must be a positive integer")
        if not math.isfinite(b.yield_):
            raise AuctionError(f"bid by {b.bidder}: yield must be finite")

    order = sorted(range(len(bids)), key=lambda i: (bids[i].yield_, i))
    allot = [0] * len(bids)
    total_bid = sum(b.amount for b in bids)
    remaining = target
    cutoff = bids[order[-1]].yield_
    fraction = 1.0

    k = 0
    while k < len(order) and remaining > 0:
        level_yield = bids[order[k]].yield_
        level = []
        while k < len(order) and bids[order[k]].yield_ == level_yield:
            level.append(order[k])
            k += 1
        level_total = sum(bids[i].amount for i in level)
        cutoff = level_yield
        if level_total <= remaining:
            for i in level:
                allot[i] = bids[i].amount
            remaining -= level_total
            continue
        # marginal level: pro-rata with largest-remainder rounding
        # (exact integer arithmetic: float division could round 2.999.. up to 3)
        fraction = remaining / level_total
        parts = [divmod(bids[i].amount * remaining, level_total) for i in level]
        floors = [q for q, _ in parts]
        leftover = remaining - sum(floors)  # 0 <= leftover < len(level)
        by_remainder = sorted(range(len(level)), key=lambda m: (-parts[m][1], m))
        for m in by_remainder[:leftover]:
            floors[m] += 1
        for m, i in enumerate(level):
            allot[i] = floors[m]
        remaining = 0

    total = sum(allot)
    return AuctionResult(cutoff, tuple(allot), total, target, total_bid, fraction)
