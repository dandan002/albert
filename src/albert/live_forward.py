"""Live (real-money) versions of the three forward paper rules (``albert.paper_forward``).

cmn and apr started 2026-11-25 at the user's request ("Let's just run the approval NO and culture
maker live please") after four days of paper trading (apr 11 fills, cmn 1 fill). hits was added
2026-11-30 ("Make sure all of the paper ones run live too") with no paper trade yet: the only
preview since the paper start (2026-11-24) was prose, with no table. The paper pass bars were not
met; the user chose to go live anyway. The paper service keeps running alongside as the control.

``cmn`` (client_order_id prefix ``albc``): the paper rule unchanged.
    At each event's scheduled close - 72 h in the 37 culture_flow series, on legs whose live book is
    really two-sided with mid <= 5c, rest a 1-contract post-only NO bid that sells YES at
    ceil(mid + 12c). Cheapest NO first, <= 3 legs per event. Each order expires at its leg's close.
    It is cancelled when the leg leaves the open listing or the event's close moves. Fills are the
    exchange's, held to settlement.
``apr`` (prefix ``alba``): the paper rule unchanged.
    12 h before each KXTRUMPAPPROVE settlement, buy 1 NO at 1 - best YES bid on every leg with
    5c < mid <= 15c, spread <= 10c and at least 1 contract bid, except legs where NO plus the fee
    costs 99c or more (no possible profit). The order is immediate-or-cancel
    with that limit price.
``hits`` (prefix ``albh``): the paper rule with smaller orders.
    On first sight of a HITS Daily Double chart preview with a table (listing pages polled every 5 min
    Tue 13:00-21:00 ET, every 30 min otherwise; raw HTML frozen under ``<env>/hits_raw/``), price every
    open KXALBUMEQUIV strike of that tracking week with the frozen dev fit. Buy YES at the best ask or NO
    at 1 - best bid when the edge after the taker fee is >= 5c, immediate-or-cancel at that price, up
    to the displayed size, $1.00 per order and $1.25 per event (the paper sizes on its $25 bankroll),
    best edge first. The one change: at most 5 contracts per order (paper 10), the order client's
    per-order cap. Posts already up at the first start are seeded, not traded.
apr and hits are the only taker orders on the account (``KalshiTrader(allow_taker=True)`` allows
IOC/FOK only).

Safety, on top of the order layer (prod gate, write allowlist, own-orders-only cancels, per-order
caps, global KILL/HALT refusals, audit log):

* **Per-rule worst-case caps.** Resting own orders (count x price + fee) plus the cost of own fills
  whose market has not settled stay within ``cmn_cap`` / ``apr_cap`` / ``hits_cap`` (default $15 / $5 /
  $5). With the mentions bot's $40 cap, the bots' worst cases sum to the guard's $65 KILL line.
* **Hands off other orders.** A market where the account holds any position or any other resting
  order (manual, another bot or the other rule) is never touched.
* **Hard stops.** The global KILL, this bot's STOP file (``data/live/forward/STOP``) or the run time
  ending cancels every own order and exits.
* **Daily-loss HALT.** The guard's halt cancels own resting orders, and no new decision is taken
  until it lapses.
* **SIGTERM (a service stop or restart).** Cancels every own order. The next start reposts the
  cancelled cmn bids at the same price while their leg is open. They are post-only, so a bid that
  would now cross is rejected and dropped. A restart therefore does not change the rule.
* **Strays.** Own orders the ledger does not know (from a crashed run) are cancelled.

State is an append-only ledger ``data/live/forward/<env>/ledger.jsonl``, replayed on start, plus
``status.json`` each pass. The guard books the fills under the tags ``albc`` / ``alba`` / ``albh``.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import math
import os
import re
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from albert.fees import kalshi_fee
from albert.paper_forward import (
    APR_LEAD,
    APR_SERIES,
    CMN_LEAD,
    CMN_MAX_LEGS,
    CMN_PREFILTER_ASK,
    CMN_SERIES,
    DECIDE_WINDOW,
    HITS_LISTINGS,
    HITS_SERIES,
    apr_pick,
    book_top,
    cap_event,
    cmn_quote,
    cmn_rank,
    hits_fast_window,
    hits_prices,
    iso,
    listing_quote,
    no_size_at,
    parse_t,
    settle_instant,
    taker_pick,
)
from albert.venues.kalshi_trade import TradeError, order_body

PREFIX = {"cmn": "albc", "apr": "alba", "hits": "albh"}
RULES = tuple(PREFIX)
EVERY = {"cmn": timedelta(minutes=10), "apr": timedelta(minutes=5)}     # hits: hits_every()
HITS_ORDER_USD = 1.00       # paper: 4% of its $25 bankroll per order
HITS_EVENT_USD = 1.25       # paper: 5% of $25 per event
HITS_MAX_N = 5              # paper 10; the order client's per-order cap (kalshi_trade.ORDER_LIMITS)
CLOSE_MOVE_S = 60
MIN_LIFE = timedelta(minutes=5)     # no cmn bid is (re)posted with less than this left before its leg closes
MAX_ERRORS = 10                     # consecutive failed passes -> cancel everything and exit (systemd restarts)
EPS = 1e-9
# The one change from the paper rule: an apr leg whose NO costs 1 - bid + fee >= $0.99 (a 1c YES bid)
# can only lose or pay 0 (99c + the 1c fee for $1), so it is skipped (found in the dry smoke 2026-11-25).
MIN_UPSIDE = 0.01
# Prod order detail can lag the create response: on 2026-11-26, 27 and 29 all three apr IOCs were
# reported filled by the create response but read as not filled 16 ms later, so the ledger said
# "ioc not filled" for real fills. An order whose create response reported a fill is re-read
# RESOLVE_TRIES times (RESOLVE_WAIT_S x try apart), then left pending for the next pass, never ended.
RESOLVE_TRIES = 4
RESOLVE_WAIT_S = 0.5
# The resting list and order detail lag writes by up to a few seconds both ways (2026-11-30: 11 reposted
# bids were missing from the list and 404 milliseconds after their create, and still listed ~2 s after
# their cancel). An own order younger than FRESH_S that is missing or 404 is left for a later pass, and
# an own order still listed less than FRESH_S after the ledger ended it is not yet a stray.
FRESH_S = 120


@dataclass(frozen=True)
class ForwardLimits:
    cmn_cap: float = 15.0
    apr_cap: float = 5.0
    hits_cap: float = 5.0

    def cap(self, rule: str) -> float:
        return float(getattr(self, f"{rule}_cap"))


def hits_every(t: datetime) -> timedelta:
    """The paper poll cadence: 5 min Tue 13:00-21:00 ET (preview day), 30 min otherwise."""
    return timedelta(minutes=5 if hits_fast_window(t) else 30)


def rule_of(coid: str | None) -> str | None:
    for rule, p in PREFIX.items():
        if (coid or "").startswith(p):
            return rule
    return None


def order_fill(o: dict[str, Any]) -> tuple[float, float]:
    """(contracts filled, total cost including fees) of a ``GET /portfolio/orders/{id}`` order."""
    def f(k: str) -> float:
        v = o.get(k)
        return float(v) if v not in (None, "") else 0.0

    cost = (f("maker_fill_cost_dollars") + f("taker_fill_cost_dollars")
            + f("maker_fees_dollars") + f("taker_fees_dollars"))
    return f("fill_count_fp"), round(cost, 6)


def reported_fill(o: dict[str, Any]) -> float:
    """Contracts the create response said filled (an IOC's ``fill_count``); 0 for a resting post."""
    v = (o.get("response") or {}).get("fill_count")
    try:
        return float(v) if v not in (None, "") else 0.0
    except (TypeError, ValueError):
        return 0.0


def taker_body(ticker: str, side: str, price: float, n: int, coid: str, exchange_index: int = -1) -> dict[str, Any]:
    """``n`` contracts of ``side`` at limit ``price`` (that side's price), immediate-or-cancel (never rests)."""
    body = order_body(ticker, side, price, n, client_order_id=coid, post_only=False, exchange_index=exchange_index)
    body["time_in_force"] = "immediate_or_cancel"
    body.pop("cancel_order_on_pause", None)       # as in the demo plumbing taker test (live_l2)
    return body


def apr_body(ticker: str, price: float, coid: str, exchange_index: int = -1) -> dict[str, Any]:
    """1 NO at limit ``price``, immediate-or-cancel (never rests)."""
    return taker_body(ticker, "no", price, 1, coid, exchange_index)


class ForwardBot:
    def __init__(self, env: str, traders: dict[str, Any], api: Any, root: Path, *,
                 limits: ForwardLimits | None = None, rules: tuple[str, ...] = RULES, switches=None,
                 stop_file: Path | None = None, clock: Callable[[], datetime] | None = None,
                 log: Callable[[str], None] = print,
                 sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
                 web: Callable[[str], tuple[int, str, bytes]] | None = None) -> None:
        if not rules or any(r not in PREFIX for r in rules):
            raise ValueError(f"rules must be a non-empty subset of {RULES}")
        self.env, self.traders, self.api = env, traders, api
        self.rules, self.limits, self.switches = tuple(rules), limits or ForwardLimits(), switches
        self.reader = traders[self.rules[0]]
        self.dir = root / env
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "ledger.jsonl"
        self.stop_file = stop_file or root / "STOP"
        self.clock = clock or (lambda: datetime.now(UTC))
        self.say = log
        self.sleep = sleep
        self.run_id = self.clock().strftime("%Y%m%dT%H%M%S")
        self._n = 0
        self.decided: set[str] = set()
        self.orders: dict[str, dict[str, Any]] = {}     # order_id -> order record + status
        self.fills: dict[str, dict[str, Any]] = {}      # order_id -> fill record
        self.settled: dict[str, str] = {}               # ticker -> result
        self.posts: set[str] = set()                    # HITS post slugs seen (hits)
        self.web: Callable[[str], tuple[int, str, bytes]] | None = web
        self._http: Any = None
        self.due: dict[str, datetime] = {}
        self.halted_by: str | None = None
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    try:
                        self._apply(json.loads(line))
                    except ValueError:
                        continue                         # a torn last line after a crash

    # -- ledger --
    def write(self, kind: str, **rec: Any) -> dict[str, Any]:
        r = {"kind": kind, "ts": iso(self.clock()), **rec}
        with self.path.open("a") as fh:
            fh.write(json.dumps(r, default=str) + "\n")
        self._apply(r)
        return r

    def _apply(self, r: dict[str, Any]) -> None:
        k, oid = r["kind"], r.get("order_id")
        if k == "decision":
            self.decided.add(f"{r['rule']}:{r['key']}")
        elif k == "order" and oid:
            self.orders[oid] = {**r, "status": "resting"}
        elif k == "fill" and oid in self.orders:
            self.fills[oid] = r
            self.orders[oid].update(status="filled", status_ts=r["ts"])
        elif k in ("end", "park") and oid in self.orders and self.orders[oid]["status"] != "filled":
            self.orders[oid].update(status="ended" if k == "end" else "parked", status_ts=r["ts"])
        elif k == "settle":
            self.settled[r["ticker"]] = r["result"]
        elif k in ("post", "seed", "miss"):
            self.posts.add(r["slug"])

    def _coid(self, rule: str) -> str:
        self._n += 1
        return f"{PREFIX[rule]}{self.run_id}-{self._n}"

    # -- accounting --
    def resting(self, rule: str | None = None) -> list[dict[str, Any]]:
        return [o for o in self.orders.values() if o["status"] == "resting" and rule in (None, o["rule"])]

    def used(self, rule: str) -> float:
        """Worst case: resting own orders (count x price + fee) plus own fills not settled yet."""
        rest = sum(o.get("n", 1) * o["price"] + o.get("fee", 0.0) for o in self.resting(rule))
        pos = sum(f["cost"] for f in self.fills.values() if f["rule"] == rule and f["ticker"] not in self.settled)
        return round(rest + pos, 6)

    async def _pub(self, fn: Callable[..., Any], *args: Any) -> Any:
        return await asyncio.to_thread(fn, *args)

    async def blocked(self) -> set[str]:
        """Markets with any position or any resting order (every source)."""
        resting = await self.reader.orders("resting")
        pos = await self.reader.positions()
        return {o.ticker for o in resting} | {t for t, q in pos.items() if abs(q) > EPS}

    # -- exchange sync --
    async def _resolve(self, oid: str, *, note: str | None = None, cancelled: bool = False) -> str:
        """Settle an own order that left the book: logs its fill. Returns filled | ended | resting | pending.

        ``pending``: the create response reported a fill that the order detail does not show yet
        (see RESOLVE_TRIES); the order stays open in the ledger and is resolved on a later pass.
        ``cancelled``: the caller just cancelled it, so a ``resting`` read is the same lag and is re-read
        (2026-11-30: a restart read 11 just-cancelled cmn bids as resting and ended them unparked)."""
        o = self.orders[oid]
        reported = reported_fill(o)
        d: dict[str, Any] = {}
        for i in range(RESOLVE_TRIES if reported > EPS or cancelled else 1):
            if i:
                await self.sleep(RESOLVE_WAIT_S * i)
            try:
                d = (await self.reader.get(f"/portfolio/orders/{oid}")).get("order") or {}
            except TradeError as err:
                if err.status != 404:
                    raise
                d = {}
            if d.get("status") == "resting":
                if cancelled and i + 1 < RESOLVE_TRIES:
                    continue
                return "resting"
            qty, cost = order_fill(d)
            if qty > EPS:
                extra = {"note": note} if note else {}
                self.write("fill", rule=o["rule"], order_id=oid, event=o["event"], ticker=o["ticker"], side=o["side"],
                           price=o["price"], qty=qty, cost=cost, close_time=o.get("close_time"),
                           taker=float(d.get("taker_fill_cost_dollars") or 0) > 0,
                           exchange_ts=d.get("last_update_time"), reads=i + 1, **extra)
                self.say(f"{o['rule']} fill {o['ticker']} NO @{o['price']:.2f} (cost ${cost:.2f})")
                return "filled"
        if reported > EPS:
            self.say(f"{o['rule']} {oid}: create reported {reported:g} filled, order detail "
                     f"{d.get('status') or 'not found'} after {RESOLVE_TRIES} reads; resolving next pass")
            return "pending"
        if not d and self._age_s(o.get("ts")) < FRESH_S:
            return "pending"                  # too young for a 404 to mean anything (FRESH_S)
        if d:
            o["exchange_status"] = d.get("status")
        return "ended"

    def _age_s(self, ts: str | None) -> float:
        t = parse_t(ts) if ts else None
        return (self.clock() - t).total_seconds() if t else float("inf")

    async def reconcile(self) -> int:
        """Re-read own orders the ledger ended unfilled although their create response reported a fill
        (the pre-2026-11-29 race, see RESOLVE_TRIES): their fills are appended from the exchange's record."""
        n = 0
        for oid, o in list(self.orders.items()):
            if o["status"] == "ended" and oid not in self.fills and reported_fill(o) > EPS:
                st = await self._resolve(oid, note="reconciled: create response reported a fill the ledger had ended")
                n += st == "filled"
        return n

    async def sync(self) -> None:
        """Reconcile own orders with the exchange: strays are cancelled, gone orders resolved."""
        resting = await self.reader.orders("resting")
        on_book = {o.order_id for o in resting}
        for o in resting:
            rule = rule_of(o.client_order_id)
            mine = self.orders.get(o.order_id)
            # own orders the ledger does not hold as resting: unknown (a crashed run) or ended / parked
            # more than FRESH_S ago although a cancel did not take; never left on the book untracked
            if rule and (mine is None or (mine["status"] != "resting" and self._age_s(mine.get("status_ts")) >= FRESH_S)):
                try:
                    await self.traders.get(rule, self.reader).cancel(o.order_id, o.ticker)
                except TradeError as err:
                    if err.status != 404:
                        self.write("error", what=f"stray cancel {o.order_id}", error=str(err)[:200])
                        continue
                self.write("stray_cancel", order_id_stray=o.order_id, coid=o.client_order_id, ticker=o.ticker)
        for oid, o in list(self.orders.items()):
            if o["status"] == "resting" and oid not in on_book:
                st = await self._resolve(oid)
                if st == "ended":
                    self.write("end", order_id=oid, reason=o.get("exchange_status") or "left the book")

    async def _cancel(self, oid: str, reason: str, *, park: bool = False) -> None:
        o = self.orders[oid]
        try:
            await self.traders.get(o["rule"], self.reader).cancel(oid, o["ticker"])
        except TradeError as err:
            if err.status != 404:
                raise
        st = await self._resolve(oid, cancelled=True)
        if st not in ("filled", "pending"):
            self.write("park" if park else "end", order_id=oid, reason=reason)

    async def settle(self, now: datetime) -> None:
        todo = sorted({f["ticker"] for f in self.fills.values() if f["ticker"] not in self.settled
                       and (parse_t(f.get("close_time")) or now) <= now})
        if not todo:
            return
        for m in await self._pub(self.api.markets, todo):
            res = m.get("result")
            if res not in ("yes", "no") or m.get("ticker") in self.settled:
                continue
            mine = [f for f in self.fills.values() if f["ticker"] == m["ticker"]]
            pnl = sum(f["qty"] * (1.0 if res == f["side"] else 0.0) - f["cost"] for f in mine)
            self.write("settle", ticker=m["ticker"], result=res, pnl=round(pnl, 4),
                       rules=sorted({f["rule"] for f in mine}))
            self.say(f"settled {m['ticker']} {res}: {pnl:+.2f}")

    # -- cmn --
    async def cmn_scan(self, now: datetime) -> None:
        open_by_ticker: dict[str, dict[str, Any]] = {}
        events: dict[str, list[dict[str, Any]]] = {}
        listed: set[str] = set()
        for s in CMN_SERIES:
            try:
                ms = await self._pub(self.api.open_markets, s)
            except Exception as err:  # noqa: BLE001 - one series failing must not stop the scan
                self.write("error", what=f"cmn list {s}", error=repr(err)[:200])
                continue
            listed.add(s)
            for m in ms:
                open_by_ticker[m["ticker"]] = m
                events.setdefault(m["event_ticker"], []).append(m)
        for o in self.resting("cmn"):
            if o["series"] not in listed:
                continue
            ev = events.get(o["event"])
            reason = None
            if o["ticker"] not in open_by_ticker:
                reason = "left open listing"
            elif ev and abs((max(parse_t(x["close_time"]) for x in ev) - parse_t(o["ev_close"])).total_seconds()) > CLOSE_MOVE_S:
                reason = "event close moved"
            if reason:
                await self._cancel(o["order_id"], reason)
        due = []
        for ev_t, legs in sorted(events.items()):
            if f"cmn:{ev_t}" in self.decided:
                continue
            close = max(parse_t(m["close_time"]) for m in legs)
            if close - CMN_LEAD <= now < close - CMN_LEAD + DECIDE_WINDOW:
                due.append((ev_t, legs, close))
        if due:
            blocked = await self.blocked()
            for ev_t, legs, close in due:
                await self._cmn_decide(ev_t, legs, close, now, blocked)

    async def _cmn_decide(self, ev_t: str, legs: list[dict[str, Any]], close: datetime, now: datetime,
                          blocked: set[str]) -> None:
        series = ev_t.split("-")[0]
        fee_type, mult = await self._pub(self.api.fee, series)
        seen, cands = [], []
        for m in legs:
            q = listing_quote(m)
            row: dict[str, Any] = {"ticker": m["ticker"], "listing": q}
            if q["yes_ask"] is not None and q["yes_ask"] <= CMN_PREFILTER_ASK:
                ob = await self._pub(self.api.book, m["ticker"])
                top = book_top(ob)
                row["book"] = top
                quote = cmn_quote(top)
                if quote is not None:
                    quote["ahead"] = no_size_at(ob, quote["price"])
                    cands.append({"ticker": m["ticker"], "close_time": m["close_time"], **quote, "top": top})
                    row["quote"] = quote
            seen.append(row)
        placed, skipped = [], []
        shards = await self._shards([c["ticker"] for c in cands])
        for c in cmn_rank(cands):
            fee = kalshi_fee(1, c["price"], maker=True, fee_type=fee_type, multiplier=mult)
            why = None
            if len(placed) >= CMN_MAX_LEGS:
                why = "max legs"
            elif c["ticker"] in blocked:
                why = "market has a position or another order"
            elif parse_t(c["close_time"]) - now < MIN_LIFE:
                why = "leg closing"
            elif self.used("cmn") + c["price"] + fee > self.limits.cmn_cap + EPS:
                why = f"cap ${self.limits.cmn_cap:.2f}"
            if why:
                skipped.append({"ticker": c["ticker"], "price": c["price"], "why": why})
                continue
            oid = await self._post_cmn(ticker=c["ticker"], event=ev_t, series=series, price=c["price"], fee=fee,
                                       fee_type=fee_type, ev_close=iso(close), close_time=c["close_time"],
                                       shard=shards.get(c["ticker"], -1),
                                       extra={"mid": c["mid"], "sell_at": c["sell_at"], "ahead": c["ahead"],
                                              "top": c["top"]})
            if oid:
                placed.append(oid)
                blocked.add(c["ticker"])
        self.write("decision", rule="cmn", key=ev_t, series=series, ev_close=iso(close), legs=len(legs),
                   candidates=len(cands), placed=placed, skipped=skipped, seen=seen)
        if cands:
            self.say(f"cmn {ev_t}: {len(cands)} qualifying legs, {len(placed)} NO bids posted")

    async def _post_cmn(self, *, ticker: str, event: str, series: str, price: float, fee: float,
                        fee_type: str | None, ev_close: str, close_time: str, shard: int = -1,
                        extra: dict[str, Any] | None = None) -> str | None:
        coid = self._coid("cmn")
        exp = math.floor(parse_t(close_time).timestamp())
        body = order_body(ticker, "no", price, 1, client_order_id=coid, expiration_ts=exp, exchange_index=shard)
        try:
            resp = await self.traders["cmn"].create(body)
        except TradeError as err:
            self.write("reject", rule="cmn", event=event, ticker=ticker, price=price, error=str(err)[:300])
            return None
        oid = resp.get("order_id")
        if not oid:
            self.write("reject", rule="cmn", event=event, ticker=ticker, price=price, error=f"no order_id: {resp}")
            return None
        self.write("order", rule="cmn", order_id=oid, coid=coid, event=event, series=series, ticker=ticker,
                   side="no", price=price, fee=fee, fee_type=fee_type, ev_close=ev_close, close_time=close_time,
                   expiration=exp, **(extra or {}))
        return oid

    async def _shards(self, tickers: list[str]) -> dict[str, int]:
        if not tickers:
            return {}
        try:
            return await self.reader.shards(tickers)
        except TradeError:
            return {}                     # auto-route (-1)

    # -- apr --
    async def apr_scan(self, now: datetime) -> None:
        events: dict[str, list[dict[str, Any]]] = {}
        for m in await self._pub(self.api.open_markets, APR_SERIES):
            events.setdefault(m["event_ticker"], []).append(m)
        for ev_t, legs in sorted(events.items()):
            if f"apr:{ev_t}" in self.decided:
                continue
            settle = settle_instant(max(parse_t(m["close_time"]) for m in legs))
            if not settle - APR_LEAD <= now < settle - APR_LEAD + DECIDE_WINDOW:
                continue
            _, mult = await self._pub(self.api.fee, APR_SERIES)
            blocked = await self.blocked()
            shards = await self._shards([m["ticker"] for m in legs])
            seen, filled = [], 0
            for m in sorted(legs, key=lambda m: m["ticker"]):
                top = book_top(await self._pub(self.api.book, m["ticker"]))
                pick = apr_pick(top, mult)
                row: dict[str, Any] = {"ticker": m["ticker"], "top": top, "pick": pick is not None}
                if pick is not None:
                    if 1 - pick["price"] - pick["fee"] < MIN_UPSIDE - EPS:
                        row["skip"] = "no upside after fee"
                    elif m["ticker"] in blocked:
                        row["skip"] = "market has a position or another order"
                    elif self.used("apr") + pick["price"] + pick["fee"] > self.limits.apr_cap + EPS:
                        row["skip"] = f"cap ${self.limits.apr_cap:.2f}"
                    else:
                        row["result"] = await self._take_apr(ev_t, m, pick, top, shards.get(m["ticker"], -1))
                        filled += row["result"] == "filled"
                seen.append(row)
            self.write("decision", rule="apr", key=ev_t, settle=iso(settle), legs=len(legs), filled=filled, seen=seen)
            self.say(f"apr {ev_t}: {filled} NO bought")

    async def _take_apr(self, event: str, m: dict[str, Any], pick: dict[str, Any], top: dict[str, Any],
                        shard: int) -> str:
        return await self._take("apr", event=event, series=APR_SERIES, ticker=m["ticker"], side="no",
                                price=pick["price"], n=1, fee=pick["fee"], top=top, close_time=m["close_time"],
                                shard=shard, extra={"mid": pick["mid"]})

    async def _take(self, rule: str, *, event: str, series: str, ticker: str, side: str, price: float, n: int,
                    fee: float, top: dict[str, Any], close_time: str | None, shard: int,
                    extra: dict[str, Any] | None = None) -> str:
        """One immediate-or-cancel taker order, then its fill from the exchange's record."""
        coid = self._coid(rule)
        try:
            resp = await self.traders[rule].create(taker_body(ticker, side, price, n, coid, shard))
        except TradeError as err:
            self.write("reject", rule=rule, event=event, ticker=ticker, side=side, price=price, n=n,
                       error=str(err)[:300])
            return "rejected"
        oid = resp.get("order_id")
        if not oid:
            self.write("reject", rule=rule, event=event, ticker=ticker, side=side, price=price, n=n,
                       error=f"no order_id: {resp}")
            return "rejected"
        self.write("order", rule=rule, order_id=oid, coid=coid, event=event, series=series, ticker=ticker,
                   side=side, price=price, n=n, fee=fee, top=top, close_time=close_time, response=resp,
                   **(extra or {}))
        try:
            st = await self._resolve(oid)
        except TradeError as err:         # resolved on the next pass (the order is not on the book)
            self.write("error", what=f"resolve {oid}", error=str(err)[:200])
            return "unknown"
        if st == "ended":
            self.write("end", order_id=oid, reason="ioc not filled")
        return st                         # pending: the next pass's sync resolves it (still counted in used())

    # -- hits --
    async def _get_web(self, url: str) -> tuple[int, str, bytes]:
        if self.web is not None:
            return await asyncio.to_thread(self.web, url)
        if self._http is None:
            import httpx

            from albert.research.music_charts import UA

            self._http = httpx.Client(timeout=60, headers={"User-Agent": UA}, follow_redirects=True)
        r = await asyncio.to_thread(self._http.get, url)
        return r.status_code, r.text, r.content

    async def hits_scan(self, now: datetime) -> None:
        """New HITS chart posts: freeze each, and trade a tracking week's first preview with a table."""
        from albert.research import music_charts as mc

        slugs: set[str] = set()
        for path in HITS_LISTINGS:
            st, text, _ = await self._get_web(f"{mc.HITS}{path}")
            if st == 200:
                slugs |= mc.hits_page_slugs(text, now.date())           # links + recent embedded-JSON slugs
            await self.sleep(1)
        if not slugs:
            self.write("error", what="hits listings", error="no post slugs on the listing pages")
            return
        first_run = not self.posts
        for slug in sorted(slugs - self.posts):
            if first_run:
                self.write("seed", rule="hits", slug=slug)
                continue
            st, text, content = await self._get_web(f"{mc.HITS}/news/charts/{slug}")
            await self.sleep(1)
            if st == 404:                         # a JSON candidate that is not a chart post: never refetched
                self.write("miss", rule="hits", slug=slug, status=404)
                continue
            if st != 200:
                continue
            seen_t = self.clock()
            raw = self.dir / "hits_raw" / f"{slug}_{seen_t:%Y%m%dT%H%M%SZ}.html.gz"
            raw.parent.mkdir(parents=True, exist_ok=True)
            if not raw.exists():                                  # raw data is append-only
                raw.write_bytes(gzip.compress(content))
            d = mc.parse_hits_post(text, slug)
            pub = parse_t(d["published_at"])
            kind = d["kind"] if not re.search(mc.NON_ALBUM_TABLES, slug) else "non_album"
            week = mc.week_end_for_post(pub or seen_t, kind) if kind in ("preview", "final") else None
            self.write("post", rule="hits", slug=slug, published_at=d["published_at"], post_kind=kind,
                       title=d["title"], week_end=str(week) if week else None, items=d["items"], raw=str(raw),
                       lag_s=(seen_t - pub).total_seconds() if pub else None)
            self.say(f"hits post {slug}: {kind}, week {week}, {len(d['items'])} rows")
            if kind == "preview" and d["items"] and week is not None and f"hits:week:{week}" not in self.decided:
                await self._hits_decide(slug, d["items"], week)
        if first_run:
            # previews already up at the first start are not first sightings: their weeks are skipped
            for slug in sorted(self.posts):
                m = re.search(r"-(20\d\d-\d\d-\d\d)$", slug)
                if m and re.search(r"preview|projection", slug):
                    wk = mc.week_end_for_post(datetime.fromisoformat(m.group(1)).replace(hour=20, tzinfo=UTC),
                                              "preview")
                    if f"hits:week:{wk}" not in self.decided:
                        self.write("decision", rule="hits", key=f"week:{wk}", skipped="preview already up at first run")

    async def _hits_decide(self, slug: str, table: list[dict[str, Any]], week: Any) -> None:
        markets = await self._pub(self.api.open_markets, HITS_SERIES)
        priced = hits_prices(table, markets, week)
        _, mult = await self._pub(self.api.fee, HITS_SERIES)
        blocked = await self.blocked()
        shards = await self._shards([r["ticker"] for r in priced]) if priced else {}
        by_ev: dict[str, list[dict[str, Any]]] = {}
        seen = []
        for r in priced:
            top = book_top(await self._pub(self.api.book, r["ticker"]))
            pick = taker_pick(r["p_model"], top, budget=HITS_ORDER_USD, max_n=HITS_MAX_N, mult=mult)
            seen.append({"ticker": r["ticker"], "strike": r["strike"], "p_model": round(r["p_model"], 4),
                         "activity": r["activity"], "match_score": r["match_score"], "top": top, "pick": pick})
            if pick is not None:
                by_ev.setdefault(r["event_ticker"], []).append({**r, **pick, "top": top})
        rows, filled = [], 0
        for ev_t, cands in sorted(by_ev.items()):
            for o in cap_event(cands, HITS_EVENT_USD):
                cost = o["n"] * o["price"] + o["fee"]
                row: dict[str, Any] = {"ticker": o["ticker"], "side": o["side"], "price": o["price"], "n": o["n"],
                                       "edge": round(o["edge"], 4)}
                if o["ticker"] in blocked:
                    row["skip"] = "market has a position or another order"
                elif self.used("hits") + cost > self.limits.hits_cap + EPS:
                    row["skip"] = f"cap ${self.limits.hits_cap:.2f}"
                else:
                    row["result"] = await self._take(
                        "hits", event=ev_t, series=HITS_SERIES, ticker=o["ticker"], side=o["side"], price=o["price"],
                        n=o["n"], fee=o["fee"], top=o["top"], close_time=o["close_time"],
                        shard=shards.get(o["ticker"], -1),
                        extra={"p_model": o["p_model"], "edge": o["edge"], "activity": o["activity"], "slug": slug,
                               "week_end": str(week)})
                    filled += row["result"] == "filled"
                rows.append(row)
        self.write("decision", rule="hits", key=f"week:{week}", slug=slug, priced=len(priced), seen=seen,
                   orders=rows, filled=filled)
        self.say(f"hits week {week}: {len(priced)} strikes priced, {len(rows)} picks, {filled} filled")

    # -- lifecycle --
    async def prepare(self) -> None:
        """Resolve what happened while down, cancel strays, repair fills the ledger missed, then repost the
        cmn bids a SIGTERM parked."""
        await self.sync()
        if n := await self.reconcile():
            self.say(f"reconciled {n} fill(s) the ledger had ended unfilled")
        now = self.clock()
        parked = [o for o in self.orders.values() if o["status"] == "parked" and o["rule"] in self.rules]
        if not parked:
            return
        blocked = await self.blocked()
        for o in parked:
            why = None
            if parse_t(o["close_time"]) - now < MIN_LIFE:
                why = "leg closing"
            elif o["ticker"] in blocked:
                why = "market has a position or another order"
            elif self.used("cmn") + o["price"] + o.get("fee", 0.0) > self.limits.cmn_cap + EPS:
                why = "cap"
            new = None
            if why is None:
                extra = {k: o[k] for k in ("mid", "sell_at", "ahead", "top") if k in o}
                new = await self._post_cmn(ticker=o["ticker"], event=o["event"], series=o["series"], price=o["price"],
                                           fee=o.get("fee", 0.0), fee_type=o.get("fee_type"), ev_close=o["ev_close"],
                                           close_time=o["close_time"], extra={**extra, "reposts": o["order_id"]})
            self.write("end", order_id=o["order_id"], reason=f"reposted as {new}" if new else f"not reposted: {why or 'rejected'}")

    async def shutdown(self, reason: str, *, park: bool = False) -> None:
        """Cancel every own order. ``park``: cmn bids are reposted at the next start."""
        cancelled: list[str] = []
        for rule in self.rules:
            try:
                cancelled += await self.traders[rule].cancel_own(PREFIX[rule])
            except Exception as err:  # noqa: BLE001 - keep going: the guard sweeps on KILL as a backstop
                self.write("error", what=f"cancel_own {rule}", error=repr(err)[:200])
        for o in self.resting():
            try:
                st = await self._resolve(o["order_id"], cancelled=True)
            except Exception as err:  # noqa: BLE001
                self.write("error", what=f"resolve {o['order_id']}", error=repr(err)[:200])
                continue
            if st == "pending":           # left open in the ledger: the next start's sync resolves it
                continue
            if st != "filled":
                # a bid still read as resting after its cancel is parked too: the next start's sync
                # cancels it if it really is still on the book, before any repost
                kind = "park" if park and o["rule"] == "cmn" and st in ("ended", "resting") else "end"
                self.write(kind, order_id=o["order_id"], reason=f"shutdown: {reason}")
        self.write("shutdown", reason=reason, cancelled=cancelled, park=park)
        self.say(f"live forward stopped: {reason} ({len(cancelled)} orders cancelled)")

    async def tick(self) -> bool:
        """One pass; False when the bot should stop."""
        now = self.clock()
        stop = "stop file" if self.stop_file.exists() else None
        if stop is None and self.switches is not None and (k := self.switches.killed()):
            stop = f"global kill: {k}"
        if stop:
            await self.shutdown(stop)
            return False
        await self.sync()
        await self.settle(now)
        halt = self.switches.halted(now) if self.switches is not None else None
        if halt:
            if halt != self.halted_by:
                self.halted_by = halt
                self.write("halt", reason=halt)
            for o in self.resting():
                await self._cancel(o["order_id"], f"halt: {halt}")
            self.status(now)
            return True
        if self.halted_by:
            self.write("halt_lifted", reason=self.halted_by)
            self.halted_by = None
        for rule in self.rules:
            if now < self.due.get(rule, now):
                continue
            scan = {"cmn": self.cmn_scan, "apr": self.apr_scan, "hits": self.hits_scan}[rule]
            try:
                await scan(now)
            except Exception as err:  # noqa: BLE001 - one rule failing must not stop the others
                self.write("error", what=f"{rule} scan", error=repr(err)[:300])
                self.say(f"{rule} scan failed: {err!r}"[:300])
            self.due[rule] = now + (hits_every(now) if rule == "hits" else EVERY[rule])
        self.status(now)
        return True

    def status(self, now: datetime) -> dict[str, Any]:
        st: dict[str, Any] = {"ts": iso(now), "env": self.env, "rules": list(self.rules), "limits": asdict(self.limits),
                              "halted": self.halted_by}
        for rule in self.rules:
            fills = [f for f in self.fills.values() if f["rule"] == rule]
            st[rule] = {"used": self.used(rule), "cap": self.limits.cap(rule), "resting": len(self.resting(rule)),
                        "fills": len(fills), "open_fills": sum(f["ticker"] not in self.settled for f in fills),
                        "fill_cost": round(sum(f["cost"] for f in fills), 4)}
        tmp = self.dir / ".status.json.tmp"
        tmp.write_text(json.dumps(st, default=str, indent=1) + "\n")
        tmp.replace(self.dir / "status.json")
        return st

    async def run(self, minutes: float, poll_s: float = 60.0) -> None:
        self.write("start", env=self.env, rules=list(self.rules), limits=asdict(self.limits), pid=os.getpid())
        stop_at = self.clock() + timedelta(minutes=minutes)
        errors = 0
        try:
            await self.prepare()
            while self.clock() < stop_at:
                try:
                    if not await self.tick():
                        return
                    errors = 0
                except asyncio.CancelledError:
                    raise
                except Exception as err:
                    errors += 1
                    self.write("error", what="tick", error=repr(err)[:500], consecutive=errors)
                    self.say(f"live forward error: {err!r}"[:300])
                    if errors >= MAX_ERRORS:
                        await self.shutdown(f"{errors} consecutive errors", park=True)
                        raise
                await asyncio.sleep(poll_s)
            await self.shutdown("run time over")
        except asyncio.CancelledError:
            await self.shutdown("signal", park=True)
            raise


class DryTrader:
    """Real account reads, simulated writes: creates and cancels are logged, never sent."""

    def __init__(self, reader: Any) -> None:
        self.r = reader
        self.writable = True
        self.sent: list[dict[str, Any]] = []

    async def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        if path.startswith("/portfolio/orders/dry-"):
            raise TradeError(404, "dry run", path)
        return await self.r.get(path, params)

    async def orders(self, status: str = "resting", ticker: str | None = None):
        return await self.r.orders(status, ticker)

    async def positions(self) -> dict[str, float]:
        return await self.r.positions()

    async def shards(self, tickers: list[str]) -> dict[str, int]:
        return await self.r.shards(tickers)

    async def create(self, body: dict[str, Any]) -> dict[str, Any]:
        self.sent.append(body)
        return {"order_id": f"dry-{len(self.sent)}", "client_order_id": body["client_order_id"], "dry_run": True}

    async def cancel(self, order_id: str, ticker: str) -> dict[str, Any]:
        return {}

    async def cancel_own(self, prefix: str) -> list[str]:
        return []

    async def aclose(self) -> None:
        await self.r.aclose()
