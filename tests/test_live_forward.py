"""albert.live_forward on recorded payloads (paper_forward books, Kalshi portfolio orders, the demo
IOC response) and a fake exchange; plus the order client's taker exception."""

import asyncio
import json
from datetime import timedelta
from pathlib import Path

import httpx
import pytest

from albert import paper_forward as pf
from albert.live_forward import (
    PREFIX,
    RESOLVE_TRIES,
    ForwardBot,
    ForwardLimits,
    apr_body,
    order_fill,
    reported_fill,
    rule_of,
)
from albert.live_guard import Switches
from albert.venues.kalshi_trade import KalshiTrader, OrderState, Refused, TradeError, order_body

FIX = Path(__file__).parent / "fixtures"


def _j(rel):
    return json.loads((FIX / rel).read_text())


CMN = _j("paper_forward/cmn_two_sided.json")
CMN_CLOSE = pf.parse_t(CMN["market"]["close_time"])
APR_BOOK = _j("paper_forward/apr_qualifying_book.json")
APR_EVENT = _j("paper_forward/apr_event_books.json")
ORDER = _j("kalshi/portfolio_order_single.json")["order"]          # an executed 1-lot NO fill, as recorded
IOC = _j("live_forward/ioc_create_response.json")["response"]


class FakeApi:
    def __init__(self, markets, books, results=None):
        self.ms, self.books, self.results = markets, books, results or {}

    def open_markets(self, series):
        return [m for m in self.ms if m["event_ticker"].startswith(series + "-")]

    def book(self, ticker):
        return self.books[ticker]

    def fee(self, series):
        return ("quadratic", 1.0)

    def markets(self, tickers):
        return [{**m, "result": self.results.get(m["ticker"], "")} for m in self.ms if m["ticker"] in tickers]


class FakeTrader:
    """Creates rest (maker) or fill at once (IOC); order details come from the recorded order."""

    def __init__(self, positions=None, other=()):
        self.resting: list[OrderState] = list(other)
        self.pos = dict(positions or {})
        self.created: list[dict] = []
        self.cancelled: list[str] = []
        self.details: dict[str, dict] = {}
        self._id = 0

    async def get(self, path, params=None):
        oid = path.rsplit("/", 1)[-1]
        if path.startswith("/portfolio/orders/") and oid in self.details:
            return {"order": self.details[oid]}
        raise TradeError(404, {}, path)

    async def orders(self, status="resting", ticker=None):
        return [o for o in self.resting if o.status == "resting"]

    async def positions(self):
        return dict(self.pos)

    async def shards(self, tickers):
        return {}

    async def create(self, body):
        self._id += 1
        oid = f"o{self._id}"
        self.created.append(body)
        price = 1 - float(body["price"])            # NO price
        if body["time_in_force"] == "immediate_or_cancel":
            self.details[oid] = {**ORDER, "order_id": oid, "ticker": body["ticker"],
                                 "client_order_id": body["client_order_id"]}
            return {**IOC, "order_id": oid, "client_order_id": body["client_order_id"]}
        self.resting.append(OrderState(oid, body["client_order_id"], body["ticker"], "no", price, "resting",
                                       1.0, 0.0, 1.0, 0.0, None))
        self.details[oid] = {**ORDER, "order_id": oid, "status": "resting", "fill_count_fp": "0.00",
                             "maker_fill_cost_dollars": "0.000000"}
        return {"order_id": oid, "client_order_id": body["client_order_id"]}

    def fill(self, oid):
        for o in self.resting:
            if o.order_id == oid:
                o.status = "executed"
        self.details[oid] = {**ORDER, "order_id": oid}

    async def cancel(self, oid, ticker):
        self.cancelled.append(oid)
        for o in self.resting:
            if o.order_id == oid:
                o.status = "canceled"
        if oid in self.details and self.details[oid]["status"] == "resting":
            self.details[oid] = {**self.details[oid], "status": "canceled"}
        return {}

    async def cancel_own(self, prefix):
        done = [o.order_id for o in self.resting if o.status == "resting" and o.client_order_id.startswith(prefix)]
        for oid in done:
            await self.cancel(oid, "")
        return done


async def _nosleep(s):
    return None


def _bot(tmp_path, trader, api, now, **kw):
    clock = {"t": now}
    kw.setdefault("sleep", _nosleep)
    kw.setdefault("rules", ("cmn", "apr"))         # the hits tests pass rules=("hits",) and a fake web
    bot = ForwardBot("prod", {"cmn": trader, "apr": trader, "hits": trader}, api, tmp_path, clock=lambda: clock["t"],
                     log=lambda *_: None, **kw)
    return bot, clock


def _cmn_api():
    return FakeApi([CMN["market"]], {CMN["market"]["ticker"]: CMN["orderbook"]})


def test_rule_of_and_order_fill_on_the_recorded_order():
    assert rule_of("albc2026-1") == "cmn" and rule_of("alba2026-1") == "apr" and rule_of("albm1-1") is None
    assert order_fill(ORDER) == (1.0, 0.29)


def test_cmn_posts_the_paper_rule_with_real_orders_then_books_the_fill(tmp_path):
    t = FakeTrader()
    bot, clock = _bot(tmp_path, t, _cmn_api(), CMN_CLOSE - pf.CMN_LEAD + timedelta(minutes=3), rules=("cmn",))
    asyncio.run(bot.prepare())
    assert asyncio.run(bot.tick())
    [body] = t.created
    assert body["client_order_id"].startswith(PREFIX["cmn"]) and body["post_only"]
    assert body["side"] == "ask" and body["price"] == "0.1400"          # NO at 0.86 = sells YES at 0.14
    assert body["expiration_time"] == int(CMN_CLOSE.timestamp())
    assert bot.used("cmn") == pytest.approx(0.86)
    clock["t"] += timedelta(minutes=20)
    asyncio.run(bot.tick())
    assert len(t.created) == 1                                        # decided once
    t.fill("o1")
    asyncio.run(bot.tick())
    [f] = bot.fills.values()
    assert f["cost"] == 0.29 and f["rule"] == "cmn" and f["side"] == "no"     # the exchange's numbers
    bot.api.results = {CMN["market"]["ticker"]: "no"}
    clock["t"] = CMN_CLOSE + timedelta(hours=1)
    asyncio.run(bot.tick())
    assert bot.settled[CMN["market"]["ticker"]] == "no" and bot.used("cmn") == 0
    # the ledger replays to the same state
    b2, _ = _bot(tmp_path, FakeTrader(), _cmn_api(), clock["t"], rules=("cmn",))
    assert "cmn:" + CMN["market"]["event_ticker"] in b2.decided and b2.orders["o1"]["status"] == "filled"


def test_cmn_respects_the_cap_and_never_touches_a_market_with_a_position(tmp_path):
    now = CMN_CLOSE - pf.CMN_LEAD + timedelta(minutes=3)
    t = FakeTrader()
    bot, _ = _bot(tmp_path / "a", t, _cmn_api(), now, rules=("cmn",), limits=ForwardLimits(cmn_cap=0.5))
    asyncio.run(bot.tick())
    assert not t.created
    [d] = [r for r in map(json.loads, bot.path.read_text().splitlines()) if r["kind"] == "decision"]
    assert d["skipped"][0]["why"].startswith("cap")
    t = FakeTrader(positions={CMN["market"]["ticker"]: -3.0})
    bot, _ = _bot(tmp_path / "b", t, _cmn_api(), now, rules=("cmn",))
    asyncio.run(bot.tick())
    assert not t.created


def test_sigterm_parks_cmn_bids_and_the_next_start_reposts_them(tmp_path):
    t = FakeTrader()
    bot, clock = _bot(tmp_path, t, _cmn_api(), CMN_CLOSE - pf.CMN_LEAD + timedelta(minutes=3), rules=("cmn",))
    asyncio.run(bot.tick())
    asyncio.run(bot.shutdown("signal", park=True))
    assert t.cancelled == ["o1"] and bot.orders["o1"]["status"] == "parked"
    clock["t"] += timedelta(hours=1)
    b2, _ = _bot(tmp_path, t, _cmn_api(), clock["t"], rules=("cmn",))
    asyncio.run(b2.prepare())
    assert len(t.created) == 2 and t.created[1]["price"] == t.created[0]["price"]
    assert b2.orders["o1"]["status"] == "ended" and b2.orders["o2"]["reposts"] == "o1"
    asyncio.run(b2.shutdown("stop file"))                        # not a signal: nothing is parked
    b3, _ = _bot(tmp_path, t, _cmn_api(), clock["t"], rules=("cmn",))
    asyncio.run(b3.prepare())
    assert len(t.created) == 2


def test_global_kill_cancels_and_stops_and_strays_are_cancelled(tmp_path):
    stray = OrderState("x9", "albc-old-1", "T-1", "no", 0.9, "resting", 1.0, 0.0, 1.0, 0.0, None)
    manual = OrderState("m1", "", "T-2", "no", 0.08, "resting", 67.0, 0.0, 67.0, 0.0, None)
    t = FakeTrader(other=[stray, manual])
    sw = Switches(tmp_path / "live")
    bot, _ = _bot(tmp_path, t, _cmn_api(), CMN_CLOSE - pf.CMN_LEAD + timedelta(minutes=3), rules=("cmn",),
                  switches=sw)
    asyncio.run(bot.prepare())
    assert t.cancelled == ["x9"]                                  # the manual order is untouched
    asyncio.run(bot.tick())
    sw.kill("test")
    assert asyncio.run(bot.tick()) is False
    assert "o1" in t.cancelled and "m1" not in t.cancelled


def test_apr_takes_ioc_no_on_the_qualifying_leg_only(tmp_path):
    markets = APR_EVENT["markets"]
    books = {**APR_EVENT["orderbooks"], APR_BOOK["ticker"]: APR_BOOK["orderbook"]}
    if APR_BOOK["ticker"] not in {m["ticker"] for m in markets}:
        markets = markets + [{**markets[0], "ticker": APR_BOOK["ticker"]}]
    close = max(pf.parse_t(m["close_time"]) for m in markets)
    now = pf.settle_instant(close) - pf.APR_LEAD + timedelta(minutes=2)
    t = FakeTrader()
    bot, _ = _bot(tmp_path, t, FakeApi(markets, books), now, rules=("apr",))
    asyncio.run(bot.tick())
    [body] = t.created
    assert body["ticker"] == APR_BOOK["ticker"] and body["client_order_id"].startswith(PREFIX["apr"])
    assert body["side"] == "ask" and body["price"] == "0.0200" and not body["post_only"]      # NO at 0.98
    assert body["time_in_force"] == "immediate_or_cancel" and "cancel_order_on_pause" not in body
    [f] = bot.fills.values()
    assert f["rule"] == "apr" and f["cost"] == 0.29
    asyncio.run(bot.tick())
    assert len(t.created) == 1


def _prod(monkeypatch, **kw):
    monkeypatch.setenv("KALSHI_LIVE_ENABLED", "1")

    class _Signer:
        def headers(self, method, path):
            return {}

    ok = httpx.MockTransport(lambda req: httpx.Response(201, json={"order_id": "abc"}))
    return KalshiTrader("prod", _Signer(), allow_prod=True, transport=ok, **kw)


def test_order_client_allows_prod_takers_only_ioc_and_only_when_enabled(monkeypatch):
    maker = _prod(monkeypatch)
    with pytest.raises(Refused, match="post-only"):
        asyncio.run(maker.create(apr_body("T-1", 0.98, "alba1-1")))
    taker = _prod(monkeypatch, allow_taker=True)
    assert asyncio.run(taker.create(apr_body("T-1", 0.98, "alba1-2")))["order_id"] == "abc"
    gtc = order_body("T-1", "no", 0.98, 1, client_order_id="alba1-3", post_only=False)
    with pytest.raises(Refused, match="immediate_or_cancel"):
        asyncio.run(taker.create(gtc))
    big = apr_body("T-1", 0.98, "alba1-4")
    big["count"] = "3.00"                                        # $2.94 > the $2 per-order cap
    with pytest.raises(Refused, match="cap"):
        asyncio.run(taker.create(big))
    assert asyncio.run(taker.create(order_body("T-1", "no", 0.86, 1, client_order_id="albc1-1")))["order_id"]
    assert len(taker.requests) == 2 and not maker.requests


def test_apr_skips_a_leg_with_no_upside_after_the_fee(tmp_path):
    rec = _j("live_forward/apr_no_upside_book.json")             # recorded: YES bid 1c, ask 10c
    top = pf.book_top(rec["orderbook"])
    assert pf.apr_pick(top)["price"] == 0.99                     # the paper rule would take it
    m = {**APR_EVENT["markets"][0], "ticker": rec["ticker"], "event_ticker": rec["ticker"].rsplit("-", 1)[0]}
    now = pf.settle_instant(pf.parse_t(m["close_time"])) - pf.APR_LEAD + timedelta(minutes=2)
    t = FakeTrader()
    bot, _ = _bot(tmp_path, t, FakeApi([m], {rec["ticker"]: rec["orderbook"]}), now, rules=("apr",))
    asyncio.run(bot.tick())
    assert not t.created
    [d] = [r for r in map(json.loads, bot.path.read_text().splitlines()) if r["kind"] == "decision"]
    assert d["seen"][0]["skip"] == "no upside after fee"


class LaggyTrader(FakeTrader):
    """Prod's read-after-write lag (2026-11-26..29): an IOC's order detail is missing (404) or stale
    (not filled yet) for its first ``lag`` reads although the create response reported the fill."""

    def __init__(self, lag, stale="404", ioc=None, **kw):
        super().__init__(**kw)
        self.lag, self.stale, self.ioc, self.reads = lag, stale, ioc, 0

    async def create(self, body):
        resp = await super().create(body)
        return {**resp, **(self.ioc or {})}

    async def get(self, path, params=None):
        self.reads += 1
        if self.lag > 0:
            self.lag -= 1
            if self.stale == "404":
                raise TradeError(404, {}, path)
            return {"order": {**ORDER, "order_id": path.rsplit("/", 1)[-1], "status": "canceled",
                              "fill_count_fp": "0.00", "taker_fill_cost_dollars": "0.000000",
                              "taker_fees_dollars": "0.000000", "maker_fill_cost_dollars": "0.000000"}}
        return await super().get(path, params)


def _apr_setup():
    markets = APR_EVENT["markets"]
    books = {**APR_EVENT["orderbooks"], APR_BOOK["ticker"]: APR_BOOK["orderbook"]}
    if APR_BOOK["ticker"] not in {m["ticker"] for m in markets}:
        markets = markets + [{**markets[0], "ticker": APR_BOOK["ticker"]}]
    close = max(pf.parse_t(m["close_time"]) for m in markets)
    return markets, books, pf.settle_instant(close) - pf.APR_LEAD + timedelta(minutes=2)


def _ledger(bot):
    return [json.loads(x) for x in bot.path.read_text().splitlines()]


@pytest.mark.parametrize("stale", ["404", "not filled yet"])
def test_apr_books_a_fill_the_order_detail_shows_only_after_a_moment(tmp_path, stale):
    markets, books, now = _apr_setup()
    t = LaggyTrader(lag=2, stale=stale)
    waits = []

    async def sleep(s):
        waits.append(s)

    bot, _ = _bot(tmp_path, t, FakeApi(markets, books), now, rules=("apr",), sleep=sleep)
    asyncio.run(bot.tick())
    [f] = bot.fills.values()
    assert f["cost"] == 0.29 and f["reads"] == 3 and waits == [0.5, 1.0]
    assert not [r for r in _ledger(bot) if r["kind"] == "end"]


def test_apr_fill_not_visible_this_pass_stays_open_and_is_booked_next_pass(tmp_path):
    markets, books, now = _apr_setup()
    t = LaggyTrader(lag=RESOLVE_TRIES + 1)
    bot, clock = _bot(tmp_path, t, FakeApi(markets, books), now, rules=("apr",))
    asyncio.run(bot.tick())
    [o] = bot.orders.values()
    assert o["status"] == "resting" and not bot.fills                     # pending, not "ioc not filled"
    assert bot.used("apr") == pytest.approx(o["price"] + o["fee"])        # still counted against the cap
    assert not [r for r in _ledger(bot) if r["kind"] == "end"]
    clock["t"] = now + timedelta(minutes=1)
    asyncio.run(bot.tick())
    [f] = bot.fills.values()
    assert f["order_id"] == o["order_id"] and len(t.created) == 1
    again = ForwardBot("prod", {"apr": t}, FakeApi(markets, books), tmp_path, rules=("apr",),
                       clock=lambda: clock["t"], log=lambda *_: None, sleep=_nosleep)
    assert again.orders[o["order_id"]]["status"] == "filled" and again.used("apr") == 0.29


def test_apr_ioc_the_exchange_did_not_fill_ends_after_one_read(tmp_path):
    markets, books, now = _apr_setup()
    t = LaggyTrader(lag=99, stale="not filled yet", ioc={"fill_count": "0.00", "remaining_count": "1.00"})
    bot, _ = _bot(tmp_path, t, FakeApi(markets, books), now, rules=("apr",))
    asyncio.run(bot.tick())
    assert not bot.fills and t.reads == 1
    [e] = [r for r in _ledger(bot) if r["kind"] == "end"]
    assert e["reason"] == "ioc not filled"


def test_an_order_too_young_for_its_404_to_mean_anything_waits_then_ends(tmp_path):
    from albert.live_forward import FRESH_S
    markets, books, now = _apr_setup()
    t = LaggyTrader(lag=99, ioc={"fill_count": "0.00", "remaining_count": "1.00"})
    bot, clock = _bot(tmp_path, t, FakeApi(markets, books), now, rules=("apr",))
    asyncio.run(bot.tick())
    [o] = bot.orders.values()
    assert o["status"] == "resting" and not [r for r in _ledger(bot) if r["kind"] == "end"]
    clock["t"] = now + timedelta(seconds=FRESH_S + 1)
    asyncio.run(bot.tick())
    assert bot.orders[o["order_id"]]["status"] == "ended" and not bot.fills


def test_start_reconciles_a_fill_the_old_ledger_ended_unfilled(tmp_path):
    """The prod ledger before the fix: order (create response fill_count 1.00), then end 'ioc not filled'."""
    m = APR_EVENT["markets"][0]
    close = pf.parse_t(m["close_time"])
    old = [{"kind": "order", "ts": "2026-11-26T06:03:47+00:00", "rule": "apr", "order_id": "o9",
            "coid": "alba20261125T183228-1", "event": m["event_ticker"], "series": "KXTRUMPAPPROVE",
            "ticker": m["ticker"], "side": "no", "price": 0.95, "fee": 0.01, "close_time": m["close_time"],
            "response": {**IOC, "order_id": "o9"}},
           {"kind": "end", "ts": "2026-11-26T06:03:47+00:00", "order_id": "o9", "reason": "ioc not filled"}]
    (tmp_path / "prod").mkdir()
    (tmp_path / "prod" / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in old))
    t = FakeTrader()
    t.details["o9"] = {**ORDER, "order_id": "o9", "ticker": m["ticker"]}
    assert reported_fill(old[0]) == 1.0
    bot, _ = _bot(tmp_path, t, FakeApi([m], {}, results={m["ticker"]: "no"}), close + timedelta(hours=1),
                  rules=("apr",))
    assert bot.orders["o9"]["status"] == "ended" and not bot.fills
    asyncio.run(bot.prepare())
    [f] = bot.fills.values()
    assert f["order_id"] == "o9" and f["cost"] == 0.29 and f["note"].startswith("reconciled")
    asyncio.run(bot.tick())
    [s] = [r for r in _ledger(bot) if r["kind"] == "settle"]
    assert s["ticker"] == m["ticker"] and s["pnl"] == pytest.approx(0.71)
    asyncio.run(bot.prepare())                                            # idempotent
    assert len([r for r in _ledger(bot) if r["kind"] == "fill"]) == 1


# ---- hits ----------------------------------------------------------------------------------------
PF_FIX = FIX / "paper_forward"
PREVIEW = (PF_FIX / "hits_preview_20261027_trimmed.html").read_text()     # recorded HITS preview, week 2026-10-29
PREVIEW_SLUG = "chart-preview-marching-orders-2026-10-27"
ALBUM_MARKETS = _j("paper_forward/kxalbumequiv_26oct29_markets.json")["markets"]
LISTING = (FIX / "live_forward" / "hits_listing_trimmed.html").read_text()  # recorded /news links (one chart post)
BOOK_LOW = _j("live_forward/book_nit26dec10_160k.json")["orderbook"]        # recorded: YES bid 0.09, ask 0.16
BOOK_HIGH = _j("live_forward/book_nit26dec10_100k.json")["orderbook"]       # recorded: YES bid 0.69, ask 0.77
EMPTY = {"orderbook_fp": {"no_dollars": [], "yes_dollars": []}}            # a recorded book with its levels trimmed
HC = "KXALBUMEQUIV-HEAVYCROWN26OCT29"
T_PREVIEW = pf.parse_t("2026-10-27T21:00:00Z")                              # Tuesday 16:00 ET, 22 min after the post


class Books(dict):
    def __missing__(self, ticker):
        return EMPTY


class FakeWeb:
    """HITS pages: the listing (recorded) and posts by slug; counts fetches."""

    def __init__(self, listing, posts):
        self.listing, self.posts, self.got = listing, posts, []

    def __call__(self, url):
        self.got.append(url)
        if url.endswith(("hitsdailydouble.com/", "hitsdailydouble.com/news")):
            return 200, self.listing, self.listing.encode()
        slug = url.rsplit("/", 1)[-1]
        if slug in self.posts:
            return 200, self.posts[slug], self.posts[slug].encode()
        return 404, "not found", b"not found"


def _with_preview(listing):
    # the recorded listing plus a link to the recorded preview's slug (the only hand-made line)
    return listing + f'<a href="/news/charts/{PREVIEW_SLUG}" class="hits-grid">\n'


def _hits_bot(tmp_path, trader, web, **kw):
    books = Books({f"{HC}-35K": BOOK_LOW, f"{HC}-30K": BOOK_HIGH})
    return _bot(tmp_path, trader, FakeApi(ALBUM_MARKETS, books), T_PREVIEW, rules=("hits",), web=web, **kw)


def test_hits_seeds_the_first_start_then_takes_a_new_preview_within_the_order_and_event_caps(tmp_path):
    web = FakeWeb(LISTING, {PREVIEW_SLUG: PREVIEW})
    t = FakeTrader()
    bot, clock = _hits_bot(tmp_path, t, web)
    asyncio.run(bot.tick())                                       # first start: posts already up are seeded
    assert not t.created and "uk-charts-take-that-2026-11-27" in bot.posts
    assert [r["kind"] for r in _ledger(bot) if r.get("rule") == "hits"] == ["seed"]
    web.listing = _with_preview(LISTING)
    clock["t"] = T_PREVIEW + timedelta(minutes=5)
    asyncio.run(bot.tick())
    # 35K: p 0.415 vs ask 0.16 -> YES; $1 / 0.16 = 6 contracts, cut to 5 by the order cap; edge 0.245.
    # 30K: p 0.958 vs ask 0.77 -> YES, edge 0.168, but 0.85 + 0.79 > the $1.25 event cap: best edge only.
    [body] = t.created
    assert body["ticker"] == f"{HC}-35K" and body["client_order_id"].startswith(PREFIX["hits"])
    assert body["side"] == "bid" and body["price"] == "0.1600" and float(body["count"]) == 5
    assert body["time_in_force"] == "immediate_or_cancel" and not body["post_only"]
    [d] = [r for r in _ledger(bot) if r["kind"] == "decision" and r["rule"] == "hits"]
    assert d["key"] == "week:2026-10-29" and d["priced"] == 8 and d["filled"] == 1
    assert [o["ticker"] for o in d["orders"]] == [f"{HC}-35K"]
    [f] = bot.fills.values()
    assert f["rule"] == "hits" and f["side"] == "yes"
    [p] = [r for r in _ledger(bot) if r["kind"] == "post"]
    assert p["post_kind"] == "preview" and p["week_end"] == "2026-10-29" and Path(p["raw"]).exists()
    clock["t"] += timedelta(minutes=5)
    asyncio.run(bot.tick())                                       # nothing new: no refetch, no second order
    assert len(t.created) == 1 and sum(PREVIEW_SLUG in u for u in web.got) == 1


def test_hits_respects_its_cap_and_never_touches_a_market_with_a_position(tmp_path):
    web = FakeWeb(LISTING, {PREVIEW_SLUG: PREVIEW})
    t = FakeTrader()
    bot, clock = _hits_bot(tmp_path / "cap", t, web, limits=ForwardLimits(hits_cap=0.5))
    asyncio.run(bot.tick())
    web.listing = _with_preview(LISTING)
    clock["t"] += timedelta(minutes=5)
    asyncio.run(bot.tick())
    assert not t.created
    [d] = [r for r in _ledger(bot) if r["kind"] == "decision" and r["rule"] == "hits"]
    assert d["orders"][0]["skip"] == "cap $0.50"
    t2 = FakeTrader(positions={f"{HC}-35K": 3.0})
    web2 = FakeWeb(LISTING, {PREVIEW_SLUG: PREVIEW})
    bot2, clock2 = _hits_bot(tmp_path / "pos", t2, web2)
    asyncio.run(bot2.tick())
    web2.listing = _with_preview(LISTING)
    clock2["t"] += timedelta(minutes=5)
    asyncio.run(bot2.tick())
    assert not t2.created
    [d] = [r for r in _ledger(bot2) if r["kind"] == "decision" and r["rule"] == "hits"]
    assert d["orders"][0]["skip"] == "market has a position or another order"


def test_hits_records_a_candidate_that_is_not_a_chart_post_and_never_refetches_it(tmp_path):
    web = FakeWeb(LISTING, {})
    t = FakeTrader()
    bot, clock = _hits_bot(tmp_path, t, web)
    asyncio.run(bot.tick())
    web.listing = LISTING + '<a href="/news/charts/eagles-sphere-one-million-tickets-2026-11-30" class="x">\n'
    for _ in range(2):
        clock["t"] += timedelta(minutes=5)
        asyncio.run(bot.tick())
    assert [r["slug"] for r in _ledger(bot) if r["kind"] == "miss"] == ["eagles-sphere-one-million-tickets-2026-11-30"]
    assert sum("eagles-sphere" in u for u in web.got) == 1


def test_hits_polls_every_5_min_on_preview_tuesday_afternoon_and_every_30_min_otherwise():
    from albert.live_forward import hits_every
    assert hits_every(T_PREVIEW) == timedelta(minutes=5)
    assert hits_every(T_PREVIEW + timedelta(days=1)) == timedelta(minutes=30)


class CancelLagTrader(FakeTrader):
    """Prod 2026-11-30: right after a cancel, the order detail still reads ``resting`` for ``lag`` reads."""

    def __init__(self, lag, **kw):
        super().__init__(**kw)
        self.lag = lag

    async def get(self, path, params=None):
        oid = path.rsplit("/", 1)[-1]
        if oid in self.cancelled and self.lag > 0:
            self.lag -= 1
            return {"order": {**self.details[oid], "status": "resting"}}
        return await super().get(path, params)


@pytest.mark.parametrize("lag", [2, RESOLVE_TRIES + 2])
def test_sigterm_parks_bids_whose_cancel_reads_late_and_the_next_start_reposts_them(tmp_path, lag):
    t = CancelLagTrader(lag)
    bot, clock = _bot(tmp_path, t, _cmn_api(), CMN_CLOSE - pf.CMN_LEAD + timedelta(minutes=3), rules=("cmn",))
    asyncio.run(bot.tick())
    asyncio.run(bot.shutdown("signal", park=True))
    assert t.cancelled == ["o1"] and bot.orders["o1"]["status"] == "parked"
    clock["t"] += timedelta(hours=1)
    b2, _ = _bot(tmp_path, t, _cmn_api(), clock["t"], rules=("cmn",))
    asyncio.run(b2.prepare())
    assert len(t.created) == 2 and b2.orders["o2"]["reposts"] == "o1"


def test_sync_cancels_an_own_bid_the_ledger_ended_but_the_exchange_still_rests(tmp_path):
    t = FakeTrader()
    bot, _ = _bot(tmp_path, t, _cmn_api(), CMN_CLOSE - pf.CMN_LEAD + timedelta(minutes=3), rules=("cmn",))
    asyncio.run(bot.tick())
    bot.write("end", order_id="o1", reason="shutdown: signal")    # what the lag wrote on 2026-11-30
    assert bot.orders["o1"]["status"] == "ended" and t.resting[0].status == "resting"
    asyncio.run(bot.sync())
    assert t.cancelled == []                                      # still listed right after: the list lags
    bot.clock = lambda: CMN_CLOSE - pf.CMN_LEAD + timedelta(minutes=6)
    asyncio.run(bot.sync())
    assert t.cancelled == ["o1"]
    [s] = [r for r in _ledger(bot) if r["kind"] == "stray_cancel"]
    assert s["order_id_stray"] == "o1"


class FreshLagTrader(FakeTrader):
    """Prod 2026-11-30 21:25: reposted bids were missing from the resting list and 404 for a moment."""

    def __init__(self, hidden_reads, **kw):
        super().__init__(**kw)
        self.hidden_reads, self.fresh = hidden_reads, set()

    async def create(self, body):
        resp = await super().create(body)
        self.fresh.add(resp["order_id"])
        return resp

    async def orders(self, status="resting", ticker=None):
        out = await super().orders(status, ticker)
        if self.hidden_reads > 0:
            self.hidden_reads -= 1
            return [o for o in out if o.order_id not in self.fresh]
        return out

    async def get(self, path, params=None):
        if path.rsplit("/", 1)[-1] in self.fresh and self.hidden_reads > 0:
            raise TradeError(404, {}, path)
        return await super().get(path, params)


def test_reposted_bids_survive_the_first_sync_right_after_them(tmp_path):
    t = FakeTrader()
    bot, clock = _bot(tmp_path, t, _cmn_api(), CMN_CLOSE - pf.CMN_LEAD + timedelta(minutes=3), rules=("cmn",))
    asyncio.run(bot.tick())
    asyncio.run(bot.shutdown("signal", park=True))
    t2 = FreshLagTrader(hidden_reads=2)
    t2.details, t2.resting, t2.cancelled = t.details, t.resting, t.cancelled
    t2._id = t._id
    b2, _ = _bot(tmp_path, t2, _cmn_api(), clock["t"] + timedelta(seconds=30), rules=("cmn",))
    asyncio.run(b2.prepare())
    asyncio.run(b2.tick())                                        # sync milliseconds after the repost
    [new] = [o for o in b2.orders.values() if o.get("reposts") == "o1"]
    assert new["status"] == "resting" and not t2.cancelled[1:]
    asyncio.run(b2.tick())                                        # visible now: still resting, nothing cancelled
    assert b2.orders[new["order_id"]]["status"] == "resting" and t2.cancelled == ["o1"]
