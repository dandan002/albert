import json
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import typer

from albert import __version__
from albert.config import settings

app = typer.Typer(help="Albert: prediction-market research and systematic trading.",
                  no_args_is_help=True)
ingest_app = typer.Typer(help="Fetch venue data into data/tables.", no_args_is_help=True)
app.add_typer(ingest_app, name="ingest")


def _day(value: str) -> datetime:
    return datetime.combine(date.fromisoformat(value), time.min, tzinfo=UTC)


def _clients(*, live_loop: bool = False):
    from albert.ingest import Clients

    s = settings()
    return s, Clients.build(s, record_live=s.record_live if live_loop else True)


@app.command()
def version() -> None:
    typer.echo(__version__)


@ingest_app.command("kalshi")
def ingest_kalshi(
    start: str = typer.Option(..., help="YYYY-MM-DD, inclusive (market close date)"),
    end: str = typer.Option(..., help="YYYY-MM-DD, exclusive"),
    category: list[str] = typer.Option(None, help="Kalshi category, repeatable (e.g. Sports)"),
    min_volume: float = typer.Option(0.0, help="Minimum contracts traded"),
    trades: bool = typer.Option(False, help="Also fetch trades per market"),
    candles: bool = typer.Option(False, help="Also fetch bid/ask candlesticks per market"),
    candle_minutes: int = typer.Option(60, help="Candle period: 1, 60, or 1440"),
    max_markets: int = typer.Option(None, help="Fetch trades/candles for the top-N by volume"),
    per_category: bool = typer.Option(False, help="Apply --max-markets within each category"),
) -> None:
    """Settled non-financial Kalshi markets (plus optional trades and candles)."""
    from albert.ingest import ingest_kalshi as run

    s, c = _clients()
    result = run(s, c, _day(start), _day(end), categories=category or None,
                 min_volume=min_volume, trades=trades, candles=candles,
                 candle_minutes=candle_minutes, max_markets=max_markets,
                 per_category=per_category)
    typer.echo(result.summary())


@ingest_app.command("kalshi-detail")
def ingest_kalshi_detail(
    sample_per_category: int = typer.Option(0, help="Random markets per category (trade study)"),
    min_volume: float = typer.Option(500.0, help="Volume band low end for the sample"),
    max_volume: float = typer.Option(200_000.0, help="Volume band high end for the sample"),
    multi_events: int = typer.Option(0, help="Complete mutually-exclusive events to fetch"),
    max_outcomes: int = typer.Option(12, help="Max legs per multi-outcome event"),
    seed: int = typer.Option(7),
    trades: bool = typer.Option(True),
    candles: bool = typer.Option(True),
    max_trade_pages: int = typer.Option(10, help="1000-trade pages per market (newest first)"),
    series: list[str] = typer.Option(None, help="Every market of this series (one leg per event, no volume filter); repeatable"),
    start: str = typer.Option(None, help="YYYY-MM-DD, with --series"),
    end: str = typer.Option(None, help="YYYY-MM-DD, with --series"),
    category: list[str] = typer.Option(None, help="Restrict --sample-per-category to these categories"),
    all_legs: bool = typer.Option(False, help="With --series: every leg of each event, not one"),
    events_per_series: int = typer.Option(None, help="With --series: random (volume-blind) events per series"),
) -> None:
    """Trades/candles for a seeded sample of already-ingested settled Kalshi markets."""
    from albert.ingest import ingest_kalshi_detail as run

    s, c = _clients()
    result = run(s, c, sample_per_category=sample_per_category, min_volume=min_volume,
                 max_volume=max_volume, multi_events=multi_events, max_outcomes=max_outcomes,
                 seed=seed, trades=trades, candles=candles, max_trade_pages=max_trade_pages,
                 series=series or None, start=_day(start) if start else None,
                 end=_day(end) if end else None, categories=category or None,
                 all_legs=all_legs, events_per_series=events_per_series)
    typer.echo(result.summary())


@ingest_app.command("kalshi-trade-windows")
def ingest_kalshi_trade_windows(
    series: list[str] = typer.Option(..., help="Game series (one leg per game, all games); repeatable"),
    start: str = typer.Option(..., help="YYYY-MM-DD (market close date)"),
    end: str = typer.Option(..., help="YYYY-MM-DD, exclusive"),
    horizon: float = typer.Option(24.0, help="Maker order posted this many hours before scheduled expiry"),
    ttl: float = typer.Option(20.0, help="Maker order lifetime in hours"),
    anchor: str = typer.Option("scheduled", help="scheduled (expiry) or start (ticker game start)"),
    legs: str = typer.Option("population", help="population (one leg of every event) or sampled (legs with candles)"),
    tickers_file: str = typer.Option(None, help="Parquet with a `ticker` column: fetch exactly these legs"),
) -> None:
    """All trades inside each game's maker-order window (complete coverage, no volume bias)."""
    import polars as pl

    from albert.ingest import ingest_kalshi_trade_windows as run

    s, c = _clients()
    typer.echo(run(s, c, series=series, start=_day(start), end=_day(end), horizon_hours=horizon,
                   ttl_hours=ttl, anchor=anchor, legs=legs,
                   tickers=pl.read_parquet(tickers_file)["ticker"].to_list() if tickers_file else None).summary())


@ingest_app.command("weather")
def ingest_weather(
    start: str = typer.Option(..., help="YYYY-MM-DD"),
    end: str = typer.Option(..., help="YYYY-MM-DD, exclusive"),
    code: list[str] = typer.Option(None, help="CLI station code (NYC, MDW, ...); default: all Kalshi ones"),
) -> None:
    """NWS CLI reports, ASOS observations and NBM forecasts (IEM archive) for Kalshi cities."""
    from albert.ingest import ingest_weather as run

    s, c = _clients()
    typer.echo(run(s, c, _day(start), _day(end), codes=code or None).summary())


@ingest_app.command("pandascore")
def ingest_pandascore(
    start: str = typer.Option(..., help="YYYY-MM-DD"), end: str = typer.Option(..., help="YYYY-MM-DD"),
    game: list[str] = typer.Option(None, help="csgo, lol, dota2, valorant (default: all)"),
) -> None:
    """Esports match + map results from PandaScore (needs PANDASCORE_TOKEN in .env)."""
    from albert.ingest import ingest_pandascore as run

    s, c = _clients()
    typer.echo(run(s, c, _day(start), _day(end), games=tuple(game) if game else
                   ("csgo", "lol", "dota2", "valorant")).summary())


@ingest_app.command("elo-history")
def ingest_elo_history() -> None:
    """All settled markets (historical + live) for the Elo series."""
    from albert.ingest import ingest_elo_history as run

    s, c = _clients()
    typer.echo(run(s, c).summary())


@ingest_app.command("elo-candles")
def ingest_elo_candles(
    start: str = typer.Option(..., help="YYYY-MM-DD"), end: str = typer.Option(..., help="YYYY-MM-DD"),
    per_series_month: int = typer.Option(250), seed: int = typer.Option(41),
) -> None:
    """Candles for a volume-blind sample of Elo-series events (per series and month)."""
    from albert.ingest import ingest_elo_candles as run

    s, c = _clients()
    typer.echo(run(s, c, start=_day(start), end=_day(end), per_series_month=per_series_month,
                   seed=seed).summary())


@ingest_app.command("kalshi-events")
def ingest_kalshi_events(min_legs: int = typer.Option(3, help="Only events with >= N legs")) -> None:
    """Event metadata (mutually_exclusive, leg count) for multi-leg events with candles."""
    from albert.ingest import ingest_kalshi_events as run

    s, c = _clients()
    typer.echo(run(s, c, min_legs=min_legs).summary())


@ingest_app.command("kalshi-open")
def ingest_kalshi_open() -> None:
    """Snapshot currently open non-financial Kalshi markets."""
    from albert.ingest import ingest_kalshi_open as run

    s, c = _clients()
    typer.echo(f"kalshi_open_markets: {run(s, c).height} rows")


@ingest_app.command("pm-markets")
def ingest_pm_markets(
    start: str = typer.Option(..., help="YYYY-MM-DD (event end date)"),
    end: str = typer.Option(..., help="YYYY-MM-DD, exclusive"),
    open_: bool = typer.Option(False, "--open", help="Open markets instead of resolved ones"),
    min_volume: float = typer.Option(100.0, help="Minimum USDC volume"),
) -> None:
    """Polymarket intl (data only) market metadata and resolutions."""
    from albert.ingest import ingest_pm_markets as run

    s, c = _clients()
    typer.echo(run(s, c, _day(start), _day(end), closed=not open_,
                   min_volume=min_volume).summary())


@ingest_app.command("pm-wallets")
def ingest_pm_wallets(
    start: str = typer.Option(..., help="YYYY-MM-DD, trade window start"),
    end: str = typer.Option(..., help="YYYY-MM-DD, trade window end (exclusive)"),
    top: int = typer.Option(200, help="Wallets per leaderboard category"),
    category: list[str] = typer.Option(None, help="Leaderboard category (overall, sports, politics...)"),
    time_period: str = typer.Option("all", help="Leaderboard window: day, week, month, all"),
    wallet: list[str] = typer.Option(None, help="Extra wallet address, repeatable"),
    max_pages: int = typer.Option(20, help="Max 1000-trade pages per wallet"),
) -> None:
    """Leaderboard wallets and their full trade history, then backfill market resolutions."""
    from albert.ingest import ingest_pm_resolutions_for_trades
    from albert.ingest import ingest_pm_wallets as run

    s, c = _clients()
    result = run(s, c, _day(start), _day(end), top=top,
                 categories=tuple(category or ("overall",)), time_period=time_period,
                 extra_wallets=wallet, max_pages=max_pages)
    typer.echo(result.summary())
    typer.echo(ingest_pm_resolutions_for_trades(s, c).summary())


@ingest_app.command("pmus")
def ingest_pmus(
    open_: bool = typer.Option(False, "--open", help="Open markets instead of resolved ones"),
    start: str = typer.Option(None, help="YYYY-MM-DD: market end date from (needed for closed)"),
    end: str = typer.Option(None, help="YYYY-MM-DD: market end date to (exclusive)"),
    max_pages: int = typer.Option(None, help="Stop after N pages of 500 markets"),
) -> None:
    """Polymarket US market metadata (tradeable venue), non-financial categories only."""
    from albert.ingest import ingest_pmus as run

    if not open_ and not (start and end):
        typer.echo("Closed Polymarket US ingests need --start and --end (2M+ closed markets).")
        raise typer.Exit(2)
    s, c = _clients()
    typer.echo(run(s, c, closed=not open_, start=_day(start) if start else None,
                   end=_day(end) if end else None, max_pages=max_pages).summary())


@ingest_app.command("hl")
def ingest_hl_cmd(
    intervals: str = typer.Option("1h,1m", help="Candle intervals (1m, 5m, 15m, 1h); the venue keeps "
                                  "the latest 5000 of each"),
    max_outcomes: int = typer.Option(None, help="Only the first N non-financial outcomes (soonest first)"),
) -> None:
    """Hyperliquid HIP-4 outcome markets (public data; never traded): outcomes and candles."""
    from albert.ingest import HL_CANDLE_SPAN
    from albert.ingest import ingest_hl as run

    ivs = tuple(i.strip() for i in intervals.split(",") if i.strip())
    if bad := [i for i in ivs if i not in HL_CANDLE_SPAN]:
        raise typer.BadParameter(f"unknown intervals {bad}; choose from {list(HL_CANDLE_SPAN)}")
    s, c = _clients()
    typer.echo(run(s, c, intervals=ivs, max_outcomes=max_outcomes).summary())


# ---- matching / research / backtest ------------------------------------------------------------
research_app = typer.Typer(help="Research reports (written to data/reports).", no_args_is_help=True)
backtest_app = typer.Typer(help="Backtests over strategy signals.", no_args_is_help=True)
app.add_typer(research_app, name="research")
app.add_typer(backtest_app, name="backtest")


@app.command()
def match(fuzzy: bool = typer.Option(False, help="Also write fuzzy title candidates for review")) -> None:
    """Match markets across Kalshi, Polymarket intl, and Polymarket US."""
    from albert.matching import match_all

    for name, rows in match_all(settings().tables_dir, fuzzy=fuzzy).items():
        typer.echo(f"{name}: {rows} rows")


@research_app.command("calibration")
def research_calibration(
    horizon: float = typer.Option(2.0, help="Hours before close to take the decision price"),
    width: float = typer.Option(0.05, help="Price bucket width"),
) -> None:
    """Favorite-longshot / calibration tables with after-fee edges."""
    from albert.pipeline import research_calibration as run

    typer.echo(run(settings(), horizon_hours=horizon, width=width))


@research_app.command("wallets")
def research_wallets(
    split: str = typer.Option(..., help="YYYY-MM-DD: score before, evaluate after"),
    top_k: int = typer.Option(20, help="Wallets in the out-of-sample test"),
) -> None:
    """Wallet skill scores and out-of-sample persistence."""
    from albert.pipeline import research_wallets as run

    typer.echo(run(settings(), split=_day(split), top_k=top_k))


@research_app.command("gaps")
def research_gaps(half_spread: float = typer.Option(0.01, help="Assumed Polymarket half spread")) -> None:
    """Kalshi vs Polymarket price gaps on exactly matched markets."""
    from albert.pipeline import research_gaps as run

    s, c = _clients()
    typer.echo(run(s, c, half_spread=half_spread))


@research_app.command("sports")
def research_sports(
    series: list[str] = typer.Option(..., help="Kalshi series (with start times in tickers); repeatable"),
    lead: list[float] = typer.Option([1.0, 0.25], help="Hours before the scheduled start"),
    split: str = typer.Option("2026-10-01", help="Fit before, trade from"),
    anchor: str = typer.Option("start", help="start (ticker time) or scheduled (expected expiry; lead counts from it)"),
) -> None:
    """Pre-game calibration and a per-series recalibration strategy, volume-blind sample."""
    from albert.pipeline import research_sports as run

    typer.echo(run(settings(), series=series, leads=tuple(lead), split=_day(split), anchor=anchor))


@research_app.command("esports-reference")
def research_esports_reference() -> None:
    """Polymarket intl esports prices as a reference for Kalshi esports match winners."""
    from albert.pipeline import research_esports_reference as run

    s, c = _clients()
    typer.echo(run(s, c))


@research_app.command("elo")
def research_elo(
    series: list[str] = typer.Option(..., help="Two-sided series with ticker start times; repeatable"),
    lead: float = typer.Option(1.0, help="Hours before the start"),
    split: str = typer.Option("2026-10-01", help="Fit the blend before, test from"),
    cash: float = typer.Option(50.0),
) -> None:
    """Market + Elo blend for minor sports, fit before the split and tested after it."""
    from albert.pipeline import research_elo as run

    typer.echo(run(settings(), series=series, lead=lead, split=_day(split), cash=cash))


@research_app.command("elo-walk")
def research_elo_walk(
    lead: float = typer.Option(1.0), k: float = typer.Option(32.0), min_games: int = typer.Option(10),
    exclude: list[str] = typer.Option(None, help="Series to leave out; repeatable"),
    first_test: str = typer.Option("2026-04", help="First test month (YYYY-MM)"),
) -> None:
    """Monthly walk-forward of the Elo + market blend (fit on earlier months only)."""
    from albert.pipeline import research_elo_walk as run

    typer.echo(run(settings(), lead=lead, k=k, min_games=min_games, exclude=tuple(exclude or ()),
                   first_test=first_test))


@research_app.command("esports-ratings")
def research_esports_ratings(
    lead: float = typer.Option(1.0), k: float = typer.Option(24.0),
    first_test: str = typer.Option("2026-04"), min_games: int = typer.Option(10),
) -> None:
    """PandaScore Elo + Kalshi price blend for esports, monthly walk-forward."""
    from albert.pipeline import research_esports_ratings as run

    s, c = _clients()
    typer.echo(run(s, c, lead=lead, k=k, first_test=first_test, min_games=min_games))


@research_app.command("literature")
def research_literature() -> None:
    """Re-test published effects: maker/taker, leg-sum arb, category slopes, reversion, moves."""
    from albert.pipeline import research_literature as run

    typer.echo(run(settings()))


@research_app.command("lead-lag")
def research_lead_lag(
    start: str = typer.Option(None, help="First hour, YYYY-MM-DDTHH (UTC)"),
    end: str = typer.Option(None, help="End hour (exclusive), YYYY-MM-DDTHH (UTC)"),
    move: float = typer.Option(0.02, help="Mid change that counts as a move"),
    window_s: float = typer.Option(5.0, help="...within this many seconds"),
    gap_s: float = typer.Option(30.0, help="At most one move per market per this many seconds"),
) -> None:
    """Paired game moneylines: does Kalshi follow Polymarket intl moves, or the reverse?"""
    from albert.research.leadlag import lead_lag

    typer.echo(lead_lag(settings(), start=start, end=end, move=move, window_s=window_s, gap_s=gap_s))


@backtest_app.command("weather")
def backtest_weather(
    split: str = typer.Option("2026-10-01", help="YYYY-MM-DD: fit before, trade from this day"),
    slot: list[str] = typer.Option(None, help="Decision slots: 'd-1 15h', 'd 10h', 'd 13h', 'd 16h'"),
    cash: float = typer.Option(50.0, help="Kalshi bankroll"),
    min_edge: float = typer.Option(0.05, help="Model prob - price - fee needed to trade"),
    kelly: float = typer.Option(0.25),
    max_bet: float = typer.Option(10.0),
) -> None:
    """NWS (NBM forecast + ASOS observations) model vs Kalshi daily-high brackets."""
    from albert.pipeline import backtest_weather as run
    from albert.risk import RiskConfig

    typer.echo(run(settings(), split=_day(split), slots=tuple(slot) if slot else None, cash=cash,
                   cfg=RiskConfig(kelly_fraction=kelly, min_edge=min_edge, max_bet_dollars=max_bet)))


@backtest_app.command("maker")
def backtest_maker(
    horizon: list[float] = typer.Option([24.0, 6.0], help="Hours before scheduled expiry to post"),
    size: int = typer.Option(5, help="Contracts per order in the flat test"),
    cash: float = typer.Option(50.0, help="Kalshi bankroll for the compounding simulation"),
    category: list[str] = typer.Option(["Climate and Weather", "Sports"], help="Kalshi categories"),
    lo: float = typer.Option(0.50, help="Lowest favorite bid"),
    hi: float = typer.Option(0.95, help="Highest favorite bid"),
    ttl: float = typer.Option(None, help="Cancel after N hours (default: at market close)"),
    exclude_tickers: str = typer.Option(None, help="Parquet with a `ticker` column to exclude (holdout test)"),
    queue: str = typer.Option("any", help="any, join (1-tick markets only), improve (wider only)"),
    universe: str = typer.Option("sample", help="sample (random volume band; biased) or population (all games, windowed trades)"),
    anchor: str = typer.Option("scheduled", help="scheduled (expiry - horizon) or start (ticker start - horizon)"),
    series: list[str] = typer.Option(None, help="Restrict to these series"),
) -> None:
    """Resting bids on Kalshi favorites, filled only by later real trades into our price."""
    from pathlib import Path

    from albert.pipeline import backtest_maker as run

    typer.echo(run(settings(), horizons=tuple(horizon), size=size, cash=cash,
                   categories=tuple(category), lo=lo, hi=hi, ttl_hours=ttl,
                   exclude_tickers=Path(exclude_tickers) if exclude_tickers else None,
                   queue=queue, universe=universe, anchor=anchor, series=series or None))


@backtest_app.command("run")
def backtest_run(
    strategy: list[str] = typer.Option(["longshot"], help="longshot, slope, and/or wallet_follow"),
    split: str = typer.Option(..., help="YYYY-MM-DD: train before, trade after"),
    kalshi_cash: float = typer.Option(50.0),
    pmus_cash: float = typer.Option(50.0),
    kelly: float = typer.Option(0.25, help="Fraction of full Kelly"),
    min_edge: float = typer.Option(0.03, help="Required edge per contract after fees"),
    max_bet: float = typer.Option(10.0, help="Max dollars per order"),
    min_price: float = typer.Option(0.03, help="Skip contracts cheaper than this"),
    max_price: float = typer.Option(0.97, help="Skip contracts dearer than this"),
    horizon: float = typer.Option(2.0, help="longshot: hours before close"),
    prior: float = typer.Option(200.0, help="longshot: pseudo-observations at the market price"),
    anchor: str = typer.Option("scheduled", help="Decision anchor: scheduled (no leak) or close (leaky, for comparison)"),
    universe: str = typer.Option("all", help="Kalshi markets: all, or population (volume-blind game sample)"),
    delay: float = typer.Option(5.0, help="wallet_follow: minutes after the wallet's trade"),
    top_k: int = typer.Option(20, help="wallet_follow: wallets to copy"),
) -> None:
    """Simulate strategies with real fees, bid/ask fills, fractional Kelly, and risk caps."""
    from albert.pipeline import backtest
    from albert.risk import RiskConfig

    s, c = _clients()
    cfg = RiskConfig(kelly_fraction=kelly, min_edge=min_edge, max_bet_dollars=max_bet,
                     min_price=min_price, max_price=max_price)
    typer.echo(backtest(s, c, strategies=strategy, split=_day(split),
                        cash={"kalshi": kalshi_cash, "pmus": pmus_cash}, cfg=cfg,
                        horizon_hours=horizon, delay_minutes=delay, top_k=top_k, prior=prior,
                        anchor=anchor, universe=universe))


# ---- paper trading -------------------------------------------------------------------------------
paper_app = typer.Typer(help="Paper trading on live quotes (no real orders).", no_args_is_help=True)
app.add_typer(paper_app, name="paper")


@paper_app.command("l2")
def paper_l2(
    minutes: float = typer.Option(1440.0, help="How long to run"),
    kalshi: int = typer.Option(150, help="Kalshi markets (sampled like `albert record`)"),
    days: float = typer.Option(7.0, help="Kalshi: markets closing within N days"),
    paired_days: float = typer.Option(3.0, help="Also game moneylines played within N days, with "
                                      "their Polymarket intl price as a signal (0 = off)"),
    seed: int = typer.Option(1, help="Seed for the Kalshi market sample"),
    latency_ms: float = typer.Option(20.0, help="Decision-to-exchange latency for place and cancel"),
    writes_per_s: float = typer.Option(10.0),
    holdback_ms: float = typer.Option(500.0, help="Bookkeeping delay to pair trades with deltas"),
    min_spread: float = typer.Option(0.05),
    improve: bool = typer.Option(True),
    cooldown_s: float = typer.Option(5.0, max=5.0, help="Pause after a fill, seconds (at most 5)"),
    max_pos: float = typer.Option(3.0, help="Max net contracts per market"),
    max_gross: float = typer.Option(30.0, help="Stop adding exposure above this many contracts"),
    max_loss: float = typer.Option(5.0, help="Halt when run PnL (marked to mid) < -$X"),
    pm_band: float = typer.Option(None, help="Keep bids this far inside the Polymarket fair value"),
    pm_pull: float = typer.Option(0.0, help="Pull quotes when Polymarket moved this much"),
    skew: float = typer.Option(0.0, help="Inventory skew toward flat, $ per net contract (0 = off)"),
    pair_edge: float = typer.Option(0.01, help="A skewed pairing bid keeps a pair this profitable"),
    cooldown_side: bool = typer.Option(True, help="The cooldown pauses only the side that filled "
                                       "(the pairing side keeps its place in the queue)"),
    out: str = typer.Option("paper_l2", help="Folder under data/ for runs, STOP file and log"),
    max_spread: float = typer.Option(0.25, help="Select: widest quoted spread"),
    select_min_spread: float = typer.Option(0.0, help="Select: narrowest quoted spread"),
    min_vol24h: float = typer.Option(None, help="Select: trailing 24 h volume >= this (contracts)"),
    max_vol24h: float = typer.Option(None, help="Select: trailing 24 h volume <= this (illiquid universe)"),
) -> None:
    """Live paper maker: the backtest's Quoter and queue model on live WebSocket books.
    No orders are sent. Stop with `touch data/<out>/STOP` or SIGTERM."""
    import asyncio
    import signal

    from albert.backtest.l2 import Quoter, SimConfig
    from albert.ingest import kalshi_series
    from albert.paper_l2 import Guards, PaperMaker, market_result
    from albert.stream import select_kalshi, select_paired
    from albert.venues.kalshi_auth import KalshiSigner

    s, c = _clients(live_loop=True)   # settlement polls are not recorded unless ALBERT_RECORD_LIVE=1
    series = kalshi_series(s, c)
    vol = None if min_vol24h is None and max_vol24h is None else (min_vol24h or 0.0, max_vol24h if max_vol24h is not None else float("inf"))
    k_rows = select_kalshi(series, kalshi, days=days, seed=seed, max_spread=max_spread, min_spread=select_min_spread,
                           vol24h=vol) if kalshi else []
    pairs = select_paired(paired_days) if paired_days else []
    tickers = [m["ticker"] for m in k_rows]
    tickers += [p["kalshi_ticker"] for p in pairs if p["kalshi_ticker"] not in set(tickers)]
    tokens = sorted({p["token_id"] for p in pairs})
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    root = s.data_dir / out
    run_dir = root / run_id
    (run_dir / "stream" / "pairs").mkdir(parents=True)
    (run_dir / "stream" / "pairs" / f"{run_id}.json").write_text(json.dumps(pairs, indent=1))
    params = {"min_spread": min_spread, "improve": improve, "cooldown_s": cooldown_s,
              "max_pos": max_pos, "pm_band": pm_band, "pm_pull": pm_pull, "skew": skew,
              "pair_edge": pair_edge, "cooldown_side": cooldown_side}
    strat = Quoter(category_of={k: v.get("category") for k, v in series.items()}, **params)
    cfg = SimConfig(latency_ms=latency_ms, fee_info=series, writes_per_s=writes_per_s or None)
    guards = Guards(max_gross=max_gross, max_loss=max_loss)
    pm = PaperMaker(run_dir, KalshiSigner.from_env(), strategy=strat, cfg=cfg, pairs=pairs,
                    guards=guards, holdback_ms=holdback_ms, stop_file=root / "STOP",
                    fetch_result=lambda t: market_result(
                        c.kalshi.client.get(f"/markets/{t}", cache=False).payload.get("market", {})))
    pm.write("start", {"run_id": run_id, "minutes": minutes, "params": params,
                       "latency_ms": latency_ms, "writes_per_s": writes_per_s,
                       "holdback_ms": holdback_ms, "guards": vars(guards), "seed": seed,
                       "select": {"days": days, "max_spread": max_spread, "min_spread": select_min_spread, "vol24h": vol},
                       "kalshi_markets": tickers, "pm_tokens": tokens, "pairs": len(pairs)})
    typer.echo(f"paper l2 {run_id}: {len(tickers)} Kalshi markets, {len(tokens)} Polymarket tokens")

    async def main():
        loop = asyncio.get_running_loop()
        def on_signal(name: str) -> None:
            pm.rec.stopped_reason = f"signal {name}"
            pm.rec.stop.set()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, on_signal, sig.name)
        await pm.run(minutes=minutes, kalshi=tickers, pm_tokens=tokens)

    asyncio.run(main())
    end = pm.close()
    typer.echo(f"{end['stopped_reason']}: {end['fills']} fills, {end['orders']} orders, "
               f"equity {end['equity']:+.2f}, halted={end['halted']}  ({run_dir})")


@paper_app.command("mentions-report")
def paper_mentions_report(env: str = typer.Option("paper", help="Ledger folder under data/live/mentions")) -> None:
    """Score the mentions bot's runs: bids, simulated (paper) or real fills, settlement PnL."""
    import polars as pl

    from albert.paper_trader import ledger_report

    s = settings()
    ledgers = sorted((s.data_dir / "live" / "mentions" / env).glob("*/ledger.jsonl"))
    df = ledger_report(s, ledgers)
    if not df.height:
        typer.echo(f"no orders yet in {len(ledgers)} {env} runs")
        return
    f = df.filter("filled")
    settled = f.filter(pl.col("pnl").is_not_null())
    typer.echo(f"{env}: {df.height} bids on {df['event'].n_unique()} events, {f.height} filled "
               f"({f.height / df.height:.0%}), {settled.height} settled")
    if settled.height:
        typer.echo(f"settled PnL ${settled['pnl'].sum():+.2f} ({settled['pnl'].mean() * 100:+.1f}c per fill), "
                   f"cost ${settled['price'].sum():.2f}")
    with pl.Config(tbl_rows=50, tbl_cols=20, tbl_width_chars=160):
        if df["phase"].n_unique() > 1:
            typer.echo(df.group_by("phase").agg(pl.len().alias("bids"), pl.col("filled").sum().alias("fills"),
                                                (pl.col("filled") & pl.col("pnl").is_not_null()).sum().alias("settled"),
                                                (pl.col("pnl").filter(pl.col("filled")).mean() * 100).round(2)
                                                .alias("c_per_fill"), pl.col("pnl").sum().round(2).alias("pnl"))
                       .sort("phase"))
        typer.echo(df.group_by("event").agg(pl.len().alias("bids"), pl.col("filled").sum().alias("fills"),
                                            pl.col("pnl").sum().round(2).alias("pnl")).sort("event"))


@paper_app.command("l2-report")
def paper_l2_report(run: str = typer.Option(None, help="Run id under data/<out> (default: all)"),
                    out: str = typer.Option("paper_l2", help="Runs folder under data/ (paper_l2_illiquid, ...)")) -> None:
    """Score live paper maker runs: markouts, mark-to-mid and settlement PnL."""
    from albert.paper_l2 import report

    s, c = _clients()
    typer.echo(report(s, c, run, out))


@paper_app.command("reset")
def paper_reset(kalshi_cash: float = typer.Option(50.0), pmus_cash: float = typer.Option(50.0),
                yes: bool = typer.Option(False, "--yes", help="Confirm wiping the paper account")) -> None:
    """Start a fresh paper account (the ledger is kept and appended to)."""
    from albert.paper import PaperTrader

    s = settings()
    if (s.paper_dir / "state.json").exists() and not yes:
        typer.echo("A paper account exists. Re-run with --yes to replace it.")
        raise typer.Exit(1)
    PaperTrader.reset(s, {"kalshi": kalshi_cash, "pmus": pmus_cash})
    typer.echo(f"paper account reset: kalshi={kalshi_cash} pmus={pmus_cash}")


@paper_app.command("run")
def paper_run(
    strategy: list[str] = typer.Option(["maker"], help="maker, elo, longshot, wallet_follow, xvenue"),
    interval: float = typer.Option(60.0, help="Seconds between ticks"),
    iterations: int = typer.Option(0, help="Number of ticks (0 = run until stopped)"),
    horizon: float = typer.Option(2.0, help="longshot: hours before close"),
    prior: float = typer.Option(200.0, help="longshot: pseudo-observations at the market price"),
    kelly: float = typer.Option(0.25),
    min_edge: float = typer.Option(0.03),
    max_bet: float = typer.Option(10.0),
    top_k: int = typer.Option(20, help="wallet_follow: wallets to follow"),
    maker_horizon: float = typer.Option(24.0, help="maker: post this many hours before scheduled expiry"),
    maker_ttl: float = typer.Option(20.0, help="maker: cancel unfilled orders after N hours"),
    maker_size: float = typer.Option(10.0, help="maker: max dollars per order"),
) -> None:
    """Poll live quotes, simulate fills, and settle positions as markets resolve."""
    from albert.paper import PaperTrader, run_loop
    from albert.risk import RiskConfig

    s, c = _clients(live_loop=True)
    trader = PaperTrader(s, c, cfg=RiskConfig(kelly_fraction=kelly, min_edge=min_edge,
                                              max_bet_dollars=max_bet),
                         strategies=tuple(strategy), horizon_hours=horizon, top_k=top_k,
                         prior=prior, maker_horizon=maker_horizon, maker_ttl=maker_ttl,
                         maker_size_dollars=maker_size)
    run_loop(trader, interval_seconds=interval, iterations=iterations)


@paper_app.command("elo-bootstrap")
def paper_elo_bootstrap(since: str = typer.Option("2026-08-01", help="Fetch settled results from this date")) -> None:
    """Fetch settled results for the Elo series (needed once on a fresh machine/VM)."""
    from albert.ingest import refresh_elo_markets

    s, c = _clients()
    typer.echo(f"elo_markets: {refresh_elo_markets(s, c, since=_day(since))} settled markets upserted")


@paper_app.command("status")
def paper_status() -> None:
    """Paper account equity, cash, and open positions."""
    from albert.paper import status

    typer.echo(status(settings()))


live_app = typer.Typer(help="Real Kalshi orders (demo or prod). Prod needs KALSHI_LIVE_ENABLED=1 "
                       "in .env and --live on every run.", no_args_is_help=True)
app.add_typer(live_app, name="live")
ENV_OPT = typer.Option("demo", "--env", help="demo | prod")


def _safety(env: str) -> dict:
    """Audit log and (prod) global switches for a KalshiTrader (albert.live_guard)."""
    from albert.live_guard import Audit, Switches

    root = settings().data_dir / "live"
    return {"audit": Audit(root / "audit" / env), "switches": Switches(root) if env == "prod" else None}


def _echo_switches(env: str) -> None:
    from albert.live_guard import Switches, read_status

    root = settings().data_dir / "live"
    sw = Switches(root)
    typer.echo(f"global kill: {sw.killed() or 'off'}   daily-loss halt: {sw.halted() or 'off'}")
    st = read_status(root, env)
    if st is None:
        typer.echo("guard: no status yet")
        return
    age = (datetime.now(UTC) - datetime.fromisoformat(st["ts"])).total_seconds()
    typer.echo(f"guard ({age:.0f} s ago): bot day PnL ${st['day_pnl']:+.2f} (cap -${st['limits']['max_day_loss']:.2f}), "
               f"at risk ${st['at_risk']:.2f} (cap ${st['limits']['max_at_risk']:.2f}), "
               f"bot equity ${st['equity']:+.2f}, {st['fills_total']} account fills")
    for tag, b in sorted(st["book"].items()):
        r = st["resting"].get(tag, {})
        typer.echo(f"  {tag}: {b['fills']} fills, cost ${b['cost']:.2f}, equity ${b['equity']:+.2f}, "
                   f"unsettled ${b['unsettled_cost']:.2f} in {b['open_markets']} markets, "
                   f"resting {r.get('orders', 0)} (${r.get('collateral', 0.0):.2f})")


@live_app.command("check")
def live_check(env: str = ENV_OPT) -> None:
    """Read-only account check: key environment, balance, limits, bot vs manual orders, positions,
    the global switches and the guard's last pass."""
    import asyncio

    from albert.live_l2 import BOT_PREFIX
    from albert.venues.kalshi_trade import KalshiTrader, signer_for

    async def main():
        t = KalshiTrader(env, signer_for(env))
        try:
            limits = await t.get("/account/limits")
            bal = await t.balance()
            resting = await t.orders("resting")
            pos = await t.positions()
        finally:
            await t.aclose()
        bot = [o for o in resting if o.client_order_id.startswith(BOT_PREFIX)]
        typer.echo(f"{env}: balance ${bal:.2f}  tier {limits.get('usage_tier')}  "
                   f"write {limits.get('write')}  writable={t.writable}")
        typer.echo(f"resting orders: {len(resting)} ({len(bot)} bot)")
        for o in resting:
            who = "BOT" if o in bot else "manual"
            typer.echo(f"  {who:6} {o.ticker} {o.side} @{o.price:.4f} x{o.remaining:g}")
        typer.echo(f"positions: {pos or 'none'}")
        _echo_switches(env)

    asyncio.run(main())


@live_app.command("cancel-own")
def live_cancel_own(env: str = ENV_OPT, live: bool = typer.Option(False, "--live")) -> None:
    """Cancel every resting bot order (client_order_id prefix) and nothing else."""
    import asyncio

    from albert.live_l2 import BOT_PREFIX
    from albert.venues.kalshi_trade import KalshiTrader, signer_for

    async def main():
        t = KalshiTrader(env, signer_for(env), allow_prod=live, actor="cli", **_safety(env))
        try:
            return await t.cancel_own(BOT_PREFIX)
        finally:
            await t.aclose()

    typer.echo(f"cancelled {asyncio.run(main())}")


@live_app.command("plumbing")
def live_plumbing(market: str = typer.Option(None, help="Demo market (default: pick one)")) -> None:
    """Demo plumbing test: resting order, queue position, cancel, post-only reject, expiry, one
    taker fill, order-group trigger, cancel-own sweep. Saves every response for fixtures."""
    import asyncio

    from albert.live_l2 import plumbing
    from albert.venues.kalshi_trade import KalshiTrader, signer_for

    s = settings()
    out = s.data_dir / "live" / "plumbing" / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    async def main():
        signer = signer_for("demo")
        t = KalshiTrader("demo", signer, actor="plumbing", audit=_safety("demo")["audit"])
        try:
            return await plumbing(t, signer, out, market=market)
        finally:
            await t.aclose()

    steps = asyncio.run(main())
    for st in steps:
        typer.echo(f"{'PASS' if st.ok else 'FAIL'}  {st.name}  {json.dumps(st.detail, default=str)[:200]}")
    typer.echo(f"{sum(st.ok for st in steps)}/{len(steps)} passed  ({out})")
    if not all(st.ok for st in steps):
        raise typer.Exit(1)


@live_app.command("mentions")
def live_mentions(
    env: str = typer.Option("demo", "--env", help="demo | prod | paper (prod market data, simulated fills, no orders)"),
    live: bool = typer.Option(False, "--live", help="Required for prod (with KALSHI_LIVE_ENABLED=1)"),
    minutes: float = typer.Option(1440.0),
    margin: float = typer.Option(0.12, help="NO bid at floor(1 - fair - margin)"),
    max_collateral: float = typer.Option(20.0, help="$ hard cap (worst case): resting NO bids + fills not yet settled"),
    max_expected: float = typer.Option(0.0, "--max-expected",
                                       help="$ target for the expected fill cost (fills not yet settled + each resting "
                                            "bid's fill probability x price); fills that push it over cancel resting "
                                            "bids (0 = off)"),
    max_daily_loss: float = typer.Option(10.0, help="$: no new events once today's fill cost reaches this"),
    max_events: int = typer.Option(3),
    group_limit: int = typer.Option(5, help="Exchange-side: contracts matched per rolling 15 s per event"),
    poll_s: float = typer.Option(60.0),
    force_event: str = typer.Option(None, help="Demo/paper only: post this event now (orders expire in 15 min)"),
    early_hours: float = typer.Option(0.0, "--early-hours",
                                      help="Also bid from start - H to start - 6 h, then the 6 h order on "
                                           "unfilled legs (0 = off, else > 7)"),
) -> None:
    """Pre-speech NO bids on Kalshi mention markets (research/mentions_history). Stop with
    `touch data/live/mentions/STOP` or SIGTERM; every bot order carries an expiration_time.
    `--env paper` runs the same bot on prod markets with simulated orders (albert.paper_trader);
    its kill file is data/live/mentions/paper/STOP."""
    import asyncio
    import signal

    from albert.live_mentions import MentionLimits, MentionsBot
    from albert.venues.kalshi_trade import ENVS, KalshiTrader, signer_for

    if force_event and env not in ("demo", "paper"):
        raise typer.BadParameter("--force-event is for demo and paper only")
    if early_hours and early_hours <= 7:
        raise typer.BadParameter("--early-hours must be 0 (off) or more than 7")
    if max_expected < 0 or (max_expected and max_expected > max_collateral):
        raise typer.BadParameter("--max-expected must be 0 (off) or at most --max-collateral")
    s = settings()
    root = s.data_dir / "live" / "mentions"
    stop_file = root / "STOP"
    if env == "paper":
        from albert.paper_trader import PaperTrader

        if live:
            raise typer.BadParameter("--live makes no sense with --env paper")
        trader = PaperTrader(KalshiTrader("prod", signer_for("prod"), allow_prod=False))
        data_env, stop_file = "prod", root / "paper" / "STOP"
    else:
        trader = KalshiTrader(env, signer_for(env), allow_prod=live, actor="albm", **_safety(env))
        data_env = env
    if not trader.writable:
        raise typer.BadParameter(f"{env} is not enabled for orders (prod needs KALSHI_LIVE_ENABLED=1 and --live)")
    run_dir = root / env / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    limits = MentionLimits(margin=margin, max_collateral=max_collateral, max_daily_loss=max_daily_loss,
                           max_events=max_events, group_limit=group_limit, early_hours=early_hours,
                           max_expected=max_expected)
    def load_series() -> dict[str, dict]:
        from albert.ingest import kalshi_series

        return kalshi_series(s, _clients(live_loop=True)[1])

    bot = MentionsBot(s, env, trader, run_dir, limits=limits, base=ENVS[data_env]["rest_data"], stop_file=stop_file,
                      log=typer.echo, series_loader=load_series,
                      switches=_safety(env)["switches"] if env != "paper" else None)

    async def main():
        task = asyncio.current_task()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, task.cancel)
        bot.write("start", {"env": env, "limits": vars(limits), "minutes": minutes, "force_event": force_event})
        typer.echo(f"live mentions {env}: margin {margin:.2f}, collateral cap ${max_collateral:.2f}, "
                   f"expected fill target ${max_expected:.2f} ({run_dir})")
        try:
            await bot.run(minutes, poll_s, force_events=[force_event] if force_event else None)
        except asyncio.CancelledError:
            pass
        finally:
            await trader.aclose()

    asyncio.run(main())


@live_app.command("forward")
def live_forward(
    env: str = typer.Option("prod", "--env", help="prod (real orders; needs --live and KALSHI_LIVE_ENABLED=1) | "
                            "dry (prod data and account reads; orders are only logged)"),
    live: bool = typer.Option(False, "--live", help="Required for prod"),
    rules: str = typer.Option("cmn,apr,hits", help="Comma list: cmn (culture maker NO), apr (approval NO), "
                              "hits (HITS preview -> KXALBUMEQUIV taker)"),
    cmn_cap: float = typer.Option(15.0, help="$ worst case for cmn: resting NO bids + fills not yet settled"),
    apr_cap: float = typer.Option(5.0, help="$ worst case for apr: fills not yet settled"),
    hits_cap: float = typer.Option(5.0, help="$ worst case for hits: fills not yet settled"),
    minutes: float = typer.Option(525600.0),
    poll_s: float = typer.Option(60.0),
    once: bool = typer.Option(False, "--once", help="dry only: one pass (decisions due now), then exit"),
) -> None:
    """Culture maker NO (albc), approval NO (alba) and HITS preview taker (albh) with real orders: the
    albert.paper_forward rules run by albert.live_forward. Stop with `touch data/live/forward/STOP` or SIGTERM (a SIGTERM's
    cancelled cmn bids are reposted at the next start)."""
    import asyncio
    import signal

    from albert.live_forward import RULES, DryTrader, ForwardBot, ForwardLimits
    from albert.paper_forward import Public
    from albert.venues.kalshi_trade import KalshiTrader, signer_for

    want = tuple(r.strip() for r in rules.split(",") if r.strip())
    if not want or any(r not in RULES for r in want):
        raise typer.BadParameter(f"--rules must be a comma list of {', '.join(RULES)}")
    if env not in ("prod", "dry"):
        raise typer.BadParameter("--env must be prod or dry")
    if once and env != "dry":
        raise typer.BadParameter("--once is for --env dry")
    if cmn_cap <= 0 or apr_cap <= 0 or hits_cap <= 0:
        raise typer.BadParameter("caps must be positive")
    root = settings().data_dir / "live" / "forward"
    dry = None
    if env == "dry":
        if live:
            raise typer.BadParameter("--live makes no sense with --env dry")
        dry = DryTrader(KalshiTrader("prod", signer_for("prod"), allow_prod=False, actor="forward-dry"))
        traders, switches, closers = {r: dry for r in want}, None, [dry]
    else:
        safety = _safety("prod")
        traders = {}
        if "cmn" in want:
            traders["cmn"] = KalshiTrader("prod", signer_for("prod"), allow_prod=live, actor="albc", **safety)
        if "apr" in want:
            traders["apr"] = KalshiTrader("prod", signer_for("prod"), allow_prod=live, actor="alba",
                                          allow_taker=True, **safety)
        if "hits" in want:
            traders["hits"] = KalshiTrader("prod", signer_for("prod"), allow_prod=live, actor="albh",
                                           allow_taker=True, **safety)
        closers = list(traders.values())
        if not all(t.writable for t in closers):
            raise typer.BadParameter("prod is not enabled for orders (needs KALSHI_LIVE_ENABLED=1 and --live)")
        switches = safety["switches"]
    bot = ForwardBot(env, traders, Public(), root, limits=ForwardLimits(cmn_cap, apr_cap, hits_cap), rules=want,
                     switches=switches, stop_file=root / "STOP",
                     log=lambda m: typer.echo(f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} {m}"))

    async def main():
        task = asyncio.current_task()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, task.cancel)
        typer.echo(f"live forward {env}: rules {','.join(want)}, caps cmn ${cmn_cap:.2f} apr ${apr_cap:.2f} "
                   f"hits ${hits_cap:.2f} ({bot.dir})")
        try:
            if once:
                await bot.prepare()
                await bot.tick()
                typer.echo(json.dumps(bot.status(bot.clock()), indent=1, default=str))
                typer.echo(f"dry orders logged (not sent): {len(dry.sent)}")
                for b in dry.sent:
                    typer.echo(f"  {b['client_order_id']} {b['ticker']} {b['side']} {b['price']} "
                               f"post_only={b['post_only']} tif={b['time_in_force']}")
            else:
                await bot.run(minutes, poll_s)
        except asyncio.CancelledError:
            pass
        finally:
            for c in closers:
                await c.aclose()

    asyncio.run(main())


@live_app.command("l2")
def live_l2(
    env: str = ENV_OPT,
    live: bool = typer.Option(False, "--live", help="Required for prod (with KALSHI_LIVE_ENABLED=1)"),
    minutes: float = typer.Option(60.0),
    kalshi: int = typer.Option(20, help="Markets to quote (sampled like `albert record`)"),
    markets: str = typer.Option(None, help="Comma-separated tickers instead of sampling"),
    days: float = typer.Option(7.0),
    seed: int = typer.Option(1),
    min_spread: float = typer.Option(0.05),
    improve: bool = typer.Option(True),
    cooldown_s: float = typer.Option(5.0, max=5.0, help="Pause after a fill, seconds (at most 5)"),
    cooldown_side: bool = typer.Option(True, help="The cooldown pauses only the side that filled"),
    max_pos: float = typer.Option(1.0, help="Max net contracts per market"),
    max_gross: float = typer.Option(10.0),
    max_loss: float = typer.Option(10.0, help="Halt when run PnL (marked to mid) < -$X"),
    group_limit: int = typer.Option(5, help="Exchange-side: contracts matched per rolling 15 s"),
    expiry_s: float = typer.Option(900.0, help="expiration_time on every order"),
    tag: str = typer.Option(..., help="One letter naming this maker (client ids alb<tag>...; not "
                            "'m', the mentions bot). Runs live in data/live/<env>/<tag>/"),
    max_cost: float = typer.Option(5.0, help="$ deployed: unsettled fill cost (incl. earlier runs of "
                                   "this tag) + open orders' collateral"),
    writes_per_s: float = typer.Option(4.0, help="Order writes per second (the account's Basic "
                                       "bucket, ~10 creates/s, is shared by every bot)"),
    max_spread: float = typer.Option(0.25, help="Select: widest quoted spread"),
    select_min_spread: float = typer.Option(0.0, help="Select: narrowest quoted spread"),
    min_vol24h: float = typer.Option(None, help="Select: trailing 24 h volume >= this (contracts)"),
    max_vol24h: float = typer.Option(None, help="Select: trailing 24 h volume <= this"),
    exclude_category: list[str] = typer.Option(["Mentions"], help="Series categories never quoted "
                                               "(Mentions: the mentions bot's markets)"),
) -> None:
    """Live maker with real orders: the paper maker's Quoter, own orders netted from the book,
    guards and exchange-side backstops. Stop with `touch data/live/STOP` (every live maker) or
    SIGTERM."""
    import asyncio
    import signal

    from albert.backtest.l2 import Quoter, SimConfig
    from albert.ingest import kalshi_series
    from albert.live_l2 import LiveGuards, LiveMaker, carried_from_ledgers, check_tag
    from albert.stream import select_kalshi
    from albert.venues.kalshi_trade import ENVS, KalshiTrader, signer_for

    s, c = _clients()
    series = kalshi_series(s, c)
    signer = signer_for(env)
    check_tag(tag)
    safety = _safety(env)
    trader = KalshiTrader(env, signer, allow_prod=live, actor=f"alb{tag}", **safety)
    if not trader.writable:
        raise typer.BadParameter(f"{env} is not enabled for orders (prod needs KALSHI_LIVE_ENABLED=1 and --live)")
    vol = None if min_vol24h is None and max_vol24h is None else (
        min_vol24h or 0.0, max_vol24h if max_vol24h is not None else float("inf"))
    skip = set(exclude_category or ())
    tickers = ([t.strip() for t in markets.split(",") if t.strip()] if markets else
               [m["ticker"] for m in select_kalshi(series, kalshi, days=days, seed=seed,
                                                   rest=ENVS[env]["rest_data"], max_spread=max_spread,
                                                   min_spread=select_min_spread, vol24h=vol)])
    from albert.categories import kalshi_financial_series

    fin = kalshi_financial_series(series)
    tickers = [t for t in tickers if series.get(t.split("-", 1)[0], {}).get("category") not in skip
               and t.split("-", 1)[0] not in fin and t.split("-", 1)[0] in series]
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    root = s.data_dir / "live"
    tag_dir = root / env / tag
    carried = carried_from_ledgers(sorted(tag_dir.glob("*/ledger.jsonl")))
    run_dir = tag_dir / run_id
    run_dir.mkdir(parents=True)
    params = {"min_spread": min_spread, "improve": improve, "cooldown_s": cooldown_s, "max_pos": max_pos,
              "cooldown_side": cooldown_side}
    strat = Quoter(category_of={k: v.get("category") for k, v in series.items()}, **params)
    guards = LiveGuards(max_gross=max_gross, max_loss=max_loss, group_contracts_limit=group_limit,
                        order_expiry_s=expiry_s, max_cost=max_cost)
    lm = LiveMaker(run_dir, env, signer, trader, run_id=run_id, strategy=strat,
                   cfg=SimConfig(fee_info=series, writes_per_s=writes_per_s), guards=guards, pairs=[],
                   stop_file=root / "STOP", tag=tag, carried=carried, financial_series=fin,
                   switches=safety["switches"])

    async def main():
        loop = asyncio.get_running_loop()

        def on_signal(name: str) -> None:
            lm.rec.stopped_reason = f"signal {name}"
            lm.rec.stop.set()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, on_signal, sig.name)
        try:
            ok = await lm.prepare(tickers)
            lm.write("start", {"run_id": run_id, "env": env, "tag": tag, "minutes": minutes,
                               "params": params, "guards": vars(guards), "markets": ok, "seed": seed,
                               "writes_per_s": writes_per_s,
                               "select": {"kalshi": kalshi, "days": days, "max_spread": max_spread,
                                          "min_spread": select_min_spread, "vol24h": vol,
                                          "exclude_category": sorted(skip)}})
            typer.echo(f"live l2 {env} {run_id}: {len(ok)} markets ({len(tickers) - len(ok)} blocked)")
            await lm.run(minutes=minutes, kalshi=ok, pm_tokens=[])
        finally:
            end = await lm.shutdown()
            await trader.aclose()
        return end

    end = asyncio.run(main())
    typer.echo(f"{end['stopped_reason']}: {end['fills']} fills, {end['orders']} orders, "
               f"equity {end['equity']:+.2f}, halted={end['halted']}  ({run_dir})")


@live_app.command("guard")
def live_guard(
    env: str = typer.Option("prod", "--env", help="demo | prod"),
    live: bool = typer.Option(False, "--live", help="Let the guard cancel bot orders (prod needs KALSHI_LIVE_ENABLED=1); "
                              "without it the guard only records and reports"),
    max_day_loss: float = typer.Option(15.0, help="$: bot-book loss since 00:00 UTC that halts new orders until "
                                       "the next 00:00 UTC"),
    max_at_risk: float = typer.Option(60.0, help="$: resting bot collateral + unsettled bot fill cost that trips "
                                      "the global kill switch"),
    minutes: float = typer.Option(525600.0),
    poll_s: float = typer.Option(60.0),
) -> None:
    """Account-wide guard across every bot (albert.live_guard): exchange-sourced fill audit, bot-book
    mark-to-market, daily-loss halt and at-risk kill switch. Its client can only cancel."""
    import asyncio
    import signal

    from albert.live_guard import Guard, GuardLimits
    from albert.venues.kalshi_trade import KalshiTrader, signer_for

    if max_day_loss <= 0 or max_at_risk <= 0:
        raise typer.BadParameter("limits must be positive")
    trader = KalshiTrader(env, signer_for(env), allow_prod=live, actor="guard", cancel_only=True,
                          audit=_safety(env)["audit"])
    if live and not trader.writable:
        raise typer.BadParameter(f"{env} is not enabled for orders (prod needs KALSHI_LIVE_ENABLED=1)")
    g = Guard(env, trader, settings().data_dir / "live", limits=GuardLimits(max_day_loss, max_at_risk),
              log=typer.echo)
    typer.echo(f"live guard {env}: day loss cap ${max_day_loss:.2f}, at-risk cap ${max_at_risk:.2f}, "
               f"cancels {'on' if trader.writable else 'off (read-only)'}")

    async def main():
        task = asyncio.current_task()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, task.cancel)
        try:
            await g.run(minutes, poll_s)
        except asyncio.CancelledError:
            g.write("stop", {"reason": "signal"})
        finally:
            await trader.aclose()

    asyncio.run(main())


@live_app.command("kill")
def live_kill(
    reason: str = typer.Option("manual", help="Why (kept in the kill file)"),
    live: bool = typer.Option(False, "--live", help="Also cancel every bot order now (prod, KALSHI_LIVE_ENABLED=1); "
                              "otherwise the bots and the guard do it within a minute"),
) -> None:
    """Global kill switch: write data/live/KILL. Every new prod order is refused, each bot cancels its
    own orders and exits, and the guard sweeps every bot order each pass. Undo: `albert live resume`."""
    import asyncio

    from albert.live_guard import BOT_PREFIX, Switches
    from albert.venues.kalshi_trade import KalshiTrader, signer_for

    sw = Switches(settings().data_dir / "live")
    sw.kill(f"manual: {reason}")
    typer.echo(f"kill switch on ({sw.kill_path})")
    if not live:
        return

    async def main():
        t = KalshiTrader("prod", signer_for("prod"), allow_prod=True, actor="cli", **_safety("prod"))
        try:
            return await t.cancel_own(BOT_PREFIX) if t.writable else None
        finally:
            await t.aclose()

    done = asyncio.run(main())
    typer.echo("prod not writable (KALSHI_LIVE_ENABLED); bots and guard will sweep" if done is None
               else f"cancelled {len(done)} bot orders")


@live_app.command("resume")
def live_resume(halt: bool = typer.Option(False, "--halt", help="Also lift the guard's daily-loss halt early")) -> None:
    """Remove the global kill switch (and with --halt the daily-loss halt). Bots that exited on the
    kill switch stay down until restarted (sudo systemctl restart albert-mentions@prod)."""
    from albert.live_guard import Switches

    gone = Switches(settings().data_dir / "live").resume(halt=halt)
    typer.echo(f"removed {', '.join(gone)}" if gone else "nothing to remove")


@live_app.command("audit")
def live_audit(env: str = typer.Option("prod", "--env"), days: int = typer.Option(7)) -> None:
    """Summarise the audit log: order requests by day and actor (sent, rejected by the exchange,
    refused by the client, cancels) and exchange fills by day and bot."""
    import polars as pl

    from albert.live_guard import Audit, tag_of
    from albert.venues.kalshi_trade import parse_fill

    a = Audit(settings().data_dir / "live" / "audit" / env)
    since = (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%d")
    rows = []
    for path in sorted(a.root.glob("orders-*.jsonl")):
        if path.stem.removeprefix("orders-") < since:
            continue
        for r in a.read(path.name):
            create = r.get("method") == "POST" and r.get("path") == "/portfolio/events/orders"
            rows.append({"day": r["ts"][:10], "actor": r.get("actor") or "?",
                         "creates": create and r.get("status") == "ok",
                         "rejected": create and r.get("status") not in ("ok", None) and "refused" not in r,
                         "refused": "refused" in r,
                         "cancels": r.get("method") == "DELETE" and r.get("status") == "ok"})
    with pl.Config(tbl_rows=60, tbl_width_chars=160):
        if rows:
            typer.echo(pl.DataFrame(rows).group_by("day", "actor").agg(
                pl.col("creates", "rejected", "refused", "cancels").sum()).sort("day", "actor"))
        else:
            typer.echo(f"no order requests audited since {since}")
        tags = {r["order_id"]: r.get("client_order_id") for r in a.read("order_tags.jsonl")}
        fills = []
        for r in a.read("fills.jsonl"):
            fr = parse_fill(r["fill"])
            day = datetime.fromtimestamp(fr.ts_ms / 1000, UTC).strftime("%Y-%m-%d") if fr.ts_ms else r["seen"][:10]
            if day >= since:
                fills.append({"day": day, "bot": tag_of(tags.get(fr.order_id)) or "manual",
                              "fills": 1, "contracts": fr.qty, "cost": fr.qty * fr.price + fr.fee})
        if fills:
            typer.echo(pl.DataFrame(fills).group_by("day", "bot").agg(
                pl.col("fills", "contracts", "cost").sum().round(2)).sort("day", "bot"))
        else:
            typer.echo(f"no fills audited since {since} (the guard writes them)")
    _echo_switches(env)


@app.command("compact-raw")
def compact_raw_cmd(min_age: float = typer.Option(60.0, help="Skip files younger than N seconds")) -> None:
    """Compress legacy plain-JSON raw files to .json.zst (lossless, verified, in place)."""
    from albert.http import compact_raw

    files, before, after = compact_raw(settings().raw_dir, min_age_seconds=min_age)
    typer.echo(f"compacted {files} files: {before / 1e9:.2f} GB -> {after / 1e9:.2f} GB")


@app.command()
def capture(out: str = typer.Option("tests/fixtures", help="Fixture root directory"),
            only: str = typer.Option("", help="Capture one group only: 'vol' (record-vol pages), "
                                     "'guard' (the live guard's portfolio reads) or 'hl' "
                                     "(Hyperliquid outcome data)")) -> None:
    """Record trimmed real API responses as test fixtures."""
    from pathlib import Path

    from albert.capture import capture as run
    from albert.capture import capture_guard, capture_hl, capture_vol

    if only not in ("", "vol", "guard", "hl"):
        raise typer.BadParameter("--only must be '', 'vol', 'guard' or 'hl'")
    if only == "hl":
        s, c = _clients()
        for path in capture_hl(c, Path(out)):
            typer.echo(path)
        return
    if only == "guard":
        for path in capture_guard(Path(out)):
            typer.echo(path)
        return
    s, c = _clients()
    for path in (capture_vol if only == "vol" else run)(s, c, Path(out)):
        typer.echo(path)


@app.command("record")
def record_cmd(
    minutes: float = typer.Option(60.0, help="How long to record"),
    kalshi: int = typer.Option(300, help="Kalshi markets to record (0 = none)"),
    pm: int = typer.Option(60, help="Polymarket intl YES tokens to record (0 = none)"),
    days: float = typer.Option(7.0, help="Kalshi: only markets closing within N days"),
    chunk: int = typer.Option(100, help="Markets per WebSocket connection"),
    check_every: float = typer.Option(600.0, help="Seconds between REST book cross-checks"),
    check_sample: int = typer.Option(5, help="Markets per REST cross-check (0 = off)"),
    seed: int = typer.Option(0, help="Seed for the Kalshi market sample"),
    min_free_gb: float = typer.Option(10.0, help="Stop when free disk space drops below this"),
    paired_days: float = typer.Option(0.0, help="Also record Kalshi game moneylines played within "
                                      "N days and their Polymarket intl moneyline (0 = off)"),
    skip_vol: bool = typer.Option(False, help="Leave every vol-study family (stream.vol_family) to "
                                  "`albert record-vol`: none in the sample, no Kalshi legs of pairs"),
) -> None:
    """Record live order books and trades over WebSocket into data/raw/stream (append-only)."""
    import asyncio
    import signal
    from dataclasses import asdict
    from pathlib import Path

    from albert.ingest import kalshi_series
    from albert.store import write_manifest
    from albert.stream import Recorder, record, select_kalshi, select_paired, select_pm, vol_family
    from albert.venues.kalshi_auth import KalshiSigner

    s, c = _clients()
    k_rows = select_kalshi(kalshi_series(s, c), kalshi, days=days, seed=seed, skip_vol=skip_vol) if kalshi else []
    pm_rows = select_pm(pm) if pm else []
    pairs = select_paired(paired_days) if paired_days else []
    have_k, have_pm = {m["ticker"] for m in k_rows}, {m["token_id"] for m in pm_rows}
    k_rows += [{"ticker": p["kalshi_ticker"], "event_ticker": p["kalshi_ticker"].rsplit("-", 1)[0],
                "category": "Sports"} for p in pairs if p["kalshi_ticker"] not in have_k
               and not (skip_vol and vol_family(p["kalshi_ticker"].split("-", 1)[0], "Sports"))]
    for p in pairs:
        if p["token_id"] not in have_pm:
            have_pm.add(p["token_id"])
            pm_rows.append({"token_id": p["token_id"], "question": p["question"], "pm_slug": p["pm_slug"]})
    typer.echo(f"recording {len(k_rows)} Kalshi markets and {len(pm_rows)} Polymarket tokens "
               f"for {minutes:g} min")
    if kalshi and not k_rows:
        raise typer.Exit("no eligible Kalshi markets")

    started = datetime.now(UTC)
    if pairs:   # written up front: replays of a still-running recording need the pairing
        pairs_dir = s.raw_dir / "stream" / "pairs"
        pairs_dir.mkdir(parents=True, exist_ok=True)
        (pairs_dir / f"{started:%Y%m%dT%H%M%SZ}.json").write_text(json.dumps(pairs, indent=1))

    rec = Recorder(s.raw_dir / "stream", KalshiSigner.from_env() if k_rows else None)

    async def main():
        loop = asyncio.get_running_loop()
        def on_signal(name: str) -> None:
            rec.stopped_reason = f"signal {name}"
            rec.stop.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, on_signal, sig.name)
        await record(rec, minutes=minutes, kalshi_markets=[m["ticker"] for m in k_rows],
                     pm_tokens=[m["token_id"] for m in pm_rows], chunk=chunk,
                     check_every=check_every, check_sample=check_sample, min_free_gb=min_free_gb)

    asyncio.run(main())
    files = rec.close()
    stats = {conn: st.as_dict() for conn, st in rec.stats.items()}
    checks = rec.checks
    path = write_manifest(s.data_dir, "record", {
        "minutes": minutes, "days": days, "min_free_gb": min_free_gb, "chunk": chunk, "seed": seed,
        "skip_vol": skip_vol, "started_at": started,
        "kalshi_markets": [{k: m[k] for k in ("ticker", "event_ticker", "category")} for m in k_rows],
        "pm_tokens": pm_rows, "pairs": pairs,
    }, {"files": [asdict(f) for f in files], "stats": stats, "book_checks": checks,
        "stopped_reason": rec.stopped_reason},
        [Path(f.path) for f in files])
    total = sum(f.bytes for f in files)
    gaps = sum(len(st["gaps"]) for st in stats.values())
    matched = sum(ch["match"] for ch in checks)
    typer.echo(f"{len(files)} files, {total / 1e6:.1f} MB compressed, "
               f"{sum(st['frames'] for st in stats.values())} frames, {gaps} seq gaps, "
               f"book checks {matched}/{len(checks)} matched")
    typer.echo(f"manifest: {path}")


@app.command("record-vol")
def record_vol_cmd(
    minutes: float = typer.Option(1440.0, help="How long to record"),
    hours: float = typer.Option(48.0, help="Markets whose expected expiration is within N hours "
                                "(48 h covers the longest lead in pm_smile)"),
    families: str = typer.Option("game,half,ladder,weather",
                                 help="Comma-separated vol families (stream.VOL_FAMILIES)"),
    refresh_min: float = typer.Option(60.0, help="Minutes between re-selections (new markets only)"),
    ladder_interval_ms: int = typer.Option(0, help="Conflate ladder books (100 or 1000 ms; 0 = real-time)"),
    chunk: int = typer.Option(100, help="Markets per WebSocket connection"),
    check_every: float = typer.Option(600.0, help="Seconds between REST book cross-checks"),
    check_sample: int = typer.Option(5, help="Markets per REST cross-check (0 = off)"),
    min_free_gb: float = typer.Option(20.0, help="Stop when free disk drops below this (above "
                                      "`albert record`'s 10 GB, so this recorder stops first)"),
) -> None:
    """Record complete vol-study events (game winners, first-half winners, game ladders, weather
    ladders) into data/raw/stream, adding newly listed markets every hour without restarting.
    Run `albert record --skip-vol` alongside so no market is recorded twice."""
    import asyncio
    import signal
    from collections import Counter
    from dataclasses import asdict
    from pathlib import Path

    from albert.ingest import kalshi_series
    from albert.store import write_manifest
    from albert.stream import VOL_FAMILIES, Recorder, VolUniverse, record_vol, select_vol
    from albert.venues.kalshi_auth import KalshiSigner

    fams = tuple(f.strip() for f in families.split(",") if f.strip())
    if bad := [f for f in fams if f not in VOL_FAMILIES]:
        raise typer.BadParameter(f"unknown families {bad}; choose from {VOL_FAMILIES}")
    if ladder_interval_ms not in (0, 100, 1000):
        raise typer.BadParameter("ladder-interval-ms must be 0, 100 or 1000")
    s, c = _clients()
    info = kalshi_series(s, c)

    def select() -> list[dict]:
        return select_vol(info, hours, families=fams)

    started = datetime.now(UTC)
    initial = select()
    typer.echo(f"recording {len(initial)} vol markets ({dict(Counter(r['family'] for r in initial))}) "
               f"for {minutes:g} min, refreshing every {refresh_min:g} min")
    if not initial:
        raise typer.Exit("no vol markets in the window")
    rec = Recorder(s.raw_dir / "stream", KalshiSigner.from_env())
    uni = VolUniverse(chunk=chunk, ladder_interval_ms=ladder_interval_ms)

    async def main():
        loop = asyncio.get_running_loop()

        def on_signal(name: str) -> None:
            rec.stopped_reason = f"signal {name}"
            rec.stop.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, on_signal, sig.name)
        await record_vol(rec, uni, minutes=minutes, initial=initial, select=select,
                         refresh_every=refresh_min * 60, check_every=check_every,
                         check_sample=check_sample, min_free_gb=min_free_gb)

    asyncio.run(main())
    files = rec.close()
    stats = {conn: st.as_dict() for conn, st in rec.stats.items()}
    checks = rec.checks
    path = write_manifest(s.data_dir, "record-vol", {
        "minutes": minutes, "hours": hours, "families": list(fams), "refresh_min": refresh_min,
        "ladder_interval_ms": ladder_interval_ms, "chunk": chunk, "min_free_gb": min_free_gb,
        "started_at": started, "kalshi_markets": uni.markets, "conns": uni.conns,
    }, {"files": [asdict(f) for f in files], "stats": stats, "book_checks": checks,
        "refreshes": uni.refreshes, "stopped_reason": rec.stopped_reason},
        [Path(f.path) for f in files])
    total = sum(f.bytes for f in files)
    gaps = sum(len(st["gaps"]) for st in stats.values())
    matched = sum(ch["match"] for ch in checks)
    typer.echo(f"{len(uni.markets)} markets on {len(uni.conns)} connections, {len(files)} files, "
               f"{total / 1e6:.1f} MB compressed, {sum(st['frames'] for st in stats.values())} frames, "
               f"{gaps} seq gaps, book checks {matched}/{len(checks)} matched")
    typer.echo(f"manifest: {path}")


@app.command("record-hl")
def record_hl_cmd(
    minutes: float = typer.Option(1440.0, help="How long to record"),
    refresh_min: float = typer.Option(60.0, help="Minutes between outcomeMeta refreshes (new markets)"),
    chunk: int = typer.Option(150, help="Coins per WebSocket connection (2 subscriptions each)"),
    max_coins: int = typer.Option(450, help="Coin cap (Hyperliquid: 1000 subscriptions per IP)"),
    min_free_gb: float = typer.Option(10.0, help="Stop when free disk drops below this"),
) -> None:
    """Record Hyperliquid HIP-4 outcome books and trades (non-financial markets, side 0; public
    data, never traded) into data/raw/stream/hl, adding new markets every hour. Trades carry the
    buyer and seller addresses; each hourly outcomeMeta is recorded as an `hlmeta` frame."""
    import asyncio
    import signal
    from dataclasses import asdict
    from pathlib import Path

    from albert.store import write_manifest
    from albert.stream import HlUniverse, Recorder, fetch_hl_meta, record_hl
    from albert.venues import hyperliquid as hl

    s = settings()
    started = datetime.now(UTC)
    initial = fetch_hl_meta()
    coins = hl.non_financial_coins(json.loads(initial))
    typer.echo(f"recording {min(len(coins), max_coins)} Hyperliquid outcome coins for {minutes:g} min, "
               f"refreshing every {refresh_min:g} min")
    if not coins:
        raise typer.Exit("no non-financial Hyperliquid outcomes")
    rec = Recorder(s.raw_dir / "stream", None)
    uni = HlUniverse(chunk=chunk, max_coins=max_coins)

    async def main():
        loop = asyncio.get_running_loop()

        def on_signal(name: str) -> None:
            rec.stopped_reason = f"signal {name}"
            rec.stop.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, on_signal, sig.name)
        await record_hl(rec, uni, minutes=minutes, initial_meta=initial, fetch_meta=fetch_hl_meta,
                        refresh_every=refresh_min * 60, min_free_gb=min_free_gb)

    asyncio.run(main())
    files = rec.close()
    stats = {conn: st.as_dict() for conn, st in rec.stats.items()}
    path = write_manifest(s.data_dir, "record-hl", {
        "minutes": minutes, "refresh_min": refresh_min, "chunk": chunk, "max_coins": max_coins,
        "min_free_gb": min_free_gb, "started_at": started, **uni.manifest(),
    }, {"files": [asdict(f) for f in files], "stats": stats, "stopped_reason": rec.stopped_reason},
        [Path(f.path) for f in files])
    total = sum(f.bytes for f in files)
    typer.echo(f"{len(uni.added)} coins on {len(uni.conns)} connections, {len(files)} files, "
               f"{total / 1e6:.1f} MB compressed, {sum(st['frames'] for st in stats.values())} frames, "
               f"{sum(st['error_count'] for st in stats.values())} errors")
    typer.echo(f"manifest: {path}")


ARCHIVE_BUCKET = "albert-archive-091914201487"


def _s3():
    try:
        import boto3
    except ImportError as e:
        raise typer.Exit("boto3 missing: pip install -e '.[archive]'") from e
    return boto3.client("s3", region_name="us-east-2")


@app.command("archive-stream")
def archive_stream_cmd(
    keep_days: int = typer.Option(4, help="Keep the last N UTC days on disk (min 1: today is open)"),
    bucket: str = typer.Option(ARCHIVE_BUCKET, envvar="ALBERT_ARCHIVE_BUCKET", help="S3 bucket"),
    delete_local: bool = typer.Option(True, help="Delete local files once every file of the day "
                                      "is verified in S3"),
    workers: int = typer.Option(8, help="Parallel uploads"),
) -> None:
    """Upload closed raw stream days (data/raw/stream/{kalshi,pm}/<date>) to S3 with SHA-256
    verification, then free the disk. Each day keeps an _archived.json marker; readers raise
    instead of running on archived hours. Bring a day back with `albert restore-stream`."""
    from albert.archive import archive_day, closed_days
    from albert.store import write_manifest

    if keep_days < 1:
        raise typer.BadParameter("keep-days must be at least 1 (recorders write into today)")
    s = settings()
    client = _s3()
    days = closed_days(s.raw_dir / "stream", keep_days)
    if not days:
        typer.echo("nothing to archive")
        return
    out, failed = [], 0
    for venue, d in days:
        r = archive_day(client, bucket, venue, d, delete_local=delete_local, workers=workers)
        failed += len(r.errors)
        out.append({"venue": venue, "day": r.day, "files": len(r.files), "uploaded": r.uploaded,
                    "already": r.already, "bytes": r.bytes, "deleted": r.deleted, "errors": r.errors})
        typer.echo(f"{venue} {r.day}: {len(r.files)} files, {r.bytes / 1e9:.2f} GB "
                   f"({r.uploaded} uploaded, {r.already} already there), {r.deleted} deleted locally"
                   + (f", {len(r.errors)} ERRORS (day kept on disk)" if r.errors else ""))
    path = write_manifest(s.data_dir, "archive-stream",
                          {"keep_days": keep_days, "bucket": bucket, "delete_local": delete_local},
                          {"days": out}, [])
    typer.echo(f"manifest: {path}")
    if failed:
        raise typer.Exit(1)


@app.command("restore-stream")
def restore_stream_cmd(
    day: str = typer.Argument(..., help="UTC day YYYY-MM-DD"),
    venue: str = typer.Option("kalshi", help="kalshi or pm"),
    workers: int = typer.Option(8, help="Parallel downloads"),
) -> None:
    """Download an archived stream day back into data/raw/stream/<venue>/<day> (SHA-256 checked)."""
    from albert.archive import restore_day

    got = restore_day(_s3(), settings().raw_dir / "stream" / venue / day, workers=workers)
    typer.echo(f"{venue} {day}: {got['restored']} restored, {got['present']} already present")


@backtest_app.command("l2")
def backtest_l2_cmd(
    start: str = typer.Option(None, help="First hour, YYYY-MM-DDTHH (UTC)"),
    end: str = typer.Option(None, help="End hour (exclusive), YYYY-MM-DDTHH (UTC)"),
    strategy: str = typer.Option("quote", help="Strategy name: quote | join"),
    latency_ms: float = typer.Option(20.0, help="Decision-to-exchange latency for place and cancel"),
    queue: str = typer.Option("risk_averse", help="risk_averse or optimistic cancel attribution"),
    writes_per_s: float = typer.Option(10.0, help="Order write budget per second (0 = unlimited)"),
    min_spread: float = typer.Option(0.05, help="Quote only when the spread is at least this"),
    max_spread: float = typer.Option(1.0, help="quote: and at most this"),
    max_pos: float = typer.Option(3.0, help="Max net contracts per market"),
    improve: bool = typer.Option(True, help="quote: one tick inside the best instead of joining"),
    cooldown_s: float = typer.Option(0.0, help="quote: pause a market this long after a fill"),
    pull_frac: float = typer.Option(0.0, help="quote: cancel when the queue ahead shrinks by this"),
    category: list[str] = typer.Option(None, help="quote: series categories to trade (repeatable)"),
    pm_band: float = typer.Option(None, help="quote: keep bids this far inside the Polymarket "
                                  "intl fair value on paired markets"),
    pm_pull: float = typer.Option(0.0, help="quote: pull when Polymarket moved this much"),
    pm_window_s: float = typer.Option(10.0, help="quote: ...within this many seconds"),
    pm_only: bool = typer.Option(False, help="quote: trade only markets with a Polymarket price"),
    skew: float = typer.Option(0.0, help="quote: inventory skew toward flat, $ per net contract "
                               "(raise the pairing bid, lower the adding bid; 0 = off)"),
    pair_edge: float = typer.Option(0.01, help="quote: a skewed pairing bid keeps a YES+NO pair "
                                    "at least this profitable"),
    cooldown_side: bool = typer.Option(False, help="quote: the cooldown pauses only the side that "
                                       "filled (the pairing side keeps quoting)"),
    root: str = typer.Option(None, help="Stream root to replay (default data/raw/stream; a paper "
                             "run's data/paper_l2/<run>/stream reconciles that run)"),
) -> None:
    """Replay recorded Kalshi order books and simulate a maker strategy with queue position."""
    from albert.backtest.l2 import backtest_l2

    params: dict = {"min_spread": min_spread, "max_pos": max_pos}
    if strategy == "quote":
        params |= {"max_spread": max_spread, "improve": improve, "cooldown_s": cooldown_s,
                   "pull_frac": pull_frac, "categories": set(category) if category else None,
                   "pm_band": pm_band, "pm_pull": pm_pull, "pm_window_s": pm_window_s,
                   "pm_only": pm_only, "skew": skew, "pair_edge": pair_edge,
                   "cooldown_side": cooldown_side}
    s, c = _clients()
    typer.echo(backtest_l2(s, c, start=start, end=end, strategy=strategy, latency_ms=latency_ms,
                           queue=queue, writes_per_s=writes_per_s or None, params=params,
                           root=Path(root) if root else None))
