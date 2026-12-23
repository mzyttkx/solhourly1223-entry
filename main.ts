// Hourly Solana Trading Bot Challenge (Dec 23) — momentum rotation.
//
// Fresh variant for this round: rank the whole universe every hour by
// volatility-adjusted momentum and rotate into the leaders, rather
// than timing a single asset. Two horizons are blended (4h for the
// move that is happening, 12h for the move that has been happening),
// an EMA5/EMA16 spread confirms the short trend is actually pointing
// the same way, and names that just fell hard are taxed so the bot
// does not catch falling knives dressed up as "cheap momentum".
//
//   score = 0.55*tanh(4h return / (3.5*vol))
//         + 0.35*tanh(12h return / (6*vol))
//         + 0.45*tanh(EMA spread / vol)
//         - 0.60*max(0, vol-1.2%)/1%          (wild names taxed)
//         - 0.35*tanh(max(0,-4h return)/(2*vol))
//         + stability prior (SOL/WETH/JITOSOL > memecoins)
//
// Exposure follows breadth: the share of positive scores plus SOL's
// own score set a 0.12..0.95 dial, so a broad sell-off parks the book
// in cash and a broad rally stays nearly fully invested. The top two
// names split exposure by softmax, each capped by the harness weight
// cap and 58% of equity; even the leader must clear a small positive
// bar (0.05) and a second name a higher one (0.12), or that share
// stays in cash instead of padding the book with a loser. Drawdown
// brakes bite earlier than before (8% / 14% from peak equity).
//
// Execution hygiene: sells go alone (their proceeds cannot fund
// same-reply buys), buys follow next bar; an 8%-of-equity band and a
// 4-bar cooldown stop fee churn unless the gap is a regime shift
// (>26%); buy size is halved until modelled impact is <= 45 bps.
// Deterministic: no clock, environment, randomness or network.
import { runBars } from './vendor/makefun-bars.ts';

const UNIVERSE = ['FARTCOIN', 'JITOSOL', 'POPCAT', 'RAY', 'SOL', 'WETH', 'WIF'];
const PRIOR: Record<string, number> = {
  SOL: 0.2, WETH: 0.18, JITOSOL: 0.16, RAY: 0.04,
  WIF: 0.0, POPCAT: -0.02, FARTCOIN: -0.05,
};

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}
function mean(xs: number[]): number {
  let s = 0;
  for (const x of xs) s += x;
  return xs.length ? s / xs.length : 0;
}
function stdev(xs: number[]): number {
  if (xs.length < 2) return 0;
  const m = mean(xs);
  return Math.sqrt(mean(xs.map((x) => (x - m) ** 2)));
}
function ema(xs: number[], span: number): number {
  const k = 2 / (Math.min(span, xs.length) + 1);
  let a = xs[0]!;
  for (let i = 1; i < xs.length; i++) a = xs[i]! * k + a * (1 - k);
  return a;
}

const history = new Map<string, number[]>();
let lastTradeBar = -10;
let peakEquity = 0;

await runBars({
  onBatch(state, batch) {
    for (const bar of batch.bars) {
      const info = state.symbols.get(bar.symbol);
      if (!info) continue;
      const close = Number(BigInt(bar.c)) / 10 ** info.price_scale;
      if (!(close > 0)) continue;
      const h = history.get(bar.symbol) ?? [];
      h.push(close);
      if (h.length > 120) h.shift();
      history.set(bar.symbol, h);
    }
    if (state.warmingUp) return [];

    const symbols = UNIVERSE.filter(
      (s) => state.symbols.has(s) && (history.get(s)?.length ?? 0) > 0,
    );
    if (symbols.length === 0) return [];
    const barIndex = state.seq - state.warmupBars;
    const quoteScale = state.hello.capital.quote_scale;
    const equity = Number(state.equity) / 10 ** quoteScale;
    if (!(equity > 0)) return [];
    if (equity > peakEquity) peakEquity = equity;
    const drawdown = peakEquity > 0 ? 1 - equity / peakEquity : 0;

    // --- Score every symbol by blended momentum ------------------------
    type Scored = { symbol: string; score: number; vol: number };
    const scored: Scored[] = symbols.map((symbol) => {
      const h = history.get(symbol)!;
      const spot = h[h.length - 1]!;
      const ago = (n: number) => h[Math.max(0, h.length - 1 - n)]!;
      const rets: number[] = [];
      for (let i = Math.max(1, h.length - 16); i < h.length; i++) {
        rets.push(h[i]! / h[i - 1]! - 1);
      }
      const vol = Math.max(stdev(rets), 0.003);
      const ret4 = spot / ago(4) - 1;
      const ret12 = spot / ago(12) - 1;
      const spread = (ema(h, 5) - ema(h, 16)) / spot;
      const score =
        0.55 * Math.tanh(ret4 / (3.5 * vol)) +
        0.35 * Math.tanh(ret12 / (6 * vol)) +
        0.45 * Math.tanh(spread / vol) -
        0.6 * Math.max(0, vol - 0.012) / 0.01 -
        0.35 * Math.tanh(Math.max(0, -ret4) / (2 * vol)) +
        (PRIOR[symbol] ?? 0);
      return { symbol, score, vol };
    });
    scored.sort((a, b) => b.score - a.score || (a.symbol < b.symbol ? -1 : 1));

    // --- Exposure dial from breadth + SOL trend + drawdown -------------
    const breadth = scored.filter((s) => s.score > 0.1).length / scored.length;
    const sol = scored.find((s) => s.symbol === 'SOL');
    let exposure = clamp(0.2 + 0.8 * breadth + 0.14 * (sol?.score ?? 0), 0.12, 0.95);
    if (drawdown > 0.08) exposure = Math.min(exposure, 0.45);
    if (drawdown > 0.14) exposure = Math.min(exposure, 0.15);

    // --- Target weights: softmax over the top two ----------------------
    const weightCap = Math.min(0.58, (state.hello.caps.max_weight_bps / 10_000) * 0.95);
    const picks = scored
      .slice(0, Math.min(2, scored.length))
      .filter((p, i) => p.score > (i === 0 ? 0.05 : 0.12));
    const exps = picks.map((p) => Math.exp(clamp(p.score, -1.5, 1.5) * 1.8));
    const expSum = exps.reduce((a, b) => a + b, 0);
    const target = new Map<string, number>();
    picks.forEach((p, i) => {
      target.set(p.symbol, Math.min(weightCap, (exposure * exps[i]!) / expSum));
    });

    const currentWeight = (symbol: string): number => {
      const pos = state.positions.get(symbol);
      if (!pos || pos.qty === 0n) return 0;
      return Number(state.value(symbol, pos.qty)) / 10 ** quoteScale / equity;
    };

    const maxOrders = Math.max(1, state.hello.caps.max_orders_per_bar);
    const minNotional = BigInt(state.hello.fees.min_notional_quote_units);
    const gaps = symbols.map((s) => ({
      symbol: s,
      gap: (target.get(s) ?? 0) - currentWeight(s),
    }));
    const biggestGap = Math.max(...gaps.map((g) => Math.abs(g.gap)));
    if (barIndex - lastTradeBar < 4 && biggestGap <= 0.26) return [];

    // --- Sells first, alone ---------------------------------------------
    const sells = gaps
      .filter((g) => g.gap < -0.06)
      .sort((a, b) => a.gap - b.gap)
      .slice(0, maxOrders)
      .flatMap((g) => {
        const pos = state.positions.get(g.symbol);
        if (!pos || pos.qty === 0n) return [];
        const held = currentWeight(g.symbol);
        const frac = held > 0 ? clamp(-g.gap / held, 0, 1) : 1;
        const qty =
          frac >= 0.999
            ? pos.qty
            : (pos.qty * BigInt(Math.floor(frac * 10_000))) / 10_000n;
        return qty > 0n
          ? [{ side: 'sell' as const, symbol: g.symbol, qty, max_slippage_bps: 260 }]
          : [];
      });
    if (sells.length > 0) {
      lastTradeBar = barIndex;
      return sells;
    }

    // --- Buys: fill deficits, cash- and impact-aware --------------------
    let cashLeft = (state.cash * 97n) / 100n;
    const buys: Array<{
      side: 'buy'; symbol: string; notional_quote_units: bigint; max_slippage_bps: number;
    }> = [];
    for (const g of gaps.filter((x) => x.gap > 0.06).sort((a, b) => b.gap - a.gap)) {
      if (buys.length >= maxOrders || cashLeft <= 0n) break;
      let amount = BigInt(Math.floor(equity * g.gap * 10 ** quoteScale));
      if (amount > cashLeft) amount = cashLeft;
      const room = state.weightRoom(g.symbol);
      if (amount > room) amount = room;
      for (let i = 0; i < 8; i++) {
        const impact = state.impactBps(g.symbol, amount);
        if (impact === null || impact <= 45n) break;
        amount /= 2n;
      }
      if (amount >= minNotional && amount > 0n) {
        buys.push({
          side: 'buy', symbol: g.symbol,
          notional_quote_units: amount, max_slippage_bps: 160,
        });
        cashLeft -= amount;
      }
    }
    if (buys.length > 0) lastTradeBar = barIndex;
    return buys;
  },
});
