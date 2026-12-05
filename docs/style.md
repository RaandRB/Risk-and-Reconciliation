# The RandR page style: "quiet map"

Every RandR dashboard uses this look. It is a neat, ordinary-looking page and does not try to be clever. The page answers
its question on the first screen, and the colour means one thing: how unusual a number is. The CSS is
`src/randr/dashboard/css/randr.css`, read through `randr.dashboard.style.css("randr")`. A page inlines that sheet plus
its own small page sheet. The market data monitor (`src/randr/dashboard/market_data/`) is the reference page.

## Tokens

All colours are `light-dark()` pairs in `:root`. Never write a hex value in a page sheet.

| token | use |
|---|---|
| `--page`, `--surface`, `--calm` | warm off-white page, the panels on it, an untinted cell (dark: slate) |
| `--ink`, `--ink-2`, `--ink-3` | text, captions and labels, axis and faint text |
| `--rule`, `--rule-2` | hairlines; control borders |
| `--accent`, `--focus` | links, the selected tab, the focus ring (one blue) |
| `--d1..--d3`, `--u1..--u3` | σ tints: d is a fall (blue) and u a rise (orange), in steps at 1σ, 2σ and 3σ |
| `--fall`, `--rise` | the same two hues at full strength, for marks |
| `--s1..--s5` | categorical series colours for charts, used in this order |
| `--good`, `--warn`, `--crit` | status only (a feed on time, late, missing), never data |

Blue and orange stay safe for colour-blind readers. Only status uses red or green.

## Type

- The font is `system-ui` at 14px/1.45. There are no web fonts, so the page works offline.
- Numbers use tabular figures (`.num`, `td.n`, cell values). Code and ids use `--mono`.
- Sizes: the verdict is 22px/600, a stat value 22px/600, a section head 15px/600, a desk head 12px uppercase,
  and a caption 12.5px in `--ink-2`.

## Layout order (top to bottom)

1. **Header** `.top`: the brand, `RandR / Page name`, then the as-of line (data date, build time, data age), with the
   theme toggle on the right.
2. **Verdict** `.verdict h1`: one sentence that answers the page's question with the key number, for example
   "Data for Fri 27 Nov is complete and usable. S&P 500 fell 3.32% (−2.5σ)".
3. **Stats row** `.stats > .stat`: three to five numbers, each with a label and a small qualifier. A flag count lists
   its notes.
4. **The σ grid** `.map`: the main figure (see Components).
5. **Panels**: the supporting evidence, two side by side at most (`.panel`, `h2` + `.cap`).
6. **Tabs** `.tabs` and `.tabpanel`: the detail by desk or by book, with charts and tables. A `.seg` switches the range.
7. **Footer**: the sources, the method in one line, and a link to the write-up.

The content width is `.wrap` (1360px max, 28px gutter; 14px below 640px). The grid has four columns, two below
1100px and one below 640px.

## Components

- **Cell** `.cell`: a button with the name, the move with its unit, and the move in σ. Its background is the tint
  class (`d1..d3`, `u1..u3`, or none within ±1σ). Clicking it opens the history dialog.
- **Desk** `.desk` with `h3` (a name, and the unit on the right) holds `.cells`. `.sub` heads a group
  inside a desk, such as an issuer.
- **Flag** `.flag`: an outlined chip with a 3px left rule on the cell, used for a data problem ("stale",
  "1 day behind"). **Tag** `.tag`: a quiet chip for context ("2-day" across a market holiday).
  A data problem is always a flag and never a tint.
- **Legend** `.legend`: the six tint swatches, "steps at 1σ, 2σ, 3σ", and the flag and tag chips.
- **Dialog** `dialog`: a title and sub-line, `.facts` (three to five numbers), a chart, a caption, and a table.
  Esc and the close button dismiss it.
- **Tables** go in `.tbl-wrap`, which scrolls sideways inside itself on a phone; the page itself never scrolls
  sideways. Numbers align right (`td.n`).
- **Focus**: every control is a real `button` and shows `:focus-visible` with a 2px `--focus` ring.

## Charts

- Charts are inline SVG drawn by the page's own JS. Do not use Plotly or other chart libraries.
- Axis text is `--ink-3` at 11px, and axis lines are `--rule-2`. Data lines are 2px, or 1.5px when thin or many.
- Series take `--s1`, `--s2` and so on in order. A legend is needed only for two or more series.
- A hover tooltip `.tip` shows the date and the values. The range control (`.seg`: 1M, 3M, 1Y, All) applies to
  the whole tab.
- A level against its own past is drawn as a band from p5 to p95 (`--band`) with a dot for today. Plain bars count
  things, such as issues by kind.

## Theme mechanism

- The page is light by default. Dark comes only from the toggle and never follows the OS.
- `<meta name="color-scheme" content="light">` is in the head. A one-line head script sets it from
  `localStorage["color-scheme"]` before the first paint, so the page does not flash.
- The toggle `#theme` stores "dark", or removes the key for light.
- `randr.css` switches `color-scheme` with `:root:has(meta[content=dark])`. Then every `light-dark()` token
  follows, and no other rule needs a dark variant.

## Prose budget

- The verdict is one sentence, two at most. A caption is one or two sentences.
- No paragraphs on the dashboard. Method, equations and references go on the write-up page, which the footer and each
  panel link to.
- Say the number and its unit: "−3.0 bp", "fell 3.32%", "−2.5σ".

## σ, defined once

- A move is a percent change for equities and FX, a bp change for rates, slopes and spreads, and a point change for vol and
  bond prices.
- σ is the RMS of the 250 daily moves before today. Today is excluded, so a shock does not dampen itself.
- A move across a market holiday carries the "2-day" tag. A level (an FX cross gap) gets a p5 to p95 band rather than a σ.

## Mapping a risk page onto it

- The verdict answers "what drives today's P&L or VaR". The stats row has VaR, ES, the day's P&L, and the backtest
  breaches.
- The grid's cells are risk factors, grouped by desk, or positions, grouped by book (`--cols` sets the column count).
- Each cell shows the factor's move in σ, or the position's P&L. Tint it by σ for market moves, or by the cell's share of
  total VaR for contributions, with the same six steps: blue reduces risk or loses, orange adds risk or gains.
  State the scale in the legend.
- Flags mark data problems behind a number, such as a factor proxied or a price stale. The dialog shows the factor's
  history or the position's P&L vector. The tabs hold the detail by book, with scenario P&L histograms as plain bars.
