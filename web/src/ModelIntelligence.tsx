import { useEffect, useState } from 'react'
import { api, type ModelCard, type RecallBin } from './api'
import { GroupedBars, LineChart } from './charts'
import { CLASS_STYLE, FOG_LEVELS } from './classes'

// Fixed per model, never by rank (dark categorical slots 1-3, validated against --panel)
const MODEL_COLOUR: Record<string, string> = {
  'Stock COCO': '#3987e5',
  'Run 1, resized': '#d95926',
  'Run 2, tiled': '#199e70',
}
const pct = (x: number, digits = 0) => `${(100 * x).toFixed(digits)}%`

export default function ModelIntelligence() {
  const [card, setCard] = useState<ModelCard | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.card().then(setCard, (e) => setError((e as Error).message))
  }, [])

  if (error) return <div className="error">{error}</div>
  if (!card) return <p className="muted">Loading…</p>

  const rows = card.results.rows
  const ours = rows[rows.length - 1]
  const stock = rows[0]

  return (
    <div className="intel">
      <section className="panel">
        <h2>On flights it never saw</h2>
        <div className="stats">
          <Stat value={pct(ours.swimmer_recall)} label="of swimmers found" sub={`stock model: ${pct(stock.swimmer_recall)}`} />
          <Stat value={ours.ap50.toFixed(1)} label="AP50, swimmer + boat" sub={`stock model: ${stock.ap50.toFixed(1)}`} />
          <Stat
            value={(ours.false_swimmer_alerts_per_100 / 100).toFixed(1)}
            label="false swimmer alerts per frame"
            sub="what the operator dismisses"
          />
          <Stat
            value={`${(card.latency.server_p50_ms / 1000).toFixed(1)} s`}
            label="per 4K frame on the server"
            sub={`p95 ${(card.latency.server_p95_ms / 1000).toFixed(1)} s, CPU only`}
          />
        </div>
        <p className="muted small">
          {card.results.split}. Threshold {ours.threshold.toFixed(2)}, chosen on dev before this test set was scored. A
          hit is a box overlapping the label by IoU ≥ 0.5.
        </p>
      </section>

      <section className="panel">
        <h2>Three models, same test</h2>
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Model</th>
                <th>AP50</th>
                <th>Swimmers found</th>
                <th>False alerts / frame</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.name}>
                  <td className="nowrap">
                    <span className="swatch" style={{ background: MODEL_COLOUR[r.name] }} /> {r.name}
                  </td>
                  <td>{r.ap50.toFixed(1)}</td>
                  <td>{pct(r.swimmer_recall, 1)}</td>
                  <td>{(r.false_swimmer_alerts_per_100 / 100).toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="muted small">
          AP50 over swimmer and boat; recall and false alerts are for swimmers, each model at its own threshold (stock{' '}
          {stock.threshold.toFixed(2)}, ours {ours.threshold.toFixed(2)}). Swimmer AP50: stock {stock.swimmer_ap50.toFixed(1)},
          run 2 {ours.swimmer_ap50.toFixed(1)}.
        </p>
        <p className="muted small">
          Stock: Faster R-CNN R50-FPN with COCO weights ("person" mapped to swimmer). Run 1: fine-tuned on whole frames
          resized to 800 px. Run 2: fine-tuned on 1024 px tiles at full resolution, so a 30 px swimmer stays 30 px.
        </p>
      </section>

      <ThresholdSection card={card} />
      <BeyondIoU card={card} />
      <Failures card={card} />
      <FogSection card={card} />
      <ModelDetails card={card} />
    </div>
  )
}

function Stat({ value, label, sub }: { value: string; label: string; sub: string }) {
  return (
    <div className="stat">
      <div className="stat-value">{value}</div>
      <div>{label}</div>
      <div className="muted small">{sub}</div>
    </div>
  )
}

function ThresholdSection({ card }: { card: ModelCard }) {
  const s = card.dev_sweep
  const xTicks = [0.1, 0.3, 0.5, 0.7, 0.9]
  const marker = { x: s.operating_threshold, label: `chosen ${s.operating_threshold.toFixed(2)}` }
  const one = (name: string, key: 'recall' | 'false_alerts_per_100', scale = 1) => [
    { name, colour: MODEL_COLOUR['Run 2, tiled'], points: s.points.map((p) => ({ x: p.threshold, y: p[key] * scale })) },
  ]
  return (
    <section className="panel">
      <h2>Choosing the alert threshold</h2>
      <p className="muted small">
        Measured on held-out dev flights. Lower thresholds find more swimmers and raise more false alerts. The threshold
        maximises F2 (recall weighted twice precision), because a missed swimmer costs more than an alert the operator
        dismisses. These are the numbers the Mission Control slider shows.
      </p>
      <div className="two-up">
        <div>
          <h3>Swimmers found</h3>
          <LineChart
            series={one('Swimmers found', 'recall')}
            xTicks={xTicks}
            yMax={1}
            yTicks={[0, 0.25, 0.5, 0.75, 1]}
            xFormat={(x) => x.toFixed(2)}
            yFormat={(y) => pct(y)}
            xLabel="alert threshold"
            yLabel="recall"
            marker={marker}
          />
        </div>
        <div>
          <h3>False swimmer alerts per frame</h3>
          <LineChart
            series={one('False alerts per frame', 'false_alerts_per_100', 0.01)}
            xTicks={xTicks}
            yMax={12}
            yTicks={[0, 3, 6, 9, 12]}
            xFormat={(x) => x.toFixed(2)}
            yFormat={(y) => y.toFixed(1)}
            xLabel="alert threshold"
            yLabel="per frame"
            marker={marker}
          />
        </div>
      </div>
      <h3>Recall by class at {s.operating_threshold.toFixed(2)}</h3>
      <div className="table-wrap">
        <table className="table">
          <tbody>
            {Object.entries(s.recall_by_class).map(([name, r]) => (
              <tr key={name}>
                <td>{CLASS_STYLE[name]?.label ?? name}</td>
                <td>{pct(r, 1)}</td>
                <td className="muted small">
                  {r === 0 && 'Never detected at this threshold: a rare class (under 100 boxes in dev and in locked). A known gap.'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}

function BeyondIoU({ card }: { card: ModelCard }) {
  const runs = Object.entries(card.beyond_iou.runs)
  const ious = [0.1, 0.2, 0.3, 0.4, 0.5]
  const budgets = ['50', '100', '150']
  return (
    <section className="panel">
      <h2>Is IoU 0.5 too strict for 30 px swimmers?</h2>
      <p className="muted small">
        The standard rule counts a box on the right swimmer as a miss <em>and</em> a false alert when its edges differ
        from the label by a few pixels. Below, the same detections under looser rules. Post hoc: {card.beyond_iou.note}.
        The reported numbers stay at IoU 0.5.
      </p>
      <div className="two-up">
        <div>
          <h3>Swimmers found, by how much overlap counts as a hit</h3>
          <LineChart
            series={runs.map(([name, r]) => ({
              name,
              colour: MODEL_COLOUR[name],
              points: ious.map((iou) => ({ x: iou, y: r.iou_curve[String(iou)].all_frames.recall })),
            }))}
            xTicks={ious}
            yMax={1}
            yTicks={[0, 0.25, 0.5, 0.75, 1]}
            xFormat={(x) => `IoU ${x.toFixed(1)}`}
            yFormat={(y) => pct(y)}
            xLabel="minimum IoU for a hit"
            yLabel="recall"
          />
        </div>
        <div>
          <h3>Swimmers found at the same false-alert budget</h3>
          <GroupedBars
            groups={budgets.map((b) => `${Number(b) / 100} / frame`)}
            series={runs.map(([name, r]) => ({
              name,
              colour: MODEL_COLOUR[name],
              values: budgets.map((b) => r.equal_false_alerts[b]?.recall ?? null),
            }))}
            yMax={1}
            yTicks={[0, 0.25, 0.5, 0.75, 1]}
            yFormat={(y) => pct(y)}
            xLabel="false swimmer alerts allowed"
            yLabel="recall"
          />
        </div>
      </div>
      <p className="muted small">
        Comparing models at their own thresholds isn't like-for-like; the bars set each model's threshold so all three
        raise the same number of false alerts. Run 2 finds the most swimmers at every budget.
      </p>
    </section>
  )
}

function BinTable({ title, bins, note }: { title: string; bins: Record<string, RecallBin>; note?: string }) {
  return (
    <div>
      <h3>{title}</h3>
      <table className="table">
        <tbody>
          {Object.entries(bins).map(([label, b]) => (
            <tr key={label}>
              <td>{label}</td>
              <td>{pct(b.recall)}</td>
              <td className="muted small">{b.swimmers.toLocaleString()} swimmers</td>
            </tr>
          ))}
        </tbody>
      </table>
      {note && <p className="muted small">{note}</p>}
    </div>
  )
}

function Failures({ card }: { card: ModelCard }) {
  const e = card.errors
  return (
    <section className="panel">
      <h2>Where it fails</h2>
      <p className="muted small">
        Of {e.swimmers.toLocaleString()} swimmers in the test set, {e.misses.toLocaleString()} were missed and{' '}
        {e.false_alerts.toLocaleString()} false swimmer alerts were raised. A sample of 25 of each, sorted by hand:
      </p>
      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr>
              <th>What went wrong</th>
              <th>Misses</th>
              <th>False alerts</th>
            </tr>
          </thead>
          <tbody>
            {e.sample.categories.map((c) => (
              <tr key={c.name}>
                <td>{c.name}</td>
                <td>{c.misses}</td>
                <td>{c.false_alerts}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted small">
        {e.sample.note}. Most errors are box-edge disagreements on swimmers the model did find. The dataset itself has{' '}
        {e.shifted_frames.count} test frames ({e.shifted_frames.swimmer_labels} swimmer labels) where every label is
        shifted off its person; they stay in the score (without them: {pct(e.shifted_frames.recall_without, 1)}).
      </p>
      <div className="gallery">
        {card.gallery.map((g) => (
          <figure key={g.src}>
            <img src={g.src} alt={g.caption} loading="lazy" />
            <figcaption className="small">{g.caption}</figcaption>
          </figure>
        ))}
      </div>
      <p className="muted small">Green: label. Red: model. Yellow: the error shown.</p>
      <div className="two-up">
        <BinTable title="Swimmers found, by size" bins={e.recall_by_size} />
        <BinTable
          title="Swimmers found, by altitude"
          bins={e.recall_by_altitude}
          note="The ≥ 50 m band is a single video with an oblique camera: one data point, not a trend."
        />
      </div>
    </section>
  )
}

// Metrics, not models, so they take categorical slots 4, 5 and 7 (validated on --panel), never the model colours
const FOG_SERIES = [
  { name: 'Swimmers found', colour: '#c98500', value: (l: ModelCard['fog']['levels'][number]) => l.swimmer_recall },
  { name: 'Swimmer AP50', colour: '#d55181', value: (l: ModelCard['fog']['levels'][number]) => l.swimmer_ap50 / 100 },
  { name: 'Boat AP50', colour: '#8b7cf0', value: (l: ModelCard['fog']['levels'][number]) => l.boat_ap50 / 100 },
]
const signed = (x: number, digits = 1) => `${x > 0 ? '+' : x < 0 ? '−' : '±'}${Math.abs(x).toFixed(digits)}`

function FogSection({ card }: { card: ModelCard }) {
  const fog = card.fog
  return (
    <section className="panel">
      <h2>Simulated fog</h2>
      <p className="muted small">
        The same test frames with synthetic fog at three strengths: each pixel is blended toward grey, keeping a share t
        of the scene (I = J·t + A·(1 − t)). Fog washes out contrast, so small dark swimmers fade before large white
        boats. This ranks sensitivity to poor visibility; it doesn't predict performance in real fog, which would need
        labelled footage from real fog.
      </p>
      <LineChart
        series={FOG_SERIES.map((m) => ({
          name: m.name,
          colour: m.colour,
          points: fog.levels.map((l) => ({ x: l.level, y: m.value(l) })),
        }))}
        xTicks={[0, 1, 2, 3]}
        yMax={1}
        yTicks={[0, 0.25, 0.5, 0.75, 1]}
        xFormat={(x) => FOG_LEVELS[x].label}
        yFormat={(y) => pct(y)}
        xLabel="fog level (t = 1, 0.8, 0.6, 0.4)"
        yLabel="score"
      />
      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr>
              <th>Fog</th>
              <th>Swimmers found</th>
              <th>Swimmer AP50</th>
              <th>Boat AP50</th>
              <th>False alerts / frame</th>
            </tr>
          </thead>
          <tbody>
            {fog.levels.map((l) => (
              <tr key={l.level}>
                <td className="nowrap">{FOG_LEVELS[l.level].label}</td>
                <td>
                  {pct(l.swimmer_recall, 1)}{' '}
                  {l.level > 0 && <span className="muted">{signed(100 * l.drop.swimmer_recall)}</span>}
                </td>
                <td>
                  {l.swimmer_ap50.toFixed(1)} {l.level > 0 && <span className="muted">{signed(l.drop.swimmer_ap50)}</span>}
                </td>
                <td>
                  {l.boat_ap50.toFixed(1)} {l.level > 0 && <span className="muted">{signed(l.drop.boat_ap50)}</span>}
                </td>
                <td>{(l.false_swimmer_alerts_per_100 / 100).toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted small">
        Changes are against clear weather, in points. False alerts fall too: fog lowers the model's confidence in
        everything, fake swimmers included. Try it on a real frame with "Simulate fog" in Mission Control's live check.
      </p>
      {fog.examples.map((ex, i) => (
        <div key={i}>
          <h3>
            Example {i + 1}: {ex.swimmers} swimmers in view
          </h3>
          <div className="fog-figs">
            {FOG_LEVELS.map((f) => (
              <figure key={f.level}>
                <img src={ex.images[String(f.level)]} alt={`${f.label} fog`} loading="lazy" />
                <figcaption className="small">
                  {f.label}: {ex.found[String(f.level)]} of {ex.swimmers} boxed
                </figcaption>
              </figure>
            ))}
          </div>
        </div>
      ))}
      <p className="muted small">
        Boxes: the model at {fog.threshold.toFixed(2)} (red swimmer, blue boat). "Boxed" means a box is on the swimmer
        (IoU ≥ 0.3), so the examples show fog hiding swimmers rather than boxes drifting.
      </p>
    </section>
  )
}

function ModelDetails({ card }: { card: ModelCard }) {
  const m = card.model
  const tile = card.latency.per_tile_cpu_ms
  return (
    <section className="panel">
      <h2>The served model</h2>
      <dl className="facts">
        <dt>Version</dt>
        <dd>
          {m.model_version} <span className="muted">sha256 {m.sha256.slice(0, 12)}</span>
        </dd>
        <dt>Trained from</dt>
        <dd>
          {m.training.run_id}, {m.training.weights.split('/').pop()}{' '}
          {m.training.weights_sha256 && <span className="muted">sha256 {m.training.weights_sha256.slice(0, 12)}</span>}
        </dd>
        <dt>Data</dt>
        <dd>{m.training.dataset}, split by whole flight so test flights are never seen in training</dd>
        <dt>Runs as</dt>
        <dd>
          ONNX (opset {m.opset}) on ONNX Runtime, CPU, no PyTorch in the server.{' '}
          {m.tiling && `${m.tiling.tile} px tiles with ${m.tiling.overlap * 100}% overlap, merged back to the frame.`}
        </dd>
        <dt>Export check</dt>
        <dd>
          {card.parity.matched}/{card.parity.detections_compared} detections match PyTorch, max box difference{' '}
          {card.parity.max_box_diff_px.toFixed(4)} px
        </dd>
        <dt>Speed</dt>
        <dd>
          {(card.latency.server_p50_ms / 1000).toFixed(1)} s per 4K frame on {card.latency.host}. The worker peaks at{' '}
          {card.latency.worker_peak_memory_mb} MB of RAM.
          {tile && ` Per tile on a laptop CPU: ONNX Runtime ${(tile.onnxruntime / 1000).toFixed(1)} s vs PyTorch ${(tile.pytorch / 1000).toFixed(1)} s.`}
        </dd>
      </dl>
    </section>
  )
}
