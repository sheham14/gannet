import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  api,
  type Detection,
  type Frame,
  type Mission,
  type ModelCard,
  type ModelInfo,
  type ProgressEvent,
  type ReviewAction,
  type SweepPoint,
} from './api'
import { CLASS_STYLE, FOG_LEVELS, PRIORITY_LABEL, PRIORITY_RANK } from './classes'
import Pipeline from './Pipeline'

const POLL_MS = 1500
const LIVE_POLL_MS = 700 // a live run reports each tile; poll fast enough to watch them land

export default function MissionControl({ missionId }: { missionId: string | null }) {
  const [mission, setMission] = useState<Mission | null>(null)
  const [frames, setFrames] = useState<Frame[]>([])
  const [selected, setSelected] = useState<number | null>(null) // null = follow the latest processed frame
  const [focus, setFocus] = useState<number | null>(null) // highlighted detection id
  const [model, setModel] = useState<ModelInfo | null>(null)
  const [card, setCard] = useState<ModelCard | null>(null)
  const [threshold, setThreshold] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [starting, setStarting] = useState(false)

  useEffect(() => {
    api
      .model()
      .then((m) => {
        setModel(m)
        setThreshold((t) => t ?? m.operating_threshold ?? 0.5)
      })
      .catch((e) => setError((e as Error).message))
    api.card().then(setCard, () => setCard(null)) // optional: the stock model has no card
  }, [])

  const refresh = useCallback(async (id: string) => {
    try {
      const [m, f] = await Promise.all([api.mission(id), api.frames(id)])
      setMission(m)
      setFrames(f)
      setError(null)
      return m
    } catch (e) {
      setError((e as Error).message)
      return null
    }
  }, [])

  // Poll while the mission is pending or running (App remounts this view for each mission id)
  useEffect(() => {
    if (!missionId) return
    let stop = false
    let timer: number
    const tick = async () => {
      const m = await refresh(missionId)
      if (!stop && (!m || m.status === 'pending' || m.status === 'running')) timer = window.setTimeout(tick, POLL_MS)
    }
    tick()
    return () => {
      stop = true
      window.clearTimeout(timer)
    }
  }, [missionId, refresh])

  const start = async () => {
    setStarting(true)
    try {
      const m = await api.createMission({ mode: 'replay' })
      window.location.hash = `#/control?mission=${m.id}`
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setStarting(false)
    }
  }

  const review = async (det: Detection, action: ReviewAction) => {
    try {
      const updated = await api.review(det.id, action)
      setFrames((fs) =>
        fs.map((f) => ({ ...f, detections: f.detections.map((d) => (d.id === updated.id ? updated : d)) })),
      )
    } catch (e) {
      setError((e as Error).message)
    }
  }

  const t = threshold ?? 0.5
  const processed = frames.filter((f) => f.processed)
  const current =
    selected !== null ? frames.find((f) => f.idx === selected) : (processed[processed.length - 1] ?? frames[0])
  const alerts = useMemo(
    () =>
      (current?.detections ?? [])
        .filter((d) => d.score >= t)
        .sort(
          (a, b) =>
            PRIORITY_RANK[CLASS_STYLE[a.class_name]?.priority ?? 'info'] -
              PRIORITY_RANK[CLASS_STYLE[b.class_name]?.priority ?? 'info'] || b.score - a.score,
        ),
    [current, t],
  )
  const counts = useMemo(() => {
    const all = processed.flatMap((f) => f.detections.filter((d) => d.score >= t))
    return {
      total: all.length,
      pending: all.filter((d) => d.review_status === 'pending').length,
      confirmed: all.filter((d) => d.review_status === 'confirmed').length,
      dismissed: all.filter((d) => d.review_status === 'dismissed').length,
    }
  }, [processed, t])

  return (
    <>
      {error && <div className="error">{error}</div>}

      <div className="toolbar">
        <button className="primary" onClick={start} disabled={starting}>
          {starting ? 'Starting…' : mission ? 'New mission' : 'Start mission'}
        </button>
        {model && <span className="muted small">Model {model.model_version}</span>}
      </div>

      {!missionId && (
        <section className="empty">
          <h1>Find people in the water from the air</h1>
          <p>
            Start a mission to replay a drone flight through the detector. Alerts appear frame by frame; swimmers come
            first. Each alert has a zoomed crop so you can confirm or dismiss it, and every decision is logged.
          </p>
        </section>
      )}

      {mission && (
        <>
          <MissionBar mission={mission} card={card} counts={counts} />
          <section className="viewer">
            {current ? (
              <FrameView frame={current} detections={alerts} focus={focus} onFocus={setFocus} />
            ) : (
              <div className="placeholder">Waiting for the first frame…</div>
            )}
          </section>

          <section className="controls">
            <ThresholdSlider value={t} onChange={setThreshold} sweep={card?.dev_sweep.points ?? null} />
            <div className="scrubber">
              {frames.map((f) => (
                <button
                  key={f.id}
                  className={`frame-dot ${f.processed ? 'done' : ''} ${current?.id === f.id ? 'active' : ''}`}
                  onClick={() => setSelected(f.idx)}
                  disabled={!f.processed}
                  aria-label={`Frame ${f.idx + 1}`}
                >
                  {f.idx + 1}
                </button>
              ))}
              {selected !== null && mission.status === 'running' && (
                <button className="link" onClick={() => setSelected(null)}>
                  Follow live
                </button>
              )}
            </div>
          </section>

          {current?.processed && (
            <AlertQueue frame={current} alerts={alerts} focus={focus} onFocus={setFocus} onReview={review} />
          )}
          {current?.processed && mission.mode === 'replay' && (
            <LiveCheck
              key={current.id}
              mission={mission}
              frame={current}
              threshold={t}
              tiling={card?.model.tiling ?? null}
            />
          )}
        </>
      )}
    </>
  )
}

function MissionBar({
  mission,
  card,
  counts,
}: {
  mission: Mission
  card: ModelCard | null
  counts: { total: number; pending: number; confirmed: number; dismissed: number }
}) {
  const pct = mission.frames_total ? Math.round((100 * mission.frames_done) / mission.frames_total) : 0
  const measured = card ? `${(card.latency.server_p50_ms / 1000).toFixed(1)} s` : null
  const source =
    mission.mode === 'live'
      ? 'Live inference on the server CPU'
      : mission.from_cache
        ? `Replayed from precomputed results${measured ? ` · the server takes ${measured} per 4K frame` : ''}`
        : mission.from_cache === false
          ? mission.status === 'completed'
            ? 'First run with this model: inferred live and cached for replays'
            : 'First run with this model: inferring live and caching for replays'
          : 'Replay'
  return (
    <section className="mission">
      <div className="mission-row">
        <span className={`status ${mission.status}`}>{mission.status}</span>
        <span>
          {mission.frames_done}/{mission.frames_total} frames
        </span>
        <span>
          {counts.total} alerts · {counts.pending} to review · {counts.confirmed} confirmed · {counts.dismissed}{' '}
          dismissed
        </span>
      </div>
      <div className="bar">
        <div style={{ width: `${pct}%` }} />
      </div>
      <div className="muted small">{source}</div>
      {mission.error && <div className="error">{mission.error}</div>}
    </section>
  )
}

function ThresholdSlider({
  value,
  onChange,
  sweep,
}: {
  value: number
  onChange: (v: number) => void
  sweep: SweepPoint[] | null
}) {
  const point = sweep?.find((p) => Math.abs(p.threshold - value) < 0.001)
  return (
    <label className="slider">
      <span>
        Alert when confidence ≥ <strong>{value.toFixed(2)}</strong>
      </span>
      <input
        type="range"
        min={0.05}
        max={0.9}
        step={0.05}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      {point && (
        <span className="measured">
          Measured on held-out dev flights at {value.toFixed(2)}: finds <strong>{pct(point.recall)}</strong> of
          swimmers · <strong>{(point.false_alerts_per_100 / 100).toFixed(1)}</strong> false swimmer alerts per frame ·{' '}
          {pct(point.precision)} of swimmer alerts are real
        </span>
      )}
    </label>
  )
}

function FrameView({
  frame,
  detections,
  focus,
  onFocus,
}: {
  frame: Frame
  detections: Detection[]
  focus: number | null
  onFocus: (id: number) => void
}) {
  return (
    <div className="frame" style={{ aspectRatio: `${frame.width} / ${frame.height}` }}>
      <img src={api.frameImage(frame.id)} alt={`Frame ${frame.idx + 1}`} />
      <svg viewBox={`0 0 ${frame.width} ${frame.height}`} preserveAspectRatio="none">
        {detections.map((d) => {
          const [x1, y1, x2, y2] = d.box_xyxy
          const style = CLASS_STYLE[d.class_name]
          const focused = d.id === focus
          const pad = Math.max(6, frame.width / 400) // tiny boxes get a halo so they're visible on a phone
          return (
            <rect
              key={d.id}
              x={x1 - pad}
              y={y1 - pad}
              width={x2 - x1 + 2 * pad}
              height={y2 - y1 + 2 * pad}
              fill="transparent"
              stroke={focused ? '#fff' : (style?.colour ?? '#fff')}
              strokeWidth={focused ? 4 : 2.5}
              strokeDasharray={d.review_status === 'dismissed' ? '6 4' : undefined}
              vectorEffect="non-scaling-stroke"
              onClick={() => onFocus(d.id)}
            />
          )
        })}
      </svg>
    </div>
  )
}

function AlertQueue({
  frame,
  alerts,
  focus,
  onFocus,
  onReview,
}: {
  frame: Frame
  alerts: Detection[]
  focus: number | null
  onFocus: (id: number) => void
  onReview: (d: Detection, action: ReviewAction) => void
}) {
  return (
    <section className="detections">
      <div className="detections-head">
        <h2>Alerts in frame {frame.idx + 1}</h2>
        <span className="muted small">
          {alerts.length} at this threshold · {frame.detections.length - alerts.length} below it hidden
          {frame.inference_ms !== null && ` · inference ${(frame.inference_ms / 1000).toFixed(1)} s`}
        </span>
      </div>
      <ul className="alerts">
        {alerts.map((d) => {
          const style = CLASS_STYLE[d.class_name]
          const priority = style?.priority ?? 'info'
          return (
            <li
              key={d.id}
              className={`alert prio-${priority} ${d.id === focus ? 'focused' : ''} ${d.review_status}`}
              onClick={() => onFocus(d.id)}
            >
              <img className="crop" src={api.crop(d.id)} alt={`${style?.label ?? d.class_name} crop`} loading="lazy" />
              <div className="alert-body">
                <div className="alert-title">
                  <span className="swatch" style={{ background: style?.colour }} />
                  <span className="name">{style?.label ?? d.class_name}</span>
                  <span className={`chip ${priority}`}>{PRIORITY_LABEL[priority]}</span>
                </div>
                <div className="muted small">confidence {d.score.toFixed(2)}</div>
                <div className="review">
                  {d.review_status === 'pending' ? (
                    <>
                      <button className="ok" onClick={(e) => (e.stopPropagation(), onReview(d, 'confirm'))}>
                        Confirm
                      </button>
                      <button className="no" onClick={(e) => (e.stopPropagation(), onReview(d, 'dismiss'))}>
                        Dismiss
                      </button>
                    </>
                  ) : (
                    <>
                      <span className={`decided ${d.review_status}`}>
                        {d.review_status === 'confirmed' ? '✓ Confirmed' : '✕ Dismissed'}
                      </span>
                      <button className="link" onClick={(e) => (e.stopPropagation(), onReview(d, 'reset'))}>
                        Undo
                      </button>
                    </>
                  )}
                </div>
              </div>
            </li>
          )
        })}
        {alerts.length === 0 && <li className="muted">No alerts at this threshold.</li>}
      </ul>
    </section>
  )
}

// Tile starts along one axis, the same rule as gannet/tiling.py tile_origins (the last tile ends at the edge)
function tileStarts(length: number, tile: number, overlap: number): number {
  if (length <= tile) return 1
  const step = Math.floor(tile * (1 - overlap))
  const n = Math.ceil((length - tile) / step) + 1
  return new Set(Array.from({ length: n }, (_, i) => Math.min(i * step, length - tile))).size
}

// Runs the current frame through the model now (a one-frame live mission) and compares with the replay:
// proof that replayed boxes are what the model really produces, and what a frame really costs
function LiveCheck({
  mission,
  frame,
  threshold,
  tiling,
}: {
  mission: Mission
  frame: Frame
  threshold: number
  tiling: { tile: number; overlap: number } | null
}) {
  const [state, setState] = useState<'idle' | 'running' | 'done' | 'failed'>('idle')
  const [elapsed, setElapsed] = useState(0)
  const [result, setResult] = useState<Frame | null>(null)
  const [progress, setProgress] = useState<ProgressEvent[]>([])
  const [fog, setFog] = useState(0) // "Simulate fog" level for the next run
  const [ranFog, setRanFog] = useState(0) // level of the run on screen

  useEffect(() => {
    if (state !== 'running') return
    const t0 = Date.now()
    const timer = window.setInterval(() => setElapsed(Math.round((Date.now() - t0) / 1000)), 500)
    return () => window.clearInterval(timer)
  }, [state])

  const run = async () => {
    setState('running')
    setElapsed(0)
    setResult(null)
    setProgress([])
    setRanFog(fog)
    try {
      const live = await api.createMission({ mode: 'live', frame: frame.idx, sequence: mission.sequence, fog })
      for (;;) {
        await new Promise((r) => setTimeout(r, LIVE_POLL_MS))
        const m = await api.mission(live.id)
        setProgress(m.progress ?? [])
        if (m.status === 'failed') throw new Error(m.error ?? 'live mission failed')
        if (m.status === 'completed') break
      }
      setResult((await api.frames(live.id))[0])
      setState('done')
    } catch {
      setState('failed')
    }
  }

  const tiles = tiling
    ? tileStarts(frame.width, tiling.tile, tiling.overlap) * tileStarts(frame.height, tiling.tile, tiling.overlap)
    : 1
  const work = tiling
    ? `Cutting the ${frame.width} × ${frame.height} frame into ${tiles} tiles of ${tiling.tile} px and running each through the model`
    : 'Running the frame through the model'
  const above = (ds: Detection[]) => ds.filter((d) => d.score >= threshold)
  const key = (ds: Detection[]) =>
    above(ds)
      .map((d) => `${d.class_name}:${d.score.toFixed(3)}`)
      .sort()
      .join(',')
  const live = result ? above(result.detections).length : 0
  const replayed = above(frame.detections).length
  const same = result !== null && key(result.detections) === key(frame.detections)
  const seconds = (result?.inference_ms ?? 0) / 1000
  const plural = (n: number) => `${n} alert${n === 1 ? '' : 's'}`

  return (
    <section className="live">
      <div>
        <strong>Check it live.</strong>{' '}
        <span className="muted">
          The boxes above are replayed from an earlier run. Run frame {frame.idx + 1} through the model on the server
          now to check they're real and see what a frame really costs.
        </span>
      </div>
      {state === 'running' && (
        <div className="small">
          {work} on the server's CPU… <strong>{elapsed} s</strong> <span className="muted">(usually about 19 s)</span>
        </div>
      )}
      {state !== 'idle' && progress.length > 0 && (
        <Pipeline frame={frame} progress={progress} threshold={threshold} fog={ranFog} />
      )}
      {state === 'done' && result && (
        <>
          <div className={`badge ${ranFog ? 'fog' : same ? 'match' : 'differs'}`}>
            {ranFog
              ? `${FOG_LEVELS[ranFog].label} simulated fog: ${plural(live)} vs ${plural(replayed)} in clear weather`
              : same
                ? `✓ Live run matches the replay: same ${plural(live)}`
                : `⚠ Live run differs from the replay: ${plural(live)} live vs ${plural(replayed)} replayed`}
          </div>
          <div className="small muted">
            {seconds.toFixed(1)} s on the server's CPU
            {tiling && ` · ${tiles} tiles × about ${(seconds / tiles).toFixed(1)} s each`} · no GPU
          </div>
        </>
      )}
      {state === 'failed' && <div className="error">The live run failed; the queue may be busy. Try again.</div>}
      {state !== 'running' && (
        <>
          <div className="fog-pick">
            <span className="small muted">Simulate fog</span>
            <div className="seg">
              {FOG_LEVELS.map((f) => (
                <button key={f.level} className={fog === f.level ? 'on' : ''} onClick={() => setFog(f.level)}>
                  {f.label}
                </button>
              ))}
            </div>
          </div>
          <button className="secondary" onClick={run}>
            {state === 'idle' ? 'Run live on this frame' : 'Run again'}
            {fog ? ` in ${FOG_LEVELS[fog].label.toLowerCase()} fog` : ''}
          </button>
        </>
      )}
    </section>
  )
}

const pct = (x: number) => `${Math.round(100 * x)}%`
