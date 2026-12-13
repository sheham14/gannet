import { useCallback, useEffect, useMemo, useState } from 'react'
import { api, type Detection, type Frame, type Mission } from './api'
import { CLASS_STYLE } from './classes'

const POLL_MS = 1500
const DEFAULT_THRESHOLD = 0.5

function missionIdFromHash(): string | null {
  const m = window.location.hash.match(/mission=([0-9a-f-]{36})/)
  return m ? m[1] : null
}

export default function App() {
  const [missionId, setMissionId] = useState<string | null>(missionIdFromHash)
  const [mission, setMission] = useState<Mission | null>(null)
  const [frames, setFrames] = useState<Frame[]>([])
  const [selected, setSelected] = useState<number | null>(null) // null = follow the latest processed frame
  const [threshold, setThreshold] = useState(DEFAULT_THRESHOLD)
  const [error, setError] = useState<string | null>(null)
  const [starting, setStarting] = useState(false)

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

  // Poll while the mission is pending or running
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
      const m = await api.createMission()
      window.location.hash = `mission=${m.id}`
      setMission(m)
      setFrames([])
      setSelected(null)
      setMissionId(m.id)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setStarting(false)
    }
  }

  const processed = frames.filter((f) => f.processed)
  const current =
    selected !== null ? frames.find((f) => f.idx === selected) : processed[processed.length - 1] ?? frames[0]
  const visible = useMemo(
    () => (current ? current.detections.filter((d) => d.score >= threshold) : []),
    [current, threshold],
  )

  return (
    <div className="app">
      <header>
        <div className="brand">
          <span className="logo">Gannet</span>
          <span className="tag">Maritime detection · operator view</span>
        </div>
        <button className="primary" onClick={start} disabled={starting}>
          {starting ? 'Starting…' : mission ? 'New mission' : 'Start mission'}
        </button>
      </header>

      {error && <div className="error">{error}</div>}

      {!mission && !error && (
        <section className="empty">
          <h1>Find people in the water from the air</h1>
          <p>
            Start a mission to run the detector over a drone flight. Each frame is processed by the model on the
            server; detections appear as boxes you can filter by confidence.
          </p>
        </section>
      )}

      {mission && (
        <>
          <MissionBar mission={mission} />
          <section className="viewer">
            {current ? (
              <FrameView frame={current} detections={visible} />
            ) : (
              <div className="placeholder">Waiting for the first frame…</div>
            )}
          </section>

          <section className="controls">
            <label className="slider">
              <span>
                Confidence ≥ <strong>{threshold.toFixed(2)}</strong>
              </span>
              <input
                type="range"
                min={0.05}
                max={0.95}
                step={0.05}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
              />
            </label>
            <div className="scrubber">
              {frames.map((f) => (
                <button
                  key={f.id}
                  className={`frame-dot ${f.processed ? 'done' : ''} ${current?.id === f.id ? 'active' : ''}`}
                  onClick={() => setSelected(f.idx)}
                  disabled={!f.processed}
                  title={`Frame ${f.idx + 1}`}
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

          {current && <DetectionList frame={current} detections={visible} />}
        </>
      )}
    </div>
  )
}

function MissionBar({ mission }: { mission: Mission }) {
  const pct = mission.frames_total ? Math.round((100 * mission.frames_done) / mission.frames_total) : 0
  return (
    <section className="mission">
      <div className="mission-row">
        <span className={`status ${mission.status}`}>{mission.status}</span>
        <span>
          {mission.frames_done}/{mission.frames_total} frames
        </span>
        <span className="muted">model {mission.model_version}</span>
      </div>
      <div className="bar">
        <div style={{ width: `${pct}%` }} />
      </div>
      {mission.error && <div className="error">{mission.error}</div>}
    </section>
  )
}

function FrameView({ frame, detections }: { frame: Frame; detections: Detection[] }) {
  return (
    <div className="frame" style={{ aspectRatio: `${frame.width} / ${frame.height}` }}>
      <img src={api.frameImage(frame.id)} alt={`Frame ${frame.idx + 1}`} />
      <svg viewBox={`0 0 ${frame.width} ${frame.height}`} preserveAspectRatio="none">
        {detections.map((d) => {
          const [x1, y1, x2, y2] = d.box_xyxy
          const style = CLASS_STYLE[d.class_name]
          const pad = Math.max(6, frame.width / 400) // tiny boxes get a halo so they're visible on a phone
          return (
            <rect
              key={d.id}
              x={x1 - pad}
              y={y1 - pad}
              width={x2 - x1 + 2 * pad}
              height={y2 - y1 + 2 * pad}
              fill="none"
              stroke={style?.colour ?? '#fff'}
              strokeWidth={2.5}
              vectorEffect="non-scaling-stroke"
            />
          )
        })}
      </svg>
    </div>
  )
}

function DetectionList({ frame, detections }: { frame: Frame; detections: Detection[] }) {
  return (
    <section className="detections">
      <div className="detections-head">
        <h2>Frame {frame.idx + 1}</h2>
        <span className="muted">
          {detections.length} shown of {frame.detections.length}
          {frame.inference_ms !== null && ` · inference ${(frame.inference_ms / 1000).toFixed(1)} s`}
        </span>
      </div>
      <ul>
        {detections.map((d) => {
          const style = CLASS_STYLE[d.class_name]
          return (
            <li key={d.id} className={`prio-${style?.priority ?? 'info'}`}>
              <span className="swatch" style={{ background: style?.colour }} />
              <span className="name">{style?.label ?? d.class_name}</span>
              <span className="score">{d.score.toFixed(2)}</span>
            </li>
          )
        })}
        {detections.length === 0 && <li className="muted">No detections above the threshold.</li>}
      </ul>
    </section>
  )
}
