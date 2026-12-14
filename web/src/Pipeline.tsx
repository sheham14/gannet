// Draws a live run's real pipeline events (gannet/tiling.py): the tile grid, each tile's raw boxes as it finishes,
// the merge across tiles, then the alert threshold. Teaching view for what tiled inference does to a 4K frame.
import { useState } from 'react'
import { api, type CompactBox, type Frame, type ProgressEvent } from './api'
import { CLASS_NAMES, CLASS_STYLE } from './classes'

type TilesEvent = Extract<ProgressEvent, { stage: 'tiles' }>
type TileEvent = Extract<ProgressEvent, { stage: 'tile' }>
type MergedEvent = Extract<ProgressEvent, { stage: 'merged' }>

export default function Pipeline({
  frame,
  progress,
  threshold,
  fog,
}: {
  frame: Frame
  progress: ProgressEvent[]
  threshold: number
  fog: number
}) {
  const [view, setView] = useState<'before' | 'after'>('after')
  const tiles = progress.find((e): e is TilesEvent => e.stage === 'tiles')
  const done = progress.filter((e): e is TileEvent => e.stage === 'tile')
  const merged = progress.find((e): e is MergedEvent => e.stage === 'merged')
  if (!tiles) return null

  const [w, h] = tiles.frame
  const doneIdx = new Set(done.map((e) => e.idx))
  const runningIdx = merged ? null : done.length
  const raw = done.flatMap((e) => e.boxes)
  const showRaw = !merged || view === 'before'
  const alerts = merged ? merged.boxes.filter((b) => b[4] >= threshold).length : 0
  const last = done[done.length - 1]
  const pad = Math.max(6, w / 400) // halo so small boxes show on a phone
  const font = Math.round(tiles.tile / 9)
  // how many tile boxes each merged box absorbed (same class, mostly inside it): shown as "x2" after the merge
  const absorbed = (m: CompactBox) =>
    raw.filter((r) => {
      if (r[5] !== m[5]) return false
      const iw = Math.max(0, Math.min(r[2], m[2]) - Math.max(r[0], m[0]))
      const ih = Math.max(0, Math.min(r[3], m[3]) - Math.max(r[1], m[1]))
      return iw * ih > 0.5 * (r[2] - r[0]) * (r[3] - r[1])
    }).length

  const box = (b: CompactBox, i: number, faint: boolean, translucent = false) => (
    <rect
      key={i}
      x={b[0] - pad}
      y={b[1] - pad}
      width={b[2] - b[0] + 2 * pad}
      height={b[3] - b[1] + 2 * pad}
      fill="none"
      stroke={CLASS_STYLE[CLASS_NAMES[b[5]]]?.colour ?? '#fff'}
      strokeWidth={faint ? 1.5 : 2.5}
      strokeDasharray={faint ? '4 3' : undefined}
      opacity={translucent ? 0.5 : faint ? 0.6 : 1} // translucent raw boxes: duplicates stack brighter
      vectorEffect="non-scaling-stroke"
    />
  )

  return (
    <div className="pipeline">
      <div className="frame" style={{ aspectRatio: `${w} / ${h}` }}>
        <img src={api.frameImage(frame.id, fog)} alt={`Frame ${frame.idx + 1}, live run`} />
        <svg viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none">
          {tiles.tiles.map(([x, y, tw, th], i) => (
            <g key={i}>
              {/* translucent fills stack, so pixels two tiles share look darker: the overlap */}
              <rect x={x} y={y} width={tw} height={th} className={`tile ${doneIdx.has(i) ? 'done' : ''}`} />
              {i === runningIdx && <rect x={x} y={y} width={tw} height={th} className="tile running" />}
              {!merged && (
                <text x={x + font * 0.4} y={y + font * 1.1} className="tile-num" fontSize={font}>
                  {i + 1}
                </text>
              )}
            </g>
          ))}
          {showRaw
            ? raw.map((b, i) => box(b, i, false, true))
            : merged.boxes.map((b, i) => {
                const n = absorbed(b)
                return (
                  <g key={i}>
                    {box(b, i, b[4] < threshold)}
                    {n > 1 && (
                      <text x={b[2] + pad * 2} y={b[1]} className="absorbed" fontSize={font * 0.8}>
                        ×{n}
                      </text>
                    )}
                  </g>
                )
              })}
        </svg>
      </div>

      {merged && (
        <div className="seg">
          <button className={view === 'before' ? 'on' : ''} onClick={() => setView('before')}>
            Before merge ({merged.before})
          </button>
          <button className={view === 'after' ? 'on' : ''} onClick={() => setView('after')}>
            After merge ({merged.after})
          </button>
        </div>
      )}

      <ol className="steps small">
        <li className="ok">
          <strong>Tile.</strong> The {w} × {h} frame is cut into {tiles.tiles.length} tiles of {tiles.tile} px with{' '}
          {Math.round(tiles.overlap * 100)}% overlap (darker where tiles share pixels), so a 30 px swimmer stays 30 px
          instead of shrinking to 10 px in a resized frame.
        </li>
        <li className={merged ? 'ok' : 'now'}>
          <strong>Detect, tile by tile.</strong>{' '}
          {merged
            ? `All ${tiles.tiles.length} tiles done: ${merged.before} boxes in total.`
            : `Tile ${done.length + 1} of ${tiles.tiles.length} on the server CPU…`}
          {last && !merged && ` Tile ${last.idx + 1}: ${last.count} boxes in ${(last.ms / 1000).toFixed(1)} s.`} Each
          tile is resized and padded to the model's input, and its boxes are shifted back to frame pixels.
        </li>
        {merged && (
          <li className="ok">
            <strong>Merge.</strong> {merged.before} → {merged.after} boxes. An object in an overlap is seen by two
            tiles, and one cut by a tile edge comes back as a half box; both are fused into one.
          </li>
        )}
        {merged && (
          <li className="ok">
            <strong>Threshold.</strong> Everything above 0.05 is stored; at {threshold.toFixed(2)} the operator sees{' '}
            {alerts} alert{alerts === 1 ? '' : 's'} (fainter boxes are below it). Faint raw boxes under 0.25 aren't
            drawn.
          </li>
        )}
      </ol>
    </div>
  )
}
