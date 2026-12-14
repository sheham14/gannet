// Draws a live run's real pipeline events (gannet/tiling.py): the tile grid, each tile's raw boxes as it finishes,
// the merge across tiles, then the alert threshold. Teaching view for what tiled inference does to a 4K frame.
import { useEffect, useState } from 'react'
import { api, type CompactBox, type Frame, type ProgressEvent } from './api'
import { CLASS_NAMES, CLASS_STYLE } from './classes'

type TilesEvent = Extract<ProgressEvent, { stage: 'tiles' }>
type TileEvent = Extract<ProgressEvent, { stage: 'tile' }>
type MergedEvent = Extract<ProgressEvent, { stage: 'merged' }>

const MERGE_COLOUR = '#ffffff' // tile boxes that are one object seen by several tiles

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
  const [view, setView] = useState<'before' | 'after'>('before')
  const tiles = progress.find((e): e is TilesEvent => e.stage === 'tiles')
  const done = progress.filter((e): e is TileEvent => e.stage === 'tile')
  const merged = progress.find((e): e is MergedEvent => e.stage === 'merged')

  // When the merge arrives, show the tile boxes for a moment, then play the merge once
  const mergedReady = merged !== undefined
  useEffect(() => {
    if (!mergedReady) return
    const timer = window.setTimeout(() => setView('after'), 1200)
    return () => window.clearTimeout(timer)
  }, [mergedReady])

  if (!tiles) return null

  const [w, h] = tiles.frame
  const doneIdx = new Set(done.map((e) => e.idx))
  const runningIdx = merged ? null : done.length
  const after = merged !== undefined && view === 'after'
  const alerts = merged ? merged.boxes.filter((b) => b[4] >= threshold).length : 0
  const last = done[done.length - 1]
  const pad = Math.max(6, w / 400) // halo so small boxes show on a phone
  const font = Math.round(tiles.tile / 9)
  const rect = (b: CompactBox) => ({ x: b[0] - pad, y: b[1] - pad, w: b[2] - b[0] + 2 * pad, h: b[3] - b[1] + 2 * pad })

  // Each tile box, and the merged box it became (from the server's merge, not a guess)
  const group = new Map<string, number>()
  merged?.members.forEach((members, g) => members.forEach(([tile, k]) => group.set(`${tile}-${k}`, g)))
  const raw = done.flatMap((e) => e.boxes.map((b, k) => ({ key: `${e.idx}-${k}`, b, g: group.get(`${e.idx}-${k}`) })))
  const size = (g: number | undefined) => (g === undefined || !merged ? 1 : merged.members[g].length)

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
              <text x={x + font * 0.4} y={y + font * 1.1} className="tile-num" fontSize={font}>
                {i + 1}
              </text>
            </g>
          ))}
          {raw.map(({ key, b, g }) => {
            const from = rect(b)
            const target = after && g !== undefined ? rect(merged.boxes[g]) : from
            const faint = after && g !== undefined && merged.boxes[g][4] < threshold
            return (
              <rect
                key={key}
                className="tilebox"
                x={from.x}
                y={from.y}
                width={from.w}
                height={from.h}
                stroke={size(g) > 1 ? MERGE_COLOUR : (CLASS_STYLE[CLASS_NAMES[b[5]]]?.colour ?? '#fff')}
                strokeWidth={faint ? 1.5 : 2.5}
                strokeDasharray={faint ? '4 3' : undefined}
                opacity={faint ? 0.6 : 1}
                vectorEffect="non-scaling-stroke"
                style={{
                  // slide and resize onto the merged box (transform-origin is the box's top-left corner)
                  transform: `translate(${target.x - from.x}px, ${target.y - from.y}px) scale(${target.w / from.w}, ${target.h / from.h})`,
                }}
              />
            )
          })}
          {/* before the merge, each white box names the tile that reported it: "t6" and "t7" on one boat */}
          {merged?.members.map((members, g) =>
            members.length > 1
              ? members.map(([tile], j) => (
                  <text
                    key={`${g}-${j}`}
                    x={merged.boxes[g][2] + pad * 2}
                    y={merged.boxes[g][1] + j * font * 0.85}
                    className={`tilelabel ${after ? '' : 'shown'}`}
                    fontSize={font * 0.75}
                  >
                    t{tile + 1}
                  </text>
                ))
              : null,
          )}
          {merged?.boxes.map((b, g) =>
            size(g) > 1 ? (
              <text key={g} x={b[2] + pad * 2} y={b[1]} className={`absorbed ${after ? 'shown' : ''}`} fontSize={font * 0.8}>
                ×{size(g)}
              </text>
            ) : null,
          )}
        </svg>
      </div>

      {merged && (
        <>
          <div className="seg">
            <button className={view === 'before' ? 'on' : ''} onClick={() => setView('before')}>
              Before merge ({merged.before})
            </button>
            <button className={view === 'after' ? 'on' : ''} onClick={() => setView('after')}>
              After merge ({merged.after})
            </button>
          </div>
          <p className="small muted legend-note">
            <span className="swatch" style={{ background: MERGE_COLOUR }} /> White: the same object reported by more
            than one tile (t6, t7 = tile numbers); the merge fuses them into one box (×n). Coloured: one tile only, kept
            as it is.
          </p>
        </>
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
