// Small SVG charts for Model Intelligence: one y-axis each, thin marks, recessive grid, a legend for 2+ series
// plus direct labels, and a hover/touch tooltip. Series colours are validated for the dark panel (index.css).
import { useEffect, useRef, useState, type PointerEvent, type ReactNode } from 'react'

export interface Series {
  name: string
  colour: string
  points: { x: number; y: number }[]
}

const M = { top: 12, right: 16, bottom: 38, left: 46 }
const LABEL_SPACE = 100 // right margin for direct labels, only on screens wide enough to spare it

function useWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null)
  const [width, setWidth] = useState(600)
  useEffect(() => {
    if (!ref.current) return
    const ro = new ResizeObserver(([entry]) => setWidth(Math.max(280, entry.contentRect.width)))
    ro.observe(ref.current)
    return () => ro.disconnect()
  }, [])
  return [ref, width] as const
}

function Legend({ items }: { items: { name: string; colour: string }[] }) {
  if (items.length < 2) return null
  return (
    <div className="legend">
      {items.map((s) => (
        <span key={s.name}>
          <span className="swatch" style={{ background: s.colour }} />
          {s.name}
        </span>
      ))}
    </div>
  )
}

function Tooltip({ x, y, width, children }: { x: number; y: number; width: number; children: ReactNode }) {
  const left = Math.min(Math.max(x + 12, 0), width - 190)
  return (
    <div className="tooltip" style={{ left, top: Math.max(0, y - 10) }}>
      {children}
    </div>
  )
}

export function LineChart({
  series,
  xTicks,
  yMax,
  yTicks,
  xFormat,
  yFormat,
  xLabel,
  yLabel,
  marker,
  height = 220,
}: {
  series: Series[]
  xTicks: number[]
  yMax: number
  yTicks: number[]
  xFormat: (x: number) => string
  yFormat: (y: number) => string
  xLabel: string
  yLabel: string
  marker?: { x: number; label: string }
  height?: number
}) {
  const [ref, width] = useWidth<HTMLDivElement>()
  const [hover, setHover] = useState<number | null>(null) // index into xs
  const direct = series.length > 1 && series.length <= 4 && width >= 480 // the legend covers narrow screens
  const m = { ...M, right: direct ? LABEL_SPACE : M.right }
  const xs = [...new Set(series.flatMap((s) => s.points.map((p) => p.x)))].sort((a, b) => a - b)
  const [x0, x1] = [Math.min(...xTicks, ...xs), Math.max(...xTicks, ...xs)]
  const iw = width - m.left - m.right
  const ih = height - m.top - m.bottom
  const sx = (x: number) => m.left + ((x - x0) / (x1 - x0 || 1)) * iw
  const sy = (y: number) => m.top + ih - (Math.min(y, yMax) / yMax) * ih

  const onMove = (e: PointerEvent<SVGSVGElement>) => {
    const px = e.clientX - e.currentTarget.getBoundingClientRect().left
    let best = 0
    xs.forEach((x, i) => Math.abs(sx(x) - px) < Math.abs(sx(xs[best]) - px) && (best = i))
    setHover(best)
  }
  const hx = hover !== null ? xs[hover] : null
  // direct labels at each line's end, nudged apart so they never overlap (at least 13 px)
  const labelY = new Map<string, number>()
  series
    .map((s) => ({ name: s.name, y: sy(s.points[s.points.length - 1].y) }))
    .sort((a, b) => a.y - b.y)
    .forEach((l, i, all) => labelY.set(l.name, i > 0 ? Math.max(l.y, labelY.get(all[i - 1].name)! + 13) : l.y))

  return (
    <div className="chart" ref={ref}>
      <Legend items={series} />
      <svg width={width} height={height} onPointerMove={onMove} onPointerLeave={() => setHover(null)}>
        {yTicks.map((t) => (
          <g key={t}>
            <line className="grid" x1={m.left} x2={m.left + iw} y1={sy(t)} y2={sy(t)} />
            <text className="tick" x={m.left - 6} y={sy(t)} dy="0.32em" textAnchor="end">
              {yFormat(t)}
            </text>
          </g>
        ))}
        {xTicks.map((t) => (
          <text key={t} className="tick" x={sx(t)} y={m.top + ih + 16} textAnchor="middle">
            {xFormat(t)}
          </text>
        ))}
        <text className="axis-label" x={m.left + iw / 2} y={height - 4} textAnchor="middle">
          {xLabel}
        </text>
        <text className="axis-label" transform={`translate(11 ${m.top + ih / 2}) rotate(-90)`} textAnchor="middle">
          {yLabel}
        </text>
        {marker && (
          <g>
            <line className="marker" x1={sx(marker.x)} x2={sx(marker.x)} y1={m.top} y2={m.top + ih} />
            <text className="tick" x={sx(marker.x) + 4} y={m.top + 10}>
              {marker.label}
            </text>
          </g>
        )}
        {hx !== null && <line className="crosshair" x1={sx(hx)} x2={sx(hx)} y1={m.top} y2={m.top + ih} />}
        {series.map((s) => (
          <g key={s.name}>
            <polyline
              fill="none"
              stroke={s.colour}
              strokeWidth={2}
              strokeLinejoin="round"
              points={s.points.map((p) => `${sx(p.x)},${sy(p.y)}`).join(' ')}
            />
            {s.points.map((p) => (
              <circle
                key={p.x}
                cx={sx(p.x)}
                cy={sy(p.y)}
                r={p.x === hx ? 5 : 3.5}
                fill={s.colour}
                stroke="var(--panel)"
                strokeWidth={2}
              />
            ))}
            {direct && (
              <text
                className="direct-label"
                x={m.left + iw + 8}
                y={labelY.get(s.name)}
                dy="0.32em"
              >
                {s.name}
              </text>
            )}
          </g>
        ))}
      </svg>
      {hx !== null && (
        <Tooltip x={sx(hx)} y={m.top} width={width}>
          <div className="tooltip-head">{xFormat(hx)}</div>
          {series.map((s) => {
            const p = s.points.find((q) => q.x === hx)
            return (
              p && (
                <div key={s.name}>
                  <span className="swatch" style={{ background: s.colour }} /> {s.name}: <strong>{yFormat(p.y)}</strong>
                </div>
              )
            )
          })}
        </Tooltip>
      )}
    </div>
  )
}

export function GroupedBars({
  groups,
  series,
  yMax,
  yTicks,
  yFormat,
  xLabel,
  yLabel,
  height = 220,
}: {
  groups: string[]
  series: { name: string; colour: string; values: (number | null)[] }[]
  yMax: number
  yTicks: number[]
  yFormat: (y: number) => string
  xLabel: string
  yLabel: string
  height?: number
}) {
  const [ref, width] = useWidth<HTMLDivElement>()
  const [hover, setHover] = useState<{ g: number; s: number } | null>(null)
  const m = { ...M, right: 12 }
  const iw = width - m.left - m.right
  const ih = height - m.top - m.bottom
  const band = iw / groups.length
  const barW = Math.min(36, (band * 0.7) / series.length)
  const gap = 2 // surface gap between adjacent bars
  const sy = (y: number) => m.top + ih - (Math.min(y, yMax) / yMax) * ih
  const barX = (g: number, s: number) =>
    m.left + g * band + (band - series.length * barW) / 2 + s * barW + gap / 2

  // a bar with 4 px rounded top corners, flat on the baseline
  const bar = (x: number, w: number, y: number) => {
    const b = m.top + ih
    const r = Math.min(4, w / 2, b - y)
    return `M${x},${b}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${b}Z`
  }

  return (
    <div className="chart" ref={ref}>
      <Legend items={series} />
      <svg width={width} height={height} onPointerLeave={() => setHover(null)}>
        {yTicks.map((t) => (
          <g key={t}>
            <line className="grid" x1={m.left} x2={m.left + iw} y1={sy(t)} y2={sy(t)} />
            <text className="tick" x={m.left - 6} y={sy(t)} dy="0.32em" textAnchor="end">
              {yFormat(t)}
            </text>
          </g>
        ))}
        {groups.map((g, gi) => (
          <text key={g} className="tick" x={m.left + gi * band + band / 2} y={m.top + ih + 16} textAnchor="middle">
            {g}
          </text>
        ))}
        <text className="axis-label" x={m.left + iw / 2} y={height - 4} textAnchor="middle">
          {xLabel}
        </text>
        <text className="axis-label" transform={`translate(11 ${m.top + ih / 2}) rotate(-90)`} textAnchor="middle">
          {yLabel}
        </text>
        {series.map((s, si) =>
          s.values.map((v, gi) =>
            v === null ? null : (
              <g key={`${si}-${gi}`} onPointerEnter={() => setHover({ g: gi, s: si })}>
                <rect // hit target bigger than the mark
                  x={barX(gi, si) - gap / 2}
                  y={m.top}
                  width={barW}
                  height={ih}
                  fill="transparent"
                />
                <path d={bar(barX(gi, si), barW - gap, sy(v))} fill={s.colour} opacity={hover && hover.s !== si ? 0.55 : 1} />
              </g>
            ),
          ),
        )}
      </svg>
      {hover && series[hover.s].values[hover.g] !== null && (
        <Tooltip x={barX(hover.g, hover.s) + barW} y={sy(series[hover.s].values[hover.g] as number) - 30} width={width}>
          <div className="tooltip-head">
            {xLabel}: {groups[hover.g]}
          </div>
          <span className="swatch" style={{ background: series[hover.s].colour }} /> {series[hover.s].name}:{' '}
          <strong>{yFormat(series[hover.s].values[hover.g] as number)}</strong>
        </Tooltip>
      )}
    </div>
  )
}
