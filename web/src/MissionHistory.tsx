import { useEffect, useState } from 'react'
import { api, type MissionSummary, type ReviewEvent } from './api'
import { CLASS_STYLE } from './classes'

const when = (iso: string) =>
  new Date(iso).toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })

export default function MissionHistory({ missionId }: { missionId: string | null }) {
  const [missions, setMissions] = useState<MissionSummary[] | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.missions().then(setMissions, (e) => setError((e as Error).message))
  }, [])

  const open = missions?.find((m) => m.id === missionId)

  return (
    <>
      {error && <div className="error">{error}</div>}
      {missionId ? (
        <AuditLog missionId={missionId} mission={open ?? null} />
      ) : (
        <section className="panel">
          <h2>Missions</h2>
          <p className="muted small">Every mission run on this server, newest first. Open one for its audit log.</p>
          {missions === null && !error && <p className="muted">Loading…</p>}
          {missions?.length === 0 && <p className="muted">No missions yet. Start one in Mission Control.</p>}
          <ul className="history">
            {missions?.map((m) => (
              <li key={m.id}>
                <a href={`#/history/${m.id}`}>
                  <div className="history-row">
                    <span className={`status ${m.status}`}>{m.status}</span>
                    <span>{when(m.created_at)}</span>
                    <span className="muted">
                      {m.mode === 'live' ? 'live, 1 frame' : `replay, ${m.frames_total} frames`}
                    </span>
                  </div>
                  <div className="muted small">
                    {m.alerts} alerts · {m.confirmed} confirmed · {m.dismissed} dismissed · {m.model_version}
                  </div>
                </a>
              </li>
            ))}
          </ul>
        </section>
      )}
    </>
  )
}

function AuditLog({ missionId, mission }: { missionId: string; mission: MissionSummary | null }) {
  const [events, setEvents] = useState<ReviewEvent[] | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.events(missionId).then(setEvents, (e) => setError((e as Error).message))
  }, [missionId])

  return (
    <section className="panel">
      <a className="link back" href="#/history">
        ← All missions
      </a>
      <h2>Audit log</h2>
      {mission && (
        <p className="muted small">
          Mission of {when(mission.created_at)} · {mission.sequence} · {mission.model_version} ·{' '}
          <a href={`#/control?mission=${mission.id}`}>open in Mission Control</a>
        </p>
      )}
      <p className="muted small">
        Each operator decision, newest first. The model's original prediction is never changed; decisions are recorded
        next to it.
      </p>
      {error && <div className="error">{error}</div>}
      {events?.length === 0 && <p className="muted">No decisions recorded for this mission yet.</p>}
      {events && events.length > 0 && (
        <table className="table">
          <thead>
            <tr>
              <th>Time</th>
              <th>Frame</th>
              <th>Alert</th>
              <th>Decision</th>
            </tr>
          </thead>
          <tbody>
            {events.map((e) => (
              <tr key={e.id}>
                <td>{new Date(e.created_at).toLocaleTimeString()}</td>
                <td>{e.frame_idx + 1}</td>
                <td>
                  {CLASS_STYLE[e.class_name]?.label ?? e.class_name} {e.score.toFixed(2)}
                </td>
                <td>
                  {e.action} <span className="muted">({e.previous_status} → {e.new_status})</span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  )
}
