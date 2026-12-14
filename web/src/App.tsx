import { useEffect, useState } from 'react'
import MissionControl from './MissionControl'
import MissionHistory from './MissionHistory'
import ModelIntelligence from './ModelIntelligence'

// Hash routes: #/control[?mission=<id>], #/history[/<id>], #/model. Old links (#mission=<id>) open Mission Control.
type Route = { view: 'control' | 'history' | 'model'; id: string | null }

function parseHash(): Route {
  const hash = window.location.hash
  const id = hash.match(/([0-9a-f]{8}-[0-9a-f-]{27})/)?.[1] ?? null
  if (hash.startsWith('#/history')) return { view: 'history', id }
  if (hash.startsWith('#/model')) return { view: 'model', id: null }
  return { view: 'control', id }
}

const TABS: { view: Route['view']; label: string; href: string }[] = [
  { view: 'control', label: 'Mission Control', href: '#/control' },
  { view: 'history', label: 'History', href: '#/history' },
  { view: 'model', label: 'Model', href: '#/model' },
]

export default function App() {
  const [route, setRoute] = useState<Route>(parseHash)

  useEffect(() => {
    const onHash = () => setRoute(parseHash())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  return (
    <div className="app">
      <header>
        <div className="brand">
          <span className="logo">Gannet</span>
          <span className="tag">Maritime detection · operator view</span>
        </div>
        <nav className="tabs">
          {TABS.map((t) => (
            <a key={t.view} href={t.href} className={route.view === t.view ? 'active' : ''}>
              {t.label}
            </a>
          ))}
        </nav>
      </header>

      {route.view === 'control' && <MissionControl key={route.id ?? 'new'} missionId={route.id} />}
      {route.view === 'history' && <MissionHistory missionId={route.id} />}
      {route.view === 'model' && <ModelIntelligence />}
    </div>
  )
}
