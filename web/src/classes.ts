// Class names and ids come from contracts/classes.json (contracts §1); colours and priorities are UI choices.
import contract from '../../contracts/classes.json'

export const CLASS_NAMES: string[] = [...contract.classes].sort((a, b) => a.id - b.id).map((c) => c.name)

export const CLASS_STYLE: Record<string, { label: string; colour: string; priority: Priority }> = {
  swimmer: { label: 'Swimmer', colour: '#ff3b3b', priority: 'high' },
  life_saving_appliances: { label: 'Life-saving appliance', colour: '#34d058', priority: 'elevated' },
  boat: { label: 'Boat', colour: '#3ba7ff', priority: 'info' },
  jetski: { label: 'Jet ski', colour: '#ffc531', priority: 'info' },
  buoy: { label: 'Buoy', colour: '#e05bff', priority: 'info' },
}

// "Simulate fog" levels (gannet/fog.py FOG_LEVELS): transmission t, the share of the scene that shows through
export const FOG_LEVELS = [
  { level: 0, label: 'Clear', t: 1.0 },
  { level: 1, label: 'Light', t: 0.8 },
  { level: 2, label: 'Moderate', t: 0.6 },
  { level: 3, label: 'Heavy', t: 0.4 },
]

export type Priority = 'high' | 'elevated' | 'info'
export const PRIORITY_RANK: Record<Priority, number> = { high: 0, elevated: 1, info: 2 }
export const PRIORITY_LABEL: Record<Priority, string> = { high: 'High', elevated: 'Elevated', info: 'Info' }
