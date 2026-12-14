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

export type Priority = 'high' | 'elevated' | 'info'
export const PRIORITY_RANK: Record<Priority, number> = { high: 0, elevated: 1, info: 2 }
export const PRIORITY_LABEL: Record<Priority, string> = { high: 'High', elevated: 'Elevated', info: 'Info' }
