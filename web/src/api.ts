// Types and calls for the Gannet API (serving/app/main.py). Boxes are XYXY in full-frame pixels (contracts §2).
export type MissionStatus = 'pending' | 'running' | 'completed' | 'failed'

export interface Mission {
  id: string
  status: MissionStatus
  sequence: string
  model_version: string
  frames_total: number
  frames_done: number
  error: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
}

export interface Detection {
  id: number
  class_id: number
  class_name: string
  score: number
  box_xyxy: [number, number, number, number]
  review_status: string
}

export interface Frame {
  id: number
  idx: number
  width: number
  height: number
  processed: boolean
  inference_ms: number | null
  detections: Detection[]
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, { headers: { 'Content-Type': 'application/json' }, ...init })
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    throw new Error(body.detail ?? `${res.status} ${res.statusText}`)
  }
  return res.json()
}

export const api = {
  createMission: () => request<Mission>('/api/missions', { method: 'POST', body: '{}' }),
  mission: (id: string) => request<Mission>(`/api/missions/${id}`),
  frames: (id: string) => request<Frame[]>(`/api/missions/${id}/frames`),
  frameImage: (frameId: number) => `/api/frames/${frameId}/image`,
}
