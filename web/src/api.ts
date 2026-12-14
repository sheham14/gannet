// Types and calls for the Gannet API (serving/app/main.py). Boxes are XYXY in full-frame pixels (contracts §2).
export type MissionStatus = 'pending' | 'running' | 'completed' | 'failed'
export type MissionMode = 'replay' | 'live'
export type ReviewStatus = 'pending' | 'confirmed' | 'dismissed'
export type ReviewAction = 'confirm' | 'dismiss' | 'reset'

// Live missions with a tiled model report each pipeline step (gannet/tiling.py TiledDetector)
export type CompactBox = [number, number, number, number, number, number] // x1, y1, x2, y2, score, class_id
export type ProgressEvent =
  | { stage: 'tiles'; frame: [number, number]; tile: number; overlap: number; tiles: [number, number, number, number][] }
  | { stage: 'tile'; idx: number; ms: number; count: number; boxes: CompactBox[] }
  | { stage: 'merged'; before: number; after: number; boxes: CompactBox[]; members: [number, number][][] }

export interface Mission {
  id: string
  status: MissionStatus
  sequence: string
  model_version: string
  mode: MissionMode
  fog: number // "Simulate fog" level of a live mission (gannet/fog.py), 0 = clear
  from_cache: boolean | null // replay missions: true once the worker found precomputed detections
  progress: ProgressEvent[] | null
  frames_total: number
  frames_done: number
  error: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
}

export interface MissionSummary extends Mission {
  alerts: number // detections at or above the model's operating threshold
  confirmed: number
  dismissed: number
}

export interface Detection {
  id: number
  class_id: number
  class_name: string
  score: number
  box_xyxy: [number, number, number, number]
  review_status: ReviewStatus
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

export interface ReviewEvent {
  id: number
  detection_id: number
  frame_idx: number
  class_name: string
  score: number
  action: ReviewAction
  previous_status: ReviewStatus
  new_status: ReviewStatus
  created_at: string
}

export interface ModelInfo {
  model_version: string
  sha256: string
  operating_threshold: number | null
  min_score: number
}

// Built by scripts/build_model_card.py from committed result files; only the fields the UI reads
export interface Rates {
  recall: number
  false_alerts_per_100_frames: number
}
export interface SweepPoint {
  threshold: number
  recall: number
  precision: number
  false_alerts_per_100: number
}
export interface RecallBin {
  swimmers: number
  found: number
  recall: number
}
export interface ModelCard {
  model: {
    model_version: string
    sha256: string
    operating_threshold: number | null
    tiling: { tile: number; overlap: number } | null
    input: string
    opset: number
    training: { run_id: string; weights: string; weights_sha256: string | null; git_commit: string; dataset: string }
  }
  latency: {
    server_p50_ms: number
    server_p95_ms: number
    host: string
    worker_peak_memory_mb: number
    per_tile_cpu_ms: { pytorch: number; onnxruntime: number } | null
  }
  parity: { detections_compared: number; matched: number; max_box_diff_px: number; pass: boolean }
  results: {
    split: string
    rows: {
      name: string
      ap50: number
      swimmer_ap50: number
      boat_ap50: number
      swimmer_recall: number
      false_swimmer_alerts_per_100: number
      threshold: number
    }[]
  }
  dev_sweep: { rule: string; operating_threshold: number; points: SweepPoint[]; recall_by_class: Record<string, number> }
  beyond_iou: {
    note: string
    runs: Record<
      string,
      {
        iou_curve: Record<string, { all_frames: Rates; without_shifted: Rates }>
        equal_false_alerts: Record<string, { recall: number; threshold: number } | null>
      }
    >
  }
  errors: {
    swimmers: number
    misses: number
    false_alerts: number
    shifted_frames: { count: number; swimmer_labels: number; recall_without: number }
    recall_by_size: Record<string, RecallBin>
    recall_by_altitude: Record<string, RecallBin>
    sample: { note: string; categories: { name: string; misses: number; false_alerts: number }[] }
  }
  gallery: { src: string; caption: string }[]
  fog: {
    model: string
    threshold: number
    levels: {
      level: number
      transmission: number
      ap50: number
      swimmer_ap50: number
      boat_ap50: number
      swimmer_recall: number
      false_swimmer_alerts_per_100: number
      drop: { ap50: number; swimmer_ap50: number; boat_ap50: number; swimmer_recall: number }
    }[]
    examples: { source: string; swimmers: number; found: Record<string, number>; images: Record<string, string> }[]
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, { headers: { 'Content-Type': 'application/json' }, ...init })
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    throw new Error(body.detail ?? `${res.status} ${res.statusText}`)
  }
  return res.json()
}

const post = (body: unknown): RequestInit => ({ method: 'POST', body: JSON.stringify(body) })

export const api = {
  model: () => request<ModelInfo>('/api/model'),
  card: () => request<ModelCard>('/api/model/card'),
  createMission: (body: { mode: MissionMode; frame?: number; sequence?: string; fog?: number }) =>
    request<Mission>('/api/missions', post(body)),
  missions: () => request<MissionSummary[]>('/api/missions'),
  mission: (id: string) => request<Mission>(`/api/missions/${id}`),
  frames: (id: string) => request<Frame[]>(`/api/missions/${id}/frames`),
  events: (id: string) => request<ReviewEvent[]>(`/api/missions/${id}/events`),
  review: (detectionId: number, action: ReviewAction) =>
    request<Detection>(`/api/detections/${detectionId}/review`, post({ action })),
  frameImage: (frameId: number, fog = 0) => `/api/frames/${frameId}/image${fog ? `?fog=${fog}` : ''}`,
  crop: (detectionId: number) => `/api/detections/${detectionId}/crop`,
}
