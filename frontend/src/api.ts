// Typed client for the FastAPI backend (shapes mirror backend/app/schemas/product.py).

export const API_URL: string = import.meta.env.VITE_API_URL ?? '/api'

// shortcut: mirrors backend settings.min_good_images default; expose via API if it becomes configurable
export const MIN_GOOD_IMAGES = 20

export type ProductStatus = 'created' | 'building' | 'ready' | 'failed'

export interface Product {
  id: string
  name: string
  description: string | null
  status: ProductStatus
  num_good_images: number
  num_new_images: number
  auto_crop: boolean
  cover_image_id: number | null // reference photo shown as the product's picture
  // zero_shot: built with fewer than MIN_GOOD_IMAGES photos (WinCLIP): low confidence
  detector: 'patchcore' | 'zero_shot'
  threshold: number
  created_at: string
  error: string | null
}

export interface BuildJob {
  id: number
  product_id: string
  status: ProductStatus
  mode: 'full' | 'incremental' | 'zero_shot'
  progress: number // 0..1
  num_images: number
  error: string | null
  started_at: string
  finished_at: string | null
}

export interface ReferenceImage {
  id: number
  filename: string
  in_model: boolean
  created_at: string
  vet_score: number | null // score against a model that never saw this photo
  suspect: boolean // scores far above the other photos: check it for a defect
  from_history: boolean // added from a confirmed false alarm
}

export type Feedback = 'false_alarm' | 'missed'

export interface Inspection {
  id: number
  product_id: string
  score: number
  threshold: number
  is_defect: boolean
  created_at: string
  feedback: Feedback | null
  added_to_references: boolean
  ai_description: DefectDescription | null // cached Gemini description
  chat_messages: number // saved chat turns (you + AI) about this inspection
}

/** Gemini's reading of a defect. Model output: render as plain text only. */
export interface DefectDescription {
  defect_type: string
  location: string
  severity: 'low' | 'medium' | 'high'
  description: string
}

export interface ChatMessage {
  role: 'user' | 'model'
  text: string
  created_at: string
}

export interface FeedbackResult {
  inspection: Inspection
  threshold: number // product threshold after re-calibrating on all labels
  note: string | null
}

export interface Drift {
  status: 'ok' | 'drift' | 'not_enough_data'
  recent: number
  needed: number
  recent_low: number | null
  baseline_mean: number
  alert_above: number
}

export interface DayStats {
  day: string // YYYY-MM-DD, local
  total: number
  defects: number
  median_score: number
}

export interface ProductStats {
  total: number
  defects: number
  mean_score: number | null
  threshold: number
  bin_edges: number[] // score histogram edges (len = bins + 1)
  ok_hist: number[]
  defect_hist: number[]
  false_alarms: number
  missed: number
  daily: DayStats[] // oldest first, last 30 days with inspections
  drift: Drift | null // null: no model yet
}

export interface DefectMap {
  count: number
  png_base64: string // grey 64x64, 0 = coolest, 1 = hottest area; empty: none or spread
  spread: boolean // defects are all over the product: no area stands out
  photo_jpeg_base64: string // cover photo in the heatmap's frame (auto-cropped if on); may be empty
}

export interface InspectionResult {
  product_id: string
  score: number
  threshold: number
  is_defect: boolean
  heatmap_png_base64: string // empty when not found
  found: boolean // false: auto-crop saw no product (score/verdict meaningless)
  crop_box: number[] | null // [x0, y0, x1, y1] fractions of the photo the heatmap covers
  inspection_id: number | null // history row (null when not saved)
}

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(API_URL + path, init)
  if (!res.ok) {
    let message = res.statusText
    try {
      const body = await res.json()
      // FastAPI: {detail: "text"} or {detail: [{msg, ...}]} for validation errors
      message =
        typeof body.detail === 'string'
          ? body.detail
          : (body.detail?.[0]?.msg ?? message)
    } catch {
      // non-JSON error body: keep statusText
    }
    throw new ApiError(res.status, message)
  }
  if (res.status === 204) return undefined as T // e.g. DELETE: no body
  return res.json() as Promise<T>
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

const form = (field: string, files: File[]): RequestInit => {
  const data = new FormData()
  for (const f of files) data.append(field, f)
  return { method: 'POST', body: data }
}

export const api = {
  health: () => request<{ status: string }>('/health'),
  products: () => request<Product[]>('/products'),
  product: (id: string) => request<Product>(`/products/${id}`),
  createProduct: (body: { name: string; description?: string; auto_crop?: boolean }) =>
    request<Product>('/products', json('POST', body)),
  /** Threshold override and/or auto-crop switch (switching discards the model). */
  updateProduct: (
    id: string,
    body: {
      threshold?: number
      auto_crop?: boolean
      name?: string
      description?: string // "" clears it
      cover_image_id?: number
    },
  ) =>
    request<Product>(`/products/${id}`, json('PATCH', body)),
  /** Removes the product with its photos, history and model (cannot be undone). */
  deleteProduct: (id: string) => request<void>(`/products/${id}`, { method: 'DELETE' }),
  stats: (id: string) =>
    request<ProductStats>(
      `/products/${id}/stats?tz_offset_minutes=${-new Date().getTimezoneOffset()}`,
    ),
  defectMap: (id: string) => request<DefectMap>(`/products/${id}/defect-map`),
  goodImages: (id: string) => request<ReferenceImage[]>(`/products/${id}/good-images`),
  /** Drops the model if it used this photo (full build needed). */
  deleteGoodImage: (id: string, imageId: number) =>
    request<Product>(`/products/${id}/good-images/${imageId}`, { method: 'DELETE' }),
  /** Label a result (null clears it); the threshold is re-calibrated. */
  setFeedback: (id: string, inspectionId: number, label: Feedback | null) =>
    request<FeedbackResult>(
      `/products/${id}/inspections/${inspectionId}/feedback`,
      json('PUT', { label }),
    ),
  /** Copy a false-alarm photo into the reference photos. */
  addToReferences: (id: string, inspectionId: number) =>
    request<Product>(`/products/${id}/inspections/${inspectionId}/to-reference`, {
      method: 'POST',
    }),
  uploadGoodImages: (id: string, files: File[]) =>
    request<Product>(`/products/${id}/good-images`, form('files', files)),
  build: (id: string, full = false) =>
    request<Product>(`/products/${id}/build${full ? '?full=true' : ''}`, { method: 'POST' }),
  /** Latest build job, or null if the product was never built. */
  buildJob: (id: string) =>
    request<BuildJob>(`/products/${id}/build`).catch((e: unknown) => {
      if (e instanceof ApiError && e.status === 404) return null
      throw e
    }),
  /** `save: false` previews (heatmap) without adding a history row. */
  inspect: (id: string, file: File, save = true) =>
    request<InspectionResult>(`/inspect/${id}${save ? '' : '?save=false'}`, form('file', [file])),
  /** Scores of a chunk of video frames (≤ 32), in order; nothing is stored. */
  scoreFrames: (id: string, frames: File[]) =>
    request<{ scores: number[]; found: boolean[]; threshold: number }>(
      `/inspect/${id}/frames`,
      form('files', frames),
    ),
  inspections: (id: string, limit = 50, offset = 0) =>
    request<Inspection[]>(`/products/${id}/inspections?limit=${limit}&offset=${offset}`),
  inspection: (id: string, inspectionId: number) =>
    request<Inspection>(`/products/${id}/inspections/${inspectionId}`),
  aiStatus: () => request<{ enabled: boolean; model: string | null }>('/ai/status'),
  /** Sends the photo to Google Gemini; cached after the first call. */
  /** `refresh` ignores the cached description and asks again. */
  describe: (id: string, inspectionId: number, refresh = false) =>
    request<DefectDescription>(
      `/products/${id}/inspections/${inspectionId}/describe${refresh ? '?refresh=true' : ''}`,
      { method: 'POST' },
    ),
  chat: (id: string, inspectionId: number) =>
    request<ChatMessage[]>(`/products/${id}/inspections/${inspectionId}/chat`),
  ask: (id: string, inspectionId: number, question: string) =>
    request<ChatMessage[]>(
      `/products/${id}/inspections/${inspectionId}/chat`,
      json('POST', { question }),
    ),
  /** Printable HTML QC report of one local day (YYYY-MM-DD). */
  reportUrl: (id: string, day: string) =>
    `${API_URL}/products/${id}/report?day=${day}&tz_offset_minutes=${-new Date().getTimezoneOffset()}`,
  imageUrl: (kind: 'reference' | 'inspection', id: number) =>
    `${API_URL}/images/${kind}/${id}`,
}
