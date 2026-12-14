import { useEffect } from 'react'

// Heatmap scale from the design (normal -> anomalous). The backend heatmap is grey 0..1 with
// the threshold at 0.5, so the warm colours start right where a pixel becomes suspicious.
const STOPS: [number, [number, number, number]][] = [
  [0.25, [217, 232, 240]], // mist
  [0.45, [132, 179, 206]], // rock blue
  [0.6, [227, 168, 87]], // amber
  [0.85, [196, 85, 58]], // terracotta
]
export const LEGEND = 'linear-gradient(90deg, #D9E8F0, #84B3CE, #E3A857, #C4553A)'

function colour(v: number): [number, number, number, number] {
  let [lo, hi] = [STOPS[0], STOPS[STOPS.length - 1]]
  for (let i = 0; i < STOPS.length - 1; i++) {
    if (v >= STOPS[i][0] && v <= STOPS[i + 1][0]) [lo, hi] = [STOPS[i], STOPS[i + 1]]
  }
  const t = hi[0] === lo[0] ? 1 : Math.min(1, Math.max(0, (v - lo[0]) / (hi[0] - lo[0])))
  const rgb = lo[1].map((c, k) => Math.round(c + (hi[1][k] - c) * t))
  const alpha = Math.min(1, Math.max(0, (v - 0.3) / 0.35)) * 235 // calm areas stay see-through
  return [rgb[0], rgb[1], rgb[2], alpha]
}

/** Paint the grey PNG heatmap onto `canvas` with the design's colour scale. */
export function useColouredHeatmap(canvas: HTMLCanvasElement | null, pngBase64: string | undefined) {
  useEffect(() => {
    if (!canvas || !pngBase64) return
    let cancelled = false
    const img = new Image()
    img.onload = () => {
      if (cancelled) return
      canvas.width = img.width
      canvas.height = img.height
      const ctx = canvas.getContext('2d')
      if (!ctx) return
      ctx.drawImage(img, 0, 0)
      const data = ctx.getImageData(0, 0, img.width, img.height)
      const px = data.data
      for (let i = 0; i < px.length; i += 4) {
        const [r, g, b, a] = colour(px[i] / 255)
        px[i] = r
        px[i + 1] = g
        px[i + 2] = b
        px[i + 3] = a
      }
      ctx.putImageData(data, 0, 0)
    }
    img.src = `data:image/png;base64,${pngBase64}`
    return () => {
      cancelled = true
    }
  }, [canvas, pngBase64])
}

const OUTLINE: [number, number, number] = [255, 138, 31] // bright orange, readable on any photo

/**
 * Draw the outline of the flagged areas (heatmap >= 0.5, i.e. at or over the threshold) onto
 * `canvas`, on its own layer so it stays visible whatever the heatmap opacity.
 */
export function useHeatmapOutline(canvas: HTMLCanvasElement | null, pngBase64: string | undefined) {
  useEffect(() => {
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!pngBase64) {
      ctx?.clearRect(0, 0, canvas.width, canvas.height)
      return
    }
    let cancelled = false
    const img = new Image()
    img.onload = () => {
      if (cancelled || !ctx) return
      const w = (canvas.width = img.width)
      const h = (canvas.height = img.height)
      ctx.drawImage(img, 0, 0)
      const grey = ctx.getImageData(0, 0, w, h).data
      const hot = new Uint8Array(w * h)
      for (let i = 0; i < w * h; i++) hot[i] = grey[i * 4] >= 128 ? 1 : 0
      const out = ctx.createImageData(w, h)
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const i = y * w + x
          // boundary: hot pixel with a cold neighbour within 1 px (a ~2-3 px line once scaled up)
          let edge = false
          if (hot[i]) {
            for (let dy = -1; dy <= 1 && !edge; dy++) {
              for (let dx = -1; dx <= 1 && !edge; dx++) {
                const xx = x + dx
                const yy = y + dy
                edge = xx < 0 || yy < 0 || xx >= w || yy >= h || !hot[yy * w + xx]
              }
            }
          }
          if (edge) {
            out.data.set([...OUTLINE, 255], i * 4)
          }
        }
      }
      ctx.putImageData(out, 0, 0)
    }
    img.src = `data:image/png;base64,${pngBase64}`
    return () => {
      cancelled = true
    }
  }, [canvas, pngBase64])
}

/** CSS position of a [x0, y0, x1, y1] fraction box (whole picture when null). */
export const boxStyle = (box?: number[] | null) =>
  box
    ? {
        left: `${box[0] * 100}%`,
        top: `${box[1] * 100}%`,
        width: `${(box[2] - box[0]) * 100}%`,
        height: `${(box[3] - box[1]) * 100}%`,
      }
    : { left: 0, top: 0, width: '100%', height: '100%' }
