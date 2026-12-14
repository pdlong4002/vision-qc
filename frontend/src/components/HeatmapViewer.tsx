import { useState } from 'react'
import { boxStyle, LEGEND, useColouredHeatmap, useHeatmapOutline } from './heatmap'

/** Photo with the anomaly heatmap on top, an opacity slider and the colour legend. */
export function HeatmapViewer({
  photoUrl,
  heatmap,
  cropBox,
  alt,
}: {
  photoUrl: string
  heatmap?: string // grey PNG, base64; hidden while undefined
  cropBox?: number[] | null // auto-crop square the heatmap covers (fractions of the photo)
  alt: string
}) {
  const [opacity, setOpacity] = useState(60)
  const [canvas, setCanvas] = useState<HTMLCanvasElement | null>(null)
  const [outlineCanvas, setOutlineCanvas] = useState<HTMLCanvasElement | null>(null)
  const [outline, setOutline] = useState(true)
  useColouredHeatmap(canvas, heatmap)
  useHeatmapOutline(outlineCanvas, heatmap)
  return (
    <>
      <div className="relative mx-auto w-full max-w-[560px] overflow-hidden rounded-[18px] border-[3px] border-ink bg-ink">
        <img src={photoUrl} alt={alt} className="block w-full" />
        {/* heatmap is computed on the photo resized to a square, so stretching it back
            over the photo's own box lines the pixels up again */}
        <canvas
          ref={setCanvas}
          aria-hidden="true"
          className="absolute"
          style={{ ...boxStyle(cropBox), opacity: heatmap ? opacity / 100 : 0 }}
        />
        {/* the flagged areas' outline: own layer, unaffected by the opacity slider */}
        <canvas
          ref={setOutlineCanvas}
          aria-hidden="true"
          className="pointer-events-none absolute"
          style={{ ...boxStyle(cropBox), opacity: heatmap && outline ? 1 : 0 }}
        />
        {cropBox && heatmap && (
          <span
            aria-hidden="true"
            className="pointer-events-none absolute border-2 border-dashed border-paper/80"
            style={boxStyle(cropBox)}
          />
        )}
      </div>
      <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
        <label htmlFor="op" className="flex-none text-sm font-medium">
          Heatmap opacity
        </label>
        <input
          id="op"
          type="range"
          min={0}
          max={100}
          value={opacity}
          onChange={(e) => setOpacity(Number(e.target.value))}
          className="h-11 flex-[1_1_200px] accent-venice"
        />
        <span className="w-11 font-mono text-sm text-venice">{opacity}%</span>
        <label className="flex items-center gap-2 text-sm font-medium">
          <input
            type="checkbox"
            checked={outline}
            onChange={(e) => setOutline(e.target.checked)}
            className="size-4 accent-venice"
          />
          Outline defects
        </label>
      </div>
      <div className="flex items-center gap-2.5 text-xs text-muted">
        <span>normal</span>
        <span aria-hidden="true" className="h-2 flex-1 rounded-full" style={{ background: LEGEND }} />
        <span>anomalous</span>
      </div>
    </>
  )
}
