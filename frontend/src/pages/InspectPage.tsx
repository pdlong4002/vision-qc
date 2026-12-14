import { useMutation, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router'
import { api, type Product } from '../api'
import { CameraCapture } from '../components/CameraCapture'
import { HeatmapViewer } from '../components/HeatmapViewer'
import { Card, Dropzone, ErrorNote, Segmented } from '../components/ui'
import { AiPanel } from '../components/AiPanel'
import { Verdict } from '../components/Verdict'
import { useProduct } from './productContext'
import { VideoInspector } from './VideoInspector'

const MODES = [
  ['photo', 'Photo'],
  ['video', 'Video'],
] as const
type Mode = (typeof MODES)[number][0]

export function InspectPage() {
  const product = useProduct()
  const [mode, setMode] = useState<Mode>('photo')
  if (product.status !== 'ready') return <NotReady product={product} />
  return (
    <>
      <Segmented label="Input" options={MODES} value={mode} onChange={setMode} />
      {mode === 'photo' ? <PhotoInspector product={product} /> : <VideoInspector product={product} />}
    </>
  )
}

export function NoProduct() {
  return (
    <Card className="flex flex-col gap-2">
      <h2 className="m-0 text-2xl font-extrabold tracking-tight">No product found</h2>
      <p className="m-0 text-sm text-muted">
        Auto-crop could not find the product in this picture. Put it on the same plain
        background as the reference photos, fully in view.
      </p>
    </Card>
  )
}

function NotReady({ product: p }: { product: Product }) {
  return (
    <Card className="flex flex-col items-start gap-3">
      <h2 className="m-0 text-2xl font-extrabold tracking-tight">
        {p.status === 'building' ? 'The model is building' : 'Build the model first'}
      </h2>
      <p className="m-0 text-muted">
        {p.status === 'building'
          ? 'Inspection is available as soon as the build finishes. This page updates by itself.'
          : 'Upload good photos and build the model, then come back to inspect.'}
      </p>
      <Link to={`/products/${p.id}`}>Go to reference photos →</Link>
    </Card>
  )
}

function PhotoInspector({ product: p }: { product: Product }) {
  const qc = useQueryClient()
  const [file, setFile] = useState<File | null>(null)
  const [photoUrl, setPhotoUrl] = useState<string | null>(null)
  const [seconds, setSeconds] = useState<number | null>(null)
  const started = useRef(0)

  const inspect = useMutation({
    mutationFn: (f: File) => {
      started.current = performance.now()
      return api.inspect(p.id, f)
    },
    onSuccess: () => {
      setSeconds((performance.now() - started.current) / 1000)
      qc.invalidateQueries({ queryKey: ['inspections', p.id] })
    },
  })
  const result = inspect.data

  useEffect(() => () => void (photoUrl && URL.revokeObjectURL(photoUrl)), [photoUrl])

  const run = (f: File) => {
    setFile(f)
    setPhotoUrl(URL.createObjectURL(f))
    inspect.mutate(f)
  }

  return (
    <div className="flex flex-wrap items-start gap-6">
      <section
        aria-label="Photo with anomaly heatmap"
        className="flex min-w-0 flex-[999_1_520px] flex-col gap-4 card-block p-5"
      >
        {!photoUrl ? (
          <Dropzone
            onFiles={([f]) => run(f)}
            title="Drop a photo to inspect"
            hint="One photo from the production line, same camera as the reference photos."
            action="Choose photo"
          />
        ) : (
          <>
            <div className="flex items-center justify-between gap-3">
              <span className="truncate font-mono text-[13px] text-muted">{file?.name}</span>
              {inspect.isPending && <span className="text-sm text-muted">Scoring…</span>}
            </div>
            <HeatmapViewer
              photoUrl={photoUrl}
              heatmap={result?.heatmap_png_base64 || undefined}
              cropBox={result?.crop_box}
              alt={`Inspected photo ${file?.name ?? ''}`}
            />
          </>
        )}
        <ErrorNote error={inspect.error} />
      </section>

      <aside className="flex min-w-0 flex-[1_1_340px] flex-col gap-4">
        {result && !result.found ? (
          <NoProduct />
        ) : result ? (
          <Verdict
            score={result.score}
            threshold={result.threshold}
            isDefect={result.is_defect}
            note={[
              seconds === null ? '' : `Answered in ${seconds.toFixed(2)} s.`,
              p.detector === 'zero_shot'
                ? 'Low confidence: zero-shot model (too few reference photos). If this is wrong, mark it in History.'
                : '',
            ]
              .filter(Boolean)
              .join(' ') || undefined}
          />
        ) : (
          <Card className="text-sm text-muted">
            {inspect.isPending
              ? 'Scoring the photo…'
              : `The result appears here: OK or Defect, the anomaly score and a heatmap of where it looks wrong. Threshold: ${p.threshold.toFixed(2)}.`}
          </Card>
        )}
        {result?.is_defect && result.inspection_id !== null && (
          <AiPanel
            key={result.inspection_id}
            productId={p.id}
            inspectionId={result.inspection_id}
          />
        )}
        {photoUrl && (
          <Dropzone
            compact
            onFiles={([f]) => run(f)}
            disabled={inspect.isPending}
            title="Inspect another photo"
            hint="Drop it here or choose a file."
            action="Choose photo"
          />
        )}
        <CameraCapture compact={!!photoUrl} onCapture={run} disabled={inspect.isPending} />
        <Link to={`/products/${p.id}/history`} className="text-sm font-medium">
          See all inspections of this product →
        </Link>
      </aside>
    </div>
  )
}
