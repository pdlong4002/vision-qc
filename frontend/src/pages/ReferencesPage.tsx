import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState, type FormEvent } from 'react'
import { Link } from 'react-router'
import { api, MIN_GOOD_IMAGES, type BuildJob, type Product, type ReferenceImage } from '../api'
import { Badge, Button, Card, Dropzone, ErrorNote, ProgressBar } from '../components/ui'
import { useProduct } from './productContext'

const UPLOAD_BATCH = 20 // keep each request small; 200 full-size photos in one POST is heavy

export function ReferencesPage() {
  const product = useProduct()
  return (
    <div className="flex flex-wrap items-start gap-6">
      <ReferencePhotos product={product} />
      <aside className="flex min-w-0 flex-[1_1_340px] flex-col gap-4">
        <ModelCard product={product} />
        <ThresholdCard product={product} />
        <AutoCropCard product={product} />
      </aside>
    </div>
  )
}

function ReferencePhotos({ product: p }: { product: Product }) {
  const qc = useQueryClient()
  const images = useQuery({
    queryKey: ['good-images', p.id],
    queryFn: () => api.goodImages(p.id),
  })
  const [sent, setSent] = useState<{ done: number; total: number } | null>(null)
  const upload = useMutation({
    mutationFn: async (files: File[]) => {
      setSent({ done: 0, total: files.length })
      for (let i = 0; i < files.length; i += UPLOAD_BATCH) {
        const batch = files.slice(i, i + UPLOAD_BATCH)
        const updated = await api.uploadGoodImages(p.id, batch)
        qc.setQueryData(['product', p.id], updated)
        setSent({ done: i + batch.length, total: files.length })
      }
    },
    onSettled: () => {
      setSent(null)
      qc.invalidateQueries({ queryKey: ['good-images', p.id] })
      qc.invalidateQueries({ queryKey: ['product', p.id] })
      qc.invalidateQueries({ queryKey: ['products'] })
    },
  })
  const building = p.status === 'building'
  const suspects = images.data?.filter((img) => img.suspect) ?? []
  const remove = useMutation({
    mutationFn: (imageId: number) => api.deleteGoodImage(p.id, imageId),
    onSuccess: (updated) => {
      qc.setQueryData(['product', p.id], updated)
      qc.invalidateQueries({ queryKey: ['good-images', p.id] })
      qc.invalidateQueries({ queryKey: ['products'] })
    },
  })
  const confirmRemove = (img: ReferenceImage) => {
    const msg = img.in_model
      ? `Delete ${img.filename}? The model uses it, so inspection pauses until you build again.`
      : `Delete ${img.filename}?`
    if (window.confirm(msg)) remove.mutate(img.id)
  }
  const setCover = useMutation({
    mutationFn: (imageId: number) => api.updateProduct(p.id, { cover_image_id: imageId }),
    onSuccess: (updated) => {
      qc.setQueryData(['product', p.id], updated)
      qc.invalidateQueries({ queryKey: ['products'] })
    },
  })

  return (
    <section
      aria-labelledby="ref-title"
      className="flex min-w-0 flex-[999_1_560px] flex-col gap-4"
    >
      <Dropzone
        multiple
        disabled={upload.isPending || building}
        onFiles={(files) => upload.mutate(files)}
        title="Drop defect‑free photos here"
        hint="PNG or JPG, many at once. Use the same camera, angle and lighting as production."
      />
      {sent && (
        <div className="flex flex-col gap-2">
          <span className="text-sm text-muted">
            Uploading {sent.done} / {sent.total} photos…
          </span>
          <ProgressBar value={sent.done / sent.total} label="Upload progress" />
        </div>
      )}
      {building && (
        <p className="m-0 text-sm text-muted">Uploads are paused while the model builds.</p>
      )}
      <ErrorNote error={upload.error} />

      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <span className="font-semibold">{p.num_good_images} photos</span>
        <span className="text-sm text-muted">
          {p.num_good_images === 0
            ? `Add at least ${MIN_GOOD_IMAGES}`
            : p.num_new_images > 0
              ? `${p.num_new_images} not in the model yet`
              : 'All photos are in the model'}
        </span>
      </div>
      <ErrorNote error={images.error} />
      <ErrorNote error={remove.error} />
      {suspects.length > 0 && (
        <div
          role="status"
          className="flex flex-col gap-1 rounded-[14px] border-[2.5px] border-ink bg-sand-soft px-4 py-3 text-sm"
        >
          <span className="font-bold">
            ⚠ {suspects.length} photo{suspects.length > 1 ? 's look' : ' looks'} unusual (marked
            CHECK)
          </span>
          <span className="text-muted">
            Compared with the other photos, {suspects.length > 1 ? 'they score' : 'it scores'} like
            a defect. If you see a defect, delete the photo and build again, otherwise the model
            learns that defect as normal.
          </span>
        </div>
      )}
      {/* shortcut: thumbnails are the full uploaded files (lazy-loaded); add server-side
          thumbnails if products with hundreds of large photos feel slow */}
      <ul className="m-0 grid list-none grid-cols-[repeat(auto-fill,minmax(84px,1fr))] gap-2.5 p-0">
        {images.data?.map((img) => (
          <li
            key={img.id}
            className={`group relative aspect-square overflow-hidden rounded-[14px] bg-rock ${
              img.suspect ? 'border-defect' : 'border-ink'
            } ${img.id === p.cover_image_id || img.suspect ? 'border-[3.5px]' : 'border-2'}`}
          >
            <img
              src={api.imageUrl('reference', img.id)}
              alt={img.filename}
              loading="lazy"
              className="size-full object-cover"
            />
            <span className="absolute top-1.5 left-1.5 flex gap-1">
              {!img.in_model && (
                <span className="rounded-full bg-venice px-1.5 text-[10px] font-semibold text-paper">
                  NEW
                </span>
              )}
              {img.suspect && (
                <span
                  title={`Scores ${img.vet_score?.toFixed(2)} against the other photos: check it for a defect`}
                  className="rounded-full border border-ink bg-defect px-1.5 text-[10px] font-extrabold text-paper"
                >
                  CHECK
                </span>
              )}
            </span>
            <button
              type="button"
              onClick={() => confirmRemove(img)}
              disabled={remove.isPending || building}
              aria-label={`Delete ${img.filename}`}
              title="Delete photo"
              className={`absolute top-1.5 right-1.5 grid size-6 cursor-pointer place-items-center rounded-full border-2 border-ink bg-paper text-xs font-extrabold transition-opacity group-hover:opacity-100 focus-visible:opacity-100 ${
                img.suspect ? 'opacity-100' : 'opacity-0'
              }`}
            >
              ✕
            </button>
            {img.id === p.cover_image_id ? (
              <span className="absolute right-1.5 bottom-1.5 rounded-full border-2 border-ink bg-rock px-1.5 text-[10px] font-extrabold text-ink">
                COVER
              </span>
            ) : (
              <button
                type="button"
                onClick={() => setCover.mutate(img.id)}
                disabled={setCover.isPending}
                aria-label={`Use ${img.filename} as the product picture`}
                className="absolute inset-x-1.5 bottom-1.5 cursor-pointer rounded-lg border-2 border-ink bg-paper py-0.5 text-[11px] font-bold opacity-0 transition-opacity group-hover:opacity-100 focus-visible:opacity-100"
              >
                Set as cover
              </button>
            )}
          </li>
        ))}
      </ul>
    </section>
  )
}

const STAGES = [
  'Reading photos & extracting features',
  'Selecting the memory bank',
  'Checking each photo against the others',
  'Calibrating the threshold',
]

function ModelCard({ product: p }: { product: Product }) {
  const qc = useQueryClient()
  const job = useQuery({
    queryKey: ['build', p.id],
    queryFn: () => api.buildJob(p.id),
    enabled: p.status !== 'created', // never built: no job yet (avoids a 404 per visit)
    refetchInterval: p.status === 'building' ? 1000 : false,
  })
  const build = useMutation({
    mutationFn: (full: boolean) => api.build(p.id, full),
    onSuccess: (updated) => {
      qc.setQueryData(['product', p.id], updated)
      qc.invalidateQueries({ queryKey: ['build', p.id] })
      qc.invalidateQueries({ queryKey: ['products'] })
    },
  })
  const enough = p.num_good_images >= MIN_GOOD_IMAGES
  const zeroShot = p.status === 'ready' && p.detector === 'zero_shot'
  // a zero-shot model is never grown as a memory bank: new photos mean a full build
  const canAdd = p.status === 'ready' && p.detector === 'patchcore' && p.num_new_images > 0

  return (
    <Card aria-labelledby="build-title" className="flex flex-col gap-3.5">
      <h2 id="build-title" className="m-0 text-2xl font-extrabold tracking-tight">
        Model
      </h2>

      {p.status === 'building' ? (
        <BuildingState job={job.data ?? null} />
      ) : (
        <>
          {p.error && <ErrorNote error={p.error} />}
          {!enough ? (
            <p className="m-0 text-sm text-muted">
              The full model needs {MIN_GOOD_IMAGES} good photos (you have {p.num_good_images});
              50 or more gives fewer false alarms. Until then you can start with a{' '}
              <strong>zero-shot</strong> model: it needs 0–{MIN_GOOD_IMAGES - 1} photos (more is
              better) but makes more mistakes, so check results and mark wrong ones in History.
            </p>
          ) : zeroShot ? (
            <p className="m-0 text-sm text-muted">
              You now have enough photos for the full model, which is much more accurate than the
              zero-shot one in use.
            </p>
          ) : p.status === 'ready' && p.num_new_images === 0 ? (
            <p className="m-0 text-sm text-muted">
              The model is up to date. <Link to={`/products/${p.id}/inspect`}>Inspect a photo →</Link>
            </p>
          ) : p.status === 'ready' ? (
            <p className="m-0 text-sm text-muted">
              {p.num_new_images} photos are not in the model yet. Adding them is quick: old photos
              are not re‑processed.
            </p>
          ) : (
            <p className="m-0 text-sm text-muted">
              Ready to build from {p.num_good_images} photos. About 1–2 minutes per 100 photos.
            </p>
          )}
          <ErrorNote error={build.error} />
          {canAdd && (
            <Button disabled={build.isPending} onClick={() => build.mutate(false)}>
              Add {p.num_new_images} new photos to model
            </Button>
          )}
          {(p.status !== 'ready' || (zeroShot && (enough || p.num_new_images > 0))) && (
            <Button disabled={build.isPending} onClick={() => build.mutate(true)}>
              {enough ? 'Build model' : p.status === 'ready' ? 'Update zero-shot model' : 'Start with zero-shot'}
            </Button>
          )}
          {p.status === 'ready' && !zeroShot && (
            <Button
              variant="quiet"
              disabled={build.isPending}
              onClick={() => build.mutate(true)}
            >
              Rebuild from scratch
            </Button>
          )}
        </>
      )}

      {job.data && job.data.status !== 'building' && <LastBuild job={job.data} />}
    </Card>
  )
}

function BuildingState({ job }: { job: BuildJob | null }) {
  const pct = job?.progress ?? 0
  // stage boundaries match PatchCoreDetector.fit progress: extraction 0-50%, coreset 50-75%,
  // vetting 75-90% (incremental adds report 0-60-100%: the labels are approximate there)
  const stage = pct < 0.5 ? 0 : pct < 0.75 ? 1 : pct < 0.9 ? 2 : 3
  if (job?.mode === 'zero_shot') {
    return (
      <>
        <div className="flex justify-between text-sm">
          <span className="font-semibold">Encoding photos with CLIP (zero-shot)</span>
          <span className="font-mono text-venice">{Math.round(pct * 100)}%</span>
        </div>
        <ProgressBar value={pct} label="Build progress" />
      </>
    )
  }
  return (
    <>
      <div className="flex justify-between text-sm">
        <span className="font-semibold">{STAGES[stage]}</span>
        <span className="font-mono text-venice">{Math.round(pct * 100)}%</span>
      </div>
      <ProgressBar value={pct} label="Build progress" />
      <ol className="m-0 flex list-none flex-col gap-1.5 p-0 text-[13px] text-muted">
        {STAGES.map((label, i) => (
          <li key={label} className="flex items-center gap-2">
            <span
              aria-hidden="true"
              className={`size-2 rounded-full ${
                i < stage ? 'bg-venice' : i === stage ? 'bg-rock' : 'bg-sand'
              }`}
            />
            {label}
            <span className="sr-only">{i < stage ? '(done)' : i === stage ? '(running)' : ''}</span>
          </li>
        ))}
      </ol>
      <p className="m-0 text-[13px] text-muted">Inspection pauses while the model builds.</p>
    </>
  )
}

function LastBuild({ job }: { job: BuildJob }) {
  const secs = job.finished_at
    ? Math.round((Date.parse(job.finished_at) - Date.parse(job.started_at)) / 1000)
    : null
  const took = secs === null ? '—' : secs >= 60 ? `${Math.floor(secs / 60)} min ${secs % 60} s` : `${secs} s`
  return (
    <dl className="m-0 grid grid-cols-2 gap-x-4 gap-y-2.5 border-t-2 border-ink/20 pt-3 text-[13px]">
      <div>
        <dt className="text-muted">Last build</dt>
        <dd className="m-0 font-medium">
          {job.status === 'failed'
            ? 'Failed'
            : { full: 'Full', incremental: 'Added photos', zero_shot: 'Zero-shot' }[job.mode]} ·{' '}
          {took}
        </dd>
      </div>
      <div>
        <dt className="text-muted">Photos used</dt>
        <dd className="m-0 font-mono font-medium">{job.num_images}</dd>
      </div>
    </dl>
  )
}

function AutoCropCard({ product: p }: { product: Product }) {
  const qc = useQueryClient()
  const save = useMutation({
    mutationFn: (on: boolean) => api.updateProduct(p.id, { auto_crop: on }),
    onSuccess: (updated) => {
      qc.setQueryData(['product', p.id], updated)
      qc.invalidateQueries({ queryKey: ['good-images', p.id] })
      qc.invalidateQueries({ queryKey: ['products'] })
    },
  })
  const built = p.status === 'ready' || p.status === 'failed'
  return (
    <Card aria-labelledby="crop-title" className="flex flex-col gap-3">
      <h2 id="crop-title" className="m-0 text-2xl font-extrabold tracking-tight">
        Auto-crop
      </h2>
      <label className="flex items-start gap-2.5 text-sm">
        <input
          type="checkbox"
          checked={p.auto_crop}
          disabled={save.isPending || p.status === 'building'}
          onChange={(e) => {
            const on = e.target.checked
            if (!built || window.confirm('Changing auto-crop discards the current model. Build again afterwards?'))
              save.mutate(on)
          }}
          className="mt-0.5 size-4 flex-none accent-venice"
        />
        <span>
          <span className="font-medium">Find and crop the product before checking</span>
          <br />
          <span className="text-muted">
            For one product on a plain background: it may sit anywhere in the picture, and an
            empty frame shows "No product" instead of a defect.
          </span>
        </span>
      </label>
      <ErrorNote error={save.error} />
    </Card>
  )
}

function ThresholdCard({ product: p }: { product: Product }) {
  const qc = useQueryClient()
  const [value, setValue] = useState(p.threshold.toFixed(2))
  const [editedFor, setEditedFor] = useState(p.threshold)
  if (editedFor !== p.threshold) {
    // threshold changed elsewhere (e.g. a rebuild recalculated it): show the new value
    setEditedFor(p.threshold)
    setValue(p.threshold.toFixed(2))
  }
  const save = useMutation({
    mutationFn: (t: number) => api.updateProduct(p.id, { threshold: t }),
    onSuccess: (updated) => {
      qc.setQueryData(['product', p.id], updated)
      qc.invalidateQueries({ queryKey: ['products'] })
    },
  })
  const parsed = Number(value)
  const valid = value.trim() !== '' && Number.isFinite(parsed) && parsed > 0
  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (valid) save.mutate(parsed)
  }

  return (
    <Card aria-labelledby="thr-title" className="flex flex-col gap-3.5">
      <div className="flex items-baseline justify-between">
        <h2 id="thr-title" className="m-0 text-2xl font-extrabold tracking-tight">
          Threshold
        </h2>
        {p.status === 'ready' && <Badge tone="ok">{p.threshold.toFixed(2)}</Badge>}
      </div>
      {p.status !== 'ready' ? (
        <p className="m-0 text-[13px] text-muted">
          {p.status === 'building'
            ? 'Recalculated when the build finishes.'
            : 'Set automatically when the model is built.'}
        </p>
      ) : (
        <form onSubmit={submit} className="flex flex-col gap-1.5">
          <label htmlFor="thr" className="text-sm font-medium">
            Flag as defect when score ≥
          </label>
          <div className="flex gap-2">
            <input
              id="thr"
              type="number"
              step="0.01"
              min="0.01"
              value={value}
              onChange={(e) => setValue(e.target.value)}
              className="h-11 min-w-0 flex-1 rounded-[14px] border-[2.5px] border-ink bg-paper px-3 font-mono text-ink focus:outline-2 focus:outline-venice"
            />
            <Button
              type="submit"
              variant="secondary"
              disabled={!valid || save.isPending || parsed === p.threshold}
            >
              Save
            </Button>
          </div>
          <ErrorNote error={save.error} />
        </form>
      )}
      <p className="m-0 text-[13px] text-muted">
        Set automatically from the good photos (each scored against the others, mean + 3σ), then adjusted to the results you
        marked as false alarm or missed in History. Raise it for fewer false alarms, lower it to
        catch subtler defects. The next build recalculates it (your History marks still apply).
      </p>
    </Card>
  )
}
