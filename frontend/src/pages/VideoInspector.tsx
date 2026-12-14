// Video mode: live camera or an uploaded video file, any length.
// Camera: every frame is scored as soon as the previous answer is back (~2-3/s), with the
// verdict and heatmap drawn over the preview; recording collects those scores for the timeline.
// Uploaded video: ~2 frames/s sampled and scored in chunks. Either way only the worst frame
// is saved to history (one row per clip).
import { useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'
import { api, type InspectionResult, type Product } from '../api'
import { boxStyle, useColouredHeatmap } from '../components/heatmap'
import { HeatmapViewer } from '../components/HeatmapViewer'
import { Badge, Button, Card, Dropzone, ErrorNote, ProgressBar } from '../components/ui'
import { Verdict } from '../components/Verdict'

const STEP_S = 0.5 // seconds between sampled frames
const CHUNK = 4 // frames per request while recording (~2 s of video)
const MAX_SIDE = 384 // frames are downscaled: the model sees 256x256 anyway
// zero-shot (CLIP, ~3-10 s per frame on a CPU): uploaded video only, a few frames, 2 per request
const ZS_MIN_STEP_S = 2
const ZS_MAX_FRAMES = 12
const ZS_BATCH = 2
// auto-crop keeps only the product (~half the frame): send more pixels so the crop isn't upscaled
const MAX_SIDE_CROP = 768
const LIVE_MIN_GAP_MS = 330 // live: at most ~3 requests/s, keeps the CPU free for builds
const DEFECT_STREAK = 2 // live: frames in a row over the threshold before showing DEFECT
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))
// shortcut: every sampled frame stays in memory (~20 KB each, ~150 MB per hour of video);
// keep only suspicious frames if very long sessions become common

type Phase = 'idle' | 'live' | 'recording' | 'reading' | 'finishing' | 'done'

/** Grab the current picture of a <video> as a small JPEG. */
function grabFrame(video: HTMLVideoElement, maxSide = MAX_SIDE): Promise<Blob> {
  const scale = Math.min(1, maxSide / Math.max(video.videoWidth, video.videoHeight))
  const canvas = document.createElement('canvas')
  canvas.width = Math.round(video.videoWidth * scale)
  canvas.height = Math.round(video.videoHeight * scale)
  canvas.getContext('2d')?.drawImage(video, 0, 0, canvas.width, canvas.height)
  return new Promise((resolve, reject) =>
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('Could not read a frame'))), 'image/jpeg', 0.9),
  )
}

const fmt = (s: number) =>
  `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`

export function VideoInspector({ product: p }: { product: Product }) {
  const qc = useQueryClient()
  const frameSide = p.auto_crop ? MAX_SIDE_CROP : MAX_SIDE
  const zeroShot = p.detector === 'zero_shot'
  const [phase, setPhase] = useState<Phase>('idle')
  const [error, setError] = useState<string | null>(null)
  const [scores, setScores] = useState<Score[]>([])
  const [threshold, setThreshold] = useState(p.threshold)
  const [elapsed, setElapsed] = useState(0) // seconds recorded / read
  const [duration, setDuration] = useState<number | null>(null) // uploaded file only
  const [saved, setSaved] = useState<InspectionResult | null>(null)
  const [selected, setSelected] = useState<number | null>(null)
  const [stream, setStream] = useState<MediaStream | null>(null)
  // render copy of the captured frames (the refs below are for the async scoring code)
  const [clip, setClip] = useState<{ frames: Blob[]; times: number[] }>({ frames: [], times: [] })

  const frames = useRef<Blob[]>([])
  const scored = useRef<Score[]>([]) // same as `scores`, readable inside async code
  const times = useRef<number[]>([])
  const pending = useRef<Blob[]>([])
  const chain = useRef<Promise<void>>(Promise.resolve())
  const failed = useRef(false)
  const live = useRef<HTMLVideoElement>(null)
  const looping = useRef(false)
  const loopDone = useRef<Promise<void>>(Promise.resolve())
  const recStart = useRef<number | null>(null) // set while recording
  const [liveResult, setLiveResult] = useState<InspectionResult | null>(null)
  const [liveStats, setLiveStats] = useState({ fps: 0, latency: 0, streak: 0 })
  const [showHeat, setShowHeat] = useState(true)
  const [overlay, setOverlay] = useState<HTMLCanvasElement | null>(null)
  useColouredHeatmap(overlay, liveResult?.heatmap_png_base64)

  // camera preview + release on close/unmount
  useEffect(() => {
    if (live.current) live.current.srcObject = stream
    return () => stream?.getTracks().forEach((t) => t.stop())
  }, [stream])
  useEffect(
    () => () => {
      looping.current = false
    },
    [],
  )

  const reset = () => {
    frames.current = []
    scored.current = []
    times.current = []
    pending.current = []
    chain.current = Promise.resolve()
    failed.current = false
    setScores([])
    setClip({ frames: [], times: [] })
    setSaved(null)
    setSelected(null)
    setError(null)
    setElapsed(0)
    setDuration(null)
  }

  /** Queue frames for scoring; requests run one after another so scores stay in order. */
  const send = (force = false) => {
    if (!force && pending.current.length < CHUNK) return
    while (pending.current.length) {
      const batch = pending.current.splice(0, zeroShot ? ZS_BATCH : 32)
      chain.current = chain.current.then(async () => {
        if (failed.current) return
        try {
          const files = batch.map((b, i) => new File([b], `frame-${i}.jpg`, { type: 'image/jpeg' }))
          const r = await api.scoreFrames(p.id, files)
          setThreshold(r.threshold)
          scored.current.push(...r.scores.map((v, i) => (r.found[i] ? v : null)))
          setScores([...scored.current])
        } catch (e) {
          failed.current = true
          setError(e instanceof Error ? e.message : String(e))
        }
      })
    }
  }

  const addFrame = (blob: Blob, t: number) => {
    frames.current.push(blob)
    times.current.push(t)
    setClip({ frames: [...frames.current], times: [...times.current] })
    pending.current.push(blob)
    send()
  }

  /** Flush, wait for all scores, then save the worst frame as this clip's history row. */
  const finish = async (label: string) => {
    setPhase('finishing')
    send(true)
    await chain.current
    if (failed.current || frames.current.length === 0) {
      if (!frames.current.length) setError('No frames were captured.')
      setPhase('done')
      return
    }
    const worst = indexOfMax(scored.current)
    if (worst < 0) {
      setError('No product was seen in this clip (auto-crop found nothing in any frame).')
      setPhase('done')
      return
    }
    try {
      const t = times.current[worst]
      const file = new File([frames.current[worst]], `${label}-worst-at-${t.toFixed(1)}s.jpg`, {
        type: 'image/jpeg',
      })
      setSaved(await api.inspect(p.id, file))
      setSelected(worst)
      qc.invalidateQueries({ queryKey: ['inspections', p.id] })
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
    setPhase('done')
  }

  // ---- live camera ----
  const openCamera = async () => {
    reset()
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('This browser cannot open a camera here (it needs https or localhost).')
      return
    }
    try {
      setStream(
        await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'environment', width: { ideal: 1280 } },
          audio: false,
        }),
      )
      setPhase('live')
      runLive()
    } catch (e) {
      const name = e instanceof DOMException ? e.name : ''
      setError(
        name === 'NotAllowedError'
          ? 'Camera permission was denied. Allow it in the browser address bar and try again.'
          : name === 'NotFoundError'
            ? 'No camera was found on this device.'
            : `Could not open the camera${e instanceof Error ? `: ${e.message}` : ''}.`,
      )
    }
  }
  /** Score the newest camera frame, wait for the answer, repeat (no queue builds up). */
  const runLive = () => {
    if (looping.current) return
    looping.current = true
    loopDone.current = (async () => {
      let streak = 0
      let last = performance.now()
      while (looping.current) {
        const v = live.current
        if (!v || !v.videoWidth) {
          await sleep(100)
          continue
        }
        const blob = await grabFrame(v, frameSide)
        const t0 = performance.now()
        try {
          const file = new File([blob], 'live.jpg', { type: 'image/jpeg' })
          const r = await api.inspect(p.id, file, false)
          const now = performance.now()
          streak = r.found && r.is_defect ? streak + 1 : 0
          setLiveResult(r)
          setThreshold(r.threshold)
          setLiveStats({ fps: 1000 / (now - last), latency: now - t0, streak })
          last = now
          if (recStart.current !== null && looping.current) {
            const t = (t0 - recStart.current) / 1000
            frames.current.push(blob)
            times.current.push(t)
            scored.current.push(r.found ? r.score : null)
            setClip({ frames: [...frames.current], times: [...times.current] })
            setScores([...scored.current])
            setElapsed(t)
          }
        } catch (e) {
          setError(e instanceof Error ? e.message : String(e))
          looping.current = false
          break
        }
        await sleep(LIVE_MIN_GAP_MS - (performance.now() - t0))
      }
    })()
  }
  const stopLive = async () => {
    looping.current = false
    await loopDone.current
    setLiveResult(null)
  }

  const startRecording = () => {
    reset()
    recStart.current = performance.now()
    setPhase('recording')
  }
  const stopRecording = async () => {
    recStart.current = null
    await stopLive()
    setStream(null) // camera off, as asked: record, stop, then analyse
    await finish('camera')
  }
  const closeCamera = async () => {
    recStart.current = null
    await stopLive()
    setStream(null)
    setPhase('idle')
  }

  // ---- uploaded video ----
  const readVideo = async (file: File) => {
    reset()
    setStream(null)
    setPhase('reading')
    const url = URL.createObjectURL(file)
    const v = document.createElement('video')
    v.muted = true
    v.playsInline = true
    v.preload = 'auto'
    v.src = url
    try {
      await new Promise<void>((resolve, reject) => {
        v.onloadeddata = () => resolve()
        v.onerror = () => reject(new Error('This browser cannot play this video format (try MP4/H.264 or WebM).'))
      })
      if (!Number.isFinite(v.duration) || v.duration <= 0) {
        throw new Error('Could not read the video length.')
      }
      setDuration(v.duration)
      const step = zeroShot ? Math.max(ZS_MIN_STEP_S, v.duration / ZS_MAX_FRAMES) : STEP_S
      for (let t = 0; t < v.duration && !failed.current; t += step) {
        v.currentTime = t
        await new Promise((r) => v.addEventListener('seeked', r, { once: true }))
        addFrame(await grabFrame(v, frameSide), t)
        setElapsed(t)
      }
      await finish(file.name.replace(/\.[^.]+$/, '') || 'video')
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      setPhase('idle')
    } finally {
      URL.revokeObjectURL(url)
    }
  }

  const busy = phase === 'recording' || phase === 'reading' || phase === 'finishing'

  return (
    <div className="flex flex-wrap items-start gap-6">
      <section
        aria-label="Video"
        className="flex min-w-0 flex-[999_1_520px] flex-col gap-4 card-block p-5"
      >
        {(phase === 'live' || phase === 'recording') && (
          <>
            <div className="relative overflow-hidden rounded-[18px] border-[3px] border-ink bg-ink">
              <video ref={live} autoPlay muted playsInline aria-label="Camera preview" className="block w-full" />
              {/* heatmap of the last scored frame (~0.3 s old), stretched over the whole picture */}
              <canvas
                ref={setOverlay}
                aria-hidden="true"
                className="pointer-events-none absolute"
                style={{
                  ...boxStyle(liveResult?.crop_box),
                  opacity: showHeat && liveResult?.found ? 0.55 : 0,
                }}
              />
              <LiveBadge result={liveResult} streak={liveStats.streak} />
              {liveResult && (
                <span className="absolute bottom-3 left-3 rounded-full bg-ink/75 px-3 py-1 font-mono text-xs text-paper">
                  {liveStats.fps.toFixed(1)} fps · {Math.round(liveStats.latency)} ms
                </span>
              )}
              {phase === 'recording' && (
                <span className="absolute top-3 left-3 inline-flex items-center gap-2 rounded-full bg-ink/75 px-3 py-1 font-mono text-sm text-paper">
                  <span className="size-2.5 animate-pulse rounded-full bg-[#E5484D]" aria-hidden="true" />
                  REC {fmt(elapsed)}
                </span>
              )}
            </div>
            <div className="flex flex-wrap gap-2">
              {phase === 'live' ? (
                <>
                  <Button onClick={startRecording}>Start recording</Button>
                  <Button variant="quiet" onClick={closeCamera}>
                    Close camera
                  </Button>
                </>
              ) : (
                <Button onClick={stopRecording}>Stop &amp; analyse</Button>
              )}
              <span className="self-center text-sm text-muted" aria-live="polite">
                {phase === 'recording'
                  ? `${scores.length} frames checked`
                  : 'Checking live. Record to keep a timeline and save the worst frame.'}
              </span>
              <label className="ml-auto flex items-center gap-2 self-center text-sm">
                <input
                  type="checkbox"
                  checked={showHeat}
                  onChange={(e) => setShowHeat(e.target.checked)}
                  className="size-4 accent-venice"
                />
                Heatmap
              </label>
            </div>
          </>
        )}

        {phase === 'idle' && (
          <div className="grid gap-4 md:grid-cols-2">
            {zeroShot ? (
              <Card className="flex flex-col gap-2 text-[13px] text-muted">
                <h2 className="m-0 text-base font-semibold text-ink">Slow mode (zero-shot)</h2>
                <p className="m-0">
                  This product uses the zero-shot model, which takes several seconds per frame on a
                  CPU. A video is checked on up to {ZS_MAX_FRAMES} frames (one every{' '}
                  {ZS_MIN_STEP_S} s or more), so a 30 s clip takes about 1-2 minutes. A defect that
                  shows only briefly can fall between two frames.
                </p>
                <p className="m-0 rounded-xl border-2 border-ink bg-sand-soft px-3 py-2 font-medium text-ink">
                  Weaker than photo inspection: video frames are smaller and sparser, and the
                  zero-shot model is already less accurate. Use it for a quick look, then confirm a
                  suspicious frame with a photo.
                </p>
                <p className="m-0">Live camera needs the full model (20+ good photos).</p>
              </Card>
            ) : (
            <Card className="flex flex-col items-start gap-3">
              <h2 className="m-0 text-base font-semibold">Live camera</h2>
              <p className="m-0 text-[13px] text-muted">
                See OK / Defect and the heatmap live. Record as long as you like to keep a timeline.
              </p>
              <Button variant="secondary" onClick={openCamera}>
                Open camera
              </Button>
            </Card>
            )}
            <Dropzone
              onFiles={([f]) => readVideo(f)}
              accept="video/*"
              title="Upload a video"
              hint="MP4 or WebM, any length. One product in view."
              action="Choose video"
            />
          </div>
        )}

        {(phase === 'reading' || phase === 'finishing') && (
          <div className="flex flex-col gap-2" aria-live="polite">
            <span className="text-sm font-semibold">
              {phase === 'finishing'
                ? `Scoring frames: ${scores.length} of ${clip.frames.length}`
                : `Reading the video: ${fmt(elapsed)} / ${fmt(duration ?? 0)}`}
            </span>
            {/* reading is fast; afterwards the bar follows the scoring, which is the slow part */}
            <ProgressBar
              value={
                phase === 'finishing'
                  ? clip.frames.length
                    ? scores.length / clip.frames.length
                    : 0
                  : duration
                    ? elapsed / duration
                    : 0
              }
              label="Video progress"
            />
            <span className="text-[13px] text-muted">
              {scores.length} of {clip.frames.length} frames scored
              {zeroShot && clip.frames.length > scores.length
                ? ` · zero-shot takes ~3-10 s per frame: about ${Math.ceil(
                    ((clip.frames.length - scores.length) * 6) / 60,
                  )} min left`
                : ''}
            </span>
          </div>
        )}

        {zeroShot && scores.length > 0 && (
          <p className="m-0 flex flex-wrap items-center gap-2 text-[13px] text-muted">
            <Badge tone="warn">Low confidence</Badge>
            Zero-shot video check: fewer, smaller frames than a photo. Confirm defects with a photo.
          </p>
        )}
        {scores.length > 0 && (
          <Timeline
            scores={scores}
            times={clip.times}
            threshold={threshold}
            selected={selected}
            onSelect={phase === 'done' ? setSelected : undefined}
          />
        )}

        {phase === 'done' && selected !== null && clip.frames[selected] && (
          <FramePreview
            key={selected}
            productId={p.id}
            frame={clip.frames[selected]}
            time={clip.times[selected]}
            saved={selected === indexOfMax(scores) ? saved : null}
            noProduct={scores[selected] === null}
          />
        )}

        <ErrorNote error={error} />
        {phase === 'done' && (
          <Button
            variant="secondary"
            className="self-start"
            onClick={() => {
              reset()
              setPhase('idle')
            }}
          >
            New video
          </Button>
        )}
      </section>

      <aside className="flex min-w-0 flex-[1_1_340px] flex-col gap-4">
        {saved ? (
          <Verdict
            score={saved.score}
            threshold={saved.threshold}
            isDefect={saved.is_defect}
            okText="No frame looks defective"
            note={`Worst of ${scores.length} frames, saved to history.`}
          />
        ) : (
          <Card className="text-sm text-muted">
            {busy
              ? 'Scoring frames as they come in…'
              : 'The clip is judged by its worst frame: Defect if any moment crosses the threshold. The worst frame is saved to history.'}
          </Card>
        )}
        {scores.length > 0 && <ClipStats scores={scores} threshold={threshold} times={clip.times} />}
      </aside>
    </div>
  )
}

/** Live verdict over the camera; one frame over the threshold is only "suspicious". */
function LiveBadge({ result, streak }: { result: InspectionResult | null; streak: number }) {
  if (!result) {
    return (
      <span className="absolute top-3 right-3 rounded-full bg-ink/75 px-3 py-1 text-sm text-paper">
        Starting…
      </span>
    )
  }
  const [label, cls] = !result.found
    ? ['No product', 'bg-paper text-ink']
    : streak >= DEFECT_STREAK
      ? ['DEFECT', 'bg-terra text-paper']
      : result.is_defect
        ? ['Suspicious', 'bg-[#E3A857] text-ink']
        : ['OK', 'bg-rock text-ink']
  return (
    <span
      role="status"
      className={`absolute top-3 right-3 rounded-full border-[2.5px] border-ink px-4 py-1.5 font-extrabold shadow-block-sm ${cls}`}
    >
      {label}
      {result.found && ` · ${result.score.toFixed(2)}`}
    </span>
  )
}

type Score = number | null // null: no product in that frame

/** Index of the highest score, ignoring frames without a product; -1 when there is none. */
const indexOfMax = (xs: Score[]) =>
  xs.reduce<number>((best, x, i) => (x !== null && (best < 0 || x > (xs[best] as number)) ? i : best), -1)

function ClipStats({ scores, threshold, times }: { scores: Score[]; threshold: number; times: number[] }) {
  const seen = scores.filter((s) => s !== null)
  const bad = seen.filter((s) => s >= threshold).length
  const worst = indexOfMax(scores)
  const missing = scores.length - seen.length
  return (
    <Card className="grid grid-cols-2 gap-x-4 gap-y-3 text-[13px]">
      <div>
        <div className="text-muted">Frames checked</div>
        <div className="font-mono text-base font-medium">
          {seen.length}
          {missing > 0 && <span className="text-sm text-muted"> (+{missing} no product)</span>}
        </div>
      </div>
      <div>
        <div className="text-muted">Frames over threshold</div>
        <div className={`font-mono text-base font-medium ${bad ? 'text-defect' : ''}`}>{bad}</div>
      </div>
      <div>
        <div className="text-muted">Worst moment</div>
        <div className="font-mono text-base font-medium">{worst < 0 ? '—' : fmt(times[worst])}</div>
      </div>
      <div>
        <div className="text-muted">Worst score</div>
        <div className="font-mono text-base font-medium">{worst < 0 ? '—' : scores[worst]?.toFixed(2)}</div>
      </div>
    </Card>
  )
}

/** Score over time; bars above the threshold line are defects. Click or use the slider. */
function Timeline({
  scores,
  times,
  threshold,
  selected,
  onSelect,
}: {
  scores: Score[]
  times: number[]
  threshold: number
  selected: number | null
  onSelect?: (i: number) => void
}) {
  const top = Math.max(threshold * 1.6, ...scores.map((s) => s ?? 0)) * 1.05
  const n = scores.length
  const W = 1000
  const H = 120
  const bw = W / n
  const pick = (clientX: number, el: Element) => {
    const r = el.getBoundingClientRect()
    onSelect?.(Math.min(n - 1, Math.max(0, Math.floor(((clientX - r.left) / r.width) * n))))
  }
  return (
    <div className="flex flex-col gap-2">
      <div className="flex justify-between text-[13px] text-muted">
        <span>Anomaly score over time</span>
        <span>{fmt(times[n - 1] ?? 0)}</span>
      </div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="none"
        role="img"
        aria-label={`Scores of ${n} frames; ${scores.filter((s) => s !== null && s >= threshold).length} above the threshold, ${scores.filter((s) => s === null).length} without a product`}
        className={`h-[120px] w-full rounded-[14px] border-[2.5px] border-ink bg-paper ${onSelect ? 'cursor-pointer' : ''}`}
        onClick={(e) => pick(e.clientX, e.currentTarget)}
      >
        {scores.map((s, i) => {
          const v = s ?? top * 0.04 // no product: a short grey stub
          return (
            <rect
              key={i}
              x={i * bw}
              y={H - (v / top) * H}
              width={Math.max(bw - (n < 200 ? 1 : 0), 0.5)}
              height={(v / top) * H}
              fill={i === selected ? '#1F3442' : s === null ? '#B7AE9A' : s >= threshold ? '#9A3F2A' : '#84B3CE'}
            />
          )
        })}
        <line
          x1={0}
          x2={W}
          y1={H - (threshold / top) * H}
          y2={H - (threshold / top) * H}
          stroke="#16587B"
          strokeWidth={2}
          strokeDasharray="8 6"
          vectorEffect="non-scaling-stroke"
        />
      </svg>
      {onSelect && (
        <label className="flex items-center gap-3 text-sm">
          <span className="flex-none font-medium">Frame</span>
          <input
            type="range"
            min={0}
            max={n - 1}
            value={selected ?? 0}
            onChange={(e) => onSelect(Number(e.target.value))}
            className="h-11 flex-1 accent-venice"
          />
          <span className="w-24 text-right font-mono text-muted">
            {selected === null
              ? ''
              : `${fmt(times[selected])} · ${scores[selected]?.toFixed(2) ?? 'no product'}`}
          </span>
        </label>
      )}
    </div>
  )
}

/** One frame with its heatmap; non-saved frames are previewed with save=false (debounced). */
function FramePreview({
  productId,
  frame,
  time,
  saved,
  noProduct = false,
}: {
  productId: string
  frame: Blob
  time: number
  saved: InspectionResult | null
  noProduct?: boolean
}) {
  const [url, setUrl] = useState<string | null>(null)
  const [result, setResult] = useState<InspectionResult | null>(saved)
  const [error, setError] = useState<unknown>(null)
  useEffect(() => {
    // created and revoked in the same effect: survives StrictMode's mount/unmount/mount
    const u = URL.createObjectURL(frame)
    // oxlint-disable-next-line react/set-state-in-effect -- syncing with an external resource (blob URL)
    setUrl(u)
    return () => URL.revokeObjectURL(u)
  }, [frame])
  useEffect(() => {
    if (saved) return
    let cancelled = false
    const t = window.setTimeout(() => {
      api
        .inspect(productId, new File([frame], 'frame.jpg', { type: 'image/jpeg' }), false)
        .then((r) => !cancelled && setResult(r))
        .catch((e) => !cancelled && setError(e))
    }, 250) // dragging the slider should not fire a request per step
    return () => {
      cancelled = true
      window.clearTimeout(t)
    }
  }, [productId, frame, saved])
  return (
    <div className="flex flex-col gap-3">
      <span className="text-sm text-muted">
        Frame at <span className="font-mono">{fmt(time)}</span>
        {result?.found && ` · score ${result.score.toFixed(2)}${result.is_defect ? ' (defect)' : ''}`}
        {(noProduct || result?.found === false) && ' · no product found by auto-crop'}
      </span>
      {url && (
        <HeatmapViewer
          photoUrl={url}
          heatmap={result?.heatmap_png_base64 || undefined}
          cropBox={result?.crop_box}
          alt={`Video frame at ${fmt(time)}`}
        />
      )}
      <ErrorNote error={error} />
    </div>
  )
}
