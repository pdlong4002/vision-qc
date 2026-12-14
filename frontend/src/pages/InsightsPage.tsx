// Insights: how the model separates good from defective photos.
// Two series (OK / Defect) on paper: #1F6FB0 and #C4553A pass the CVD + contrast checks.
import { useQuery } from '@tanstack/react-query'
import { useState, type ReactNode } from 'react'
import { Link } from 'react-router'
import { api, type Drift, type ProductStats } from '../api'
import { LEGEND, useColouredHeatmap } from '../components/heatmap'
import { Card, ErrorNote } from '../components/ui'
import { useProduct } from './productContext'

const OK = '#1F6FB0'
const DEFECT = '#C4553A'
const H = 150

export function InsightsPage() {
  const p = useProduct()
  const stats = useQuery({ queryKey: ['stats', p.id], queryFn: () => api.stats(p.id) })

  if (stats.isPending) return <p className="m-0 text-muted">Loading insights…</p>
  if (stats.error) return <ErrorNote error={stats.error} />
  const s = stats.data
  if (s.total === 0) {
    return (
      <p className="m-0 rounded-[22px] border-[3px] border-dashed border-ink bg-paper p-6 text-center text-muted">
        No inspections yet, so nothing to analyse.{' '}
        <Link to={`/products/${p.id}/inspect`}>Inspect a photo →</Link>
      </p>
    )
  }
  const rate = s.defects / s.total

  return (
    <>
      <div className="grid grid-cols-[repeat(auto-fit,minmax(180px,1fr))] gap-5">
        <Stat label="Inspections" value={String(s.total)} />
        <Stat label="Defects" value={String(s.defects)} tone={s.defects ? 'defect' : undefined} />
        <Stat label="Defect rate" value={`${(rate * 100).toFixed(1)}%`} />
        <Stat
          label="Mean score"
          value={(s.mean_score ?? 0).toFixed(2)}
          note={`threshold ${s.threshold.toFixed(2)}`}
        />
      </div>

      {s.drift && <DriftCard d={s.drift} />}

      <Card className="flex flex-col gap-3">
        <ChartHeader
          title="Score distribution"
          sub="How far each inspection scored from normal. A clear gap between the colours around the threshold means the model separates good from defective well."
        />
        <Histogram s={s} />
        {(s.false_alarms > 0 || s.missed > 0) && (
          <p className="m-0 text-sm text-muted">
            You marked {s.false_alarms} false alarm{s.false_alarms === 1 ? '' : 's'} and{' '}
            {s.missed} missed defect{s.missed === 1 ? '' : 's'} in History; the threshold follows
            those marks.
          </p>
        )}
      </Card>

      {s.daily.length > 0 && (
        <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,420px),1fr))] gap-5">
          <Card className="flex flex-col gap-3">
            <ChartHeader
              title="Inspections per day"
              sub="Bar height = inspections; the defect share sits on top."
            />
            <DailyBars s={s} />
          </Card>
          <Card className="flex flex-col gap-3">
            <ChartHeader
              title="Median score per day"
              sub="A steady climb towards the threshold usually means the lighting or camera changed."
              legend={false}
            />
            <DailyMedian s={s} />
          </Card>
        </div>
      )}

      <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,420px),1fr))] items-start gap-5">
        <DefectMapCard />
        <ReportCard />
      </div>
    </>
  )
}

function Stat({ label, value, tone, note }: { label: string; value: string; tone?: 'defect'; note?: string }) {
  return (
    <div className="card-block flex flex-col gap-1 px-5 py-4">
      <span className="text-[13px] text-muted">{label}</span>
      <span className={`font-mono text-[34px] leading-tight ${tone === 'defect' ? 'text-defect' : ''}`}>
        {value}
      </span>
      {note && <span className="text-xs text-muted">{note}</span>}
    </div>
  )
}

function DriftCard({ d }: { d: Drift }) {
  const view = {
    ok: { icon: '✓', title: 'Scores are stable', tone: 'bg-rock' },
    drift: { icon: '⚠', title: 'Scores are drifting up', tone: 'bg-sand-soft' },
    not_enough_data: { icon: '…', title: 'Not enough recent inspections', tone: 'bg-paper' },
  }[d.status]
  return (
    <section
      aria-labelledby="drift-title"
      className={`card-block flex flex-wrap items-center gap-x-6 gap-y-2 px-5 py-4 ${view.tone}`}
    >
      <span aria-hidden="true" className="text-3xl font-extrabold">
        {view.icon}
      </span>
      <div className="flex min-w-0 flex-[1_1_300px] flex-col gap-0.5">
        <h2 id="drift-title" className="m-0 text-xl font-extrabold tracking-tight">
          {view.title}
        </h2>
        <p className="m-0 text-sm text-muted">
          {d.status === 'not_enough_data'
            ? `Drift is checked once ${d.needed} photos have been inspected since the last build (${d.recent} so far).`
            : d.status === 'drift'
              ? 'Recent photos score well above the good photos the model learned from, so false alarms will follow. Check the lighting, camera position and focus; if the change is intended, add new good photos and build again.'
              : 'Recent photos score like the good photos the model learned from.'}
        </p>
      </div>
      {d.recent_low !== null && (
        <dl className="m-0 flex gap-6 font-mono text-sm">
          <div>
            <dt
              className="font-sans text-xs text-muted"
              title="25th percentile: a quarter of recent photos score below it. Defects barely move it; a lighting change moves it a lot."
            >
              Typical low of last {d.recent}
            </dt>
            <dd className="m-0 text-lg">{d.recent_low.toFixed(2)}</dd>
          </div>
          <div>
            <dt className="font-sans text-xs text-muted">Good photos at build</dt>
            <dd className="m-0 text-lg">{d.baseline_mean.toFixed(2)}</dd>
          </div>
          <div>
            <dt className="font-sans text-xs text-muted">Alert above</dt>
            <dd className="m-0 text-lg">{d.alert_above.toFixed(2)}</dd>
          </div>
        </dl>
      )}
    </section>
  )
}

const shortDay = (day: string) =>
  new Date(`${day}T00:00:00`).toLocaleDateString(undefined, { day: 'numeric', month: 'short' })

// chart frame: margins hold the axis numbers; children draw in plot coords (0..plotW(w), 0..H).
// Each chart's viewBox width `w` is close to its on-screen width so 12px text stays ~12px.
const ML = 44
const MR = 10
const MT = 20 // room for value labels above the tallest mark
const MB = 24
const plotW = (w: number) => w - ML - MR
const WIDE = 1040 // full-width card
const HALF = 500 // half-width card
const INK = '#1F3442'

/** Round axis ticks from 0 (steps of 1, 2, 2.5, 5 x 10^k); the last tick is >= max. */
function niceTicks(max: number, integer = false, count = 4): number[] {
  const raw = Math.max(max, integer ? 1 : 1e-6) / count
  const mag = 10 ** Math.floor(Math.log10(raw))
  let step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((v) => v >= raw) ?? 10 * mag
  if (integer) step = Math.max(1, Math.ceil(step))
  const ticks = [0]
  while (ticks[ticks.length - 1] < max) ticks.push(+(ticks[ticks.length - 1] + step).toFixed(6))
  return ticks
}

/** Every label when few, otherwise about `max` evenly spaced ones (always the last). */
const sparse = <T,>(items: T[], max = 8) => {
  const every = Math.ceil(items.length / max)
  return items.filter((_, i) => i % every === 0 || i === items.length - 1)
}

function Frame({
  w,
  label,
  yTicks,
  yFormat,
  yTitle,
  xLabels,
  children,
}: {
  w: number
  label: string
  yTicks: number[]
  yFormat: (v: number) => string
  yTitle: string
  xLabels: { x: number; text: string }[]
  children: ReactNode
}) {
  const top = yTicks[yTicks.length - 1]
  return (
    <svg viewBox={`0 0 ${w} ${MT + H + MB}`} className="h-auto w-full" role="img" aria-label={label}>
      <g className="font-mono text-muted" fill="currentColor" fontSize={12}>
        <text x={0} y={10}>
          {yTitle}
        </text>
        {yTicks.map((t) => {
          const y = MT + H - (t / top) * H
          return (
            <g key={t}>
              <line x1={ML} x2={w - MR} y1={y} y2={y} stroke={INK} strokeOpacity={0.12} />
              <text x={ML - 6} y={y} dy="0.32em" textAnchor="end">
                {yFormat(t)}
              </text>
            </g>
          )
        })}
        {xLabels.map((l, i) => (
          <text key={i} x={ML + l.x} y={MT + H + 17} textAnchor="middle">
            {l.text}
          </text>
        ))}
      </g>
      <g transform={`translate(${ML},${MT})`}>
        {children}
        <line x1={0} x2={plotW(w)} y1={H + 1} y2={H + 1} stroke={INK} strokeWidth={2} />
      </g>
    </svg>
  )
}

function DailyBars({ s }: { s: ProductStats }) {
  const yTicks = niceTicks(Math.max(...s.daily.map((d) => d.total)), true)
  const top = yTicks[yTicks.length - 1]
  const bw = plotW(HALF) / Math.max(s.daily.length, 7) // few days: keep bars from getting huge
  return (
    <figure className="m-0">
      <Frame
        w={HALF}
        label={`Inspections per day over ${s.daily.length} days`}
        yTicks={yTicks}
        yFormat={String}
        yTitle="inspections"
        xLabels={sparse(s.daily.map((d, i) => ({ x: (i + 0.5) * bw, text: shortDay(d.day) })))}
      >
        {s.daily.map((d, i) => (
          <Stacked
            key={d.day}
            x={i * bw + 2}
            width={bw - 4}
            ok={d.total - d.defects}
            defect={d.defects}
            top={top}
            showTotal
            label={`${shortDay(d.day)}: ${d.total} inspections, ${d.defects} defects (${((d.defects / d.total) * 100).toFixed(0)}%)`}
          />
        ))}
      </Frame>
    </figure>
  )
}

function DailyMedian({ s }: { s: ProductStats }) {
  // 15% headroom: the value labels above the points stay clear of the top tick
  const yTicks = niceTicks(1.15 * Math.max(s.threshold, ...s.daily.map((d) => d.median_score)))
  const PW = plotW(HALF)
  const top = yTicks[yTicks.length - 1]
  const n = s.daily.length
  const x = (i: number) => (n === 1 ? PW / 2 : 16 + (i * (PW - 32)) / (n - 1))
  const y = (v: number) => H - (v / top) * H
  const ty = y(s.threshold)
  return (
    <figure className="m-0">
      <Frame
        w={HALF}
        label={`Median score per day over ${n} days, threshold ${s.threshold.toFixed(2)}`}
        yTicks={yTicks}
        yFormat={(v) => v.toFixed(1)}
        yTitle="score"
        xLabels={sparse(s.daily.map((d, i) => ({ x: x(i), text: shortDay(d.day) })))}
      >
        <line x1={0} x2={PW} y1={ty} y2={ty} stroke={INK} strokeWidth={2} strokeDasharray="6 5" />
        <text x={PW} y={ty - 5} textAnchor="end" fontSize={12} className="font-mono" fill={INK}>
          threshold {s.threshold.toFixed(2)}
        </text>
        <polyline
          points={s.daily.map((d, i) => `${x(i)},${y(d.median_score)}`).join(' ')}
          fill="none"
          stroke={OK}
          strokeWidth={2}
          strokeLinejoin="round"
        />
        {s.daily.map((d, i) => (
          <g key={d.day}>
            <title>{`${shortDay(d.day)}: median ${d.median_score.toFixed(2)} (${d.total} inspections)`}</title>
            <circle cx={x(i)} cy={y(d.median_score)} r={4.5} fill={OK} stroke="#FBF7EE" strokeWidth={2} />
            {n <= 14 && (
              <text
                x={x(i)}
                y={y(d.median_score) - 9}
                textAnchor="middle"
                fontSize={12}
                className="font-mono"
                fill={INK}
              >
                {d.median_score.toFixed(2)}
              </text>
            )}
            {/* wide invisible hit area */}
            <rect x={x(i) - PW / n / 2} y={0} width={PW / n} height={H} fill="transparent" />
          </g>
        ))}
      </Frame>
    </figure>
  )
}

function DefectMapCard() {
  const p = useProduct()
  const map = useQuery({ queryKey: ['defect-map', p.id], queryFn: () => api.defectMap(p.id) })
  const [canvas, setCanvas] = useState<HTMLCanvasElement | null>(null)
  useColouredHeatmap(canvas, map.data?.png_base64 || undefined)
  // the backend sends the cover photo in the heatmap's frame (cropped when auto-crop is on)
  const photo = map.data?.photo_jpeg_base64 ? `data:image/jpeg;base64,${map.data.photo_jpeg_base64}` : null
  return (
    <Card className="flex flex-col gap-3">
      <div className="flex max-w-[640px] flex-col gap-1">
        <h2 className="m-0 text-2xl font-extrabold tracking-tight">Where defects appear</h2>
        <p className="m-0 text-sm text-muted">
          Average heatmap of the defects found
          {p.auto_crop ? ', as a position on the cropped product' : ''}. Hot areas are where
          defects keep showing up: a recurring machine fault, a worn tool, a dirty lens. Photos
          you marked as false alarm are left out.
        </p>
      </div>
      <ErrorNote error={map.error} />
      {map.data &&
        (map.data.count === 0 ? (
          <p className="m-0 text-sm text-muted">
            No defects with a saved heatmap yet (heatmaps are kept for inspections made from now
            on).
          </p>
        ) : map.data.spread ? (
          <p className="m-0 text-sm text-muted">
            The {map.data.count} defects are spread all over the product: no area keeps coming
            back.
          </p>
        ) : (
          <>
            {/* the photo alone, then the same photo with the heatmap: easier to read side by side */}
            <div className="grid max-w-[460px] grid-cols-2 gap-3">
              {photo && (
                <figure className="m-0 flex flex-col gap-1">
                  <img
                    src={photo}
                    alt={`${p.name} reference photo`}
                    className="aspect-square w-full rounded-[14px] border-[3px] border-ink object-fill"
                  />
                  <figcaption className="text-xs text-muted">
                    Product photo{p.auto_crop ? ' (cropped, as the model sees it)' : ''}
                  </figcaption>
                </figure>
              )}
              <figure className="m-0 flex flex-col gap-1">
                <div className="relative aspect-square w-full overflow-hidden rounded-[14px] border-[3px] border-ink bg-ink">
                  {photo && (
                    <img
                      src={photo}
                      alt=""
                      className="absolute inset-0 size-full object-fill opacity-70"
                    />
                  )}
                  <canvas
                    ref={setCanvas}
                    role="img"
                    aria-label={`Average defect heatmap over ${map.data.count} defects`}
                    className="absolute inset-0 size-full"
                  />
                </div>
                <figcaption className="text-xs text-muted">
                  Where defects appear{p.auto_crop ? ' (cropped product)' : ''}
                </figcaption>
              </figure>
            </div>
            <div className="flex max-w-[460px] items-center gap-2.5 text-xs text-muted">
              <span>rare</span>
              <span aria-hidden="true" className="h-2 flex-1 rounded-full" style={{ background: LEGEND }} />
              <span>frequent</span>
            </div>
            <p className="m-0 text-xs text-muted">Based on {map.data.count} defects.</p>
          </>
        ))}
    </Card>
  )
}

function ChartHeader({ title, sub, legend = true }: { title: string; sub: string; legend?: boolean }) {
  return (
    <div className="flex flex-wrap items-start justify-between gap-3">
      <div className="flex max-w-[640px] flex-col gap-1">
        <h2 className="m-0 text-2xl font-extrabold tracking-tight">{title}</h2>
        <p className="m-0 text-sm text-muted">{sub}</p>
      </div>
      {legend && <Legend />}
    </div>
  )
}

function Legend() {
  return (
      <div className="flex gap-4 text-sm font-bold" aria-hidden="true">
        <span className="flex items-center gap-1.5">
          <span className="size-3 rounded-sm" style={{ background: OK }} /> OK
        </span>
        <span className="flex items-center gap-1.5">
          <span className="size-3 rounded-sm" style={{ background: DEFECT }} /> Defect
        </span>
      </div>
  )
}

/** Stacked bars: OK at the bottom, defect on top; a 2px paper gap separates the segments. */
function Stacked({
  x,
  width,
  ok,
  defect,
  top,
  label,
  showTotal = false,
}: {
  x: number
  width: number
  ok: number
  defect: number
  top: number
  label: string
  showTotal?: boolean // number above the bar
}) {
  const hOk = (ok / top) * H
  const hBad = (defect / top) * H
  return (
    <g>
      <title>{label}</title>
      {ok > 0 && <rect x={x} y={H - hOk} width={width} height={hOk} rx={3} fill={OK} />}
      {defect > 0 && (
        <rect x={x} y={H - hOk - hBad} width={width} height={Math.max(hBad - (ok ? 2 : 0), 1)} rx={3} fill={DEFECT} />
      )}
      {showTotal && ok + defect > 0 && (
        <text
          x={x + width / 2}
          y={H - hOk - hBad - 5}
          textAnchor="middle"
          fontSize={12}
          className="font-mono"
          fill={INK}
        >
          {ok + defect}
        </text>
      )}
      {/* wide invisible hit area so the tooltip works on thin bars too */}
      <rect x={x} y={0} width={width} height={H} fill="transparent" />
    </g>
  )
}

function Histogram({ s }: { s: ProductStats }) {
  const n = s.ok_hist.length
  const lo = s.bin_edges[0]
  const hi = s.bin_edges[n]
  const yTicks = niceTicks(Math.max(...s.ok_hist.map((v, i) => v + s.defect_hist[i])), true)
  const top = yTicks[yTicks.length - 1]
  const PW = plotW(WIDE)
  const bw = PW / n
  const tx = ((s.threshold - lo) / (hi - lo)) * PW
  return (
    <figure className="m-0 flex flex-col gap-1">
      <Frame
        w={WIDE}
        label={`Score histogram: ${s.total - s.defects} OK and ${s.defects} defective inspections, threshold ${s.threshold.toFixed(2)}`}
        yTicks={yTicks}
        yFormat={String}
        yTitle="inspections"
        xLabels={s.bin_edges
          .map((e, i) => ({ x: i * bw, text: e.toFixed(1) }))
          .filter((_, i) => i % 4 === 0)}
      >
        {s.ok_hist.map((ok, i) => (
          <Stacked
            key={i}
            x={i * bw + 2}
            width={bw - 4}
            ok={ok}
            defect={s.defect_hist[i]}
            top={top}
            showTotal
            label={`Score ${s.bin_edges[i].toFixed(2)}–${s.bin_edges[i + 1].toFixed(2)}: ${ok} OK, ${s.defect_hist[i]} defect`}
          />
        ))}
        <line x1={tx} x2={tx} y1={-6} y2={H} stroke={INK} strokeWidth={2} strokeDasharray="6 5" />
        <text
          x={tx + 6}
          y={4}
          textAnchor={tx > PW - 140 ? 'end' : 'start'}
          dx={tx > PW - 140 ? -12 : 0}
          fontSize={12}
          className="font-mono"
          fill={INK}
        >
          threshold {s.threshold.toFixed(2)}
        </text>
      </Frame>
      <figcaption className="text-center font-mono text-xs text-muted">score →</figcaption>
    </figure>
  )
}

const today = () => new Date(Date.now() - new Date().getTimezoneOffset() * 60_000).toISOString().slice(0, 10)

/** One day's printable QC report (opens in a new tab; Print -> Save as PDF). */
function ReportCard() {
  const p = useProduct()
  const [day, setDay] = useState(today)
  return (
    <Card className="flex flex-col gap-3">
      <div className="flex max-w-[640px] flex-col gap-1">
        <h2 className="m-0 text-2xl font-extrabold tracking-tight">QC report</h2>
        <p className="m-0 text-sm text-muted">
          One day: totals, every defect with its photo and AI description (if asked for). Opens in
          a new tab; use Print to save it as PDF.
        </p>
      </div>
      <div className="flex flex-wrap items-end gap-3">
        <label className="flex flex-col gap-1 text-sm font-medium">
          Day
          <input
            type="date"
            value={day}
            max={today()}
            onChange={(e) => setDay(e.target.value)}
            className="h-11 rounded-[14px] border-[2.5px] border-ink bg-paper px-3 font-mono"
          />
        </label>
        <a
          href={api.reportUrl(p.id, day)}
          target="_blank"
          rel="noreferrer"
          className="inline-flex h-12 items-center rounded-[14px] border-[2.5px] border-ink bg-venice px-5 font-bold text-paper no-underline shadow-block-sm hover:text-paper"
        >
          Open report
        </a>
      </div>
    </Card>
  )
}
