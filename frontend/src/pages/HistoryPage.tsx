import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { Link } from 'react-router'
import { api, type Feedback, type Inspection } from '../api'
import { Badge, Button, ErrorNote, Segmented } from '../components/ui'
import { useProduct } from './productContext'

const PAGE = 50
const FILTERS = [
  ['all', 'All'],
  ['bad', 'Defects'],
  ['ok', 'OK'],
] as const
type Filter = (typeof FILTERS)[number][0]

const time = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'medium' })

export function HistoryPage() {
  const p = useProduct()
  const [filter, setFilter] = useState<Filter>('all')
  // AI column only when Gemini is on (the inspection page hides chat otherwise)
  const ai = useQuery({ queryKey: ['ai-status'], queryFn: api.aiStatus, staleTime: 60_000 })
  const aiOn = ai.data?.enabled === true
  const history = useInfiniteQuery({
    queryKey: ['inspections', p.id],
    queryFn: ({ pageParam }) => api.inspections(p.id, PAGE, pageParam),
    initialPageParam: 0,
    getNextPageParam: (last, pages) => (last.length < PAGE ? undefined : pages.length * PAGE),
  })

  const rows = history.data?.pages.flat() ?? []
  const defects = rows.filter((r) => r.is_defect).length
  const shown = rows.filter((r) => filter === 'all' || (filter === 'bad') === r.is_defect)

  if (history.isPending) return <p className="m-0 text-muted">Loading inspections…</p>
  if (history.error) return <ErrorNote error={history.error} />
  if (rows.length === 0) {
    return (
      <p className="m-0 rounded-[22px] border-[3px] border-dashed border-ink bg-paper p-6 text-center text-muted">
        No inspections yet.{' '}
        <Link to={`/products/${p.id}/inspect`}>Inspect a photo →</Link>
      </p>
    )
  }

  return (
    <>
      <div className="grid grid-cols-[repeat(auto-fit,minmax(200px,1fr))] gap-4">
        <Stat label="Inspections loaded" value={String(rows.length)} />
        <Stat label="Defects" value={String(defects)} tone="defect" />
        <Stat label="Defect rate" value={`${((defects / rows.length) * 100).toFixed(1)}%`} />
      </div>

      <section
        aria-labelledby="h-title"
        className="overflow-hidden card-block"
      >
        <div className="flex flex-wrap items-center justify-between gap-3 border-b-[3px] border-ink px-5 py-4">
          <h2 id="h-title" className="m-0 text-2xl font-extrabold tracking-tight">
            Recent inspections
          </h2>
          <Segmented label="Filter" options={FILTERS} value={filter} onChange={setFilter} />
        </div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[920px] border-collapse text-sm">
            <thead>
              <tr className="text-left text-[13px] text-muted">
                <th scope="col" className="px-5 py-3 font-medium">Photo</th>
                <th scope="col" className="px-3 py-3 font-medium">Time</th>
                <th scope="col" className="px-3 py-3 font-medium">Score</th>
                <th scope="col" className="px-3 py-3 font-medium">Threshold</th>
                <th scope="col" className="px-3 py-3 font-medium">Result</th>
                <th scope="col" className="px-3 py-3 font-medium">Wrong result?</th>
                {aiOn && (
                  <th scope="col" className="px-5 py-3 font-medium">
                    AI chat
                  </th>
                )}
              </tr>
            </thead>
            <tbody>
              {shown.map((r) => (
                <tr key={r.id} className="border-t-2 border-ink/20-soft">
                  <td className="px-5 py-2.5">
                    {/* details: photo, AI description and chat */}
                    <Link
                      to={`/products/${p.id}/history/${r.id}`}
                      className="inline-flex items-center gap-3"
                    >
                      <img
                        src={api.imageUrl('inspection', r.id)}
                        alt={`Inspection ${r.id}`}
                        loading="lazy"
                        className="size-11 rounded-lg bg-ink object-cover"
                      />
                      <span className="font-mono text-[13px]">#{r.id}</span>
                    </Link>
                  </td>
                  <td className="px-3 py-2.5 whitespace-nowrap text-muted">
                    {time.format(new Date(r.created_at))}
                  </td>
                  <td className="px-3 py-2.5 font-mono font-medium">{r.score.toFixed(2)}</td>
                  <td className="px-3 py-2.5 font-mono text-muted">{r.threshold.toFixed(2)}</td>
                  <td className="px-3 py-2.5">
                    <Badge tone={r.is_defect ? 'defect' : 'ok'}>
                      {r.is_defect ? 'Defect' : 'OK'}
                    </Badge>
                  </td>
                  <td className="px-5 py-2.5">
                    <FeedbackCell r={r} />
                  </td>
                  {aiOn && (
                    <td className="px-5 py-2.5">
                      {(r.is_defect && r.feedback !== 'false_alarm') || r.feedback === 'missed' ? (
                        <Link
                          to={`/products/${p.id}/history/${r.id}`}
                          className="inline-flex h-9 items-center gap-1.5 rounded-xl border-[2.5px] border-ink bg-paper px-3 text-sm font-bold whitespace-nowrap text-ink no-underline shadow-block-sm hover:bg-rock/40 hover:text-ink"
                        >
                          {r.chat_messages > 0 ? `💬 ${r.chat_messages} messages` : 'Ask AI →'}
                        </Link>
                      ) : (
                        <span className="text-xs text-muted">—</span>
                      )}
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
          {shown.length === 0 && (
            <p className="m-0 px-5 py-6 text-center text-muted">Nothing matches this filter.</p>
          )}
        </div>
        <div className="flex flex-wrap items-center justify-between gap-2 border-t-2 border-ink/20 px-5 py-3.5 text-[13px] text-muted">
          <span>
            Showing {shown.length} of {rows.length} loaded
          </span>
          {history.hasNextPage && (
            <Button
              variant="quiet"
              disabled={history.isFetchingNextPage}
              onClick={() => history.fetchNextPage()}
            >
              {history.isFetchingNextPage ? 'Loading…' : 'Load older'}
            </Button>
          )}
        </div>
      </section>
    </>
  )
}

/** Mark a wrong verdict; the backend re-calibrates the threshold on every mark. */
function FeedbackCell({ r }: { r: Inspection }) {
  const p = useProduct()
  const qc = useQueryClient()
  const [note, setNote] = useState<string | null>(null)
  const refresh = () => {
    qc.invalidateQueries({ queryKey: ['inspections', p.id] })
    qc.invalidateQueries({ queryKey: ['product', p.id] })
    qc.invalidateQueries({ queryKey: ['stats', p.id] })
    qc.invalidateQueries({ queryKey: ['products'] })
  }
  const label = useMutation({
    mutationFn: (value: Feedback | null) => api.setFeedback(p.id, r.id, value),
    onSuccess: (res, value) => {
      const moved =
        res.threshold !== p.threshold
          ? `Threshold ${p.threshold.toFixed(2)} → ${res.threshold.toFixed(2)}.`
          : null
      // a raised threshold also lets real defects below it pass; teaching the model is better
      const hint =
        value === 'false_alarm' && res.threshold > p.threshold
          ? ' Adding the photo to the references and building again usually keeps it lower.'
          : ''
      setNote(res.note ?? (moved ? moved + hint : null))
    },
    onSettled: refresh,
  })
  const toRefs = useMutation({
    mutationFn: () => api.addToReferences(p.id, r.id),
    onSuccess: () => {
      setNote('Added: build the model to use it')
      qc.invalidateQueries({ queryKey: ['good-images', p.id] })
    },
    onSettled: refresh,
  })
  const busy = label.isPending || toRefs.isPending || p.status === 'building'

  return (
    <div className="flex flex-col items-start gap-1.5">
      {r.feedback === null ? (
        <Button
          size="sm"
          variant="quiet"
          disabled={busy}
          onClick={() => label.mutate(r.is_defect ? 'false_alarm' : 'missed')}
          title={
            r.is_defect
              ? 'This product is actually good: raise the threshold above this score'
              : 'This product actually has a defect: lower the threshold to catch it'
          }
        >
          {r.is_defect ? 'Not a defect' : 'Missed defect'}
        </Button>
      ) : (
        <div className="flex flex-wrap items-center gap-2">
          <Badge tone="warn">{r.feedback === 'false_alarm' ? 'False alarm' : 'Missed'}</Badge>
          <button
            type="button"
            disabled={busy}
            onClick={() => label.mutate(null)}
            className="cursor-pointer text-[13px] font-semibold text-venice underline disabled:opacity-50"
          >
            Undo
          </button>
        </div>
      )}
      {r.feedback === 'false_alarm' &&
        (r.added_to_references ? (
          <span className="text-xs text-muted">In reference photos</span>
        ) : (
          <Button size="sm" variant="secondary" disabled={busy} onClick={() => toRefs.mutate()}>
            Add to reference photos
          </Button>
        ))}
      {note && (
        <span role="status" className="max-w-[260px] text-xs text-muted">
          {note}
        </span>
      )}
      <ErrorNote error={label.error ?? toRefs.error} />
    </div>
  )
}

function Stat({ label, value, tone }: { label: string; value: string; tone?: 'defect' }) {
  return (
    <div className="flex flex-col gap-1 card-block px-5 py-4">
      <span className="text-[13px] text-muted">{label}</span>
      <span
        className={`font-mono text-[34px] leading-tight font-medium ${
          tone === 'defect' ? 'text-defect' : ''
        }`}
      >
        {value}
      </span>
    </div>
  )
}
