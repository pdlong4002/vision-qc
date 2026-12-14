import { useQuery } from '@tanstack/react-query'
import { Link, useParams } from 'react-router'
import { api } from '../api'
import { AiPanel } from '../components/AiPanel'
import { Badge, ErrorNote } from '../components/ui'
import { Verdict } from '../components/Verdict'
import { useProduct } from './productContext'

const time = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'medium' })

/** One history row: the photo, its verdict, and the AI description + chat for defects. */
export function InspectionPage() {
  const p = useProduct()
  const id = Number(useParams().inspectionId)
  const insp = useQuery({ queryKey: ['inspection', p.id, id], queryFn: () => api.inspection(p.id, id) })
  if (insp.isPending) return <p className="m-0 text-muted">Loading inspection…</p>
  if (insp.error) return <ErrorNote error={insp.error} />
  const r = insp.data
  const defect = (r.is_defect && r.feedback !== 'false_alarm') || r.feedback === 'missed'
  return (
    <div className="flex flex-wrap items-start gap-6">
      <section className="flex min-w-0 flex-[999_1_480px] flex-col gap-3">
        <Link to={`/products/${p.id}/history`} className="text-sm">
          ← All inspections
        </Link>
        <img
          src={api.imageUrl('inspection', r.id)}
          alt={`Inspection ${r.id}`}
          className="w-full max-w-[640px] rounded-[18px] border-[3px] border-ink bg-ink"
        />
        <p className="m-0 text-sm text-muted">
          #{r.id} · {time.format(new Date(r.created_at))}
          {r.feedback && (
            <>
              {' '}
              · <Badge tone="warn">{r.feedback === 'false_alarm' ? 'False alarm' : 'Missed'}</Badge>
            </>
          )}
        </p>
      </section>
      <aside className="flex min-w-0 flex-[1_1_340px] flex-col gap-4">
        <Verdict score={r.score} threshold={r.threshold} isDefect={r.is_defect} />
        {defect ? (
          <AiPanel productId={p.id} inspectionId={r.id} cached={r.ai_description} />
        ) : (
          <p className="m-0 text-sm text-muted">The AI description is only available for defects.</p>
        )}
      </aside>
    </div>
  )
}
