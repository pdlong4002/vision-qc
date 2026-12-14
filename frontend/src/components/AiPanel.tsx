// Gemini description + chat about one defect. Model text is untrusted: plain text only.
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState, type FormEvent } from 'react'
import { Link } from 'react-router'
import { api, type DefectDescription } from '../api'
import { Badge, Button, Card, ErrorNote } from './ui'

const SEVERITY = { low: 'Low', medium: 'Medium', high: 'High' } as const

export function AiPanel({
  productId,
  inspectionId,
  cached,
  chat: withChat = true,
}: {
  productId: string
  inspectionId: number
  cached?: DefectDescription | null
  chat?: boolean // false: link to the inspection page instead (keeps Inspect short)
}) {
  const qc = useQueryClient()
  const status = useQuery({ queryKey: ['ai-status'], queryFn: api.aiStatus, staleTime: 60_000 })
  const describe = useMutation({
    mutationFn: (refresh: boolean) => api.describe(productId, inspectionId, refresh),
  })
  const chatKey = ['chat', productId, inspectionId]
  const chat = useQuery({
    queryKey: chatKey,
    queryFn: () => api.chat(productId, inspectionId),
    enabled: status.data?.enabled === true && withChat,
  })
  const [question, setQuestion] = useState('')
  const ask = useMutation({
    mutationFn: (q: string) => api.ask(productId, inspectionId, q),
    onSuccess: (messages) => {
      qc.setQueryData(chatKey, messages)
      setQuestion('')
    },
  })
  if (!status.data?.enabled) return null // no key / switched off: the feature is hidden
  const desc = describe.data ?? cached
  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (question.trim()) ask.mutate(question.trim())
  }

  return (
    <Card aria-labelledby={`ai-${inspectionId}`} className="flex flex-col gap-2 p-4!">
      <div className="flex items-baseline justify-between gap-2">
        <h2 id={`ai-${inspectionId}`} className="m-0 text-lg font-extrabold tracking-tight">
          AI description
        </h2>
        <span
          className="text-xs text-muted"
          title={`Asking sends this photo to Google Gemini (${status.data.model}). Answers can be wrong.`}
        >
          sent to Google Gemini ⓘ
        </span>
      </div>
      {desc ? (
        <dl className="m-0 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1.5 text-sm">
          <dt className="text-muted">Defect</dt>
          <dd className="m-0 font-semibold">{desc.defect_type}</dd>
          <dt className="text-muted">Where</dt>
          <dd className="m-0">{desc.location}</dd>
          <dt className="text-muted">Severity</dt>
          <dd className="m-0">
            <Badge tone={desc.severity === 'high' ? 'defect' : 'warn'}>{SEVERITY[desc.severity]}</Badge>
          </dd>
          <dd className="col-span-2 m-0 whitespace-pre-wrap">{desc.description}</dd>
        </dl>
      ) : (
        <Button
          size="sm"
          variant="secondary"
          disabled={describe.isPending}
          onClick={() => describe.mutate(false)}
        >
          {describe.isPending ? 'Asking Gemini…' : 'Describe this defect'}
        </Button>
      )}
      {desc && (
        <button
          type="button"
          onClick={() => describe.mutate(true)}
          disabled={describe.isPending}
          title="Ask Gemini again and replace this description"
          className="cursor-pointer self-start text-[13px] font-semibold text-venice underline disabled:cursor-wait disabled:opacity-50"
        >
          {describe.isPending ? 'Asking Gemini…' : 'Regenerate'}
        </button>
      )}
      <ErrorNote error={describe.error} />

      {!withChat ? (
        <Link to={`/products/${productId}/history/${inspectionId}`} className="text-sm font-medium">
          Ask follow-up questions →
        </Link>
      ) : (
      <div className="flex flex-col gap-2 border-t-2 border-ink/20 pt-2">
        <h3 className="m-0 text-sm font-bold">Ask about this defect</h3>
        {!!chat.data?.length && (
          // long chats scroll inside the card instead of stretching the page
          <div className="flex max-h-56 flex-col gap-1.5 overflow-y-auto">
            {chat.data.map((m, i) => (
              <p
                key={i}
                className={`m-0 rounded-xl px-3 py-1.5 text-sm whitespace-pre-wrap ${
                  m.role === 'user' ? 'self-end bg-rock/40' : 'bg-sand-soft'
                }`}
              >
                {m.text}
              </p>
            ))}
          </div>
        )}
        <form onSubmit={submit} className="flex gap-2">
          <label htmlFor={`q-${inspectionId}`} className="sr-only">
            Question
          </label>
          <input
            id={`q-${inspectionId}`}
            value={question}
            maxLength={1000}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="e.g. What could cause this?"
            className="h-9 min-w-0 flex-1 rounded-xl border-2 border-ink bg-paper px-3 text-sm"
          />
          <Button type="submit" size="sm" disabled={ask.isPending || !question.trim()}>
            {ask.isPending ? '…' : 'Ask'}
          </Button>
        </form>
        <ErrorNote error={ask.error ?? chat.error} />
      </div>
      )}
    </Card>
  )
}
