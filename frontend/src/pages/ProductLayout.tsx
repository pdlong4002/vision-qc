import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Link, NavLink, Outlet, useLocation, useNavigate, useParams } from 'react-router'
import { api, ApiError, MIN_GOOD_IMAGES, type Product } from '../api'
import { Badge, Button, ButtonLink, ErrorNote, StatusBadge } from '../components/ui'

/** Back to the product list (tabs are switched in place, so "back" means leaving the product). */
function BackButton() {
  // an inspection opened from History goes back to History; elsewhere, to the product list
  const { pathname } = useLocation()
  const inspection = pathname.match(/^(\/products\/[^/]+\/history)\/\d+/)
  return (
    <ButtonLink
      to={inspection ? inspection[1] : '/'}
      className="h-9 rounded-xl px-3.5 text-sm"
      variant="secondary"
    >
      ← Back
    </ButtonLink>
  )
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex flex-col">
      <dt className="text-xs text-muted">{label}</dt>
      <dd className="m-0 font-mono text-lg font-medium">{value}</dd>
    </div>
  )
}

const TABS = [
  ['', 'Reference photos'],
  ['inspect', 'Inspect'],
  ['history', 'History'],
  ['insights', 'Insights'],
] as const

const fieldClass =
  'min-w-0 rounded-xl border-2 border-ink bg-paper px-3 text-ink focus:outline-2 focus:outline-venice'

/** Cover, name, status and description; "Edit" turns name + description into a form. */
function ProductInfo({ product: p, progress }: { product: Product; progress?: number }) {
  const qc = useQueryClient()
  const [editing, setEditing] = useState(false)
  const [name, setName] = useState(p.name)
  const [description, setDescription] = useState(p.description ?? '')
  const save = useMutation({
    mutationFn: () => api.updateProduct(p.id, { name: name.trim(), description: description.trim() }),
    onSuccess: (updated) => {
      qc.setQueryData(['product', p.id], updated)
      qc.invalidateQueries({ queryKey: ['products'] })
      setEditing(false)
    },
  })
  const navigate = useNavigate()
  const remove = useMutation({
    mutationFn: () => api.deleteProduct(p.id),
    onSuccess: () => {
      qc.removeQueries({ queryKey: ['product', p.id] })
      qc.invalidateQueries({ queryKey: ['products'] })
      navigate('/')
    },
  })
  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (name.trim()) save.mutate()
  }
  const confirmDelete = () => {
    if (
      window.confirm(
        `Delete "${p.name}"? Its ${p.num_good_images} reference photos, inspection history and model are removed for good.`,
      )
    )
      remove.mutate()
  }
  const cover = p.cover_image_id && (
    <img
      src={api.imageUrl('reference', p.cover_image_id)}
      alt=""
      className="size-24 flex-none rounded-[18px] border-[3px] border-ink object-cover shadow-block-sm sm:size-28"
    />
  )

  if (!editing) {
    return (
      <div className="flex flex-wrap items-center gap-x-6 gap-y-4 p-5 sm:p-6">
        {cover}
        <div className="flex min-w-0 flex-[1_1_260px] flex-col gap-1.5">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
            <h1 className="m-0 text-[36px] leading-[0.95] font-extrabold tracking-tighter sm:text-[48px]">
              {p.name}
            </h1>
            <StatusBadge status={p.status} progress={progress} />
            {p.status === 'ready' && p.detector === 'zero_shot' && (
              <span title={`Zero-shot model: fewer than ${MIN_GOOD_IMAGES} good photos. Results are less reliable; mark wrong ones in History.`}>
                <Badge tone="warn">Low confidence</Badge>
              </span>
            )}
          </div>
          {p.description && (
            <p className="m-0 mt-1 max-w-[620px] border-l-4 border-rock pl-3 text-[15px] font-medium text-ink/75">
              {p.description}
            </p>
          )}
        </div>
        <dl className="m-0 flex gap-6">
          <Stat label="Photos" value={String(p.num_good_images)} />
          <Stat label="Threshold" value={p.status === 'ready' ? p.threshold.toFixed(2) : '—'} />
          <Stat label="Model" value={p.status !== 'ready' ? '—' : p.detector === 'zero_shot' ? 'Zero-shot' : 'PatchCore'} />
        </dl>
        <button
            type="button"
            onClick={() => {
              setName(p.name)
              setDescription(p.description ?? '')
              setEditing(true)
            }}
            className="h-9 cursor-pointer rounded-xl border-2 border-ink bg-paper px-3 text-sm font-bold shadow-block-sm hover:bg-sand-soft"
          >
            Edit
          </button>
      </div>
    )
  }
  return (
    <form
      onSubmit={submit}
      onKeyDown={(e) => e.key === 'Escape' && setEditing(false)}
      className="flex max-w-[520px] flex-col gap-2 p-5 sm:p-6"
    >
      <label htmlFor="pname-edit" className="text-xs font-bold">
        Name
      </label>
      <input
        id="pname-edit"
        autoFocus
        required
        maxLength={100}
        value={name}
        onChange={(e) => setName(e.target.value)}
        className={`${fieldClass} h-10 text-lg font-extrabold tracking-tight`}
      />
      <label htmlFor="pdesc-edit" className="text-xs font-bold">
        Description <span className="font-normal text-muted">(optional)</span>
      </label>
      <textarea
        id="pdesc-edit"
        rows={2}
        maxLength={500}
        value={description}
        onChange={(e) => setDescription(e.target.value)}
        placeholder="Camera, lighting, what counts as a defect"
        className={`${fieldClass} py-2 text-sm`}
      />
      <ErrorNote error={save.error ?? remove.error} />
      <div className="flex flex-wrap items-center gap-2 pt-1">
        <Button type="submit" size="sm" disabled={save.isPending || !name.trim()}>
          {save.isPending ? 'Saving…' : 'Save'}
        </Button>
        <Button variant="quiet" size="sm" onClick={() => setEditing(false)}>
          Cancel
        </Button>
        <Button
          variant="quiet"
          size="sm"
          onClick={confirmDelete}
          disabled={remove.isPending || p.status === 'building'}
          title={p.status === 'building' ? 'Wait for the build to finish' : undefined}
          className="ml-auto text-defect!"
        >
          {remove.isPending ? 'Deleting…' : 'Delete product'}
        </Button>
      </div>
    </form>
  )
}

export function ProductLayout() {
  const { id = '' } = useParams()
  const qc = useQueryClient()
  const product = useQuery({
    queryKey: ['product', id],
    queryFn: () => api.product(id),
    refetchInterval: (q) => (q.state.data?.status === 'building' ? 1500 : false),
  })
  const job = useQuery({
    queryKey: ['build', id],
    queryFn: () => api.buildJob(id),
    enabled: product.data?.status === 'building',
    refetchInterval: 1000,
  })

  // when a build finishes, refresh everything that depends on the model
  const prevStatus = useRef(product.data?.status)
  useEffect(() => {
    const status = product.data?.status
    if (prevStatus.current === 'building' && status !== 'building') {
      qc.invalidateQueries({ queryKey: ['build', id] })
      qc.invalidateQueries({ queryKey: ['good-images', id] })
      qc.invalidateQueries({ queryKey: ['products'] })
    }
    prevStatus.current = status
  }, [product.data?.status, id, qc])

  if (product.isPending) return <p className="m-0 text-muted">Loading…</p>
  if (product.error) {
    const missing = product.error instanceof ApiError && product.error.status === 404
    return (
      <div className="flex flex-col items-start gap-4">
        {missing ? (
          <h1 className="m-0 text-[44px] leading-none font-extrabold tracking-tighter">Product not found</h1>
        ) : (
          <ErrorNote error={product.error} />
        )}
        <ButtonLink to="/" variant="secondary">
          Back to products
        </ButtonLink>
      </div>
    )
  }

  const p = product.data
  return (
    <>
      <div className="flex flex-col gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <BackButton />
          <nav aria-label="Breadcrumb" className="text-sm text-muted">
            <Link to="/">Products</Link> / {p.name}
          </nav>
        </div>
        {/* one block: who the product is, its numbers, and the sections as a tab bar */}
        <section aria-label={p.name} className="card-block overflow-hidden">
          <ProductInfo product={p} progress={job.data?.progress} />
          <nav
            aria-label="Product sections"
            className="grid grid-cols-2 border-t-[3px] border-ink sm:grid-cols-4"
          >
            {TABS.map(([path, label], i) => (
              <NavLink
                key={label}
                to={path ? `/products/${id}/${path}` : `/products/${id}`}
                end={path !== 'history'}
                className={({ isActive }) =>
                  `px-3 py-3 text-center font-bold no-underline ${
                    i > 0 ? 'sm:border-l-[3px] sm:border-ink' : ''
                  } ${i % 2 ? 'border-l-[3px] border-ink sm:border-l-[3px]' : ''} ${
                    i > 1 ? 'border-t-[3px] border-ink sm:border-t-0' : ''
                  } ${
                    isActive
                      ? 'bg-ink text-paper hover:text-paper'
                      : 'bg-paper text-ink hover:bg-sand-soft hover:text-ink'
                  }`
                }
              >
                {label}
              </NavLink>
            ))}
          </nav>
        </section>
      </div>

      <Outlet context={p} />
    </>
  )
}
