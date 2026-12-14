import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState, type FormEvent } from 'react'
import { Link, useNavigate } from 'react-router'
import { api, MIN_GOOD_IMAGES, type Product } from '../api'
import { ProductGlyph } from '../components/ProductGlyph'
import { Button, Card, ErrorNote, ProgressBar, StatusBadge } from '../components/ui'

const inputClass =
  'h-11 rounded-[14px] border-[2.5px] border-ink bg-paper px-3.5 text-ink placeholder:text-[#7b8a93] focus:outline-2 focus:outline-venice'

const STEPS = [
  ['Create the product', 'Give it a name your line operators recognise.'],
  [
    'Upload 50+ good photos',
    `Same camera and lighting as production. ${MIN_GOOD_IMAGES} is the minimum.`,
  ],
  ['Build, then inspect', 'About 1–2 minutes for 100 photos. Results come with a heatmap.'],
]

export function ProductsPage() {
  const products = useQuery({
    queryKey: ['products'],
    queryFn: api.products,
    refetchInterval: (q) => (q.state.data?.some((p) => p.status === 'building') ? 2000 : false),
  })

  return (
    <>
      <div className="flex max-w-[640px] flex-col gap-1.5 pt-3">
        <h1 className="m-0 text-[40px] leading-[0.95] sm:text-[56px] font-extrabold tracking-tighter">
          Products
        </h1>
        <p className="m-0 text-base text-muted">
          Each product learns what “good” looks like from its own defect‑free photos. No
          labelling, no GPU.
        </p>
      </div>

      <Card aria-labelledby="new-title" className="grid gap-x-10 gap-y-6 md:grid-cols-2">
        <CreateProductForm />
        <ol className="m-0 flex list-none flex-col gap-3.5 self-center p-0">
          {STEPS.map(([title, text], i) => (
            <li key={title} className="flex items-start gap-3.5">
              <span className="flex size-8 flex-none items-center justify-center rounded-full border-[2.5px] border-ink bg-rock font-extrabold text-ink">
                {i + 1}
              </span>
              <span>
                <strong className="font-semibold">{title}</strong>
                <br />
                <span className="text-muted">{text}</span>
              </span>
            </li>
          ))}
        </ol>
      </Card>

      <section aria-labelledby="list-title" className="flex flex-col gap-4">
        <div className="flex flex-wrap items-baseline justify-between gap-3">
          <h2 id="list-title" className="m-0 text-2xl font-extrabold tracking-tight">
            Your products
          </h2>
          {products.data && (
            <span className="text-sm text-muted">
              {products.data.length} {products.data.length === 1 ? 'product' : 'products'}
            </span>
          )}
        </div>
        {products.isPending && <p className="m-0 text-muted">Loading products…</p>}
        <ErrorNote error={products.error} />
        {products.data?.length === 0 && (
          <p className="m-0 rounded-[22px] border-[3px] border-dashed border-ink bg-paper p-6 text-center text-muted">
            No products yet. Add your first one above.
          </p>
        )}
        <div className="grid grid-cols-[repeat(auto-fill,minmax(260px,1fr))] gap-5">
          {products.data?.map((p) => <ProductCard key={p.id} product={p} />)}
        </div>
      </section>
    </>
  )
}

function CreateProductForm() {
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [autoCrop, setAutoCrop] = useState(false)
  const navigate = useNavigate()
  const qc = useQueryClient()
  const create = useMutation({
    mutationFn: api.createProduct,
    onSuccess: (p) => {
      qc.invalidateQueries({ queryKey: ['products'] })
      navigate(`/products/${p.id}`)
    },
  })
  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (name.trim()) {
      create.mutate({
        name: name.trim(),
        description: description.trim() || undefined,
        auto_crop: autoCrop,
      })
    }
  }

  return (
    <form onSubmit={submit} className="flex flex-col gap-4">
      <h2 id="new-title" className="m-0 text-2xl font-extrabold tracking-tight">
        Add a product
      </h2>
      <div className="flex flex-col gap-1.5">
        <label htmlFor="pname" className="text-sm font-medium">
          Name
        </label>
        <input
          id="pname"
          required
          maxLength={100}
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder="e.g. Bottle — line 2"
          className={inputClass}
        />
      </div>
      <div className="flex flex-col gap-1.5">
        <label htmlFor="pdesc" className="text-sm font-medium">
          Description <span className="font-normal text-muted">(optional)</span>
        </label>
        <input
          id="pdesc"
          value={description}
          onChange={(e) => setDescription(e.target.value)}
          placeholder="Camera, lighting, what counts as a defect"
          className={inputClass}
        />
      </div>
      <label className="flex items-start gap-2.5 text-sm">
        <input
          type="checkbox"
          checked={autoCrop}
          onChange={(e) => setAutoCrop(e.target.checked)}
          className="mt-0.5 size-4 flex-none accent-venice"
        />
        <span>
          <span className="font-medium">Auto-crop the product</span>
          <br />
          <span className="text-muted">
            The product may sit anywhere in the picture. Needs a plain background that differs
            from it.
          </span>
        </span>
      </label>
      <ErrorNote error={create.error} />
      <Button type="submit" disabled={create.isPending || !name.trim()} className="self-start">
        <svg
          width="18"
          height="18"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          aria-hidden="true"
        >
          <path d="M12 5v14M5 12h14" />
        </svg>
        {create.isPending ? 'Creating…' : 'Create product'}
      </Button>
    </form>
  )
}

function ProductCard({ product: p }: { product: Product }) {
  const meta =
    p.status === 'ready'
      ? `${p.num_good_images} good photos · threshold ${p.threshold.toFixed(2)}`
      : p.status === 'building'
        ? `${p.num_good_images} good photos · building the model`
        : p.status === 'failed'
          ? (p.error ?? 'Build failed')
          : `${p.num_good_images} of ${MIN_GOOD_IMAGES} photos uploaded`
  return (
    <Link
      to={`/products/${p.id}`}
      className="card-block flex flex-col overflow-hidden text-ink no-underline transition-transform hover:-translate-y-1 hover:text-ink"
    >
      {p.cover_image_id ? (
        <img
          src={api.imageUrl('reference', p.cover_image_id)}
          alt=""
          loading="lazy"
          className="h-[150px] w-full border-b-[3px] border-ink object-cover"
        />
      ) : (
        <div className="flex h-[150px] items-center justify-center border-b-[3px] border-ink bg-rock">
          <ProductGlyph size={72} />
        </div>
      )}
      <div className="flex flex-col gap-2.5 px-[18px] pt-4 pb-[18px]">
        <div className="flex items-center justify-between gap-2">
          <span className="line-clamp-2 text-lg leading-tight font-extrabold tracking-tight">{p.name}</span>
          <StatusBadge status={p.status} />
        </div>
        {p.status === 'building' && <BuildProgress productId={p.id} />}
        <span className="line-clamp-2 text-[13px] text-muted">{meta}</span>
      </div>
    </Link>
  )
}

function BuildProgress({ productId }: { productId: string }) {
  const job = useQuery({
    queryKey: ['build', productId],
    queryFn: () => api.buildJob(productId),
    refetchInterval: 1500,
  })
  return <ProgressBar value={job.data?.progress ?? 0} label="Build progress" />
}
