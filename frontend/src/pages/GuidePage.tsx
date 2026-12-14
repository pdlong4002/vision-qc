// How to use the app + what the project is (for first-time visitors). Numbers: docs/EXPERIMENTS.md.
import type { ReactNode } from 'react'
import { MIN_GOOD_IMAGES } from '../api'
import { Badge, ButtonLink, Card } from '../components/ui'

const REPO = 'https://github.com/pdlong4002/vision-qc'

const STEPS: [string, string][] = [
  [
    'Add good photos',
    `Create a product and upload defect-free photos (${MIN_GOOD_IMAGES}+ for the full model, 50+ is better). Same camera, angle and lighting as production. No defect labels needed.`,
  ],
  [
    'Build the model',
    `Click Build. With fewer than ${MIN_GOOD_IMAGES} photos you get a zero-shot model right away (lower accuracy). Photos that look unusual are marked CHECK: delete real defects and build again.`,
  ],
  [
    'Inspect',
    'Drop a photo, use a camera, upload a video or run live. Each result has a score, OK / Defect and a heatmap of where it looks wrong.',
  ],
  [
    'Review and improve',
    'In History, mark wrong results ("Not a defect" / "Missed defect"): the threshold adapts. Insights shows trends, drift, where defects appear, and a printable daily QC report.',
  ],
]

const PIPELINE: [string, string][] = [
  ['Photo', 'optional auto-crop of the product'],
  ['Features', 'WideResNet-50 (ONNX, CPU)'],
  ['Compare', 'nearest good patch in the memory bank'],
  ['Score + heatmap', 'max distance vs. threshold'],
  ['Gemini (optional)', 'defect description and chat'],
]

const NUMBERS: [string, string][] = [
  ['98.4%', 'image AUROC, MVTec AD (15 categories), PatchCore on CPU'],
  ['~0.2–0.5 s', 'per photo with PatchCore on a laptop CPU'],
  ['93–94%', 'zero-shot WinCLIP with 1–5 good photos (vs 82–89% PatchCore with as few)'],
  ['0 labels', 'only good photos are needed to start'],
]

export function GuidePage() {
  return (
    <div className="flex flex-col gap-6">
      <div className="flex max-w-[760px] flex-col gap-2">
        <h1 className="m-0 text-[44px] leading-tight font-extrabold tracking-tighter">How Vision QC works</h1>
        <p className="m-0 text-lg text-muted">
          Visual defect inspection that learns from <strong>good photos only</strong>: no defect
          labels, no GPU. Add a product, show it what normal looks like, and it flags anything
          that differs.
        </p>
        <div className="mt-2 flex flex-wrap gap-2">
          <ButtonLink to="/">Go to products</ButtonLink>
          <a
            href={REPO}
            target="_blank"
            rel="noreferrer"
            className="inline-flex h-12 items-center rounded-[14px] border-[2.5px] border-ink bg-paper px-5 font-bold text-ink no-underline shadow-block-sm hover:text-ink"
          >
            Source on GitHub
          </a>
        </div>
      </div>

      <Section title="Use it in 4 steps">
        <ol className="m-0 grid list-none grid-cols-[repeat(auto-fit,minmax(min(100%,240px),1fr))] gap-4 p-0">
          {STEPS.map(([title, text], i) => (
            <li key={title} className="flex flex-col gap-2">
              <span
                aria-hidden="true"
                className="grid size-10 place-items-center rounded-full border-[2.5px] border-ink bg-rock font-mono text-lg font-bold"
              >
                {i + 1}
              </span>
              <h3 className="m-0 text-lg font-extrabold">{title}</h3>
              <p className="m-0 text-sm text-muted">{text}</p>
            </li>
          ))}
        </ol>
      </Section>

      <Section title="Reading a result">
        <dl className="m-0 grid grid-cols-[repeat(auto-fit,minmax(min(100%,300px),1fr))] gap-x-6 gap-y-4 text-sm">
          <Term name="Score">
            How far the photo is from the good photos. Higher = more unusual. It has no fixed
            scale: compare it with the product's threshold.
          </Term>
          <Term name="Threshold">
            Score at which a photo counts as a defect. Set from the good photos (each scored against
            the others, mean + 3σ),
            then adjusted by your History marks. You can also set it by hand.
          </Term>
          <Term name="Heatmap">
            Where the photo differs from normal. Warm colours start where a spot would be flagged
            on its own.
          </Term>
          <Term name={<Badge tone="warn">Low confidence</Badge>}>
            Zero-shot model (fewer than {MIN_GOOD_IMAGES} good photos). Useful to start, but check
            its results and mark wrong ones. Video works only in a slow mode (a few frames per
            clip, no live camera) and is weaker than photo inspection: confirm defects with a photo.
          </Term>
          <Term name={<Badge tone="defect">CHECK</Badge>}>
            A reference photo that scores like a defect against the others. If it really is
            defective, delete it: otherwise the model learns that defect as normal.
          </Term>
          <Term name="Drift">
            Recent photos score higher than the good photos did at build time: lighting, camera
            position or focus probably changed.
          </Term>
        </dl>
      </Section>

      <Section title="Under the hood">
        {/* one row on wide screens (equal columns, never wrapping one box alone), a column on phones */}
        <ol
          className="m-0 flex list-none flex-col items-stretch gap-2 p-0 lg:flex-row"
          aria-label="Inspection pipeline"
        >
          {PIPELINE.map(([name, note], i) => (
            <li key={name} className="flex min-w-0 flex-1 flex-col items-stretch gap-2 lg:flex-row lg:items-center">
              <div className="h-full min-w-0 flex-1 rounded-[14px] border-[2.5px] border-ink bg-paper px-3 py-2">
                <div className="font-bold">{name}</div>
                <div className="text-xs text-muted">{note}</div>
              </div>
              {i < PIPELINE.length - 1 && (
                <span aria-hidden="true" className="self-center font-mono text-xl">
                  <span className="lg:hidden">↓</span>
                  <span className="hidden lg:inline">→</span>
                </span>
              )}
            </li>
          ))}
        </ol>
        <p className="m-0 text-sm text-muted">
          <strong>PatchCore</strong> keeps a compact memory bank of patch features from the good
          photos; a new photo is scored by how far its patches are from the nearest good ones.
          With few photos, <strong>WinCLIP</strong> compares image windows with CLIP text prompts
          ("flawless object" vs "damaged object") and with the few good photos instead.
        </p>
      </Section>

      <Section title="Key numbers">
        <ul className="m-0 grid list-none grid-cols-[repeat(auto-fit,minmax(min(100%,220px),1fr))] gap-4 p-0">
          {NUMBERS.map(([value, label]) => (
            <li key={label} className="flex flex-col gap-1">
              <span className="font-mono text-[30px] leading-tight">{value}</span>
              <span className="text-sm text-muted">{label}</span>
            </li>
          ))}
        </ul>
        <p className="m-0 text-sm text-muted">
          Stack: FastAPI · numpy + ONNX Runtime (no torch at runtime) · SQLite + Alembic · React +
          TypeScript + Tailwind · Kaggle notebooks for training/benchmarks · Gemini API (optional).
        </p>
      </Section>
    </div>
  )
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <Card className="flex flex-col gap-4">
      <h2 className="m-0 text-2xl font-extrabold tracking-tight">{title}</h2>
      {children}
    </Card>
  )
}

function Term({ name, children }: { name: ReactNode; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-1">
      <dt className="font-bold">{name}</dt>
      <dd className="m-0 text-muted">{children}</dd>
    </div>
  )
}
