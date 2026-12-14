// Small hand-written components in style E "Bold blocks" (ink borders, offset shadows).
import { useState, type ButtonHTMLAttributes, type HTMLAttributes, type ReactNode } from 'react'
import { Link, type LinkProps } from 'react-router'
import type { ProductStatus } from '../api'

type Variant = 'primary' | 'secondary' | 'quiet'

const variants: Record<Variant, string> = {
  primary: 'bg-venice text-paper hover:bg-venice-dark hover:text-paper',
  secondary: 'bg-paper text-ink hover:bg-rock/40 hover:text-ink',
  quiet: 'bg-paper text-ink hover:bg-sand-soft hover:text-ink',
}

type Size = 'md' | 'sm'
const sizes: Record<Size, string> = {
  md: 'h-12 rounded-[14px] px-5',
  sm: 'h-9 rounded-xl px-3.5 text-sm',
}

// pressed = the block drops onto its shadow
const buttonClass = (variant: Variant = 'primary', size: Size = 'md') =>
  `inline-flex ${sizes[size]} items-center justify-center gap-2 border-[2.5px] border-ink font-bold no-underline shadow-block-sm transition-[transform,box-shadow] active:translate-x-[2px] active:translate-y-[2px] active:shadow-none disabled:cursor-not-allowed disabled:opacity-50 disabled:shadow-none ${variants[variant]}`

export function Button({
  variant = 'primary',
  size = 'md',
  className = '',
  type = 'button',
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; size?: Size }) {
  return <button type={type} className={`${buttonClass(variant, size)} ${className}`} {...rest} />
}

export function ButtonLink({
  variant = 'primary',
  className = '',
  ...rest
}: LinkProps & { variant?: Variant }) {
  return <Link className={`${buttonClass(variant)} ${className}`} {...rest} />
}

type Tone = 'ok' | 'solid' | 'warn' | 'defect'

const tones: Record<Tone, string> = {
  ok: 'bg-rock text-ink',
  solid: 'bg-venice text-paper',
  warn: 'bg-sand-soft text-warn',
  defect: 'bg-defect text-paper',
}

export function Badge({ tone, children }: { tone: Tone; children: ReactNode }) {
  return (
    <span
      className={`inline-flex shrink-0 items-center rounded-full border-2 border-ink px-2.5 py-0.5 text-xs font-bold ${tones[tone]}`}
    >
      {children}
    </span>
  )
}

export function StatusBadge({
  status,
  progress,
}: {
  status: ProductStatus
  progress?: number
}) {
  switch (status) {
    case 'ready':
      return <Badge tone="ok">Ready</Badge>
    case 'building':
      return (
        <Badge tone="solid">
          Building{progress === undefined ? '' : ` ${Math.round(progress * 100)}%`}
        </Badge>
      )
    case 'failed':
      return <Badge tone="defect">Build failed</Badge>
    default:
      return <Badge tone="warn">Needs photos</Badge>
  }
}

export function ProgressBar({ value, label }: { value: number; label: string }) {
  const pct = Math.round(Math.min(1, Math.max(0, value)) * 100)
  return (
    <div
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={pct}
      className="h-3.5 overflow-hidden rounded-full border-2 border-ink bg-paper"
    >
      <div
        className="h-full bg-venice transition-[width] duration-300"
        style={{ width: `${pct}%` }}
      />
    </div>
  )
}

export function Card({
  className = '',
  children,
  ...rest
}: { className?: string; children: ReactNode } & HTMLAttributes<HTMLElement>) {
  return (
    <section className={`card-block p-5 sm:p-6 ${className}`} {...rest}>
      {children}
    </section>
  )
}

/** Row of chunky toggle buttons (one pressed). */
export function Segmented<T extends string>({
  label,
  options,
  value,
  onChange,
}: {
  label: string
  options: readonly (readonly [T, string])[]
  value: T
  onChange: (v: T) => void
}) {
  return (
    <div role="group" aria-label={label} className="inline-flex flex-wrap gap-2 self-start">
      {options.map(([id, text]) => (
        <button
          key={id}
          type="button"
          aria-pressed={value === id}
          onClick={() => onChange(id)}
          className={`h-11 cursor-pointer rounded-[14px] border-[2.5px] border-ink px-5 font-bold shadow-block-sm ${
            value === id ? 'bg-venice text-paper' : 'bg-paper text-ink hover:bg-sand-soft'
          }`}
        >
          {text}
        </button>
      ))}
    </div>
  )
}

export function ErrorNote({ error }: { error: unknown }) {
  if (!error) return null
  return (
    <p
      role="alert"
      className="m-0 rounded-[14px] border-2 border-defect bg-defect-soft px-3.5 py-2.5 text-sm font-medium text-defect"
    >
      {error instanceof Error ? error.message : String(error)}
    </p>
  )
}

/** Drag-and-drop area with a keyboard-reachable file picker. */
export function Dropzone({
  onFiles,
  multiple = false,
  disabled = false,
  title,
  hint,
  action = 'Browse files',
  accept = 'image/*',
  compact = false,
}: {
  onFiles: (files: File[]) => void
  accept?: 'image/*' | 'video/*'
  multiple?: boolean
  disabled?: boolean
  title: string
  hint: string
  action?: string
  compact?: boolean // one short row (e.g. under a result)
}) {
  const [over, setOver] = useState(false)
  const take = (list: FileList | null) => {
    const files = Array.from(list ?? []).filter((f) => f.type.startsWith(accept.slice(0, -1)))
    if (files.length && !disabled) onFiles(multiple ? files : files.slice(0, 1))
  }
  return (
    <div
      onDragOver={(e) => {
        e.preventDefault()
        setOver(true)
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault()
        setOver(false)
        take(e.dataTransfer.files)
      }}
      className={`flex rounded-[22px] border-[3px] border-dashed border-ink transition-colors ${
        compact ? 'items-center gap-3 px-4 py-3' : 'flex-col items-center gap-2.5 px-6 py-8 text-center'
      } ${over ? 'bg-rock/40' : 'bg-paper'} ${disabled ? 'opacity-60' : ''}`}
    >
      <span
        className={`flex flex-none items-center justify-center rounded-full border-[2.5px] border-ink bg-rock ${
          compact ? 'size-9' : 'size-13'
        }`}
      >
        <UploadIcon />
      </span>
      <div className={compact ? 'min-w-0 flex-1' : 'contents'}>
        <h2 className={`m-0 font-extrabold tracking-tight ${compact ? 'text-base' : 'text-lg'}`}>
          {title}
        </h2>
        {!compact && <p className="m-0 text-sm text-muted">{hint}</p>}
      </div>
      <label
        className={`${buttonClass('secondary', compact ? 'sm' : 'md')} ${compact ? '' : 'mt-1.5'} cursor-pointer focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-venice`}
      >
        {action}
        <input
          type="file"
          accept={accept}
          multiple={multiple}
          disabled={disabled}
          className="sr-only"
          onChange={(e) => {
            take(e.target.files)
            e.target.value = '' // allow picking the same file again
          }}
        />
      </label>
    </div>
  )
}

function UploadIcon() {
  return (
    <svg
      width="24"
      height="24"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      className="text-ink"
      aria-hidden="true"
    >
      <path d="M12 16V4M7 9l5-5 5 5" />
      <path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3" />
    </svg>
  )
}
