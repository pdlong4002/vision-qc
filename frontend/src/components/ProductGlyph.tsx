/** Decorative stand-in for a product photo (concentric rings, as in the design). */
export function ProductGlyph({ size = 72 }: { size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 72 72"
      fill="none"
      stroke="currentColor"
      strokeWidth="3"
      className="text-ink"
      aria-hidden="true"
    >
      <circle cx="36" cy="36" r="30" />
      <circle cx="36" cy="36" r="19" />
      <circle cx="36" cy="36" r="8" fill="currentColor" />
    </svg>
  )
}
