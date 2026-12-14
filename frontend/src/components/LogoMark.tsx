// Logo 3 "Patch grid" from the design canvas: the image cut into patches, one flagged.
const CELLS = Array.from({ length: 9 }, (_, i) => {
  const r = Math.floor(i / 3)
  const c = i % 3
  const fill = r === 1 && c === 2 ? '#C4553A' : (r + c) % 2 ? '#FFFCF5' : '#84B3CE'
  return { x: 18 + c * 32, y: 18 + r * 32, fill }
})

export function LogoMark({ size = 38 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 124 124" aria-hidden="true">
      <rect x="6" y="6" width="112" height="112" rx="26" fill="#F5EEDD" stroke="#1F3442" strokeWidth="9" />
      {CELLS.map((c) => (
        <rect
          key={`${c.x}-${c.y}`}
          x={c.x}
          y={c.y}
          width="26"
          height="26"
          rx="6"
          fill={c.fill}
          stroke="#1F3442"
          strokeWidth="6"
        />
      ))}
    </svg>
  )
}
