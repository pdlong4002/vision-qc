/** OK / Defect block (style E): colour block, huge word, score bar with the threshold marker. */
export function Verdict({
  score,
  threshold,
  isDefect,
  note,
  okText = 'Within the range of good photos',
}: {
  score: number
  threshold: number
  isDefect: boolean
  note?: string
  okText?: string
}) {
  const scale = Math.max(score, threshold * 2) // threshold sits mid-bar unless the score is huge
  const pctOver = threshold > 0 ? Math.round((score / threshold - 1) * 100) : 0
  return (
    <section
      aria-label="Result"
      aria-live="polite"
      className={`card-block flex flex-col gap-3 p-6 ${isDefect ? 'bg-terra text-paper' : 'bg-rock text-ink'}`}
    >
      <span className="text-[60px] leading-[0.9] font-extrabold tracking-tighter">
        {isDefect ? 'Defect!' : 'OK'}
      </span>
      <span className="text-[17px]">{isDefect ? `Score is ${pctOver}% above the threshold` : okText}</span>
      <div
        className={`flex items-baseline justify-between border-t-2 border-dashed pt-3 ${
          isDefect ? 'border-paper/60' : 'border-ink/40'
        }`}
      >
        <span className="font-bold">Score</span>
        <span className="font-mono text-[26px]">
          {score.toFixed(2)} <span className="text-[15px] opacity-85">/ {threshold.toFixed(2)}</span>
        </span>
      </div>
      <div aria-hidden="true" className="relative h-3 rounded-full border-2 border-ink bg-paper">
        <div
          className={`absolute inset-y-0 left-0 rounded-full ${isDefect ? 'bg-defect' : 'bg-venice'}`}
          style={{ width: `${Math.min(100, (score / scale) * 100)}%` }}
        />
        <div
          className="absolute -top-[6px] h-5 w-[3px] rounded-sm bg-ink"
          style={{ left: `${(threshold / scale) * 100}%` }}
        />
      </div>
      <span className="text-xs opacity-85">Marker = threshold.{note && ` ${note}`}</span>
    </section>
  )
}
