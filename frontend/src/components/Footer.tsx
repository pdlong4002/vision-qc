import { Link } from 'react-router'
import { GitHubIcon, REPO_URL } from './GitHubIcon'
import { LogoMark } from './LogoMark'

const YEAR = new Date().getFullYear()

const COLUMNS: [string, [string, string][]][] = [
  ['App', [['Products', '/'], ['Guide', '/guide']]],
  [
    'Project',
    [
      ['Source code', REPO_URL],
      ['Report an issue', `${REPO_URL}/issues`],
    ],
  ],
]

export function Footer() {
  return (
    <footer className="border-t-[3px] border-ink bg-ink text-paper">
      <div className="mx-auto flex max-w-[1200px] flex-wrap gap-x-16 gap-y-8 px-4 py-10 sm:px-6">
        <div className="flex max-w-[340px] min-w-0 flex-[1_1_260px] flex-col gap-3">
          <Link to="/" aria-label="Vision QC home" className="flex items-center gap-2.5 text-[28px] font-extrabold tracking-tighter text-paper no-underline hover:text-paper">
            <LogoMark size={40} />
            <span>
              vision<span className="text-defect">qc</span>
            </span>
          </Link>
          <p className="m-0 text-sm text-paper/75">
            Visual defect inspection that learns from good photos only. Runs on a CPU.
          </p>
        </div>
        {COLUMNS.map(([title, links]) => (
          <nav key={title} aria-label={title} className="flex min-w-[140px] flex-col gap-2.5">
            <h2 className="m-0 text-base font-extrabold">{title}</h2>
            {links.map(([label, to]) =>
              to.startsWith('http') ? (
                <a key={label} href={to} target="_blank" rel="noreferrer" className="text-sm text-rock no-underline hover:text-paper hover:underline">
                  {label}
                </a>
              ) : (
                <Link key={label} to={to} className="text-sm text-rock no-underline hover:text-paper hover:underline">
                  {label}
                </Link>
              ),
            )}
          </nav>
        ))}
        <a
            href={REPO_URL}
            target="_blank"
            rel="noreferrer"
            aria-label="Source code on GitHub"
            className="ml-auto grid size-11 self-start place-items-center rounded-full bg-rock text-ink transition-transform hover:-translate-y-0.5 hover:text-ink"
          >
            <GitHubIcon size={22} />
          </a>
      </div>
      <div className="border-t border-paper/15">
        <p className="mx-auto m-0 max-w-[1200px] px-4 py-4 text-xs text-paper/60 sm:px-6">
          © {YEAR} Vision QC · by{' '}
          <a
            href="https://github.com/pdlong4002"
            target="_blank"
            rel="noreferrer"
            className="font-bold text-rock no-underline hover:text-paper hover:underline"
          >
            pdlong4002
          </a>{' '}
          · PatchCore + WinCLIP on ONNX, FastAPI, React
        </p>
      </div>
    </footer>
  )
}
