import { Link, NavLink, useLocation } from 'react-router'
import { GitHubIcon, REPO_URL } from './GitHubIcon'
import { LogoMark } from './LogoMark'

export function Header() {
  const inProduct = useLocation().pathname.startsWith('/products/')
  return (
    <header className="border-b-[3px] border-ink bg-rock">
      <div className="mx-auto flex max-w-[1200px] flex-wrap items-center gap-x-6 gap-y-3 px-4 py-3 sm:px-6">
        <Link
          to="/"
          aria-label="Vision QC home"
          className="flex items-center gap-2.5 text-[30px] font-extrabold tracking-tighter text-ink no-underline hover:text-ink"
        >
          <LogoMark size={44} />
          <span>
            vision<span className="text-defect">qc</span>
          </span>
        </Link>
        <nav aria-label="Main" className="ml-auto flex flex-wrap items-center gap-2">
          <NavLink
            to="/"
            end
            className={({ isActive }) =>
              `rounded-xl border-[2.5px] border-ink px-4 py-1.5 font-bold no-underline ${
                isActive || inProduct
                  ? 'bg-ink text-paper hover:text-paper'
                  : 'bg-paper text-ink hover:text-ink'
              }`
            }
          >
            Products
          </NavLink>
          <NavLink
            to="/guide"
            className={({ isActive }) =>
              `rounded-xl border-[2.5px] border-ink px-4 py-1.5 font-bold no-underline ${
                isActive ? 'bg-ink text-paper hover:text-paper' : 'bg-paper text-ink hover:text-ink'
              }`
            }
          >
            Guide
          </NavLink>
          <a
            href={REPO_URL}
            target="_blank"
            rel="noreferrer"
            aria-label="Source code on GitHub"
            title="Source code on GitHub"
            className="grid size-10 place-items-center rounded-xl border-[2.5px] border-ink bg-paper text-ink shadow-block-sm transition-[transform,box-shadow] hover:text-ink active:translate-x-[2px] active:translate-y-[2px] active:shadow-none"
          >
            <GitHubIcon />
          </a>
        </nav>
      </div>
    </header>
  )
}
