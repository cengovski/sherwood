import { Link } from "@tanstack/react-router";
import { Mark } from "./mark";

export function Topbar() {
  return (
    <header className="sticky top-0 z-10 border-b border-line bg-night/90 pt-[env(safe-area-inset-top)] backdrop-blur">
      <div className="mx-auto flex max-w-5xl items-center justify-between gap-2 px-3 py-3">
        <Link to="/" className="flex min-w-0 items-center gap-2">
          <Mark className="size-8 shrink-0" />
          <span className="truncate font-display text-lg tracking-tight text-ink">Sherwood</span>
        </Link>
        <nav className="flex shrink-0 items-center gap-1 text-sm">
          <Link
            to="/"
            className="rounded-full px-2 py-2 text-stone hover:text-ink"
            activeOptions={{ exact: true }}
            activeProps={{ className: "rounded-full px-2 py-2 text-neon" }}
          >
            Pieces
          </Link>
          <Link
            to="/admin"
            className="rounded-full px-2 py-2 text-stone hover:text-ink"
            activeProps={{ className: "rounded-full px-2 py-2 text-neon" }}
          >
            Admin
          </Link>
          <Link to="/ask" search={{ pack: "" }} className="rounded-full bg-neon px-3 py-2 font-medium text-night">
            Ask
          </Link>
        </nav>
      </div>
    </header>
  );
}
