export function Mark({ className = "size-9" }: { className?: string }) {
  return (
    <span
      className={`inline-flex items-center justify-center rounded-xl bg-neon text-night ${className}`}
      aria-hidden="true"
    >
      <svg viewBox="0 0 32 32" className="size-[62%] fill-none stroke-current" strokeWidth="1.8">
        <path d="M9 24c6-1.2 11-7 14.5-14.5C16 12 12.2 16.2 9.5 22.2" />
        <path d="M11 21.2c3.2-.6 6.4-3.6 8.6-8" />
        <path d="M8.2 25.2 14 22" strokeLinecap="round" />
        <path d="M22.2 8.6 26 6.2 24.4 10.2" strokeLinejoin="round" />
      </svg>
    </span>
  );
}
