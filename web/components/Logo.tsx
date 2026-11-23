// Logo "grafema + onda" (assets/logo.svg) con los tokens del tema: así se
// adapta al modo oscuro. La "a" es la vía visual; la onda, la auditiva.
export function Logo({ size = 30 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" role="img" aria-label="TinySpeak">
      <title>TinySpeak</title>
      <circle cx="20" cy="36" r="10" fill="none" stroke="var(--ink)" strokeWidth="5" />
      <path d="M30 24 V46" fill="none" stroke="var(--ink)" strokeWidth="5" strokeLinecap="round" />
      <path
        d="M30 46 C34 46 35 30 39 30 S44 42 47 42 S51 34 53 34 S56 38 58 38"
        fill="none"
        stroke="var(--sound)"
        strokeWidth="4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}
