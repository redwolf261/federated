/** Shared design tokens — pure CSS-in-JS constants, no Tailwind dependency */

export const T = {
  // Backgrounds
  bgBase:  '#050814',
  bgPanel: '#0a0f24',
  bgCard:  '#0d1530',
  bgHover: '#111827',

  // Borders
  border:  'rgba(59,130,246,0.13)',
  borderH: 'rgba(59,130,246,0.30)',

  // Text
  textPrimary: '#e2e8f0',
  textMuted:   '#64748b',
  textFaint:   '#334155',

  // Method / client accents
  flex:   '#3b9eff',
  moon:   '#a78bfa',
  fedavg: '#ff8c42',
  cA:     '#22d39a',
  cB:     '#3b9eff',
  cC:     '#ff8c42',
  cD:     '#fbbf24',
  cE:     '#a78bfa',

  // Typography
  mono: `'JetBrains Mono', 'Fira Code', 'Consolas', monospace`,
  sans: `'Inter', system-ui, sans-serif`,
  sz: {
    xxs: 9,
    xs:  11,
    sm:  12,
    md:  13,
    lg:  15,
  },
} as const;

export const clientColor = (id: string) =>
  ({ A: T.cA, B: T.cB, C: T.cC, D: T.cD, E: T.cE }[id] ?? T.textMuted);

export const methodColor = (m: string) =>
  ({ flex: T.flex, moon: T.moon, fedavg: T.fedavg }[m] ?? T.textMuted);
