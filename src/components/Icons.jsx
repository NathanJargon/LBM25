const base = {
  width: 18,
  height: 18,
  viewBox: '0 0 24 24',
  fill: 'none',
  stroke: 'currentColor',
  strokeWidth: 1.8,
  strokeLinecap: 'round',
  strokeLinejoin: 'round',
  'aria-hidden': true,
}

export const SearchIcon = ({ size = 18 }) => (
  <svg {...base} width={size} height={size}>
    <circle cx="11" cy="11" r="7" />
    <path d="m20 20-3.5-3.5" />
  </svg>
)

export const SparklesIcon = ({ size = 18 }) => (
  <svg {...base} width={size} height={size}>
    <path d="M12 3l1.9 5.3L19 10l-5.1 1.7L12 17l-1.9-5.3L5 10l5.1-1.7Z" />
    <path d="M19 16l.7 2.1L22 19l-2.3.9L19 22l-.7-2.1L16 19l2.3-.9Z" />
  </svg>
)

export const SlidersIcon = ({ size = 16 }) => (
  <svg {...base} width={size} height={size}>
    <line x1="4" y1="6" x2="20" y2="6" />
    <line x1="4" y1="12" x2="20" y2="12" />
    <line x1="4" y1="18" x2="20" y2="18" />
    <circle cx="9" cy="6" r="2" fill="var(--surface)" />
    <circle cx="15" cy="12" r="2" fill="var(--surface)" />
    <circle cx="10" cy="18" r="2" fill="var(--surface)" />
  </svg>
)

export const ChartIcon = ({ size = 16 }) => (
  <svg {...base} width={size} height={size}>
    <path d="M4 20h16" />
    <rect x="6" y="12" width="3" height="8" rx="1" />
    <rect x="11" y="7" width="3" height="13" rx="1" />
    <rect x="16" y="10" width="3" height="10" rx="1" />
  </svg>
)

export const BookIcon = ({ size = 16 }) => (
  <svg {...base} width={size} height={size}>
    <path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v16H6.5A2.5 2.5 0 0 0 4 21.5Z" />
    <path d="M4 5.5v16" />
  </svg>
)

export const SunIcon = ({ size = 17 }) => (
  <svg {...base} width={size} height={size}>
    <circle cx="12" cy="12" r="4" />
    <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
  </svg>
)

export const MoonIcon = ({ size = 17 }) => (
  <svg {...base} width={size} height={size}>
    <path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8Z" />
  </svg>
)

export const CloseIcon = ({ size = 18 }) => (
  <svg {...base} width={size} height={size}>
    <path d="M18 6 6 18M6 6l12 12" />
  </svg>
)

export const ResetIcon = ({ size = 14 }) => (
  <svg {...base} width={size} height={size}>
    <path d="M3 12a9 9 0 1 0 3-6.7L3 8" />
    <path d="M3 3v5h5" />
  </svg>
)

export const ArrowRightIcon = ({ size = 15 }) => (
  <svg {...base} width={size} height={size}>
    <path d="M5 12h14M13 6l6 6-6 6" />
  </svg>
)

export const CheckCircleIcon = ({ size = 16 }) => (
  <svg {...base} width={size} height={size}>
    <circle cx="12" cy="12" r="9" />
    <path d="m8.5 12.5 2.3 2.3 4.7-5.3" />
  </svg>
)

export const ShieldIcon = ({ size = 16 }) => (
  <svg {...base} width={size} height={size}>
    <path d="M12 3 4 6v6c0 5 3.4 8.5 8 9.8 4.6-1.3 8-4.8 8-9.8V6Z" />
    <path d="m9 12 2 2 4-4" />
  </svg>
)

export const BoltIcon = ({ size = 15 }) => (
  <svg {...base} width={size} height={size}>
    <path d="M13 2 4 14h7l-1 8 10-12h-7Z" />
  </svg>
)

export const ExternalLinkIcon = ({ size = 13 }) => (
  <svg {...base} width={size} height={size}>
    <path d="M15 3h6v6" />
    <path d="M10 14 21 3" />
    <path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6" />
  </svg>
)

export const CopyIcon = ({ size = 14 }) => (
  <svg {...base} width={size} height={size}>
    <rect x="9" y="9" width="11" height="11" rx="2" />
    <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
  </svg>
)

export const CheckIcon = ({ size = 14 }) => (
  <svg {...base} width={size} height={size}>
    <path d="m5 12 5 5L20 7" />
  </svg>
)

export const ShareIcon = ({ size = 14 }) => (
  <svg {...base} width={size} height={size}>
    <circle cx="18" cy="5" r="3" />
    <circle cx="6" cy="12" r="3" />
    <circle cx="18" cy="19" r="3" />
    <path d="m8.6 13.5 6.8 4M15.4 6.5l-6.8 4" />
  </svg>
)

export const DownloadIcon = ({ size = 14 }) => (
  <svg {...base} width={size} height={size}>
    <path d="M12 3v12m0 0-4-4m4 4 4-4" />
    <path d="M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" />
  </svg>
)

export const ClockIcon = ({ size = 13 }) => (
  <svg {...base} width={size} height={size}>
    <circle cx="12" cy="12" r="9" />
    <path d="M12 7v5l3 2" />
  </svg>
)
