import React from 'react';

export const BauhausBrandMark: React.FC<{ className?: string }> = ({ className = 'w-7 h-7' }) => (
  <svg
    viewBox="0 0 36 36"
    fill="none"
    xmlns="http://www.w3.org/2000/svg"
    className={className}
    aria-hidden="true"
  >
    <rect x="1" y="1" width="16" height="16" fill="#E53935" />
    <circle cx="27" cy="9" r="8" fill="#F4C430" />
    <path d="M1 35 L17 19 L17 35 Z" fill="#2455A4" />
    <rect x="19" y="19" width="16" height="16" fill="#171717" />
  </svg>
);

export const BauhausHeroGraphic: React.FC<{ className?: string }> = ({ className = 'w-full h-full' }) => (
  <svg
    viewBox="0 0 320 260"
    fill="none"
    xmlns="http://www.w3.org/2000/svg"
    className={className}
    aria-hidden="true"
  >
    <rect x="0" y="0" width="320" height="260" fill="#ECEAE2" />
    {/* Subtle structural grid lines */}
    <line x1="80" y1="0" x2="80" y2="260" stroke="#171717" strokeOpacity="0.1" strokeWidth="1" />
    <line x1="160" y1="0" x2="160" y2="260" stroke="#171717" strokeOpacity="0.1" strokeWidth="1" />
    <line x1="240" y1="0" x2="240" y2="260" stroke="#171717" strokeOpacity="0.1" strokeWidth="1" />
    <line x1="0" y1="65" x2="320" y2="65" stroke="#171717" strokeOpacity="0.1" strokeWidth="1" />
    <line x1="0" y1="130" x2="320" y2="130" stroke="#171717" strokeOpacity="0.1" strokeWidth="1" />
    <line x1="0" y1="195" x2="320" y2="195" stroke="#171717" strokeOpacity="0.1" strokeWidth="1" />

    {/* Bauhaus geometric atmospheric composition */}
    <rect x="24" y="24" width="112" height="112" fill="#2455A4" />
    <circle cx="80" cy="80" r="36" fill="#F5F3ED" />
    <circle cx="80" cy="80" r="14" fill="#171717" />

    <path d="M160 24 L296 24 L296 130 Z" fill="#F4C430" />
    <circle cx="242" cy="148" r="56" fill="#E53935" />
    <path d="M24 195 A56 56 0 0 1 136 195 Z" fill="#171717" />

    <rect x="24" y="195" width="112" height="40" fill="#171717" />
    <rect x="160" y="195" width="52" height="40" fill="#F5F3ED" stroke="#171717" strokeWidth="1.5" />
    <circle cx="186" cy="215" r="8" fill="#2455A4" />
    <polygon points="240,235 296,235 296,195" fill="#171717" />
  </svg>
);

export const BauhausDivider: React.FC = () => (
  <div className="flex items-center w-full gap-0 my-8" aria-hidden="true">
    <div className="h-[2px] flex-1 bg-[#171717]" />
    <div className="w-2.5 h-2.5 bg-[#E53935] shrink-0" />
    <div className="w-2.5 h-2.5 rounded-full bg-[#F4C430] shrink-0 mx-1" />
    <div className="w-2.5 h-2.5 bg-[#2455A4] shrink-0" />
    <div className="h-[1px] w-16 bg-[#171717]/40 shrink-0" />
  </div>
);
