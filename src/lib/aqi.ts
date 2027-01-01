export const CATEGORY_ORDER = [
  'Good',
  'Satisfactory',
  'Moderately Polluted',
  'Poor',
  'Very Poor',
  'Severe',
] as const;

export const CATEGORY_META: Record<
  string,
  { color: string; textOnBg: string; range: string; short: string; symbol: string }
> = {
  Good: { color: '#2E7D32', textOnBg: '#FFFFFF', range: '0–50', short: 'Good', symbol: '○' },
  Satisfactory: { color: '#7CB342', textOnBg: '#171717', range: '51–100', short: 'Sat.', symbol: '◐' },
  'Moderately Polluted': {
    color: '#F4C430',
    textOnBg: '#171717',
    range: '101–200',
    short: 'Mod.',
    symbol: '▲',
  },
  Poor: { color: '#EF6C00', textOnBg: '#FFFFFF', range: '201–300', short: 'Poor', symbol: '◆' },
  'Very Poor': { color: '#E53935', textOnBg: '#FFFFFF', range: '301–400', short: 'V. Poor', symbol: '■' },
  Severe: { color: '#8E0000', textOnBg: '#FFFFFF', range: '401–500', short: 'Severe', symbol: '✖' },
};

export function getCategoryMeta(category: string) {
  return (
    CATEGORY_META[category] || {
      color: '#5A5953',
      textOnBg: '#FFFFFF',
      range: '—',
      short: category,
      symbol: '·',
    }
  );
}

export function aqiCategoryFromValue(aqi: number): string {
  const v = Math.max(0, Math.min(500, Math.round(aqi)));
  if (v <= 50) return 'Good';
  if (v <= 100) return 'Satisfactory';
  if (v <= 200) return 'Moderately Polluted';
  if (v <= 300) return 'Poor';
  if (v <= 400) return 'Very Poor';
  return 'Severe';
}

export const POLLUTANT_UNITS: Record<string, string> = {
  'PM2.5': 'µg/m³',
  PM10: 'µg/m³',
  NO2: 'µg/m³',
  SO2: 'µg/m³',
  CO: 'mg/m³',
  O3: 'µg/m³',
  NH3: 'µg/m³',
  Temp: '°C',
  Humidity: '%',
  WindSpeed: 'm/s',
  AQI: 'index',
};

export const MONTH_NAMES = [
  'January',
  'February',
  'March',
  'April',
  'May',
  'June',
  'July',
  'August',
  'September',
  'October',
  'November',
  'December',
];

export const BAUHAUS_CITY_COLORS = [
  '#E53935',
  '#2455A4',
  '#171717',
  '#D49B00',
  '#2E7D32',
  '#8E0000',
];

export function formatDateShort(isoDate: string): string {
  const dt = new Date(isoDate + 'T00:00:00');
  if (Number.isNaN(dt.getTime())) return isoDate;
  return dt.toLocaleDateString('en-IN', { day: '2-digit', month: 'short' });
}

export function formatDateFull(isoDate: string): string {
  const dt = new Date(isoDate + 'T00:00:00');
  if (Number.isNaN(dt.getTime())) return isoDate;
  return dt.toLocaleDateString('en-IN', { day: '2-digit', month: 'short', year: 'numeric' });
}
