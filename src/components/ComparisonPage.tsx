import React, { useMemo, useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  Cell,
} from 'recharts';
import type { BootstrapPayload } from '../lib/types';
import { BAUHAUS_CITY_COLORS, CATEGORY_ORDER, POLLUTANT_UNITS, getCategoryMeta } from '../lib/aqi';
import { BauhausDivider } from './BauhausMarks';

interface ComparisonPageProps {
  data: BootstrapPayload;
  onInspectCity: (city: string) => void;
}

const POLLUTANTS = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3', 'NH3'] as const;

export const ComparisonPage: React.FC<ComparisonPageProps> = ({ data, onInspectCity }) => {
  const { summary } = data;
  const [selectedCities, setSelectedCities] = useState<string[]>([
    'Delhi',
    'Mumbai',
    'Kolkata',
    'Bengaluru',
  ]);
  const [activePollutant, setActivePollutant] = useState<(typeof POLLUTANTS)[number]>('PM2.5');
  const [sortBy, setSortBy] = useState<'mean_aqi' | 'p90_aqi' | 'severe_plus_vp_pct'>('mean_aqi');

  const toggleCity = (city: string) => {
    setSelectedCities((prev) => {
      if (prev.includes(city)) {
        return prev.length > 1 ? prev.filter((c) => c !== city) : prev;
      }
      return prev.length >= 6 ? [...prev.slice(1), city] : [...prev, city];
    });
  };

  // Build aligned monthly multi-city time series
  const trendData = useMemo(() => {
    const dateSet = new Set<string>();
    const cityMaps: Record<string, Map<string, number>> = {};
    for (const c of selectedCities) {
      const m = new Map<string, number>();
      for (const pt of summary.city_monthly[c] || []) {
        dateSet.add(pt.date);
        m.set(pt.date, pt.aqi);
      }
      cityMaps[c] = m;
    }
    return Array.from(dateSet)
      .sort()
      .map((date) => {
        const row: Record<string, string | number | null> = { date };
        for (const c of selectedCities) {
          row[c] = cityMaps[c].get(date) ?? null;
        }
        return row;
      });
  }, [selectedCities, summary.city_monthly]);

  const sortedOverview = useMemo(
    () => [...summary.city_overview].sort((a, b) => b[sortBy] - a[sortBy]),
    [summary.city_overview, sortBy]
  );

  const pollutantCompare = useMemo(
    () =>
      summary.cities
        .map((city) => ({
          city,
          value: summary.city_pollutant_avg[city]?.[activePollutant] ?? 0,
        }))
        .sort((a, b) => b.value - a.value),
    [summary.cities, summary.city_pollutant_avg, activePollutant]
  );

  const stackedCatData = useMemo(
    () =>
      summary.city_overview.map((row) => {
        const dist = summary.city_category_distribution[row.city] || {};
        const out: Record<string, string | number> = { city: row.city };
        for (const cat of CATEGORY_ORDER) {
          out[cat] = dist[cat]?.pct ?? 0;
        }
        return out;
      }),
    [summary.city_overview, summary.city_category_distribution]
  );

  return (
    <div className="space-y-8">
      <div className="pb-6 border-b border-[#171717]">
        <p className="text-xs font-mono text-[#5A5953]">Cross-City Environmental Benchmark · 2019–2026</p>
        <h1 className="text-3xl sm:text-4xl font-bold tracking-tight text-[#171717] mt-1">
          India-Wide Comparison
        </h1>
        <p className="text-sm text-[#3A3935] mt-1.5 max-w-[65ch]">
          Side-by-side analysis of all {summary.cities.length} supported Indian cities using genuine
          observed CPCB daily measurements. No fabricated data for unsupported locations.
        </p>
      </div>

      {/* Interactive Multi-City Historical Overlay */}
      <section className="border border-[#171717] bg-[#F5F3ED] p-6 space-y-5">
        <div className="flex flex-col gap-3">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <h2 className="text-xl font-bold text-[#171717]">Multi-City Monthly AQI Overlay</h2>
            <span className="text-xs font-mono text-[#5A5953]">Select 1–6 cities to compare</span>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {summary.cities.map((city) => {
              const active = selectedCities.includes(city);
              const colorIdx = selectedCities.indexOf(city);
              return (
                <button
                  key={city}
                  onClick={() => toggleCity(city)}
                  className={`px-3 py-1.5 text-xs font-medium border transition-colors cursor-pointer whitespace-nowrap ${
                    active
                      ? 'border-[#171717] text-[#F5F3ED]'
                      : 'border-[#171717]/30 text-[#171717] bg-[#ECEAE2] hover:border-[#171717]'
                  }`}
                  style={
                    active
                      ? { backgroundColor: BAUHAUS_CITY_COLORS[colorIdx % BAUHAUS_CITY_COLORS.length] }
                      : undefined
                  }
                >
                  {city}
                </button>
              );
            })}
          </div>
        </div>

        <div className="h-[310px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={trendData} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#D4D1C7" vertical={false} />
              <XAxis
                dataKey="date"
                minTickGap={38}
                tick={{ fill: '#171717', fontSize: 10.5, fontFamily: 'IBM Plex Mono' }}
                axisLine={{ stroke: '#171717' }}
              />
              <YAxis
                tick={{ fill: '#171717', fontSize: 11, fontFamily: 'IBM Plex Mono' }}
                axisLine={{ stroke: '#171717' }}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#F5F3ED',
                  border: '1px solid #171717',
                  borderRadius: 0,
                  fontSize: '12px',
                  fontFamily: 'IBM Plex Mono',
                }}
              />
              <Legend wrapperStyle={{ fontSize: '12px', fontFamily: 'DM Sans' }} />
              {selectedCities.map((city, idx) => (
                <Line
                  key={city}
                  type="monotone"
                  dataKey={city}
                  stroke={BAUHAUS_CITY_COLORS[idx % BAUHAUS_CITY_COLORS.length]}
                  strokeWidth={2}
                  dot={false}
                  connectNulls
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </section>

      {/* Pollutant Comparison + Stacked Categories */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-6 border border-[#171717] p-6 bg-[#F5F3ED] space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h2 className="text-lg font-bold text-[#171717]">Average {activePollutant} by City</h2>
              <p className="text-xs text-[#5A5953]">Measured in {POLLUTANT_UNITS[activePollutant]}</p>
            </div>
            <div className="flex flex-wrap gap-1 border border-[#171717] bg-[#ECEAE2] p-0.5">
              {POLLUTANTS.map((p) => (
                <button
                  key={p}
                  onClick={() => setActivePollutant(p)}
                  className={`px-2 py-1 text-[11px] font-mono cursor-pointer ${
                    activePollutant === p ? 'bg-[#171717] text-[#F5F3ED]' : 'text-[#171717]'
                  }`}
                >
                  {p}
                </button>
              ))}
            </div>
          </div>

          <div className="h-[320px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={pollutantCompare}
                layout="vertical"
                margin={{ top: 4, right: 16, left: 16, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#D4D1C7" horizontal={false} />
                <XAxis
                  type="number"
                  tick={{ fill: '#171717', fontSize: 10.5, fontFamily: 'IBM Plex Mono' }}
                  axisLine={{ stroke: '#171717' }}
                />
                <YAxis
                  type="category"
                  dataKey="city"
                  width={84}
                  tick={{ fill: '#171717', fontSize: 11, fontFamily: 'DM Sans' }}
                  axisLine={{ stroke: '#171717' }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#F5F3ED',
                    border: '1px solid #171717',
                    borderRadius: 0,
                    fontSize: '12px',
                    fontFamily: 'IBM Plex Mono',
                  }}
                />
                <Bar dataKey="value" stroke="#171717" strokeWidth={0.7}>
                  {pollutantCompare.map((entry, idx) => (
                    <Cell
                      key={entry.city}
                      fill={idx < 3 ? '#E53935' : idx < 7 ? '#F4C430' : '#2455A4'}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-6 border border-[#171717] p-6 bg-[#F5F3ED] space-y-4">
          <div>
            <h2 className="text-lg font-bold text-[#171717]">AQI Category Share by City</h2>
            <p className="text-xs text-[#5A5953]">100% stacked breakdown across official CPCB bands</p>
          </div>
          <div className="h-[320px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={stackedCatData}
                layout="vertical"
                margin={{ top: 4, right: 12, left: 16, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#D4D1C7" horizontal={false} />
                <XAxis
                  type="number"
                  domain={[0, 100]}
                  unit="%"
                  tick={{ fill: '#171717', fontSize: 10.5, fontFamily: 'IBM Plex Mono' }}
                  axisLine={{ stroke: '#171717' }}
                />
                <YAxis
                  type="category"
                  dataKey="city"
                  width={84}
                  tick={{ fill: '#171717', fontSize: 11, fontFamily: 'DM Sans' }}
                  axisLine={{ stroke: '#171717' }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#F5F3ED',
                    border: '1px solid #171717',
                    borderRadius: 0,
                    fontSize: '11px',
                    fontFamily: 'IBM Plex Mono',
                  }}
                />
                {CATEGORY_ORDER.map((cat) => (
                  <Bar
                    key={cat}
                    dataKey={cat}
                    stackId="a"
                    fill={getCategoryMeta(cat).color}
                    name={cat}
                  />
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      <BauhausDivider />

      {/* City Ranking Table */}
      <section className="space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <h2 className="text-xl font-bold text-[#171717]">City Summary Statistics Table</h2>
          <div className="flex items-center border border-[#171717] bg-[#ECEAE2] p-0.5 self-start text-xs">
            {(
              [
                ['mean_aqi', 'Mean AQI'],
                ['p90_aqi', '90th Pct'],
                ['severe_plus_vp_pct', 'Very Poor / Severe %'],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                onClick={() => setSortBy(k)}
                className={`px-3 py-1 font-medium cursor-pointer whitespace-nowrap ${
                  sortBy === k ? 'bg-[#171717] text-[#F5F3ED]' : 'text-[#171717]'
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto border border-[#171717] bg-[#F5F3ED]">
          <table className="w-full text-sm border-collapse">
            <thead>
              <tr className="bg-[#ECEAE2] border-b border-[#171717] text-xs font-mono">
                <th className="text-left p-3.5 font-semibold">City</th>
                <th className="text-right p-3.5 font-semibold">Observations</th>
                <th className="text-right p-3.5 font-semibold">Mean AQI</th>
                <th className="text-right p-3.5 font-semibold">Median</th>
                <th className="text-right p-3.5 font-semibold">90th Pct</th>
                <th className="text-right p-3.5 font-semibold">Peak</th>
                <th className="text-right p-3.5 font-semibold">Good/Sat %</th>
                <th className="text-right p-3.5 font-semibold">VP/Severe %</th>
                <th className="text-right p-3.5 font-semibold">Stations</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#171717]/20">
              {sortedOverview.map((row) => (
                <tr
                  key={row.city}
                  onClick={() => onInspectCity(row.city)}
                  className="hover:bg-[#ECEAE2] transition-colors cursor-pointer"
                >
                  <td className="p-3.5 font-semibold text-[#2455A4] hover:underline">{row.city}</td>
                  <td className="p-3.5 text-right font-mono tabular">{row.rows.toLocaleString()}</td>
                  <td className="p-3.5 text-right font-mono font-semibold tabular">{row.mean_aqi.toFixed(1)}</td>
                  <td className="p-3.5 text-right font-mono tabular">{row.median_aqi.toFixed(1)}</td>
                  <td className="p-3.5 text-right font-mono tabular">{row.p90_aqi.toFixed(1)}</td>
                  <td className="p-3.5 text-right font-mono tabular text-[#E53935]">{row.max_aqi.toFixed(0)}</td>
                  <td className="p-3.5 text-right font-mono tabular">{row.good_plus_sat_pct.toFixed(1)}%</td>
                  <td className="p-3.5 text-right font-mono tabular">{row.severe_plus_vp_pct.toFixed(1)}%</td>
                  <td className="p-3.5 text-right font-mono tabular">{row.max_stations}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
