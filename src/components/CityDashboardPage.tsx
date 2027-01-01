import React, { useMemo, useState } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  BarChart,
  Bar,
  ComposedChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  Cell,
} from 'recharts';
import type { BootstrapPayload } from '../lib/types';
import { CATEGORY_ORDER, POLLUTANT_UNITS, formatDateShort, getCategoryMeta } from '../lib/aqi';
import { BauhausDivider } from './BauhausMarks';

interface CityDashboardPageProps {
  data: BootstrapPayload;
  selectedCity: string;
  onSelectCity: (city: string) => void;
}

const POLLUTANTS = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3', 'NH3'] as const;

export const CityDashboardPage: React.FC<CityDashboardPageProps> = ({
  data,
  selectedCity,
  onSelectCity,
}) => {
  const { registry, summary, quality } = data;
  const [forecastModelKey, setForecastModelKey] = useState<'xgboost_direct' | 'lstm_multi_horizon'>(
    'xgboost_direct'
  );
  const [trendMode, setTrendMode] = useState<'monthly' | 'daily'>('monthly');
  const [activePollutant, setActivePollutant] = useState<(typeof POLLUTANTS)[number]>('PM2.5');

  const cityMeta = quality.city_summary[selectedCity];
  const cityForecast = registry.forecasting_7d.latest_city_forecasts[selectedCity];
  const forecastDays = cityForecast ? cityForecast[forecastModelKey] : [];
  const monthlySeries = summary.city_monthly[selectedCity] || [];
  const dailySeries = summary.city_recent_daily[selectedCity] || [];
  const catDist = summary.city_category_distribution[selectedCity] || {};
  const pollutantAvgs = summary.city_pollutant_avg[selectedCity] || {};

  const forecastChartData = useMemo(() => {
    if (!cityForecast) return [];
    const base = [
      {
        label: 'Origin',
        date: formatDateShort(cityForecast.origin_date),
        aqi: cityForecast.origin_observed_aqi,
        band: [cityForecast.origin_observed_aqi, cityForecast.origin_observed_aqi],
        isOrigin: true,
      },
    ];
    for (const d of forecastDays) {
      base.push({
        label: `Day +${d.horizon_day}`,
        date: formatDateShort(d.date),
        aqi: d.predicted_aqi,
        band: [d.lower_80, d.upper_80],
        isOrigin: false,
      });
    }
    return base;
  }, [cityForecast, forecastDays]);

  const catChartData = CATEGORY_ORDER.map((cat) => ({
    category: getCategoryMeta(cat).short,
    fullName: cat,
    pct: catDist[cat]?.pct ?? 0,
    count: catDist[cat]?.count ?? 0,
    color: getCategoryMeta(cat).color,
  }));

  const pollutantBarData = POLLUTANTS.map((p) => ({
    name: p,
    value: pollutantAvgs[p] ?? 0,
    unit: POLLUTANT_UNITS[p],
  }));

  const activeForecastName =
    forecastModelKey === 'xgboost_direct'
      ? 'XGBoost Direct Multi-Horizon (7d)'
      : 'PyTorch LSTM Multi-Horizon (7d)';

  return (
    <div className="space-y-8">
      {/* Header + City Selector */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-6 border-b border-[#171717]">
        <div>
          <p className="text-xs font-mono text-[#5A5953]">City Pollution Analysis & 7-Day ML Forecast</p>
          <h1 className="text-3xl sm:text-4xl font-bold tracking-tight text-[#171717] mt-1">
            {selectedCity}
          </h1>
          <p className="text-xs font-mono text-[#5A5953] mt-1 tabular">
            {cityMeta?.rows.toLocaleString()} observations · {cityMeta?.start_date} to {cityMeta?.end_date} · Up to{' '}
            {cityMeta?.max_stations} CPCB monitoring stations
          </p>
        </div>

        <div className="flex items-center gap-3">
          <label htmlFor="city-select" className="text-xs font-mono text-[#5A5953] whitespace-nowrap">
            Select City
          </label>
          <select
            id="city-select"
            value={selectedCity}
            onChange={(e) => onSelectCity(e.target.value)}
            className="border border-[#171717] bg-[#F5F3ED] px-4 py-2 text-sm font-medium text-[#171717] cursor-pointer min-w-[180px]"
          >
            {summary.cities.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* City Summary Metrics Strip */}
      <section className="grid grid-cols-2 lg:grid-cols-4 border border-[#171717] divide-y lg:divide-y-0 divide-x divide-[#171717] bg-[#F5F3ED]">
        <div className="p-5">
          <div className="text-xs font-mono text-[#5A5953]">Mean Historical AQI</div>
          <div className="font-mono text-3xl font-semibold tabular text-[#171717] mt-1.5">
            {cityMeta?.avg_aqi.toFixed(1)}
          </div>
          <div className="text-xs text-[#5A5953] mt-1">Median {cityMeta?.median_aqi.toFixed(1)}</div>
        </div>
        <div className="p-5">
          <div className="text-xs font-mono text-[#5A5953]">Peak Recorded AQI</div>
          <div className="font-mono text-3xl font-semibold tabular text-[#E53935] mt-1.5">
            {cityMeta?.max_aqi.toFixed(0)}
          </div>
          <div className="text-xs text-[#5A5953] mt-1">Lowest {cityMeta?.min_aqi.toFixed(0)}</div>
        </div>
        <div className="p-5">
          <div className="text-xs font-mono text-[#5A5953]">Latest Observed ({cityForecast?.origin_date})</div>
          <div className="font-mono text-3xl font-semibold tabular text-[#2455A4] mt-1.5">
            {cityForecast?.origin_observed_aqi.toFixed(0)}
          </div>
          <div className="text-xs text-[#171717] mt-1 font-medium">
            {getCategoryMeta(cityForecast?.origin_category || '').symbol} {cityForecast?.origin_category}
          </div>
        </div>
        <div className="p-5 bg-[#ECEAE2]">
          <div className="text-xs font-mono text-[#5A5953]">Good / Satisfactory Days</div>
          <div className="font-mono text-3xl font-semibold tabular text-[#171717] mt-1.5">
            {((catDist['Good']?.pct || 0) + (catDist['Satisfactory']?.pct || 0)).toFixed(1)}%
          </div>
          <div className="text-xs text-[#5A5953] mt-1">
            Very Poor / Severe: {((catDist['Very Poor']?.pct || 0) + (catDist['Severe']?.pct || 0)).toFixed(1)}%
          </div>
        </div>
      </section>

      {/* 7-Day Genuine Forecast Section */}
      <section className="border border-[#171717] bg-[#F5F3ED] p-6 space-y-6">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <p className="text-xs font-mono text-[#5A5953]">
              Origin: {cityForecast?.origin_date} (Observed AQI {cityForecast?.origin_observed_aqi}) · Local Trained Model
            </p>
            <h2 className="text-2xl font-bold tracking-tight text-[#171717] mt-0.5">
              7-Day Leakage-Free AQI Forecast
            </h2>
          </div>

          <div className="flex items-center border border-[#171717] bg-[#ECEAE2] p-0.5 self-start">
            <button
              onClick={() => setForecastModelKey('xgboost_direct')}
              className={`px-3.5 py-1.5 text-xs font-medium transition-colors cursor-pointer whitespace-nowrap ${
                forecastModelKey === 'xgboost_direct'
                  ? 'bg-[#171717] text-[#F5F3ED]'
                  : 'text-[#171717] hover:bg-[#E6E4DE]'
              }`}
            >
              XGBoost Direct (7d)
            </button>
            <button
              onClick={() => setForecastModelKey('lstm_multi_horizon')}
              className={`px-3.5 py-1.5 text-xs font-medium transition-colors cursor-pointer whitespace-nowrap ${
                forecastModelKey === 'lstm_multi_horizon'
                  ? 'bg-[#171717] text-[#F5F3ED]'
                  : 'text-[#171717] hover:bg-[#E6E4DE]'
              }`}
            >
              PyTorch LSTM (7d)
            </button>
          </div>
        </div>

        {/* 7 Day Cards */}
        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 border-t border-l border-[#171717]">
          {forecastDays.map((d) => {
            const meta = getCategoryMeta(d.category);
            return (
              <div
                key={d.horizon_day}
                className="p-3.5 border-r border-b border-[#171717] bg-[#F5F3ED] flex flex-col justify-between gap-3"
              >
                <div>
                  <div className="text-[11px] font-mono text-[#5A5953]">Day +{d.horizon_day}</div>
                  <div className="text-xs font-medium text-[#171717] mt-0.5">{formatDateShort(d.date)}</div>
                </div>
                <div className="font-mono text-3xl font-semibold tabular text-[#171717] leading-none">
                  {Math.round(d.predicted_aqi)}
                </div>
                <div className="space-y-1.5">
                  <div className="h-1.5 w-full" style={{ backgroundColor: meta.color }} />
                  <div className="text-[11px] font-medium text-[#171717] leading-tight">
                    {meta.symbol} {d.category}
                  </div>
                  <div className="text-[10px] font-mono text-[#5A5953] tabular">
                    80% PI: {Math.round(d.lower_80)}–{Math.round(d.upper_80)}
                  </div>
                </div>
              </div>
            );
          })}
        </div>

        {/* Forecast Interval Chart */}
        <div className="h-[240px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={forecastChartData} margin={{ top: 10, right: 18, left: -12, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#D4D1C7" vertical={false} />
              <XAxis
                dataKey="label"
                tick={{ fill: '#171717', fontSize: 11, fontFamily: 'IBM Plex Mono' }}
                axisLine={{ stroke: '#171717' }}
              />
              <YAxis
                domain={[0, 'auto']}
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
              <ReferenceLine y={100} stroke="#7CB342" strokeDasharray="4 4" />
              <ReferenceLine y={200} stroke="#D49B00" strokeDasharray="4 4" />
              <ReferenceLine y={300} stroke="#E53935" strokeDasharray="4 4" />
              <Area
                type="monotone"
                dataKey="band"
                fill="#2455A4"
                fillOpacity={0.14}
                stroke="#2455A4"
                strokeOpacity={0.35}
                strokeDasharray="3 3"
                name="80% Calibrated Interval"
              />
              <Line
                type="monotone"
                dataKey="aqi"
                stroke="#E53935"
                strokeWidth={2.5}
                dot={{ r: 4, fill: '#171717', stroke: '#F5F3ED', strokeWidth: 1.5 }}
                name="Predicted AQI"
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>

        <p className="text-xs text-[#5A5953] leading-relaxed border-t border-[#171717]/20 pt-3">
          <span className="font-mono font-semibold text-[#171717]">Model: {activeForecastName}.</span>{' '}
          {registry.forecasting_7d.methodology}
        </p>
      </section>

      <BauhausDivider />

      {/* Historical AQI Trend */}
      <section className="border border-[#171717] p-6 bg-[#F5F3ED] space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <h2 className="text-xl font-bold tracking-tight text-[#171717]">
              Historical AQI Trend — {selectedCity}
            </h2>
            <p className="text-xs text-[#5A5953] mt-0.5">
              Official CPCB daily 4 p.m. observations · dashed lines show 100 / 200 / 300 category boundaries
            </p>
          </div>
          <div className="flex items-center border border-[#171717] bg-[#ECEAE2] p-0.5 self-start">
            <button
              onClick={() => setTrendMode('monthly')}
              className={`px-3 py-1.5 text-xs font-medium cursor-pointer whitespace-nowrap ${
                trendMode === 'monthly' ? 'bg-[#171717] text-[#F5F3ED]' : 'text-[#171717]'
              }`}
            >
              Monthly (2019–2026)
            </button>
            <button
              onClick={() => setTrendMode('daily')}
              className={`px-3 py-1.5 text-xs font-medium cursor-pointer whitespace-nowrap ${
                trendMode === 'daily' ? 'bg-[#171717] text-[#F5F3ED]' : 'text-[#171717]'
              }`}
            >
              Recent 180 Days
            </button>
          </div>
        </div>

        <div className="h-[290px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart
              data={trendMode === 'monthly' ? monthlySeries : dailySeries}
              margin={{ top: 8, right: 16, left: -12, bottom: 4 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#D4D1C7" vertical={false} />
              <XAxis
                dataKey="date"
                minTickGap={30}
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
              <ReferenceLine y={100} stroke="#7CB342" strokeDasharray="3 3" />
              <ReferenceLine y={200} stroke="#F4C430" strokeDasharray="3 3" />
              <ReferenceLine y={300} stroke="#E53935" strokeDasharray="3 3" />
              <Line
                type="monotone"
                dataKey="aqi"
                stroke="#171717"
                strokeWidth={2}
                dot={false}
                name="Observed AQI"
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </section>

      {/* Pollutant Trends + Category Distribution */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-7 border border-[#171717] p-6 bg-[#F5F3ED] space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <h2 className="text-lg font-bold text-[#171717]">Recent Pollutant Trend (180 Days)</h2>
              <p className="text-xs text-[#5A5953]">
                Observed {activePollutant} in {POLLUTANT_UNITS[activePollutant]}
              </p>
            </div>
            <div className="flex flex-wrap gap-1 border border-[#171717] bg-[#ECEAE2] p-0.5">
              {POLLUTANTS.map((p) => (
                <button
                  key={p}
                  onClick={() => setActivePollutant(p)}
                  className={`px-2 py-1 text-[11px] font-mono cursor-pointer ${
                    activePollutant === p ? 'bg-[#2455A4] text-[#F5F3ED]' : 'text-[#171717] hover:bg-[#E6E4DE]'
                  }`}
                >
                  {p}
                </button>
              ))}
            </div>
          </div>

          <div className="h-[230px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={dailySeries} margin={{ top: 6, right: 12, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#D4D1C7" vertical={false} />
                <XAxis
                  dataKey="date"
                  minTickGap={34}
                  tick={{ fill: '#171717', fontSize: 10, fontFamily: 'IBM Plex Mono' }}
                  axisLine={{ stroke: '#171717' }}
                />
                <YAxis
                  tick={{ fill: '#171717', fontSize: 10.5, fontFamily: 'IBM Plex Mono' }}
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
                <Line
                  type="monotone"
                  dataKey={activePollutant}
                  stroke="#2455A4"
                  strokeWidth={2}
                  dot={false}
                  connectNulls
                  name={`${activePollutant} (${POLLUTANT_UNITS[activePollutant]})`}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-5 border border-[#171717] p-6 bg-[#F5F3ED] space-y-4">
          <div>
            <h2 className="text-lg font-bold text-[#171717]">AQI Category Distribution</h2>
            <p className="text-xs text-[#5A5953]">Share of historical days per official CPCB tier</p>
          </div>
          <div className="h-[230px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={catChartData} margin={{ top: 6, right: 8, left: -18, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#D4D1C7" vertical={false} />
                <XAxis
                  dataKey="category"
                  tick={{ fill: '#171717', fontSize: 10.5, fontFamily: 'DM Sans' }}
                  axisLine={{ stroke: '#171717' }}
                />
                <YAxis
                  unit="%"
                  tick={{ fill: '#171717', fontSize: 10.5, fontFamily: 'IBM Plex Mono' }}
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
                  formatter={(value: unknown, _name: unknown, props: { payload?: { count?: number; fullName?: string } }) => [
                    `${Number(value).toFixed(1)}% (${props?.payload?.count ?? 0} days)`,
                    props?.payload?.fullName || 'Share',
                  ]}
                />
                <Bar dataKey="pct" stroke="#171717" strokeWidth={0.8}>
                  {catChartData.map((entry) => (
                    <Cell key={entry.fullName} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Historical Mean Pollutant Summary Row */}
      <section className="space-y-2">
        <h3 className="text-xs font-mono font-semibold text-[#5A5953]">
          Historical Mean Pollutant Concentrations — {selectedCity}
        </h3>
        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 border border-[#171717] divide-y sm:divide-y-0 divide-x divide-[#171717] bg-[#ECEAE2]">
          {pollutantBarData.map((p) => (
            <div key={p.name} className="p-3.5">
              <div className="text-xs font-mono text-[#5A5953]">{p.name}</div>
              <div className="font-mono text-xl font-semibold tabular text-[#171717] mt-1">
                {p.value ? p.value.toFixed(p.name === 'CO' ? 2 : 1) : '—'}
              </div>
              <div className="text-[10px] font-mono text-[#5A5953]">{p.unit}</div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
};
