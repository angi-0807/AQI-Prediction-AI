import React from 'react';
import type { BootstrapPayload, PlotItem } from '../lib/types';
import { POLLUTANT_UNITS } from '../lib/aqi';
import { BauhausDivider } from './BauhausMarks';

interface EdaPageProps {
  data: BootstrapPayload;
  onOpenLightbox: (plot: PlotItem) => void;
}

export const EdaPage: React.FC<EdaPageProps> = ({ data, onOpenLightbox }) => {
  const { quality, registry, summary } = data;
  const totalRows = registry.dataset.total_rows;
  const trPct = (registry.dataset.train_rows / totalRows) * 100;
  const vaPct = (registry.dataset.val_rows / totalRows) * 100;
  const tePct = (registry.dataset.test_rows / totalRows) * 100;

  return (
    <div className="space-y-8">
      <div className="pb-6 border-b border-[#171717]">
        <p className="text-xs font-mono text-[#5A5953]">Data Quality Audit · Anti-Leakage Splits · 10 Saved Figures</p>
        <h1 className="text-3xl sm:text-4xl font-bold tracking-tight text-[#171717] mt-1">
          Exploratory Data Analysis & Dataset Report
        </h1>
        <p className="text-sm text-[#3A3935] mt-1.5 max-w-[68ch]">
          Source: {quality.data_source.name} ({quality.data_source.license}). Raw missing values are
          preserved honestly in the cleaned dataset; median imputers and scalers are fit strictly on
          the training split only.
        </p>
      </div>

      {/* Data Quality Summary Row */}
      <section className="grid grid-cols-2 lg:grid-cols-4 border border-[#171717] divide-y lg:divide-y-0 divide-x divide-[#171717] bg-[#F5F3ED]">
        <div className="p-5">
          <div className="text-xs font-mono text-[#5A5953]">Raw Station Records</div>
          <div className="font-mono text-3xl font-semibold tabular text-[#171717] mt-1.5">
            {quality.raw_station_records_filtered.toLocaleString()}
          </div>
          <div className="text-xs text-[#5A5953] mt-1">Aggregated to city-day medians</div>
        </div>
        <div className="p-5">
          <div className="text-xs font-mono text-[#5A5953]">Merged City-Days</div>
          <div className="font-mono text-3xl font-semibold tabular text-[#171717] mt-1.5">
            {quality.original_city_day_rows.toLocaleString()}
          </div>
          <div className="text-xs text-[#5A5953] mt-1">
            Duplicates removed: {quality.station_duplicates_removed + quality.aqi_duplicates_removed}
          </div>
        </div>
        <div className="p-5">
          <div className="text-xs font-mono text-[#5A5953]">Cleaned Dataset Rows</div>
          <div className="font-mono text-3xl font-semibold tabular text-[#2455A4] mt-1.5">
            {quality.cleaned_row_count.toLocaleString()}
          </div>
          <div className="text-xs text-[#5A5953] mt-1">
            Dropped (sparse / missing AQI): {quality.rows_dropped_missing_target_or_sparse_pollutants}
          </div>
        </div>
        <div className="p-5 bg-[#ECEAE2]">
          <div className="text-xs font-mono text-[#5A5953]">Observed Date Range</div>
          <div className="font-mono text-lg font-semibold tabular text-[#171717] mt-2">
            {quality.actual_date_range.start}
          </div>
          <div className="font-mono text-sm text-[#5A5953] tabular">
            → {quality.actual_date_range.end}
          </div>
        </div>
      </section>

      {/* Chronological Anti-Leakage Split Timeline */}
      <section className="border border-[#171717] bg-[#F5F3ED] p-6 space-y-4">
        <div>
          <h2 className="text-lg font-bold text-[#171717]">Chronological Train / Validation / Test Split</h2>
          <p className="text-xs text-[#5A5953] mt-0.5">
            Zero random shuffling — future observations never leak into training, imputation, or scaling.
          </p>
        </div>

        <div className="flex w-full h-10 border border-[#171717] overflow-hidden text-xs font-mono font-semibold">
          <div
            style={{ width: `${trPct}%` }}
            className="bg-[#2455A4] text-[#F5F3ED] flex items-center justify-center whitespace-nowrap px-2"
          >
            Train ({trPct.toFixed(0)}%)
          </div>
          <div
            style={{ width: `${vaPct}%` }}
            className="bg-[#F4C430] text-[#171717] flex items-center justify-center border-x border-[#171717] whitespace-nowrap px-1"
          >
            Val ({vaPct.toFixed(0)}%)
          </div>
          <div
            style={{ width: `${tePct}%` }}
            className="bg-[#E53935] text-[#F5F3ED] flex items-center justify-center whitespace-nowrap px-1"
          >
            Test ({tePct.toFixed(0)}%)
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs font-mono tabular">
          <div className="border-t-2 border-[#2455A4] pt-2">
            <div className="font-bold text-[#171717]">Training Set</div>
            <div className="text-[#5A5953]">
              {registry.dataset.splits.train.start} → {registry.dataset.splits.train.end}
            </div>
            <div className="text-[#171717]">{registry.dataset.train_rows.toLocaleString()} rows</div>
          </div>
          <div className="border-t-2 border-[#F4C430] pt-2">
            <div className="font-bold text-[#171717]">Validation Set</div>
            <div className="text-[#5A5953]">
              {registry.dataset.splits.validation.start} → {registry.dataset.splits.validation.end}
            </div>
            <div className="text-[#171717]">{registry.dataset.val_rows.toLocaleString()} rows</div>
          </div>
          <div className="border-t-2 border-[#E53935] pt-2">
            <div className="font-bold text-[#171717]">Untouched Held-Out Test</div>
            <div className="text-[#5A5953]">
              {registry.dataset.splits.test.start} → {registry.dataset.splits.test.end}
            </div>
            <div className="text-[#171717]">{registry.dataset.test_rows.toLocaleString()} rows</div>
          </div>
        </div>
      </section>

      {/* Pollutant Availability & Outliers Table */}
      <section className="space-y-3">
        <h2 className="text-xl font-bold text-[#171717]">Feature Availability & Outlier Audit</h2>
        <div className="overflow-x-auto border border-[#171717] bg-[#F5F3ED]">
          <table className="w-full text-sm border-collapse">
            <thead>
              <tr className="bg-[#ECEAE2] border-b border-[#171717] text-xs font-mono">
                <th className="text-left p-3 font-semibold">Feature</th>
                <th className="text-right p-3 font-semibold">Available</th>
                <th className="text-right p-3 font-semibold">Missing</th>
                <th className="text-right p-3 font-semibold">Mean</th>
                <th className="text-right p-3 font-semibold">Median</th>
                <th className="text-right p-3 font-semibold">Max</th>
                <th className="text-right p-3 font-semibold">Sensor Glitches Flagged</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#171717]/20">
              {Object.entries(quality.pollutant_availability).map(([col, stats]) => (
                <tr key={col} className="hover:bg-[#ECEAE2]">
                  <td className="p-3 font-medium text-[#171717]">
                    {col}{' '}
                    <span className="text-[11px] font-mono text-[#5A5953]">({POLLUTANT_UNITS[col] || ''})</span>
                  </td>
                  <td className="p-3 text-right font-mono tabular">{stats.availability_pct.toFixed(1)}%</td>
                  <td className="p-3 text-right font-mono tabular">{stats.missing_rows.toLocaleString()}</td>
                  <td className="p-3 text-right font-mono tabular">{stats.mean?.toFixed(2) ?? '—'}</td>
                  <td className="p-3 text-right font-mono tabular">{stats.median?.toFixed(2) ?? '—'}</td>
                  <td className="p-3 text-right font-mono tabular">{stats.max?.toFixed(1) ?? '—'}</td>
                  <td className="p-3 text-right font-mono tabular">
                    {quality.outliers_flagged_physical_bounds[col] ?? 0}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <BauhausDivider />

      {/* All 10 Saved EDA Plots */}
      <section className="space-y-4">
        <div>
          <h2 className="text-xl font-bold text-[#171717]">Exploratory Analysis Figures (outputs/eda/)</h2>
          <p className="text-xs text-[#5A5953] mt-0.5">
            All 10 generated figures saved directly to disk · Click any plot to inspect at full resolution
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {summary.eda_plots.map((plot, idx) => (
            <button
              key={plot.id}
              onClick={() => onOpenLightbox(plot)}
              className="text-left border border-[#171717] bg-[#F5F3ED] hover:bg-[#ECEAE2] transition-colors cursor-pointer flex flex-col overflow-hidden"
            >
              <div className="p-3 bg-[#F5F3ED] border-b border-[#171717]/20">
                <img
                  src={plot.file}
                  alt={plot.title}
                  className="w-full h-56 object-contain"
                  referrerPolicy="no-referrer"
                />
              </div>
              <div className="p-4 flex items-start gap-3">
                <span className="font-mono text-xs font-semibold text-[#E53935] shrink-0 pt-0.5 tabular">
                  {String(idx + 1).padStart(2, '0')}.
                </span>
                <div>
                  <div className="text-sm font-bold text-[#171717]">{plot.title}</div>
                  {plot.caption && <p className="text-xs text-[#5A5953] mt-1">{plot.caption}</p>}
                </div>
              </div>
            </button>
          ))}
        </div>
      </section>
    </div>
  );
};
