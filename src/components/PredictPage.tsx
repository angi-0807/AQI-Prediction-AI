import React, { useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  Cell,
} from 'recharts';
import { AlertTriangle, RotateCcw } from 'lucide-react';
import type { BootstrapPayload, PredictResponse } from '../lib/types';
import { MONTH_NAMES, POLLUTANT_UNITS, getCategoryMeta } from '../lib/aqi';

interface PredictPageProps {
  data: BootstrapPayload;
}

const POLLUTANTS = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3', 'NH3'] as const;

const PRESETS: { label: string; city: string; month: number; vals: Record<string, string> }[] = [
  {
    label: 'Winter Smog (Delhi)',
    city: 'Delhi',
    month: 11,
    vals: { 'PM2.5': '195', PM10: '340', NO2: '78', SO2: '18', CO: '2.1', O3: '34', NH3: '42' },
  },
  {
    label: 'Moderate Urban (Mumbai)',
    city: 'Mumbai',
    month: 3,
    vals: { 'PM2.5': '48', PM10: '112', NO2: '36', SO2: '12', CO: '0.9', O3: '41', NH3: '16' },
  },
  {
    label: 'Monsoon Clean (Bengaluru)',
    city: 'Bengaluru',
    month: 7,
    vals: { 'PM2.5': '16', PM10: '38', NO2: '18', SO2: '6', CO: '0.5', O3: '22', NH3: '9' },
  },
];

export const PredictPage: React.FC<PredictPageProps> = ({ data }) => {
  const { registry } = data;
  const manualModels = registry.models.filter((m) => m.supports_manual);

  const [modelId, setModelId] = useState<string>(registry.best_model_id);
  const [city, setCity] = useState<string>('Delhi');
  const [month, setMonth] = useState<number>(11);
  const [inputs, setInputs] = useState<Record<string, string>>({
    'PM2.5': '85',
    PM10: '160',
    NO2: '42',
    SO2: '12',
    CO: '1.1',
    O3: '38',
    NH3: '24',
  });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const payload: Record<string, unknown> = {
        model_id: modelId,
        city,
        month,
        day_of_week: 2,
      };
      for (const p of POLLUTANTS) {
        const raw = inputs[p]?.trim();
        payload[p] = raw === '' ? null : Number(raw);
      }
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const json = (await res.json()) as PredictResponse;
      if (!res.ok || !json.ok) {
        setError(json.error || 'Prediction failed.');
        setResult(null);
      } else {
        setResult(json);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to reach local prediction server.');
    } finally {
      setLoading(false);
    }
  };

  const applyPreset = (preset: (typeof PRESETS)[number]) => {
    setCity(preset.city);
    setMonth(preset.month);
    setInputs(preset.vals);
    setError(null);
  };

  const handleReset = () => {
    setInputs({ 'PM2.5': '', PM10: '', NO2: '', SO2: '', CO: '', O3: '', NH3: '' });
    setResult(null);
    setError(null);
  };

  const catMeta = result ? getCategoryMeta(result.category) : null;
  const shapData = result?.explanation
    ? result.explanation.contributions.slice(0, 8).map((c) => ({
        feature: c.feature,
        contribution: c.contribution,
        value: c.value,
      }))
    : [];

  return (
    <div className="space-y-8">
      {/* Page Header */}
      <div className="pb-6 border-b border-[#171717] flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <p className="text-xs font-mono text-[#5A5953]">Interactive Local ML Inference · Live SHAP Attribution</p>
          <h1 className="text-3xl sm:text-4xl font-bold tracking-tight text-[#171717] mt-1">
            Manual AQI Prediction
          </h1>
          <p className="text-sm text-[#3A3935] mt-1.5 max-w-[65ch]">
            Enter observed ambient pollutant concentrations below. The selected locally trained and
            saved model executes on the server and returns an exact prediction with per-feature
            SHAP explanation where supported.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          {PRESETS.map((pr) => (
            <button
              key={pr.label}
              type="button"
              onClick={() => applyPreset(pr)}
              className="border border-[#171717] px-3 py-1.5 text-xs font-medium text-[#171717] bg-[#ECEAE2] hover:bg-[#F4C430] transition-colors cursor-pointer whitespace-nowrap"
            >
              {pr.label}
            </button>
          ))}
        </div>
      </div>

      {/* Main Split: Form | Output */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <form
          onSubmit={handleSubmit}
          className="lg:col-span-5 border border-[#171717] bg-[#F5F3ED] p-6 space-y-5"
        >
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div className="sm:col-span-2">
              <label htmlFor="pred-model" className="block text-xs font-mono text-[#5A5953] mb-1.5">
                Trained Model
              </label>
              <select
                id="pred-model"
                value={modelId}
                onChange={(e) => setModelId(e.target.value)}
                className="w-full border border-[#171717] bg-[#F5F3ED] px-3 py-2 text-sm font-medium text-[#171717]"
              >
                {manualModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name} {m.id === registry.best_model_id ? '— Best (Val RMSE)' : ''}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor="pred-city" className="block text-xs font-mono text-[#5A5953] mb-1.5">
                City Context
              </label>
              <select
                id="pred-city"
                value={city}
                onChange={(e) => setCity(e.target.value)}
                className="w-full border border-[#171717] bg-[#F5F3ED] px-3 py-2 text-sm text-[#171717]"
              >
                {registry.dataset.cities.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor="pred-month" className="block text-xs font-mono text-[#5A5953] mb-1.5">
                Month
              </label>
              <select
                id="pred-month"
                value={month}
                onChange={(e) => setMonth(Number(e.target.value))}
                className="w-full border border-[#171717] bg-[#F5F3ED] px-3 py-2 text-sm text-[#171717]"
              >
                {MONTH_NAMES.map((mn, idx) => (
                  <option key={mn} value={idx + 1}>
                    {mn}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="border-t border-[#171717]/20 pt-4 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-mono font-semibold text-[#171717]">
                Pollutant Concentrations
              </span>
              <span className="text-[11px] font-mono text-[#5A5953]">Leave blank to impute median</span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
              {POLLUTANTS.map((p) => {
                const fr = registry.feature_ranges[p];
                return (
                  <div key={p}>
                    <div className="flex items-baseline justify-between mb-1">
                      <label htmlFor={`in-${p}`} className="text-xs font-medium text-[#171717]">
                        {p}
                      </label>
                      <span className="text-[10px] font-mono text-[#5A5953]">
                        {POLLUTANT_UNITS[p]} · med {fr?.median}
                      </span>
                    </div>
                    <input
                      id={`in-${p}`}
                      type="number"
                      step="any"
                      min="0"
                      value={inputs[p]}
                      onChange={(e) => setInputs((prev) => ({ ...prev, [p]: e.target.value }))}
                      placeholder={fr ? String(fr.median) : '0'}
                      className="w-full border border-[#171717] bg-white px-3 py-2 text-sm font-mono tabular text-[#171717]"
                    />
                  </div>
                );
              })}
            </div>
          </div>

          {error && (
            <div className="border border-[#E53935] bg-[#E53935]/10 p-3 text-xs text-[#8E0000] flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          <div className="flex items-center gap-3 pt-2">
            <button
              type="submit"
              disabled={loading}
              className="flex-1 bg-[#171717] text-[#F5F3ED] py-2.5 px-5 text-sm font-medium hover:bg-[#E53935] transition-colors cursor-pointer disabled:opacity-60"
            >
              {loading ? 'Running Model…' : 'Generate AQI Prediction'}
            </button>
            <button
              type="button"
              onClick={handleReset}
              className="border border-[#171717] p-2.5 text-[#171717] hover:bg-[#ECEAE2] cursor-pointer"
              title="Clear inputs"
            >
              <RotateCcw className="w-4 h-4" />
            </button>
          </div>

          <p className="text-[11px] text-[#5A5953] leading-snug">
            Note: The PyTorch LSTM operates on 14 consecutive prior days of time-series history and
            is used in the City Dashboard 7-day forecast track rather than single-row manual input.
          </p>
        </form>

        {/* Result Column */}
        <div className="lg:col-span-7 space-y-6">
          {!result ? (
            <div className="border border-[#171717] bg-[#ECEAE2] p-10 min-h-[360px] flex flex-col justify-center items-start gap-4">
              <div className="flex items-center gap-2" aria-hidden="true">
                <span className="w-5 h-5 bg-[#E53935]" />
                <span className="w-5 h-5 rounded-full bg-[#F4C430]" />
                <span className="w-5 h-5 bg-[#2455A4]" />
              </div>
              <h2 className="text-2xl font-bold text-[#171717]">Awaiting Pollutant Input</h2>
              <p className="text-sm text-[#3A3935] max-w-[50ch] leading-relaxed">
                Submit pollutant concentrations on the left (or select one of the presets above) to
                run inference against the locally saved machine learning models. You will see the
                predicted AQI, official CPCB category, model test metrics, and exact SHAP feature
                contributions.
              </p>
            </div>
          ) : (
            <>
              {/* Big Prediction Poster */}
              <div className="border border-[#171717] bg-[#F5F3ED] p-6 sm:p-8 space-y-6">
                <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4">
                  <div className="space-y-1">
                    <p className="text-xs font-mono font-semibold text-[#2455A4]">
                      {result.prediction_label}.
                    </p>
                    <p className="text-xs font-mono text-[#5A5953]">
                      {result.model_family} · Local Saved Model · {result.city},{' '}
                      {MONTH_NAMES[result.month - 1]}
                    </p>
                  </div>
                  <div
                    className="px-3 py-1.5 text-xs font-bold tracking-wide border border-[#171717]"
                    style={{ backgroundColor: catMeta?.color, color: catMeta?.textOnBg }}
                  >
                    {catMeta?.symbol} {result.category} ({result.category_range})
                  </div>
                </div>

                <div className="flex flex-col sm:flex-row sm:items-end gap-6 border-y border-[#171717]/20 py-6">
                  <div>
                    <div className="text-xs font-mono text-[#5A5953] mb-1">Predicted CPCB AQI</div>
                    <div className="font-mono text-6xl sm:text-7xl font-bold tabular text-[#171717] leading-none">
                      {result.predicted_aqi.toFixed(1)}
                    </div>
                  </div>
                  <p className="text-sm text-[#3A3935] leading-relaxed max-w-[42ch] pb-1">
                    {result.advisory}
                  </p>
                </div>

                {/* Test Metrics Proof */}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                  <div>
                    <div className="text-[11px] font-mono text-[#5A5953]">Test RMSE</div>
                    <div className="font-mono text-lg font-semibold tabular text-[#171717]">
                      {result.model_test_metrics.rmse.toFixed(2)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] font-mono text-[#5A5953]">Test MAE</div>
                    <div className="font-mono text-lg font-semibold tabular text-[#171717]">
                      {result.model_test_metrics.mae.toFixed(2)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] font-mono text-[#5A5953]">Test R²</div>
                    <div className="font-mono text-lg font-semibold tabular text-[#171717]">
                      {result.model_test_metrics.r2.toFixed(4)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] font-mono text-[#5A5953]">Category Acc</div>
                    <div className="font-mono text-lg font-semibold tabular text-[#171717]">
                      {(result.model_test_metrics.category_accuracy * 100).toFixed(1)}%
                    </div>
                  </div>
                </div>

                {result.warnings.length > 0 && (
                  <div className="border border-[#D49B00] bg-[#F4C430]/20 p-3.5 space-y-1">
                    <div className="text-xs font-mono font-semibold text-[#171717] flex items-center gap-1.5">
                      <AlertTriangle className="w-3.5 h-3.5" />
                      Input Reliability Notices
                    </div>
                    {result.warnings.map((w, idx) => (
                      <p key={idx} className="text-xs text-[#3A3935]">
                        · {w}
                      </p>
                    ))}
                  </div>
                )}
              </div>

              {/* SHAP / Feature Attribution Panel */}
              {result.explanation && shapData.length > 0 ? (
                <div className="border border-[#171717] bg-[#F5F3ED] p-6 space-y-4">
                  <div className="flex flex-col sm:flex-row sm:items-baseline justify-between gap-2">
                    <h3 className="text-lg font-bold text-[#171717]">
                      Prediction Explanation (Feature Contributions)
                    </h3>
                    <span className="text-xs font-mono text-[#5A5953] tabular">
                      {result.explanation.method} · Base {result.explanation.base_value.toFixed(1)}
                    </span>
                  </div>
                  <p className="text-xs text-[#5A5953]">
                    Red bars push the predicted AQI upward above the training baseline; blue bars pull it
                    downward.
                  </p>
                  <div className="h-[250px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={shapData}
                        layout="vertical"
                        margin={{ top: 4, right: 20, left: 20, bottom: 4 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#D4D1C7" horizontal={false} />
                        <XAxis
                          type="number"
                          tick={{ fill: '#171717', fontSize: 10.5, fontFamily: 'IBM Plex Mono' }}
                          axisLine={{ stroke: '#171717' }}
                        />
                        <YAxis
                          type="category"
                          dataKey="feature"
                          width={72}
                          tick={{ fill: '#171717', fontSize: 11, fontFamily: 'IBM Plex Mono' }}
                          axisLine={{ stroke: '#171717' }}
                        />
                        <ReferenceLine x={0} stroke="#171717" strokeWidth={1.2} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#F5F3ED',
                            border: '1px solid #171717',
                            borderRadius: 0,
                            fontSize: '12px',
                            fontFamily: 'IBM Plex Mono',
                          }}
                          formatter={(val: unknown) => [
                            `${Number(val) >= 0 ? '+' : ''}${Number(val).toFixed(2)} AQI`,
                            'Contribution',
                          ]}
                        />
                        <Bar dataKey="contribution" stroke="#171717" strokeWidth={0.7}>
                          {shapData.map((d) => (
                            <Cell key={d.feature} fill={d.contribution >= 0 ? '#E53935' : '#2455A4'} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              ) : (
                <div className="border border-[#171717] bg-[#ECEAE2] p-5 text-xs text-[#3A3935]">
                  Per-prediction SHAP attribution is enabled for XGBoost, Random Forest, and Ridge
                  Regression. Switch models to inspect feature-level pollutant contributions.
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
