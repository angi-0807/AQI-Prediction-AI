import React, { useState } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from 'recharts';
import type { BootstrapPayload, PlotItem } from '../lib/types';
import { BauhausDivider } from './BauhausMarks';

interface ModelsPageProps {
  data: BootstrapPayload;
  onOpenLightbox: (plot: PlotItem) => void;
}

const SHORT_LABELS = ['Good', 'Sat.', 'Mod.', 'Poor', 'V. Poor', 'Severe'];

export const ModelsPage: React.FC<ModelsPageProps> = ({ data, onOpenLightbox }) => {
  const { registry } = data;
  const [cmModelId, setCmModelId] = useState<string>(registry.best_model_id);
  const cmModel = registry.models.find((m) => m.id === cmModelId) || registry.models[0];
  const cm = cmModel.test_metrics.confusion_matrix;
  const cmMax = Math.max(1, ...cm.flat());

  const lstmModel = registry.models.find((m) => m.id === 'lstm');
  const lstmCurve = (lstmModel?.training_curve?.train_rmse || []).map((val, idx) => ({
    epoch: idx + 1,
    train: val,
    val: lstmModel?.training_curve?.val_rmse[idx] ?? null,
  }));

  const horizonChartData = [1, 2, 3, 4, 5, 6, 7].map((h) => ({
    horizon: `Day +${h}`,
    xgb: registry.forecasting_7d.horizon_metrics.xgboost_direct[String(h)]?.rmse ?? 0,
    lstm: registry.forecasting_7d.horizon_metrics.lstm_multi_horizon[String(h)]?.rmse ?? 0,
    persistence: registry.forecasting_7d.horizon_metrics.persistence_baseline[String(h)]?.rmse ?? 0,
  }));

  const importanceCompare = registry.explainability.xgboost_shap_importance.slice(0, 8).map((row) => {
    const rfRow = registry.explainability.random_forest_shap_importance.find(
      (r) => r.feature === row.feature
    );
    return {
      feature: row.feature,
      xgboost: row.mean_abs_shap,
      randomForest: rfRow?.mean_abs_shap ?? 0,
    };
  });

  return (
    <div className="space-y-8">
      <div className="pb-6 border-b border-[#171717]">
        <p className="text-xs font-mono text-[#5A5953]">
          Untouched Test Set: {registry.dataset.splits.test.start} to {registry.dataset.splits.test.end} (
          {registry.dataset.test_rows.toLocaleString()} rows)
        </p>
        <h1 className="text-3xl sm:text-4xl font-bold tracking-tight text-[#171717] mt-1">
          Model Performance & SHAP Explainability
        </h1>
        <p className="text-sm text-[#3A3935] mt-1.5 max-w-[68ch]">
          All metrics below are measured directly on the chronologically held-out test set. Best
          pollutant-to-AQI model ({registry.best_model_name}) was selected strictly by lowest
          validation RMSE ({registry.models.find((m) => m.id === registry.best_model_id)?.val_metrics.rmse.toFixed(3)}).
        </p>
      </div>

      {/* Exact Model Comparison Table */}
      <section className="space-y-3">
        <h2 className="text-xl font-bold text-[#171717]">Held-Out Test Benchmark Table</h2>
        <div className="overflow-x-auto border border-[#171717] bg-[#F5F3ED]">
          <table className="w-full text-sm border-collapse">
            <thead>
              <tr className="bg-[#ECEAE2] border-b border-[#171717] text-xs font-mono">
                <th className="text-left p-3.5 font-semibold">Model</th>
                <th className="text-left p-3.5 font-semibold">Task Track</th>
                <th className="text-right p-3.5 font-semibold">RMSE</th>
                <th className="text-right p-3.5 font-semibold">MAE</th>
                <th className="text-right p-3.5 font-semibold">R²</th>
                <th className="text-right p-3.5 font-semibold">Category Acc</th>
                <th className="text-right p-3.5 font-semibold">Macro F1</th>
                <th className="text-right p-3.5 font-semibold">Weighted F1</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#171717]/20">
              {registry.models.map((m) => {
                const isBest = m.id === registry.best_model_id;
                return (
                  <tr key={m.id} className={isBest ? 'bg-[#F4C430]/20' : 'hover:bg-[#ECEAE2]'}>
                    <td className="p-3.5">
                      <div className="font-bold text-[#171717]">{m.name}</div>
                      <div className="text-[11px] font-mono text-[#5A5953]">
                        {isBest ? 'Selected Best · ' : ''}Val RMSE {m.val_metrics.rmse.toFixed(3)}
                      </div>
                    </td>
                    <td className="p-3.5 text-xs text-[#3A3935]">{m.track}</td>
                    <td className="p-3.5 text-right font-mono font-semibold tabular">
                      {m.test_metrics.rmse.toFixed(3)}
                    </td>
                    <td className="p-3.5 text-right font-mono tabular">{m.test_metrics.mae.toFixed(3)}</td>
                    <td className="p-3.5 text-right font-mono tabular">{m.test_metrics.r2.toFixed(4)}</td>
                    <td className="p-3.5 text-right font-mono tabular">
                      {(m.test_metrics.category_accuracy * 100).toFixed(2)}%
                    </td>
                    <td className="p-3.5 text-right font-mono tabular">{m.test_metrics.macro_f1.toFixed(4)}</td>
                    <td className="p-3.5 text-right font-mono tabular">
                      {m.test_metrics.weighted_f1.toFixed(4)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="text-xs text-[#5A5953]">
          Note: Regression metrics (RMSE, MAE, R²) measure continuous AQI prediction error, whereas
          Category Accuracy & F1 measure classification into the 6 official CPCB tiers. LSTM
          operates strictly on 14 prior days without seeing target-day pollutant concentrations.
        </p>
      </section>

      {/* Confusion Matrix + 7-Day Horizon Error */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-6 border border-[#171717] p-6 bg-[#F5F3ED] space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h2 className="text-lg font-bold text-[#171717]">AQI Category Confusion Matrix</h2>
              <p className="text-xs text-[#5A5953]">Rows: Actual CPCB · Columns: Predicted</p>
            </div>
            <select
              value={cmModelId}
              onChange={(e) => setCmModelId(e.target.value)}
              className="border border-[#171717] bg-[#ECEAE2] px-2.5 py-1.5 text-xs font-medium text-[#171717]"
              aria-label="Select model for confusion matrix"
            >
              {registry.models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </select>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-[11px] font-mono border-collapse">
              <thead>
                <tr>
                  <th className="p-1.5 text-left text-[#5A5953]">Act \ Pred</th>
                  {SHORT_LABELS.map((lbl) => (
                    <th key={lbl} className="p-1.5 text-center font-semibold text-[#171717]">
                      {lbl}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {cm.map((row, rIdx) => (
                  <tr key={SHORT_LABELS[rIdx]}>
                    <td className="p-1.5 font-semibold text-[#171717] whitespace-nowrap">
                      {SHORT_LABELS[rIdx]}
                    </td>
                    {row.map((val, cIdx) => {
                      const intensity = val / cmMax;
                      const isDiag = rIdx === cIdx;
                      const bg = isDiag
                        ? `rgba(36, 85, 164, ${0.14 + intensity * 0.86})`
                        : val > 0
                        ? `rgba(229, 57, 53, ${0.06 + intensity * 0.65})`
                        : '#ECEAE2';
                      const txt = intensity > 0.45 ? '#FFFFFF' : '#171717';
                      return (
                        <td
                          key={cIdx}
                          className="p-2.5 text-center tabular border border-[#F5F3ED]"
                          style={{ backgroundColor: bg, color: txt }}
                        >
                          {val.toLocaleString()}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="text-xs font-mono text-[#5A5953] tabular pt-1">
            Accuracy: {(cmModel.test_metrics.category_accuracy * 100).toFixed(2)}% · Macro F1:{' '}
            {cmModel.test_metrics.macro_f1.toFixed(4)} · Weighted F1:{' '}
            {cmModel.test_metrics.weighted_f1.toFixed(4)}
          </div>
        </div>

        <div className="lg:col-span-6 border border-[#171717] p-6 bg-[#F5F3ED] space-y-4">
          <div>
            <h2 className="text-lg font-bold text-[#171717]">7-Day Forecast Error by Horizon</h2>
            <p className="text-xs text-[#5A5953]">
              Held-out test RMSE comparing XGBoost Direct, PyTorch LSTM 7d & Naive Persistence
            </p>
          </div>
          <div className="h-[270px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={horizonChartData} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#D4D1C7" vertical={false} />
                <XAxis
                  dataKey="horizon"
                  tick={{ fill: '#171717', fontSize: 11, fontFamily: 'IBM Plex Mono' }}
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
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Line type="monotone" dataKey="xgb" stroke="#E53935" strokeWidth={2.4} name="XGBoost Direct" />
                <Line type="monotone" dataKey="lstm" stroke="#2455A4" strokeWidth={2.4} name="PyTorch LSTM (7d)" />
                <Line
                  type="monotone"
                  dataKey="persistence"
                  stroke="#171717"
                  strokeWidth={1.8}
                  strokeDasharray="5 4"
                  name="Persistence Baseline"
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* SHAP Feature Importance + LSTM Loss Curve */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-6 border border-[#171717] p-6 bg-[#F5F3ED] space-y-4">
          <div>
            <h2 className="text-lg font-bold text-[#171717]">Global SHAP Importance Comparison</h2>
            <p className="text-xs text-[#5A5953]">Mean |SHAP| impact on predicted AQI (test sample)</p>
          </div>
          <div className="h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={importanceCompare} margin={{ top: 8, right: 12, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#D4D1C7" vertical={false} />
                <XAxis
                  dataKey="feature"
                  tick={{ fill: '#171717', fontSize: 10.5, fontFamily: 'IBM Plex Mono' }}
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
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Bar dataKey="xgboost" fill="#E53935" stroke="#171717" strokeWidth={0.7} name="XGBoost SHAP" />
                <Bar dataKey="randomForest" fill="#2455A4" stroke="#171717" strokeWidth={0.7} name="Random Forest SHAP" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-6 border border-[#171717] p-6 bg-[#F5F3ED] space-y-4">
          <div>
            <h2 className="text-lg font-bold text-[#171717]">PyTorch LSTM Training Curve</h2>
            <p className="text-xs text-[#5A5953]">
              Early stopping monitored on validation RMSE (best val RMSE:{' '}
              {lstmModel?.training_curve?.best_val_rmse?.toFixed(2)})
            </p>
          </div>
          <div className="h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={lstmCurve} margin={{ top: 8, right: 16, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#D4D1C7" vertical={false} />
                <XAxis
                  dataKey="epoch"
                  tick={{ fill: '#171717', fontSize: 10.5, fontFamily: 'IBM Plex Mono' }}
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
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Line type="monotone" dataKey="train" stroke="#2455A4" strokeWidth={2.2} name="Train RMSE" />
                <Line type="monotone" dataKey="val" stroke="#E53935" strokeWidth={2.2} name="Validation RMSE" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      <BauhausDivider />

      {/* Saved SHAP Explainability Plots Gallery */}
      <section className="space-y-4">
        <div>
          <h2 className="text-xl font-bold text-[#171717]">Saved SHAP Explainability Plots</h2>
          <p className="text-xs text-[#5A5953] mt-0.5">
            Generated during training under outputs/shap/ · Click any figure to expand
          </p>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {registry.explainability.plots.map((plot) => (
            <button
              key={plot.id}
              onClick={() => onOpenLightbox(plot)}
              className="text-left border border-[#171717] bg-[#F5F3ED] hover:bg-[#ECEAE2] transition-colors cursor-pointer overflow-hidden flex flex-col"
            >
              <div className="bg-[#F5F3ED] p-3 border-b border-[#171717]/20">
                <img
                  src={plot.file}
                  alt={plot.title}
                  className="w-full h-56 object-contain"
                  referrerPolicy="no-referrer"
                />
              </div>
              <div className="p-4">
                <div className="text-sm font-bold text-[#171717]">{plot.title}</div>
                {plot.caption && <p className="text-xs text-[#5A5953] mt-1">{plot.caption}</p>}
              </div>
            </button>
          ))}
        </div>
      </section>
    </div>
  );
};
