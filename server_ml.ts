import fs from 'fs';
import path from 'path';

interface SkTree {
  l: number[];
  r: number[];
  f: number[];
  t: number[];
  v: number[];
}

type XgbNode = [number] | [number, number, XgbNode, XgbNode, number];

interface PortableWeights {
  features: string[];
  pollutants: string[];
  cities: string[];
  city_to_id: Record<string, number>;
  feature_ranges: Record<
    string,
    { min: number; p01: number; p05: number; median: number; p95: number; p99: number; max: number }
  >;
  imputer_medians: number[];
  scaler_mean: number[];
  scaler_scale: number[];
  ridge: { coef: number[]; intercept: number; background_mean: number[] };
  decision_tree: SkTree;
  random_forest: SkTree[];
  xgboost: { base_score: number; trees: XgbNode[] };
}

interface RegistryMeta {
  trained_at: string;
  best_model_id: string;
  dataset: { date_range: { start: string; end: string } };
  models: {
    id: string;
    name: string;
    family: string;
    test_metrics: {
      rmse: number;
      mae: number;
      r2: number;
      category_accuracy: number;
      macro_f1: number;
    };
  }[];
}

function aqiToCategory(aqi: number) {
  const val = Math.max(0, Math.min(500, Math.round(aqi)));
  if (val <= 50) return { category: 'Good', color: '#2E7D32', range: '0–50', advisory: 'Minimal impact; clean air.' };
  if (val <= 100)
    return {
      category: 'Satisfactory',
      color: '#7CB342',
      range: '51–100',
      advisory: 'Minor breathing discomfort to sensitive people.',
    };
  if (val <= 200)
    return {
      category: 'Moderately Polluted',
      color: '#F4C430',
      range: '101–200',
      advisory: 'Discomfort to people with lung or heart conditions.',
    };
  if (val <= 300)
    return {
      category: 'Poor',
      color: '#EF6C00',
      range: '201–300',
      advisory: 'Breathing discomfort on prolonged exposure.',
    };
  if (val <= 400)
    return {
      category: 'Very Poor',
      color: '#E53935',
      range: '301–400',
      advisory: 'Respiratory illness risk on prolonged exposure.',
    };
  return {
    category: 'Severe',
    color: '#8E0000',
    range: '401–500',
    advisory: 'Affects healthy people; serious impact on vulnerable groups.',
  };
}

function evalSkTree(tree: SkTree, x: number[], contribs?: number[]): number {
  let idx = 0;
  let prev = tree.v[0];
  while (tree.l[idx] !== -1) {
    const f = tree.f[idx];
    const nextIdx = x[f] <= tree.t[idx] ? tree.l[idx] : tree.r[idx];
    const nextVal = tree.v[nextIdx];
    if (contribs) contribs[f] += nextVal - prev;
    prev = nextVal;
    idx = nextIdx;
  }
  return prev;
}

function evalXgbNode(node: XgbNode, x: number[]): number {
  let cur = node;
  while (cur.length !== 1) {
    const [f, th, yesN, noN, missYes] = cur;
    const v = x[f];
    const goYes = Number.isNaN(v) ? missYes === 1 : v < th;
    cur = goYes ? yesN : noN;
  }
  return cur[0];
}

export class PortableMLEngine {
  private weights: PortableWeights | null = null;
  private registry: RegistryMeta | null = null;

  constructor(private rootDir: string) {
    this.load();
  }

  private load(): void {
    const wPath = path.join(this.rootDir, 'models', 'inference_weights.json');
    const rPath = path.join(this.rootDir, 'models', 'model_registry.json');
    if (fs.existsSync(wPath) && fs.existsSync(rPath)) {
      this.weights = JSON.parse(fs.readFileSync(wPath, 'utf-8')) as PortableWeights;
      this.registry = JSON.parse(fs.readFileSync(rPath, 'utf-8')) as RegistryMeta;
    }
  }

  isReady(): boolean {
    return this.weights !== null && this.registry !== null;
  }

  getModelsLoaded(): string[] {
    if (!this.weights) return [];
    return ['ridge', 'decision_tree', 'random_forest', 'xgboost'];
  }

  predict(payload: Record<string, unknown>): Record<string, unknown> {
    if (!this.weights || !this.registry) {
      return { ok: false, error: 'Saved portable model weights (models/inference_weights.json) not found.' };
    }

    const w = this.weights;
    const modelId = String(payload.model_id ?? this.registry.best_model_id);
    if (!['ridge', 'decision_tree', 'random_forest', 'xgboost'].includes(modelId)) {
      return {
        ok: false,
        error: `Model '${modelId}' is not supported for manual input. Choose ridge, decision_tree, random_forest, or xgboost.`,
      };
    }

    const errors: string[] = [];
    const warnings: string[] = [];
    const cleaned: Record<string, number | null> = {};
    const hardMax: Record<string, number> = {
      'PM2.5': 1500,
      PM10: 2000,
      NO2: 600,
      SO2: 600,
      CO: 60,
      O3: 600,
      NH3: 600,
    };

    let nonEmpty = 0;
    for (const p of w.pollutants) {
      const raw = payload[p];
      if (raw === null || raw === undefined || raw === '') {
        cleaned[p] = null;
        warnings.push(`${p} not provided; training-set median (${w.feature_ranges[p].median}) will be imputed.`);
        continue;
      }
      const val = Number(raw);
      if (!Number.isFinite(val)) {
        errors.push(`${p} must be a valid finite number.`);
        continue;
      }
      if (val < 0) {
        errors.push(`${p} cannot be negative (received ${val}).`);
        continue;
      }
      if (val > (hardMax[p] ?? 2000)) {
        errors.push(`${p} value ${val} exceeds plausible physical bound (${hardMax[p]}).`);
        continue;
      }
      cleaned[p] = val;
      nonEmpty++;
      if (val > w.feature_ranges[p].p99) {
        warnings.push(
          `${p} = ${val} exceeds the 99th percentile of the training data (${w.feature_ranges[p].p99}). Extrapolated prediction may be less reliable.`
        );
      } else if (val < w.feature_ranges[p].min) {
        warnings.push(`${p} = ${val} is below the minimum observed in training data (${w.feature_ranges[p].min}).`);
      }
    }

    if (nonEmpty < 2) {
      errors.push('Please provide at least 2 observed pollutant measurements for a meaningful prediction.');
    }

    const city = String(payload.city ?? 'Delhi');
    if (!(city in w.city_to_id)) {
      errors.push(`Unsupported city '${city}'. Choose from: ${w.cities.join(', ')}.`);
    }

    const month = Number(payload.month ?? 11);
    if (!Number.isInteger(month) || month < 1 || month > 12) {
      errors.push('Month must be an integer between 1 and 12.');
    }

    const rawDow = Number(payload.day_of_week ?? 2);
    const dow = Number.isInteger(rawDow) && rawDow >= 0 && rawDow <= 6 ? rawDow : 2;

    if (errors.length > 0) {
      return { ok: false, error: errors.join(' '), validation_errors: errors };
    }

    // Assemble imputed feature vector in exact trained order
    const rawRow: Record<string, number | null> = {
      ...cleaned,
      Month_sin: Math.sin((2 * Math.PI * month) / 12.0),
      Month_cos: Math.cos((2 * Math.PI * month) / 12.0),
      DayOfWeek: dow,
      City_ID: w.city_to_id[city],
    };

    const xImp = w.features.map((f, i) => {
      const v = rawRow[f];
      return v === null || v === undefined || Number.isNaN(v) ? w.imputer_medians[i] : v;
    });

    const xScaled = xImp.map((v, i) => (v - w.scaler_mean[i]) / (w.scaler_scale[i] || 1));

    let rawPred = 0;
    let explanation: {
      method: string;
      base_value: number;
      contributions: { feature: string; value: number; contribution: number }[];
    } | null = null;

    if (modelId === 'ridge') {
      const bg = w.ridge.background_mean;
      const dot = w.ridge.coef.reduce((acc, c, i) => acc + c * xScaled[i], 0);
      rawPred = w.ridge.intercept + dot;
      const base = w.ridge.intercept + w.ridge.coef.reduce((acc, c, i) => acc + c * bg[i], 0);
      const contribs = w.features.map((f, i) => ({
        feature: f,
        value: Number(xImp[i].toFixed(2)),
        contribution: Number((w.ridge.coef[i] * (xScaled[i] - bg[i])).toFixed(2)),
      }));
      contribs.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
      explanation = {
        method: 'Exact Linear Attribution (Standardized Ridge)',
        base_value: Number(base.toFixed(2)),
        contributions: contribs,
      };
    } else if (modelId === 'decision_tree') {
      rawPred = evalSkTree(w.decision_tree, xImp);
    } else if (modelId === 'random_forest') {
      const contribsArr = new Array<number>(w.features.length).fill(0);
      let sumPred = 0;
      let sumBase = 0;
      for (const tree of w.random_forest) {
        sumBase += tree.v[0];
        sumPred += evalSkTree(tree, xImp, contribsArr);
      }
      const n = Math.max(1, w.random_forest.length);
      rawPred = sumPred / n;
      const contribs = w.features.map((f, i) => ({
        feature: f,
        value: Number(xImp[i].toFixed(2)),
        contribution: Number((contribsArr[i] / n).toFixed(2)),
      }));
      contribs.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
      explanation = {
        method: 'Exact Tree-Path Attribution (Random Forest)',
        base_value: Number((sumBase / n).toFixed(2)),
        contributions: contribs,
      };
    } else if (modelId === 'xgboost') {
      rawPred = w.xgboost.base_score;
      for (const tree of w.xgboost.trees) {
        rawPred += evalXgbNode(tree, xImp);
      }
      // Marginal baseline contribution vs training medians for transparent attribution
      const basePred =
        w.xgboost.base_score +
        w.xgboost.trees.reduce((acc, tree) => acc + evalXgbNode(tree, w.imputer_medians), 0);
      const contribs = w.features.map((f, i) => {
        const replaced = [...w.imputer_medians];
        replaced[i] = xImp[i];
        const p =
          w.xgboost.base_score +
          w.xgboost.trees.reduce((acc, tree) => acc + evalXgbNode(tree, replaced), 0);
        return {
          feature: f,
          value: Number(xImp[i].toFixed(2)),
          contribution: Number((p - basePred).toFixed(2)),
        };
      });
      contribs.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
      explanation = {
        method: 'Marginal Feature Attribution (XGBoost Trees)',
        base_value: Number(basePred.toFixed(2)),
        contributions: contribs,
      };
    }

    if (!Number.isFinite(rawPred)) {
      return { ok: false, error: 'Model produced a non-finite prediction.' };
    }

    const predAqi = Math.max(0, Math.min(500, rawPred));
    const cat = aqiToCategory(predAqi);
    const meta = this.registry.models.find((m) => m.id === modelId)!;

    return {
      ok: true,
      predicted_aqi: Number(predAqi.toFixed(1)),
      raw_unclipped_aqi: Number(rawPred.toFixed(2)),
      category: cat.category,
      category_range: cat.range,
      category_color: cat.color,
      advisory: cat.advisory,
      model_id: modelId,
      model_name: meta.name,
      model_family: meta.family,
      prediction_label: `Prediction generated: ${meta.name}`,
      trained_at: this.registry.trained_at,
      dataset_date_range: this.registry.dataset.date_range,
      model_test_metrics: {
        rmse: meta.test_metrics.rmse,
        mae: meta.test_metrics.mae,
        r2: meta.test_metrics.r2,
        category_accuracy: meta.test_metrics.category_accuracy,
        macro_f1: meta.test_metrics.macro_f1,
      },
      inputs_used: Object.fromEntries(w.pollutants.map((p) => [p, cleaned[p]])),
      city,
      month,
      warnings,
      explanation,
    };
  }
}
