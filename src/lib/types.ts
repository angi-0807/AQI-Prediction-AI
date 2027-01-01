export interface MetricBlock {
  n_samples: number;
  rmse: number;
  mae: number;
  r2: number;
  mape_pct: number | null;
  category_accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  weighted_f1: number;
  per_class: Record<
    string,
    { precision: number; recall: number; f1: number; support: number }
  >;
  confusion_matrix: number[][];
  category_labels: string[];
}

export interface TrainedModelMeta {
  id: string;
  name: string;
  family: string;
  track: string;
  supports_manual: boolean;
  supports_shap: boolean;
  artifact: string;
  hyperparameters: Record<string, string | number | boolean>;
  val_metrics: MetricBlock;
  test_metrics: MetricBlock;
  description: string;
  training_curve?: {
    train_rmse: number[];
    val_rmse: number[];
    best_val_rmse: number;
    epochs_ran: number;
  };
}

export interface ForecastDay {
  horizon_day: number;
  date: string;
  predicted_aqi: number;
  category: string;
  lower_80: number;
  upper_80: number;
  horizon_test_rmse: number;
}

export interface CityForecastBundle {
  origin_date: string;
  origin_observed_aqi: number;
  origin_category: string;
  primary_model: string;
  xgboost_direct: ForecastDay[];
  lstm_multi_horizon: ForecastDay[];
}

export interface PlotItem {
  id: string;
  title: string;
  file: string;
  caption?: string;
}

export interface FeatureRange {
  min: number;
  p01: number;
  p05: number;
  median: number;
  p95: number;
  p99: number;
  max: number;
  mean: number;
  std: number;
}

export interface ModelRegistry {
  version: string;
  trained_at: string;
  project: string;
  author: string;
  dataset: {
    path: string;
    total_rows: number;
    train_rows: number;
    val_rows: number;
    test_rows: number;
    date_range: { start: string; end: string };
    splits: {
      train: { start: string; end: string };
      validation: { start: string; end: string };
      test: { start: string; end: string };
    };
    cities: string[];
    tabular_features: string[];
    pollutants: string[];
  };
  best_model_id: string;
  best_model_name: string;
  selection_criterion: string;
  models: TrainedModelMeta[];
  explainability: {
    xgboost_shap_importance: { feature: string; mean_abs_shap: number }[];
    random_forest_shap_importance: { feature: string; mean_abs_shap: number }[];
    random_forest_native_importance: { feature: string; importance: number }[];
    xgboost_native_importance: { feature: string; importance: number }[];
    plots: PlotItem[];
  };
  evaluation_plots: PlotItem[];
  forecasting_7d: {
    methodology: string;
    primary_forecaster: string;
    mean_test_rmse: {
      xgboost_direct: number;
      lstm_multi_horizon: number;
      persistence_baseline: number;
    };
    horizon_metrics: {
      xgboost_direct: Record<string, MetricBlock>;
      lstm_multi_horizon: Record<string, MetricBlock>;
      persistence_baseline: Record<string, MetricBlock>;
    };
    lstm_7d_training_curve: {
      train_rmse: number[];
      val_rmse: number[];
      best_val_rmse: number;
      epochs_ran: number;
    };
    latest_city_forecasts: Record<string, CityForecastBundle>;
  };
  feature_ranges: Record<string, FeatureRange>;
  official_categories: {
    range: string;
    category: string;
    color: string;
    advisory: string;
  }[];
}

export interface DataQualityReport {
  generated_at: string;
  data_source: {
    name: string;
    mirror: string;
    license: string;
    note: string;
  };
  target_date_range: { start: string; end: string };
  actual_date_range: { start: string; end: string };
  raw_station_records_filtered: number;
  station_duplicates_removed: number;
  aqi_duplicates_removed: number;
  merged_duplicates_removed: number;
  original_city_day_rows: number;
  cleaned_row_count: number;
  rows_dropped_missing_target_or_sparse_pollutants: number;
  imputation_policy: string;
  available_cities: string[];
  missing_requested_cities: string[];
  num_cities: number;
  missing_before_cleaning: Record<string, number>;
  missing_pct_before_cleaning: Record<string, number>;
  outliers_flagged_physical_bounds: Record<string, number>;
  physical_bounds: Record<string, [number, number]>;
  pollutant_availability: Record<
    string,
    {
      available_rows: number;
      missing_rows: number;
      availability_pct: number;
      mean: number | null;
      std: number | null;
      min: number | null;
      median: number | null;
      max: number | null;
    }
  >;
  city_summary: Record<
    string,
    {
      rows: number;
      start_date: string;
      end_date: string;
      avg_aqi: number;
      median_aqi: number;
      max_aqi: number;
      min_aqi: number;
      max_stations: number;
      missing_pollutants_pct: Record<string, number>;
    }
  >;
  category_distribution: Record<string, number>;
}

export interface CityOverviewRow {
  city: string;
  rows: number;
  start_date: string;
  end_date: string;
  mean_aqi: number;
  median_aqi: number;
  p90_aqi: number;
  max_aqi: number;
  latest_aqi: number;
  latest_date: string;
  max_stations: number;
  severe_plus_vp_pct: number;
  good_plus_sat_pct: number;
}

export interface DailyPoint {
  date: string;
  aqi: number;
  'PM2.5': number | null;
  PM10: number | null;
  NO2: number | null;
  SO2: number | null;
  CO: number | null;
  O3: number | null;
  NH3: number | null;
}

export interface DashboardSummary {
  cities: string[];
  city_overview: CityOverviewRow[];
  city_monthly: Record<string, { date: string; aqi: number }[]>;
  city_recent_daily: Record<string, DailyPoint[]>;
  city_pollutant_avg: Record<string, Record<string, number | null>>;
  city_category_distribution: Record<
    string,
    Record<string, { count: number; pct: number }>
  >;
  city_seasonal: Record<string, Record<string, number | null>>;
  national_monthly_cycle: { month: string; mean: number; median: number }[];
  national_category_distribution: Record<string, { count: number; pct: number }>;
  correlation_matrix: { columns: string[]; values: number[][] };
  eda_plots: PlotItem[];
}

export interface BootstrapPayload {
  ok: boolean;
  registry: ModelRegistry;
  quality: DataQualityReport;
  summary: DashboardSummary;
  worker: {
    ready: boolean;
    models_loaded: string[];
    error: string | null;
  };
}

export interface PredictResponse {
  ok: boolean;
  predicted_aqi: number;
  raw_unclipped_aqi: number;
  category: string;
  category_range: string;
  category_color: string;
  advisory: string;
  model_id: string;
  model_name: string;
  model_family: string;
  prediction_label: string;
  trained_at: string;
  dataset_date_range: { start: string; end: string };
  model_test_metrics: {
    rmse: number;
    mae: number;
    r2: number;
    category_accuracy: number;
    macro_f1: number;
  };
  inputs_used: Record<string, number | null>;
  city: string;
  month: number;
  warnings: string[];
  explanation: {
    method: string;
    base_value: number;
    contributions: { feature: string; value: number; contribution: number }[];
  } | null;
  error?: string;
}
