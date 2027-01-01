import express, { type Request, type Response } from 'express';
import { execFileSync, spawn, type ChildProcessWithoutNullStreams } from 'child_process';
import fs from 'fs';
import path from 'path';
import readline from 'readline';
import { fileURLToPath } from 'url';
import { PortableMLEngine } from './server_ml.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname);

const PORT = Number(process.env.PORT || 3000);
const IS_PROD = process.env.NODE_ENV === 'production';

const REGISTRY_PATH = path.join(ROOT, 'models', 'model_registry.json');
const QUALITY_PATH = path.join(ROOT, 'data', 'processed', 'data_quality_report.json');
const SUMMARY_PATH = path.join(ROOT, 'data', 'processed', 'dashboard_summary.json');

interface PendingRequest {
  resolve: (value: Record<string, unknown>) => void;
  reject: (err: Error) => void;
  timer: NodeJS.Timeout;
}

class LocalInferenceBridge {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private ready = false;
  private nextId = 1;
  private pending = new Map<number, PendingRequest>();
  private starting = false;
  private lastError: string | null = null;
  private modelsLoaded: string[] = [];
  private engineMode: 'python-shap' | 'portable-local' | 'unavailable' = 'unavailable';
  private portable: PortableMLEngine;

  constructor() {
    this.portable = new PortableMLEngine(ROOT);
  }

  private findUsablePython(): string | null {
    const candidates = [
      path.join(ROOT, '.venv', 'bin', 'python'),
      process.env.PYTHON_BIN || 'python3',
    ];
    for (const bin of candidates) {
      if (bin.includes('/') && !fs.existsSync(bin)) continue;
      try {
        execFileSync(bin, ['-c', 'import joblib, numpy, pandas, sklearn, xgboost, shap'], {
          stdio: 'ignore',
          timeout: 4000,
        });
        return bin;
      } catch {
        continue;
      }
    }
    return null;
  }

  start(): void {
    if (this.proc || this.starting) return;
    if (!fs.existsSync(REGISTRY_PATH)) {
      this.lastError = 'Saved models not found. Run scripts/train_models.py first.';
      return;
    }

    const pyBin = this.findUsablePython();
    if (!pyBin) {
      // Clean fallback to genuine pure-TypeScript engine using exported trained weights/trees
      if (this.portable.isReady()) {
        this.engineMode = 'portable-local';
        this.ready = true;
        this.modelsLoaded = this.portable.getModelsLoaded();
        this.lastError = null;
        console.log(
          `[ML Engine] Running portable local inference engine (exact exported weights). Loaded models: ${this.modelsLoaded.join(', ')}`
        );
      } else {
        this.engineMode = 'unavailable';
        this.lastError = 'Python ML packages (joblib, scikit-learn, xgboost, shap) not installed and portable weights not found.';
        console.warn(`[ML Engine] ${this.lastError}`);
      }
      return;
    }

    this.starting = true;
    const workerScript = path.join(ROOT, 'scripts', 'predict_worker.py');
    const proc = spawn(pyBin, [workerScript], {
      cwd: ROOT,
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    this.proc = proc;

    const rl = readline.createInterface({ input: proc.stdout });
    rl.on('line', (line) => {
      try {
        const msg = JSON.parse(line);
        if (msg.ready) {
          this.engineMode = 'python-shap';
          this.ready = true;
          this.starting = false;
          this.lastError = null;
          this.modelsLoaded = Array.isArray(msg.models_loaded) ? msg.models_loaded : [];
          console.log(`[ML Worker] Ready (Python + SHAP). Loaded models: ${this.modelsLoaded.join(', ')}`);
          return;
        }
        if (typeof msg.id === 'number' && this.pending.has(msg.id)) {
          const item = this.pending.get(msg.id)!;
          clearTimeout(item.timer);
          this.pending.delete(msg.id);
          item.resolve(msg.result);
        }
      } catch (err) {
        console.error('[ML Worker] Invalid JSON line:', line, err);
      }
    });

    proc.stderr.on('data', (chunk) => {
      const text = chunk.toString().trim();
      if (text && !text.includes('UserWarning')) {
        console.error('[ML Worker stderr]', text);
      }
    });

    proc.on('exit', (code) => {
      this.proc = null;
      this.starting = false;
      for (const [, item] of this.pending) {
        clearTimeout(item.timer);
        item.reject(new Error(`Inference worker exited (code ${code})`));
      }
      this.pending.clear();
      if (this.portable.isReady()) {
        this.engineMode = 'portable-local';
        this.ready = true;
        this.modelsLoaded = this.portable.getModelsLoaded();
      } else {
        this.engineMode = 'unavailable';
        this.ready = false;
        this.lastError = `Inference worker exited (code ${code})`;
      }
    });
  }

  getStatus() {
    return {
      ready: this.ready,
      engine: this.engineMode,
      models_loaded: this.modelsLoaded,
      error: this.lastError,
    };
  }

  async predict(payload: Record<string, unknown>): Promise<Record<string, unknown>> {
    if (!this.ready && !this.proc && !this.starting) this.start();

    if (this.engineMode === 'portable-local' && this.portable.isReady()) {
      return this.portable.predict(payload);
    }

    if (!this.ready) {
      for (let i = 0; i < 40; i++) {
        if (this.ready) break;
        await new Promise((r) => setTimeout(r, 250));
      }
    }

    if (this.engineMode === 'portable-local' && this.portable.isReady()) {
      return this.portable.predict(payload);
    }

    if (!this.proc || !this.ready) {
      throw new Error(this.lastError || 'Local ML inference engine is still initializing.');
    }

    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error('Inference request timed out.'));
      }, 15000);
      this.pending.set(id, { resolve, reject, timer });
      this.proc!.stdin.write(JSON.stringify({ id, action: 'predict', payload }) + '\n');
    });
  }
}

function readJsonSafe(filePath: string): Record<string, unknown> | null {
  if (!fs.existsSync(filePath)) return null;
  try {
    return JSON.parse(fs.readFileSync(filePath, 'utf-8'));
  } catch {
    return null;
  }
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '256kb' }));

  const bridge = new LocalInferenceBridge();
  bridge.start();

  app.use('/outputs', express.static(path.join(ROOT, 'outputs'), { maxAge: '1h' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    const hasRegistry = fs.existsSync(REGISTRY_PATH);
    res.json({
      ok: true,
      mode: 'local-ml-inference',
      external_prediction_api: false,
      models_available: hasRegistry,
      worker: bridge.getStatus(),
    });
  });

  app.get('/api/bootstrap', (_req: Request, res: Response) => {
    const registry = readJsonSafe(REGISTRY_PATH);
    const quality = readJsonSafe(QUALITY_PATH);
    const summary = readJsonSafe(SUMMARY_PATH);

    if (!registry || !quality || !summary) {
      res.status(503).json({
        ok: false,
        error: 'Trained model artifacts or dataset summary files are missing.',
      });
      return;
    }

    res.json({
      ok: true,
      registry,
      quality,
      summary,
      worker: bridge.getStatus(),
    });
  });

  app.get('/api/models', (_req: Request, res: Response) => {
    const registry = readJsonSafe(REGISTRY_PATH);
    if (!registry) {
      res.status(503).json({ ok: false, error: 'Model registry not found.' });
      return;
    }
    res.json({ ok: true, registry });
  });

  app.get('/api/data-quality', (_req: Request, res: Response) => {
    const quality = readJsonSafe(QUALITY_PATH);
    if (!quality) {
      res.status(503).json({ ok: false, error: 'Data quality report not found.' });
      return;
    }
    res.json({ ok: true, quality });
  });

  app.get('/api/forecast/:city', (req: Request, res: Response) => {
    const registry = readJsonSafe(REGISTRY_PATH) as {
      forecasting_7d?: {
        latest_city_forecasts?: Record<string, unknown>;
        primary_forecaster?: string;
        methodology?: string;
      };
    } | null;
    if (!registry?.forecasting_7d?.latest_city_forecasts) {
      res.status(503).json({ ok: false, error: 'Saved forecasts unavailable.' });
      return;
    }
    const city = String(req.params.city);
    const fc = registry.forecasting_7d.latest_city_forecasts[city];
    if (!fc) {
      res.status(404).json({ ok: false, error: `No trained forecast available for city '${city}'.` });
      return;
    }
    res.json({
      ok: true,
      city,
      primary_forecaster: registry.forecasting_7d.primary_forecaster,
      methodology: registry.forecasting_7d.methodology,
      forecast: fc,
    });
  });

  app.post('/api/predict', async (req: Request, res: Response) => {
    try {
      const payload = req.body;
      if (!payload || typeof payload !== 'object') {
        res.status(400).json({ ok: false, error: 'Invalid JSON request body.' });
        return;
      }
      const result = await bridge.predict(payload as Record<string, unknown>);
      if (!result.ok) {
        res.status(400).json(result);
        return;
      }
      res.json(result);
    } catch (err) {
      res.status(500).json({
        ok: false,
        error: err instanceof Error ? err.message : 'Prediction failed.',
      });
    }
  });

  if (IS_PROD && fs.existsSync(path.join(ROOT, 'dist'))) {
    app.use(express.static(path.join(ROOT, 'dist')));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(ROOT, 'dist', 'index.html'));
    });
  } else {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`AQI Prediction System server running on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Fatal server startup error:', err);
  process.exit(1);
});
