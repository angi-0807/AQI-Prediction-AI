import { useEffect, useState } from 'react';
import {
  LayoutGrid,
  MapPin,
  Sliders,
  BarChart3,
  Cpu,
  FileBarChart,
  Menu,
  X,
} from 'lucide-react';
import type { BootstrapPayload, PlotItem } from './lib/types';
import { BauhausBrandMark } from './components/BauhausMarks';
import { OverviewPage } from './components/OverviewPage';
import { CityDashboardPage } from './components/CityDashboardPage';
import { PredictPage } from './components/PredictPage';
import { ComparisonPage } from './components/ComparisonPage';
import { ModelsPage } from './components/ModelsPage';
import { EdaPage } from './components/EdaPage';

type TabId = 'overview' | 'city' | 'predict' | 'comparison' | 'models' | 'eda';

const NAV_ITEMS: { id: TabId; label: string; icon: typeof LayoutGrid }[] = [
  { id: 'overview', label: 'Overview', icon: LayoutGrid },
  { id: 'city', label: 'City Explorer', icon: MapPin },
  { id: 'predict', label: 'Manual Predict', icon: Sliders },
  { id: 'comparison', label: 'India Compare', icon: BarChart3 },
  { id: 'models', label: 'Models & SHAP', icon: Cpu },
  { id: 'eda', label: 'EDA & Dataset', icon: FileBarChart },
];

export default function App() {
  const [data, setData] = useState<BootstrapPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<TabId>('overview');
  const [selectedCity, setSelectedCity] = useState<string>('Delhi');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [lightboxPlot, setLightboxPlot] = useState<PlotItem | null>(null);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const res = await fetch('/api/bootstrap');
        const json = (await res.json()) as BootstrapPayload & { error?: string };
        if (!res.ok || !json.ok) {
          throw new Error(json.error || 'Failed to load trained models and dataset summary.');
        }
        if (active) {
          setData(json);
          if (json.summary.cities.length > 0 && !json.summary.cities.includes('Delhi')) {
            setSelectedCity(json.summary.cities[0]);
          }
        }
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : 'Unable to connect to local server.');
        }
      } finally {
        if (active) setLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  const handleNavigate = (tab: string, city?: string) => {
    setActiveTab(tab as TabId);
    if (city) setSelectedCity(city);
    setMobileMenuOpen(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <div className="min-h-screen bg-[#F5F3ED] text-[#171717] flex">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:flex-col lg:w-[248px] shrink-0 border-r border-[#171717] bg-[#ECEAE2] sticky top-0 h-screen">
        <div className="p-5 border-b border-[#171717] flex items-center gap-3">
          <BauhausBrandMark className="w-7 h-7 shrink-0" />
          <div className="min-w-0">
            <div className="font-display text-base font-bold leading-tight text-[#171717] whitespace-nowrap">
              AQI Research
            </div>
            <div className="text-[11px] font-mono text-[#5A5953] truncate">
              Angel Rose · Class 12 AI
            </div>
          </div>
        </div>

        <nav className="flex-1 p-3 space-y-1" aria-label="Main navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => handleNavigate(item.id)}
                className={`w-full flex items-center gap-3 px-3.5 py-2.5 text-sm font-medium transition-colors cursor-pointer whitespace-nowrap ${
                  active
                    ? 'bg-[#171717] text-[#F5F3ED]'
                    : 'text-[#171717] hover:bg-[#E0DDD4]'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-5 border-t border-[#171717] space-y-2 text-[11px] text-[#5A5953]">
          <div className="flex items-center gap-1.5" aria-hidden="true">
            <span className="w-3 h-3 bg-[#E53935]" />
            <span className="w-3 h-3 rounded-full bg-[#F4C430]" />
            <span className="w-3 h-3 bg-[#2455A4]" />
          </div>
          <p className="leading-snug">
            All predictions execute on locally trained ML models saved under <span className="font-mono text-[#171717]">models/</span>.
          </p>
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-[#171717]/40"
            onClick={() => setMobileMenuOpen(false)}
          />
          <aside className="relative z-10 w-[260px] bg-[#ECEAE2] border-r border-[#171717] flex flex-col h-full">
            <div className="p-4 border-b border-[#171717] flex items-center justify-between">
              <div className="flex items-center gap-2.5">
                <BauhausBrandMark className="w-6 h-6" />
                <span className="font-display font-bold text-sm">AQI Research</span>
              </div>
              <button
                onClick={() => setMobileMenuOpen(false)}
                className="p-1.5 text-[#171717] cursor-pointer"
                aria-label="Close navigation menu"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <nav className="p-3 space-y-1 flex-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    onClick={() => handleNavigate(item.id)}
                    className={`w-full flex items-center gap-3 px-3.5 py-2.5 text-sm font-medium cursor-pointer ${
                      active ? 'bg-[#171717] text-[#F5F3ED]' : 'text-[#171717] hover:bg-[#E0DDD4]'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Clean 3-zone Top Bar */}
        <header className="sticky top-0 z-30 h-14 px-4 sm:px-8 border-b border-[#171717] bg-[#F5F3ED] flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-1.5 text-[#171717] cursor-pointer shrink-0"
              aria-label="Open navigation menu"
            >
              <Menu className="w-5 h-5" />
            </button>
            <button
              onClick={() => handleNavigate('overview')}
              className="font-display font-bold text-base tracking-tight text-[#171717] whitespace-nowrap shrink-0 cursor-pointer"
            >
              Air Quality Index
            </button>
          </div>

          <div className="hidden md:flex items-center gap-6 text-sm font-medium text-[#5A5953]">
            {NAV_ITEMS.slice(0, 5).map((item) => (
              <button
                key={item.id}
                onClick={() => handleNavigate(item.id)}
                className={`whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                  activeTab === item.id
                    ? 'text-[#171717] underline underline-offset-4 decoration-2 decoration-[#E53935]'
                    : 'hover:text-[#171717]'
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>

          <button
            onClick={() => handleNavigate('predict')}
            className="bg-[#171717] text-[#F5F3ED] px-4 py-1.5 text-xs font-medium hover:bg-[#E53935] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Predict AQI
          </button>
        </header>

        {/* Page Viewport */}
        <main className="flex-1 w-full max-w-[1280px] mx-auto px-4 sm:px-8 py-8">
          {loading ? (
            <div className="space-y-6 animate-pulse">
              <div className="h-56 bg-[#E6E4DE] border border-[#171717]/20" />
              <div className="grid grid-cols-1 sm:grid-cols-4 gap-4">
                <div className="h-28 bg-[#E6E4DE]" />
                <div className="h-28 bg-[#E6E4DE]" />
                <div className="h-28 bg-[#E6E4DE]" />
                <div className="h-28 bg-[#E6E4DE]" />
              </div>
            </div>
          ) : error || !data ? (
            <div className="border border-[#E53935] bg-[#E53935]/10 p-8 space-y-2">
              <h1 className="text-xl font-bold text-[#8E0000]">Unable to Load ML Workspace</h1>
              <p className="text-sm text-[#171717]">{error || 'Dataset or model files are unavailable.'}</p>
            </div>
          ) : (
            <>
              {activeTab === 'overview' && (
                <OverviewPage data={data} onNavigate={handleNavigate} />
              )}
              {activeTab === 'city' && (
                <CityDashboardPage
                  data={data}
                  selectedCity={selectedCity}
                  onSelectCity={setSelectedCity}
                />
              )}
              {activeTab === 'predict' && <PredictPage data={data} />}
              {activeTab === 'comparison' && (
                <ComparisonPage
                  data={data}
                  onInspectCity={(c) => handleNavigate('city', c)}
                />
              )}
              {activeTab === 'models' && (
                <ModelsPage data={data} onOpenLightbox={setLightboxPlot} />
              )}
              {activeTab === 'eda' && (
                <EdaPage data={data} onOpenLightbox={setLightboxPlot} />
              )}
            </>
          )}
        </main>

        {/* Quiet Footer */}
        <footer className="border-t border-[#171717] px-4 sm:px-8 py-5 bg-[#ECEAE2]">
          <div className="max-w-[1280px] mx-auto flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2 text-xs text-[#5A5953]">
            <span>
              Air Quality Index (AQI) Prediction System · Made by Angel Rose · Class 12 AI Project
            </span>
            <span className="font-mono">
              Data: CPCB India (ODbL) · Zero External Prediction APIs
            </span>
          </div>
        </footer>
      </div>

      {/* Lightbox Modal for EDA & SHAP PNG Plots */}
      {lightboxPlot && (
        <div
          className="fixed inset-0 z-50 bg-[#171717]/80 flex items-center justify-center p-4"
          onClick={() => setLightboxPlot(null)}
        >
          <div
            className="bg-[#F5F3ED] border-2 border-[#171717] max-w-5xl w-full max-h-[92vh] overflow-auto"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between gap-4 p-4 border-b border-[#171717]">
              <div>
                <h3 className="text-base font-bold text-[#171717]">{lightboxPlot.title}</h3>
                {lightboxPlot.caption && (
                  <p className="text-xs text-[#5A5953] mt-0.5">{lightboxPlot.caption}</p>
                )}
              </div>
              <button
                onClick={() => setLightboxPlot(null)}
                className="p-1.5 border border-[#171717] hover:bg-[#171717] hover:text-[#F5F3ED] transition-colors cursor-pointer shrink-0"
                aria-label="Close figure preview"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="p-4 flex justify-center bg-[#F5F3ED]">
              <img
                src={lightboxPlot.file}
                alt={lightboxPlot.title}
                className="max-w-full max-h-[75vh] object-contain"
                referrerPolicy="no-referrer"
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
