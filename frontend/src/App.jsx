import React, { lazy, Suspense } from 'react';
import { useApp } from './context/AppContext';
import SkeletonLoader from './components/ui/SkeletonLoader';
import { ArrowLeft, CheckCircle2 } from 'lucide-react';

/* ── Dynamic imports — each step is a separate JS chunk (code-split) ──────── */
const UploadView  = lazy(() => import('./views/UploadView'));
const DrawView    = lazy(() => import('./views/DrawView'));
const AnalyzeView = lazy(() => import('./views/AnalyzeView'));

/* ── Wizard step definitions ─────────────────────────────────────────────── */
const STEPS = [
  { key: 'upload',  label: 'Upload Feed' },
  { key: 'draw',    label: 'Draw Gates' },
  { key: 'analyze', label: 'Analyze' },
];

function WizardNav({ step, onRestart }) {
  const currentIdx = STEPS.findIndex(s => s.key === step);

  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
      <nav className="wizard-nav" aria-label="Workflow steps">
        {STEPS.map((s, i) => {
          const isDone   = i < currentIdx;
          const isActive = i === currentIdx;
          return (
            <div
              key={s.key}
              className={`wizard-step${isActive ? ' active' : ''}${isDone ? ' done' : ''}`}
              aria-current={isActive ? 'step' : undefined}
            >
              <span className="wizard-step-num">
                {isDone ? <CheckCircle2 size={10} /> : i + 1}
              </span>
              {s.label}
            </div>
          );
        })}
      </nav>

      {step !== 'upload' && (
        <button
          className="btn btn-secondary"
          style={{ fontSize: '0.75rem' }}
          onClick={onRestart}
        >
          <ArrowLeft size={13} /> Restart
        </button>
      )}
    </div>
  );
}

/* ── App root ─────────────────────────────────────────────────────────────── */
export default function App() {
  const { state, actions } = useApp();
  const { step } = state;

  return (
    <div className="app-shell">
      {/* ── Header ──────────────────────────────────────────────────────── */}
      <header className="app-header">
        <span className="app-wordmark">
          Omni<span>Traffic</span> Studio
        </span>
        <WizardNav step={step} onRestart={actions.restart} />
      </header>

      {/* ── Main content ─────────────────────────────────────────────────── */}
      <main className="app-body">
        <Suspense fallback={<SkeletonLoader />}>
          {step === 'upload'  && <UploadView />}
          {step === 'draw'    && <DrawView />}
          {step === 'analyze' && <AnalyzeView />}
        </Suspense>
      </main>
    </div>
  );
}
