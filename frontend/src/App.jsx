import React, { lazy, Suspense, useState } from 'react';
import { useApp } from './context/AppContext';
import SkeletonLoader from './components/ui/SkeletonLoader';
import VideoHistory from './components/VideoHistory/VideoHistory';
import { ArrowLeft, CheckCircle2, RotateCcw, History } from 'lucide-react';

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

/* ── Wizard nav with Back + History ─────────────────────────────────────── */
function WizardNav({ step, onBack, onRestart, onHistory }) {
  const currentIdx = STEPS.findIndex(s => s.key === step);
  const backLabel  = step === 'analyze' ? '← Re-draw Gates' : '← New Video';

  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
      {/* Step indicators */}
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

      {/* History button — always visible */}
      <button
        id="btn-history"
        className="btn btn-secondary"
        style={{ fontSize: '0.75rem' }}
        onClick={onHistory}
        title="Video History"
      >
        <History size={13} />
        History
      </button>

      {/* Back button — shown once past upload step */}
      {step !== 'upload' && (
        <button
          id="btn-back"
          className="btn btn-secondary"
          style={{ fontSize: '0.75rem' }}
          onClick={onBack}
          title={backLabel}
        >
          <ArrowLeft size={13} />
          {backLabel}
        </button>
      )}

      {/* Full restart — shown once past upload step */}
      {step !== 'upload' && (
        <button
          id="btn-restart"
          className="btn btn-secondary"
          style={{ fontSize: '0.75rem', color: 'var(--text-dim)' }}
          onClick={onRestart}
          title="Restart from scratch"
        >
          <RotateCcw size={13} />
        </button>
      )}
    </div>
  );
}

/* ── App root ─────────────────────────────────────────────────────────────── */
export default function App() {
  const { state, actions } = useApp();
  const { step } = state;
  const [showHistory, setShowHistory] = useState(false);

  return (
    <div className="app-shell">
      {/* ── Header ──────────────────────────────────────────────────────── */}
      <header className="app-header">
        <span className="app-wordmark">
          Omni<span>Traffic</span> Studio
        </span>
        <WizardNav
          step={step}
          onBack={actions.stepBack}
          onRestart={actions.restart}
          onHistory={() => setShowHistory(true)}
        />
      </header>

      {/* ── Main content ─────────────────────────────────────────────────── */}
      <main className="app-body">
        <Suspense fallback={<SkeletonLoader />}>
          {step === 'upload'  && <UploadView />}
          {step === 'draw'    && <DrawView />}
          {step === 'analyze' && <AnalyzeView />}
        </Suspense>
      </main>

      {/* ── History modal ─────────────────────────────────────────────────── */}
      {showHistory && (
        <VideoHistory onClose={() => setShowHistory(false)} />
      )}
    </div>
  );
}
