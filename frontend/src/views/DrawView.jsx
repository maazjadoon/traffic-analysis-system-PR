import React from 'react';
import { useApp } from '../context/AppContext';
import PathDrawer from '../components/PathDrawer/PathDrawer';
import { trafficApi } from '../services/api';
import { Play } from 'lucide-react';

/** Step 2 — gate drawing + frame-stride picker + "Execute Analyzer" CTA */
export default function DrawView() {
  const { state, actions } = useApp();
  const { video, gates, analysis } = state;

  const triggerAnalysis = async () => {
    if (!video?.id) return;
    try {
      await trafficApi.processVideo(video.id, analysis.frameStride);
      actions.onAnalysisTriggered();
    } catch (err) {
      alert('Failed to trigger analysis: ' + err.message);
    }
  };

  const STRIDES = [
    { val: 1, label: '1×', tip: 'Every frame — max accuracy' },
    { val: 2, label: '2×', tip: 'Every 2nd frame — recommended' },
    { val: 3, label: '3×', tip: 'Every 3rd frame — fast' },
    { val: 4, label: '4×', tip: 'Every 4th frame — faster' },
    { val: 6, label: '6×', tip: 'Every 6th frame — fastest' },
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>

      {/* Action bar */}
      <div className="card">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem', padding: '1rem 1.5rem' }}>
          <div>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.78rem', color: 'var(--text-secondary)', marginBottom: '0.2rem' }}>
              Active feed
            </div>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.9rem', fontWeight: 500 }}>
              {video?.fileName}
            </div>
          </div>

          {gates.saved && (
            <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', flexWrap: 'wrap' }}>
              {/* Frame stride selector */}
              <div>
                <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.68rem', color: 'var(--text-secondary)', letterSpacing: '0.06em', textTransform: 'uppercase', marginBottom: '0.35rem' }}>
                  Frame Skip
                </div>
                <div style={{ display: 'flex', gap: '0.3rem' }}>
                  {STRIDES.map(({ val, label, tip }) => (
                    <button
                      key={val}
                      title={tip}
                      onClick={() => actions.setFrameStride(val)}
                      style={{
                        fontFamily: 'var(--font-mono)',
                        fontSize: '0.72rem',
                        fontWeight: 500,
                        padding: '0.3rem 0.6rem',
                        borderRadius: 'var(--radius)',
                        border: `1px solid ${analysis.frameStride === val ? 'var(--accent)' : 'var(--border)'}`,
                        background: analysis.frameStride === val ? 'var(--accent-muted)' : 'var(--bg-raised)',
                        color: analysis.frameStride === val ? 'var(--accent)' : 'var(--text-secondary)',
                        cursor: 'pointer',
                        transition: 'all var(--t-fast)',
                        position: 'relative',
                      }}
                    >
                      {label}
                      {val === 2 && (
                        <span style={{
                          position: 'absolute', top: -8, right: -2,
                          fontSize: '0.5rem', background: 'var(--data)',
                          color: '#000', borderRadius: 3, padding: '0 3px',
                          fontWeight: 700, lineHeight: '1.5',
                          fontFamily: 'var(--font-mono)', letterSpacing: 0,
                        }}>REC</span>
                      )}
                    </button>
                  ))}
                </div>
              </div>

              <button id="execute-btn" className="btn btn-primary" onClick={triggerAnalysis}>
                <Play size={14} /> Execute Analyzer
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Canvas + controls */}
      <PathDrawer />
    </div>
  );
}
