import React, { useState } from 'react';
import VideoUpload from './components/VideoUpload/VideoUpload';
import PathDrawer from './components/PathDrawer/PathDrawer';
import Dashboard from './components/Dashboard/Dashboard';
import { trafficApi } from './services/api';
import { Play, ArrowLeft, BarChart2, PenTool, UploadCloud } from 'lucide-react';

function App() {
  const [step, setStep] = useState('upload'); // 'upload' | 'draw' | 'dashboard'
  const [videoId, setVideoId] = useState(null);
  const [fileName, setFileName] = useState('');
  const [pathsSaved, setPathsSaved] = useState(false);
  const [processingTriggered, setProcessingTriggered] = useState(false);
  const [frameStride, setFrameStride] = useState(2); // default: every 2nd frame

  const handleUploadSuccess = (id, name) => {
    setVideoId(id);
    setFileName(name);
    setStep('draw');
  };

  const handlePathsSaved = () => {
    setPathsSaved(true);
  };

  const triggerAnalysis = async () => {
    if (!videoId) return;
    try {
      setProcessingTriggered(true);
      await trafficApi.processVideo(videoId, frameStride);
      setStep('dashboard');
    } catch (err) {
      alert('Failed to trigger background processing Celery worker: ' + err.message);
      setProcessingTriggered(false);
    }
  };

  const handleRestart = () => {
    setStep('upload');
    setVideoId(null);
    setFileName('');
    setPathsSaved(false);
    setProcessingTriggered(false);
    setFrameStride(2);
  };

  return (
    <div className="app-container">
      
      {/* Premium Header */}
      <header className="app-header">
        <div className="app-title-group">
          <h1 className="app-title">OmniTraffic Studio</h1>
          <span className="app-subtitle">Heterogeneous Highway Traffic Tracker & Analytical Congestion Engine</span>
        </div>
        
        {step !== 'upload' && (
          <button className="btn-secondary" onClick={handleRestart} style={{ padding: '0.5rem 1rem', fontSize: '0.85rem' }}>
            <ArrowLeft size={15} /> Restart Analysis
          </button>
        )}
      </header>

      {/* Navigation Wizard Bar */}
      <div style={{ display: 'flex', gap: '2rem', justifyContent: 'center', marginBottom: '2.5rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', opacity: step === 'upload' ? 1 : 0.4 }}>
          <UploadCloud size={20} style={{ color: 'var(--primary)' }} />
          <span style={{ fontWeight: 600, fontSize: '0.9rem' }}>1. Upload Feed</span>
        </div>
        <div style={{ width: '40px', height: '1px', background: 'var(--border-color)', alignSelf: 'center' }}></div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', opacity: step === 'draw' ? 1 : 0.4 }}>
          <PenTool size={20} style={{ color: 'var(--accent-cyan)' }} />
          <span style={{ fontWeight: 600, fontSize: '0.9rem' }}>2. Draw Gate Zones</span>
        </div>
        <div style={{ width: '40px', height: '1px', background: 'var(--border-color)', alignSelf: 'center' }}></div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', opacity: step === 'dashboard' ? 1 : 0.4 }}>
          <BarChart2 size={20} style={{ color: 'var(--accent-purple)' }} />
          <span style={{ fontWeight: 600, fontSize: '0.9rem' }}>3. View Analytics</span>
        </div>
      </div>

      {/* Step Components */}
      {step === 'upload' && (
        <VideoUpload onUploadSuccess={handleUploadSuccess} />
      )}

      {step === 'draw' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
          <div className="glass-card" style={{ padding: '1.25rem 2rem', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem', background: 'rgba(59, 130, 246, 0.05)', border: '1px solid rgba(59, 130, 246, 0.2)' }}>
            <div>
              <h4 style={{ color: '#fff', fontSize: '1rem', fontWeight: 600 }}>Active CCTV Feed: {fileName}</h4>
              <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem', marginTop: '0.15rem' }}>Define line boundaries to trigger the tracking crossing counts.</p>
            </div>
            
            {pathsSaved && (
              <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', flexWrap: 'wrap' }}>
                {/* Frame Skip Selector */}
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.3rem' }}>
                  <label style={{ fontSize: '0.72rem', color: 'var(--text-secondary)', fontWeight: 600, letterSpacing: '0.04em', textTransform: 'uppercase' }}>
                    Frame Skip
                  </label>
                  <div style={{ display: 'flex', gap: '0.3rem' }}>
                    {[
                      { val: 1, label: '1×', tip: 'Every frame — slowest, highest accuracy' },
                      { val: 2, label: '2×', tip: 'Every 2nd frame — recommended' },
                      { val: 3, label: '3×', tip: 'Every 3rd frame — fast' },
                      { val: 4, label: '4×', tip: 'Every 4th frame — faster' },
                      { val: 6, label: '6×', tip: 'Every 6th frame — fastest, lower accuracy' },
                    ].map(({ val, label, tip }) => (
                      <button
                        key={val}
                        title={tip}
                        onClick={() => setFrameStride(val)}
                        disabled={processingTriggered}
                        style={{
                          padding: '0.3rem 0.55rem',
                          borderRadius: 'var(--radius-sm)',
                          border: frameStride === val
                            ? '1px solid rgba(139,92,246,0.7)'
                            : '1px solid var(--border-color)',
                          background: frameStride === val
                            ? 'rgba(139,92,246,0.22)'
                            : 'rgba(255,255,255,0.04)',
                          color: frameStride === val ? '#c4b5fd' : 'var(--text-secondary)',
                          fontWeight: 700,
                          fontSize: '0.78rem',
                          cursor: processingTriggered ? 'not-allowed' : 'pointer',
                          transition: 'var(--transition-smooth)',
                          position: 'relative',
                        }}
                      >
                        {label}
                        {val === 2 && (
                          <span style={{
                            position: 'absolute', top: -8, right: -4,
                            fontSize: '0.55rem', background: 'var(--accent-cyan)',
                            color: '#000', borderRadius: 4, padding: '0 3px', fontWeight: 900,
                            lineHeight: '1.4'
                          }}>REC</span>
                        )}
                      </button>
                    ))}
                  </div>
                  <p style={{ fontSize: '0.7rem', color: 'var(--text-muted)', marginTop: '0.1rem' }}>
                    Processing every <strong style={{ color: 'var(--accent-cyan)' }}>{frameStride}</strong> frame{frameStride > 1 ? 's' : ''} — {frameStride === 1 ? 'max accuracy' : frameStride <= 2 ? 'balanced speed & accuracy' : frameStride <= 4 ? 'fast processing' : 'fastest mode'}
                  </p>
                </div>

                <button className="btn-primary" onClick={triggerAnalysis} disabled={processingTriggered} style={{ alignSelf: 'flex-end' }}>
                  <Play size={16} /> Execute Traffic Analyzer
                </button>
              </div>
            )}
          </div>
          
          <PathDrawer videoId={videoId} onPathsSaved={handlePathsSaved} />
        </div>
      )}

      {step === 'dashboard' && (
        <Dashboard videoId={videoId} />
      )}

    </div>
  );
}

export default App;
