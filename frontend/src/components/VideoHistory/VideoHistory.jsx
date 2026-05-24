/**
 * VideoHistory — modal panel listing all past videos.
 *
 * "Done" videos can be loaded directly into the Analyze view via actions.loadVideo().
 * The modal is opened/closed by the parent via the `onClose` prop.
 */
import React, { useState, useEffect, useCallback } from 'react';
import {
  Clock, X, Film, CheckCircle2, AlertTriangle,
  Loader2, RefreshCw, FolderOpen, ChevronRight,
} from 'lucide-react';
import { trafficApi } from '../../services/api';
import { useApp } from '../../context/AppContext';

/* ── Status badge helpers ─────────────────────────────────────────────────── */

function StatusBadge({ status }) {
  const map = {
    done:       { color: 'var(--ok)',      label: 'Done' },
    failed:     { color: 'var(--danger)',  label: 'Failed' },
    processing: { color: 'var(--accent)',  label: 'Processing' },
    pending:    { color: 'var(--text-dim)', label: 'Pending' },
  };
  const { color, label } = map[status] || { color: 'var(--text-dim)', label: status };

  return (
    <span style={{
      display: 'inline-flex', alignItems: 'center', gap: '0.3rem',
      fontSize: '0.68rem', fontWeight: 600, letterSpacing: '0.03em',
      padding: '0.15rem 0.5rem', borderRadius: 999,
      background: `${color}22`, color, border: `1px solid ${color}44`,
      fontFamily: 'var(--font-mono)',
    }}>
      {status === 'done'       && <CheckCircle2 size={10} />}
      {status === 'failed'     && <AlertTriangle size={10} />}
      {status === 'processing' && <Loader2 size={10} className="spin" />}
      {label}
    </span>
  );
}

/* ── Duration formatter ───────────────────────────────────────────────────── */

function fmtDuration(sec) {
  if (!sec) return null;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return m > 0 ? `${m}m ${s}s` : `${s}s`;
}

/* ── Main component ───────────────────────────────────────────────────────── */

export default function VideoHistory({ onClose }) {
  const { actions } = useApp();
  const [videos,  setVideos]  = useState([]);
  const [loading, setLoading] = useState(true);
  const [error,   setError]   = useState(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await trafficApi.getVideoList();
      setVideos(data.videos || []);
    } catch (err) {
      setError(err.message || 'Failed to load history');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { load(); }, [load]);

  // Close on Escape key
  useEffect(() => {
    const handler = (e) => { if (e.key === 'Escape') onClose(); };
    window.addEventListener('keydown', handler);
    return () => window.removeEventListener('keydown', handler);
  }, [onClose]);

  const handleLoad = (v) => {
    actions.loadVideo(v.id, v.filename);
    onClose();
  };

  return (
    <>
      {/* ── Backdrop ──────────────────────────────────────────────────────── */}
      <div
        id="history-backdrop"
        onClick={onClose}
        style={{
          position: 'fixed', inset: 0,
          background: 'rgba(0,0,0,0.65)',
          backdropFilter: 'blur(6px)',
          zIndex: 1000,
          animation: 'fadeIn 0.15s ease',
        }}
      />

      {/* ── Modal ─────────────────────────────────────────────────────────── */}
      <div
        id="history-modal"
        role="dialog"
        aria-modal="true"
        aria-label="Video History"
        style={{
          position: 'fixed',
          top: '50%', left: '50%',
          transform: 'translate(-50%, -50%)',
          width: 600, maxWidth: '92vw', maxHeight: '80vh',
          background: 'var(--bg-surface)',
          border: '1px solid var(--border)',
          borderRadius: 'var(--radius-lg)',
          zIndex: 1001,
          display: 'flex', flexDirection: 'column',
          boxShadow: '0 32px 96px rgba(0,0,0,0.7)',
          overflow: 'hidden',
          animation: 'slideUp 0.2s cubic-bezier(0.16,1,0.3,1)',
        }}
      >
        {/* Header */}
        <div style={{
          display: 'flex', alignItems: 'center', justifyContent: 'space-between',
          padding: '1rem 1.25rem',
          borderBottom: '1px solid var(--border)',
          background: 'var(--bg-card)',
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
            <Clock size={15} style={{ color: 'var(--accent)' }} />
            <span style={{
              fontFamily: 'var(--font-mono)', fontSize: '0.82rem',
              fontWeight: 700, letterSpacing: '0.05em', color: 'var(--text-primary)',
            }}>
              VIDEO HISTORY
            </span>
            {!loading && (
              <span style={{
                fontSize: '0.68rem', color: 'var(--text-dim)',
                fontFamily: 'var(--font-mono)',
              }}>
                {videos.length} videos
              </span>
            )}
          </div>

          <div style={{ display: 'flex', gap: '0.5rem' }}>
            <button
              id="history-refresh-btn"
              className="btn btn-secondary"
              style={{ fontSize: '0.72rem', padding: '0.3rem 0.65rem' }}
              onClick={load}
              disabled={loading}
            >
              <RefreshCw size={12} className={loading ? 'spin' : ''} />
              Refresh
            </button>
            <button
              id="history-close-btn"
              className="btn btn-secondary"
              style={{ padding: '0.35rem', minWidth: 0 }}
              onClick={onClose}
              aria-label="Close"
            >
              <X size={14} />
            </button>
          </div>
        </div>

        {/* Body */}
        <div style={{ overflowY: 'auto', flex: 1 }}>
          {loading && (
            <div style={{
              display: 'flex', alignItems: 'center', justifyContent: 'center',
              gap: '0.6rem', padding: '3rem',
              color: 'var(--text-secondary)', fontSize: '0.83rem',
            }}>
              <Loader2 size={16} className="spin" />
              Loading history…
            </div>
          )}

          {error && !loading && (
            <div style={{
              display: 'flex', flexDirection: 'column', alignItems: 'center',
              gap: '0.75rem', padding: '2.5rem',
              color: 'var(--danger)', fontSize: '0.82rem', textAlign: 'center',
            }}>
              <AlertTriangle size={20} />
              {error}
              <button className="btn btn-secondary" style={{ fontSize: '0.75rem' }} onClick={load}>
                Try again
              </button>
            </div>
          )}

          {!loading && !error && videos.length === 0 && (
            <div style={{
              display: 'flex', flexDirection: 'column', alignItems: 'center',
              gap: '0.6rem', padding: '3rem',
              color: 'var(--text-dim)', fontSize: '0.82rem',
            }}>
              <Film size={28} style={{ opacity: 0.35 }} />
              No videos yet — upload one to get started.
            </div>
          )}

          {!loading && !error && videos.map((v, i) => (
            <div
              key={v.id}
              style={{
                display: 'flex', alignItems: 'center', gap: '1rem',
                padding: '0.85rem 1.25rem',
                borderBottom: i < videos.length - 1 ? '1px solid var(--border)' : 'none',
                transition: 'background 0.12s',
              }}
              onMouseEnter={e => e.currentTarget.style.background = 'var(--bg-card)'}
              onMouseLeave={e => e.currentTarget.style.background = 'transparent'}
            >
              {/* Icon */}
              <Film
                size={16}
                style={{ color: v.status === 'done' ? 'var(--accent)' : 'var(--text-dim)', flexShrink: 0 }}
              />

              {/* Info */}
              <div style={{ flex: 1, minWidth: 0 }}>
                <div style={{
                  fontFamily: 'var(--font-mono)', fontSize: '0.8rem', fontWeight: 500,
                  overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
                  color: 'var(--text-primary)',
                }}>
                  {v.filename}
                </div>
                <div style={{
                  fontSize: '0.7rem', color: 'var(--text-dim)',
                  marginTop: '0.2rem', display: 'flex', gap: '0.6rem',
                }}>
                  {v.processed_at
                    ? new Date(v.processed_at).toLocaleString()
                    : 'Not yet processed'}
                  {v.duration_sec && (
                    <span style={{ color: 'var(--text-secondary)' }}>
                      · {fmtDuration(v.duration_sec)}
                    </span>
                  )}
                  {v.frame_count && (
                    <span style={{ color: 'var(--text-secondary)' }}>
                      · {v.frame_count} frames
                    </span>
                  )}
                </div>
              </div>

              {/* Status + action */}
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', flexShrink: 0 }}>
                <StatusBadge status={v.status} />
                {v.status === 'done' && (
                  <button
                    id={`history-load-${v.id}`}
                    className="btn btn-primary"
                    style={{ fontSize: '0.7rem', padding: '0.3rem 0.7rem' }}
                    onClick={() => handleLoad(v)}
                  >
                    Load <ChevronRight size={11} />
                  </button>
                )}
              </div>
            </div>
          ))}
        </div>

        {/* Footer hint */}
        <div style={{
          padding: '0.6rem 1.25rem',
          borderTop: '1px solid var(--border)',
          background: 'var(--bg-card)',
          fontSize: '0.68rem', color: 'var(--text-dim)',
          display: 'flex', justifyContent: 'space-between', alignItems: 'center',
        }}>
          <span>Click <strong>Load</strong> on any completed video to view its analysis results.</span>
          <span>Press Esc to close</span>
        </div>
      </div>
    </>
  );
}
