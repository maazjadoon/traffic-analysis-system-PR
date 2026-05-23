import React, { useState, useEffect, useRef } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
  PieChart, Pie, Cell, LineChart, Line
} from 'recharts';
import { trafficApi } from '../../services/api';
import {
  Download, RefreshCw, BarChart2, Activity, ShieldAlert, Award,
  Radio, Film, Zap, Layers
} from 'lucide-react';

// ─── Small helper: animated "LIVE" dot indicator ──────────────────────────────
const LiveDot = () => (
  <span style={{
    display: 'inline-flex', alignItems: 'center', gap: '0.35rem',
    background: 'rgba(239,68,68,0.12)', border: '1px solid rgba(239,68,68,0.3)',
    padding: '0.2rem 0.6rem', borderRadius: '20px',
    fontSize: '0.7rem', fontWeight: 700, letterSpacing: '0.05em', color: '#EF4444'
  }}>
    <span style={{
      width: 7, height: 7, borderRadius: '50%', background: '#EF4444',
      animation: 'pulse 1.4s ease-in-out infinite'
    }} />
    LIVE
  </span>
);

// ─── Tab button ───────────────────────────────────────────────────────────────
const TabBtn = ({ active, onClick, icon: Icon, label, badge }) => (
  <button
    onClick={onClick}
    style={{
      display: 'flex', alignItems: 'center', gap: '0.45rem',
      padding: '0.55rem 1.1rem',
      borderRadius: 'var(--radius-md)',
      border: active ? '1px solid rgba(139,92,246,0.5)' : '1px solid transparent',
      background: active
        ? 'linear-gradient(135deg,rgba(139,92,246,0.2),rgba(59,130,246,0.15))'
        : 'rgba(255,255,255,0.04)',
      color: active ? '#fff' : 'var(--text-secondary)',
      fontFamily: 'var(--font-heading)',
      fontWeight: 600,
      fontSize: '0.85rem',
      cursor: 'pointer',
      transition: 'var(--transition-smooth)',
      boxShadow: active ? '0 0 16px rgba(139,92,246,0.2)' : 'none',
    }}
  >
    {Icon && <Icon size={15} />}
    {label}
    {badge}
  </button>
);

// ─── Main Dashboard ───────────────────────────────────────────────────────────
const Dashboard = ({ videoId }) => {
  const [status, setStatus]           = useState(null);
  const [pathStats, setPathStats]     = useState([]);
  const [analytics, setAnalytics]     = useState(null);
  const [pollingActive, setPollingActive] = useState(true);
  const [timeSeriesData, setTimeSeriesData] = useState([]);
  const [playerTab, setPlayerTab]     = useState('stream'); // 'stream' | 'video'
  const [streamError, setStreamError] = useState(false);
  const imgRef = useRef(null);

  // ── Data polling ─────────────────────────────────────────────────────────
  const fetchDashboardData = async () => {
    if (!videoId) return;
    try {
      const statusRes = await trafficApi.getVideoStatus(videoId);
      setStatus(statusRes);

      if (statusRes.status === 'done' || statusRes.status === 'processing') {
        const statsRes = await trafficApi.getPathStats(videoId);
        setPathStats(statsRes.paths || []);

        const analyticsRes = await trafficApi.getAnalytics(videoId);
        setAnalytics(analyticsRes);

        if (statsRes.paths && statsRes.paths.length > 0) {
          const mockTimeline = Array.from({ length: 8 }, (_, i) => ({
            time: `${i * 5}m`,
            crossings: Math.floor(Math.random() * (analyticsRes.total_vehicles / 5 + 5)),
          }));
          setTimeSeriesData(mockTimeline);
        }
      }

      if (statusRes.status === 'done') {
        // auto-switch to rendered video tab once done
        setPollingActive(false);
        setPlayerTab('video'); // auto-reveal the rendered video
      } else if (statusRes.status === 'failed') {
        setPollingActive(false);
      }
    } catch (err) {
      console.error('Dashboard polling error:', err);
    }
  };

  useEffect(() => {
    fetchDashboardData();
    if (!pollingActive) return;
    const interval = setInterval(fetchDashboardData, 8000);
    return () => clearInterval(interval);
  }, [videoId, pollingActive]);

  // reset stream error whenever we switch to stream tab
  useEffect(() => {
    if (playerTab === 'stream') setStreamError(false);
  }, [playerTab]);

  // ── Chart helpers ─────────────────────────────────────────────────────────
  const CLASS_COLORS = {
    car: '#3B82F6', motorcycle: '#06B6D4', truck: '#8B5CF6',
    bus: '#EF4444', bicycle: '#10B981', rickshaw: '#F59E0B',
    auto: '#EAB308', tractor: '#EC4899', vehicle: '#6B7280'
  };

  const getChartDataForClasses = () => {
    if (!analytics?.class_breakdown) return [];
    return analytics.class_breakdown.map(item => ({
      name: item.class_name.toUpperCase(),
      value: item.count,
      color: CLASS_COLORS[item.class_name] || CLASS_COLORS.vehicle
    }));
  };

  const getChartDataForPaths = () => {
    if (!pathStats) return [];
    return pathStats.map(p => ({
      name: p.label,
      [p.direction_a_label || 'A to B']: p.a_to_b_count,
      [p.direction_b_label || 'B to A']: p.b_to_a_count,
    }));
  };

  const streamUrl = trafficApi.getStreamDetectionUrl(videoId);
  const videoUrl  = trafficApi.getProcessedVideoUrl(videoId);
  const isDone        = status?.status === 'done';
  const isProcessing  = status?.status === 'processing' || status?.status === 'pending';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem', marginTop: '1.5rem' }}>

      {/* ── 1. Control Panel ─────────────────────────────────────────────── */}
      <div className="glass-card" style={{ padding: '1.5rem' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem' }}>
          <div>
            <h3 style={{ fontSize: '1.25rem', color: '#fff', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Activity className="pulse-glow" style={{ color: 'var(--accent-cyan)' }} />
              Video Analysis Task Control Panel
            </h3>
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem', marginTop: '0.25rem' }}>
              Status:&nbsp;
              <span style={{
                textTransform: 'uppercase',
                color: isDone ? 'var(--color-green)' : status?.status === 'failed' ? 'var(--color-red)' : 'var(--accent-cyan)',
                fontWeight: 700
              }}>
                {status?.status || 'Loading...'}
              </span>
            </p>
          </div>

          <div style={{ display: 'flex', gap: '0.75rem' }}>
            <button className="btn-secondary" onClick={fetchDashboardData}>
              <RefreshCw size={16} /> Sync
            </button>
            <a
              href={trafficApi.getExportCsvUrl(videoId)}
              className="btn-primary"
              style={{ textDecoration: 'none' }}
              onClick={e => {
                if (!isDone) { e.preventDefault(); alert('Reports are only exportable after processing finishes.'); }
              }}
            >
              <Download size={16} /> Export CSV
            </a>
          </div>
        </div>

        {/* Progress bar */}
        {isProcessing && (
          <div style={{ marginTop: '1.5rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem', color: 'var(--text-secondary)', marginBottom: '0.5rem' }}>
              <span>AI Pipeline Processing — Frame {status.current_frame} / {status.total_frames}</span>
              <span>{status.progress_pct}%</span>
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${status.progress_pct}%` }} />
            </div>
          </div>
        )}
      </div>

      {/* ── 2. Visual Detection Player Card ──────────────────────────────── */}
      {status && (
        <div className="glass-card" style={{ padding: '1.5rem', display: 'flex', flexDirection: 'column', gap: '1rem' }}>

          {/* Card header with tab switcher */}
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem' }}>
            <h3 style={{ fontSize: '1.2rem', color: '#fff', display: 'flex', alignItems: 'center', gap: '0.6rem', fontFamily: 'var(--font-heading)' }}>
              <Zap style={{ color: 'var(--accent-cyan)' }} size={20} />
              Real-Time Object Detection &amp; Tracking
            </h3>

            <div style={{ display: 'flex', gap: '0.5rem' }}>
              <TabBtn
                active={playerTab === 'stream'}
                onClick={() => setPlayerTab('stream')}
                icon={Radio}
                label="Live AI Stream"
                badge={<LiveDot />}
              />
              <TabBtn
                active={playerTab === 'video'}
                onClick={() => setPlayerTab('video')}
                icon={Film}
                label="Rendered Video"
                badge={
                  isDone
                    ? <span style={{ fontSize: '0.65rem', padding: '0.1rem 0.4rem', borderRadius: '8px', background: 'rgba(16,185,129,0.15)', color: 'var(--color-green)', border: '1px solid rgba(16,185,129,0.3)', fontWeight: 700 }}>READY</span>
                    : <span style={{ fontSize: '0.65rem', padding: '0.1rem 0.4rem', borderRadius: '8px', background: 'rgba(255,255,255,0.05)', color: 'var(--text-muted)', border: '1px solid var(--border-color)', fontWeight: 700 }}>PENDING</span>
                }
              />
            </div>
          </div>

          {/* ── Live AI Stream tab ─────────────────────────────────────────── */}
          {playerTab === 'stream' && (
            <div style={{ position: 'relative', borderRadius: 'var(--radius-lg)', overflow: 'hidden', border: '1px solid rgba(139,92,246,0.3)', boxShadow: '0 0 40px rgba(139,92,246,0.12)', background: '#000', minHeight: 320 }}>

              {streamError ? (
                // Friendly fallback when stream fails
                <div style={{ height: 320, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: '0.75rem', padding: '2rem' }}>
                  <Radio size={36} style={{ color: 'var(--text-muted)' }} />
                  <h4 style={{ color: '#fff', fontSize: '1rem' }}>Stream Unavailable</h4>
                  <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem', textAlign: 'center', maxWidth: 380 }}>
                    The live detection stream could not connect. Make sure the FastAPI backend is running on <code style={{ color: 'var(--accent-cyan)' }}>localhost:8000</code> and the video has been uploaded.
                  </p>
                  <button className="btn-secondary" style={{ marginTop: '0.5rem' }} onClick={() => setStreamError(false)}>
                    <RefreshCw size={14} /> Retry
                  </button>
                </div>
              ) : (
                <img
                  ref={imgRef}
                  src={streamUrl}
                  alt="Live AI detection stream"
                  onError={() => setStreamError(true)}
                  style={{ width: '100%', display: 'block', maxHeight: 560, objectFit: 'contain' }}
                />
              )}

              {/* Overlay badges */}
              {!streamError && (
                <>
                  <div style={{
                    position: 'absolute', top: 12, left: 12,
                    background: 'rgba(10,14,30,0.82)', backdropFilter: 'blur(6px)',
                    border: '1px solid rgba(139,92,246,0.35)',
                    padding: '0.3rem 0.75rem', borderRadius: '20px',
                    display: 'flex', alignItems: 'center', gap: '0.4rem',
                    fontSize: '0.72rem', fontWeight: 700, color: '#fff', letterSpacing: '0.04em'
                  }}>
                    <span style={{ width: 8, height: 8, borderRadius: '50%', background: '#8B5CF6', animation: 'pulse 1.4s infinite', display: 'inline-block' }} />
                    YOLOv8 · ByteTrack · Real-Time
                  </div>

                  <div style={{
                    position: 'absolute', bottom: 12, right: 12,
                    background: 'rgba(10,14,30,0.82)', backdropFilter: 'blur(6px)',
                    border: '1px solid rgba(6,182,212,0.3)',
                    padding: '0.3rem 0.75rem', borderRadius: '20px',
                    fontSize: '0.7rem', color: 'var(--accent-cyan)', fontWeight: 600
                  }}>
                    MJPEG · {isProcessing ? 'Processing + Streaming' : isDone ? 'Streaming Complete Video' : 'Streaming'}
                  </div>
                </>
              )}
            </div>
          )}

          {/* ── Rendered Video tab ────────────────────────────────────────── */}
          {playerTab === 'video' && (
            isDone ? (
              <div style={{ position: 'relative', borderRadius: 'var(--radius-lg)', overflow: 'hidden', border: '1px solid var(--border-color)', boxShadow: '0 10px 30px rgba(0,0,0,0.5)', background: '#000' }}>
                <video
                  src={videoUrl}
                  controls
                  autoPlay
                  loop
                  muted
                  playsInline
                  style={{ width: '100%', display: 'block', maxHeight: 560, objectFit: 'contain' }}
                />
                <div style={{
                  position: 'absolute', top: 12, left: 12,
                  background: 'rgba(10,14,30,0.82)', backdropFilter: 'blur(6px)',
                  border: '1px solid rgba(16,185,129,0.3)',
                  padding: '0.3rem 0.75rem', borderRadius: '20px',
                  fontSize: '0.72rem', fontWeight: 700, color: 'var(--color-green)',
                  display: 'flex', alignItems: 'center', gap: '0.4rem', letterSpacing: '0.04em'
                }}>
                  <span style={{ width: 8, height: 8, borderRadius: '50%', background: 'var(--color-green)', display: 'inline-block' }} />
                  H.264 ENCODED · AI OVERLAY
                </div>
                {/* Download button */}
                <a
                  href={videoUrl}
                  download
                  style={{
                    position: 'absolute', top: 12, right: 12,
                    background: 'rgba(10,14,30,0.82)', backdropFilter: 'blur(6px)',
                    border: '1px solid rgba(139,92,246,0.4)',
                    padding: '0.3rem 0.75rem', borderRadius: '20px',
                    fontSize: '0.72rem', fontWeight: 700, color: '#c4b5fd',
                    display: 'flex', alignItems: 'center', gap: '0.4rem', textDecoration: 'none',
                    letterSpacing: '0.04em', cursor: 'pointer',
                    transition: 'var(--transition-smooth)',
                  }}
                >
                  ⬇ Download MP4
                </a>
              </div>
            ) : (
              <div style={{
                height: 300, display: 'flex', flexDirection: 'column',
                justifyContent: 'center', alignItems: 'center',
                background: 'rgba(0,0,0,0.25)', borderRadius: 'var(--radius-lg)',
                border: '1px dashed var(--border-color)', gap: '1rem', padding: '2rem'
              }}>
                <RefreshCw className="spin" size={32} style={{ color: 'var(--accent-cyan)' }} />
                <div style={{ textAlign: 'center', maxWidth: 420 }}>
                  <h4 style={{ color: '#fff', fontSize: '1rem', fontWeight: 600 }}>Rendering AI-Annotated Video…</h4>
                  <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem', marginTop: '0.4rem' }}>
                    The pipeline is compiling bounding boxes &amp; gate crossing counts into an H.264 MP4.
                    Switch to the <strong>Live AI Stream</strong> tab to watch in real-time!
                  </p>
                  {/* Live progress bar inside the placeholder */}
                  {isProcessing && status?.total_frames > 0 && (
                    <div style={{ marginTop: '1.25rem', width: '100%' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', color: 'var(--text-secondary)', marginBottom: '0.4rem' }}>
                        <span>Frame {status.current_frame} / {status.total_frames}</span>
                        <span style={{ color: 'var(--accent-cyan)', fontWeight: 700 }}>{status.progress_pct}%</span>
                      </div>
                      <div className="progress-track">
                        <div className="progress-fill" style={{ width: `${status.progress_pct}%`, transition: 'width 0.8s ease' }} />
                      </div>
                      <p style={{ fontSize: '0.7rem', color: 'var(--text-muted)', marginTop: '0.5rem' }}>
                        This page updates automatically every 8 seconds. No need to refresh.
                      </p>
                    </div>
                  )}
                  {!isProcessing && status?.status !== 'done' && (
                    <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: '0.75rem' }}>
                      Status: <span style={{ color: 'var(--accent-cyan)', textTransform: 'uppercase', fontWeight: 700 }}>{status?.status}</span> — click <strong>Sync</strong> to refresh.
                    </p>
                  )}
                </div>
              </div>
            )
          )}
        </div>
      )}

      {/* ── 3. Metric Cards ───────────────────────────────────────────────── */}
      {analytics && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '1.5rem' }}>

          <div className="glass-card" style={{ padding: '1.5rem', display: 'flex', gap: '1rem', alignItems: 'center' }}>
            <div style={{ background: 'rgba(59,130,246,0.15)', padding: '1rem', borderRadius: 'var(--radius-md)' }}>
              <BarChart2 size={28} style={{ color: 'var(--primary)' }} />
            </div>
            <div>
              <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem', fontWeight: 600 }}>Total Vehicles Processed</p>
              <h2 style={{ fontSize: '2rem', color: '#fff', marginTop: '0.25rem' }}>{analytics.total_vehicles}</h2>
            </div>
          </div>

          <div className="glass-card" style={{ padding: '1.5rem', display: 'flex', gap: '1rem', alignItems: 'center' }}>
            <div style={{ background: 'rgba(139,92,246,0.15)', padding: '1rem', borderRadius: 'var(--radius-md)' }}>
              <Award size={28} style={{ color: 'var(--accent-purple)' }} />
            </div>
            <div>
              <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem', fontWeight: 600 }}>Busiest Gate Path</p>
              <h2 style={{ fontSize: '1.25rem', color: '#fff', marginTop: '0.5rem' }}>
                {analytics.top_busiest_paths?.[0]?.label || 'None'}
              </h2>
              <span style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
                {analytics.top_busiest_paths?.[0]?.total_count || 0} crossing events
              </span>
            </div>
          </div>

          <div className="glass-card" style={{ padding: '1.5rem', display: 'flex', gap: '1rem', alignItems: 'center' }}>
            <div style={{ background: 'rgba(239,68,68,0.15)', padding: '1rem', borderRadius: 'var(--radius-md)' }}>
              <ShieldAlert size={28} style={{ color: 'var(--color-red)' }} />
            </div>
            <div>
              <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem', fontWeight: 600 }}>Congestion Level Alert</p>
              <h2 style={{ fontSize: '1.25rem', color: '#fff', marginTop: '0.5rem' }}>
                {analytics.congestion_scores?.some(s => s.level === 'red') ? (
                  <span style={{ color: 'var(--color-red)' }}>High Congestion</span>
                ) : analytics.congestion_scores?.some(s => s.level === 'amber') ? (
                  <span style={{ color: 'var(--color-amber)' }}>Moderate Congestion</span>
                ) : (
                  <span style={{ color: 'var(--color-green)' }}>Free Flowing</span>
                )}
              </h2>
              <span style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
                Peak: {Math.max(...(analytics.congestion_scores?.map(s => s.crossings_per_min) || [0]))} vehicles/min
              </span>
            </div>
          </div>
        </div>
      )}

      {/* ── 4. Charts ─────────────────────────────────────────────────────── */}
      {analytics && (
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '2rem' }}>

          <div className="glass-card" style={{ padding: '1.5rem' }}>
            <h4 style={{ color: '#fff', marginBottom: '1.5rem', fontSize: '1.1rem', fontFamily: 'var(--font-heading)' }}>Gate Analysis Flow Counts</h4>
            <div style={{ width: '100%', height: 300 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={getChartDataForPaths()} margin={{ top: 20, right: 30, left: 20, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                  <XAxis dataKey="name" stroke="var(--text-secondary)" fontSize={12} />
                  <YAxis stroke="var(--text-secondary)" fontSize={12} />
                  <Tooltip contentStyle={{ background: 'var(--bg-main)', border: '1px solid var(--border-color)', color: '#fff' }} />
                  <Legend />
                  {pathStats.length > 0 && Object.keys(getChartDataForPaths()[0] || {})
                    .filter(k => k !== 'name')
                    .map((key, idx) => (
                      <Bar key={key} dataKey={key} fill={idx === 0 ? 'var(--primary)' : 'var(--accent-cyan)'} radius={[4, 4, 0, 0]} />
                    ))}
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="glass-card" style={{ padding: '1.5rem' }}>
            <h4 style={{ color: '#fff', marginBottom: '1.5rem', fontSize: '1.1rem', fontFamily: 'var(--font-heading)' }}>Vehicle Type Classifications</h4>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 150px', gap: '1rem', alignItems: 'center' }}>
              <div style={{ width: '100%', height: 280 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie data={getChartDataForClasses()} cx="50%" cy="50%" innerRadius={60} outerRadius={90} paddingAngle={4} dataKey="value">
                      {getChartDataForClasses().map((entry, idx) => (
                        <Cell key={`cell-${idx}`} fill={entry.color} />
                      ))}
                    </Pie>
                    <Tooltip contentStyle={{ background: 'var(--bg-main)', border: '1px solid var(--border-color)', color: '#fff' }} />
                  </PieChart>
                </ResponsiveContainer>
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem', maxHeight: 250, overflowY: 'auto' }}>
                {getChartDataForClasses().map((item, idx) => (
                  <div key={idx} style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', fontSize: '0.8rem' }}>
                    <div style={{ width: 10, height: 10, borderRadius: '50%', background: item.color }} />
                    <span style={{ color: 'var(--text-secondary)', fontWeight: 600 }}>{item.name}:</span>
                    <span style={{ color: '#fff' }}>{item.value}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          <div className="glass-card" style={{ padding: '1.5rem', gridColumn: 'span 2' }}>
            <h4 style={{ color: '#fff', marginBottom: '1.5rem', fontSize: '1.1rem', fontFamily: 'var(--font-heading)' }}>Gate Crossing Velocity Density Timeline</h4>
            <div style={{ width: '100%', height: 200 }}>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={timeSeriesData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
                  <XAxis dataKey="time" stroke="var(--text-secondary)" fontSize={12} />
                  <YAxis stroke="var(--text-secondary)" fontSize={12} />
                  <Tooltip contentStyle={{ background: 'var(--bg-main)', border: '1px solid var(--border-color)', color: '#fff' }} />
                  <Line type="monotone" dataKey="crossings" stroke="var(--accent-purple)" strokeWidth={3} dot={{ fill: 'var(--accent-purple)', r: 4 }} activeDot={{ r: 8 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* ── 5. Gate Crossing Breakdown ─────────────────────────────────── */}
      {pathStats && pathStats.length > 0 && (
        <div className="glass-card" style={{ padding: '1.5rem' }}>
          <h4 style={{ color: '#fff', marginBottom: '1.25rem', fontSize: '1.1rem', fontFamily: 'var(--font-heading)', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
            <Layers size={18} style={{ color: 'var(--accent-cyan)' }} />
            Gate Crossing Breakdown by Vehicle Class
          </h4>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
            {pathStats.map((gate) => {
              const total = gate.a_to_b_count + gate.b_to_a_count;
              return (
                <div key={gate.path_id} style={{ background: 'rgba(255,255,255,0.03)', borderRadius: 'var(--radius-md)', border: '1px solid var(--border-color)', overflow: 'hidden' }}>
                  {/* Gate header */}
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '0.85rem 1.25rem', borderBottom: '1px solid var(--border-color)', background: 'rgba(139,92,246,0.07)' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                      <span style={{ width: 8, height: 8, borderRadius: '50%', background: 'var(--accent-purple)', display: 'inline-block', boxShadow: '0 0 8px rgba(139,92,246,0.8)' }} />
                      <span style={{ fontWeight: 700, color: '#fff', fontSize: '0.95rem' }}>{gate.label}</span>
                    </div>
                    <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)', background: 'rgba(255,255,255,0.05)', padding: '0.2rem 0.6rem', borderRadius: 20, fontWeight: 600 }}>
                      {total} total crossings
                    </span>
                  </div>

                  <div style={{ padding: '1rem 1.25rem', display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
                    {/* Direction A → B */}
                    <div>
                      <p style={{ fontSize: '0.78rem', color: 'var(--accent-cyan)', fontWeight: 700, marginBottom: '0.5rem', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                        {gate.direction_a_label || 'A → B'}&nbsp;
                        <span style={{ color: '#fff', fontWeight: 900 }}>{gate.a_to_b_count}</span>
                      </p>
                      <div style={{ height: 6, background: 'rgba(255,255,255,0.07)', borderRadius: 3, marginBottom: '0.75rem', overflow: 'hidden' }}>
                        <div style={{ height: '100%', width: total > 0 ? `${(gate.a_to_b_count / total) * 100}%` : '0%', background: 'linear-gradient(90deg,#06B6D4,#3B82F6)', borderRadius: 3, transition: 'width 0.6s ease' }} />
                      </div>
                    </div>

                    {/* Direction B → A */}
                    <div>
                      <p style={{ fontSize: '0.78rem', color: 'var(--accent-purple)', fontWeight: 700, marginBottom: '0.5rem', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                        {gate.direction_b_label || 'B → A'}&nbsp;
                        <span style={{ color: '#fff', fontWeight: 900 }}>{gate.b_to_a_count}</span>
                      </p>
                      <div style={{ height: 6, background: 'rgba(255,255,255,0.07)', borderRadius: 3, marginBottom: '0.75rem', overflow: 'hidden' }}>
                        <div style={{ height: '100%', width: total > 0 ? `${(gate.b_to_a_count / total) * 100}%` : '0%', background: 'linear-gradient(90deg,#8B5CF6,#EC4899)', borderRadius: 3, transition: 'width 0.6s ease' }} />
                      </div>
                    </div>
                  </div>

                  {/* Per-class breakdown — split A→B / B→A */}
                  {gate.class_breakdown && gate.class_breakdown.length > 0 && (
                    <div style={{ padding: '0 1.25rem 1rem', display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(200px, 1fr))', gap: '0.6rem' }}>
                      {gate.class_breakdown
                        .slice()
                        .sort((a, b) => b.count - a.count)
                        .map((cls) => {
                          const colMap = {
                            car:        ['#3B82F6', 'rgba(59,130,246,0.12)'],
                            motorcycle: ['#06B6D4', 'rgba(6,182,212,0.12)'],
                            truck:      ['#8B5CF6', 'rgba(139,92,246,0.12)'],
                            bus:        ['#EF4444', 'rgba(239,68,68,0.12)'],
                            bicycle:    ['#10B981', 'rgba(16,185,129,0.12)'],
                            rickshaw:   ['#F59E0B', 'rgba(245,158,11,0.12)'],
                            auto:       ['#EAB308', 'rgba(234,179,8,0.12)'],
                          };
                          const [fg, bg] = colMap[cls.class_name] || ['#9CA3AF', 'rgba(156,163,175,0.12)'];
                          const clsTotal = cls.a_to_b_count + cls.b_to_a_count || cls.count || 1;
                          const aFrac = Math.round((cls.a_to_b_count / clsTotal) * 100);
                          const bFrac = 100 - aFrac;
                          return (
                            <div
                              key={cls.class_name}
                              style={{
                                background: bg,
                                border: `1px solid ${fg}35`,
                                borderRadius: 'var(--radius-sm)',
                                padding: '0.6rem 0.75rem',
                                display: 'flex', flexDirection: 'column', gap: '0.45rem',
                              }}
                            >
                              {/* Class label + total */}
                              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                                <span style={{ display: 'flex', alignItems: 'center', gap: '0.35rem', fontSize: '0.75rem', fontWeight: 800, color: fg }}>
                                  <span style={{ width: 7, height: 7, borderRadius: '50%', background: fg, display: 'inline-block' }} />
                                  {cls.class_name.toUpperCase()}
                                </span>
                                <span style={{ fontSize: '0.78rem', fontWeight: 700, color: '#fff' }}>{cls.count}</span>
                              </div>

                              {/* Stacked direction mini-bar */}
                              <div style={{ height: 5, borderRadius: 3, overflow: 'hidden', display: 'flex', background: 'rgba(255,255,255,0.07)' }}>
                                <div style={{ width: `${aFrac}%`, background: '#06B6D4', transition: 'width 0.5s ease' }} />
                                <div style={{ width: `${bFrac}%`, background: '#8B5CF6', transition: 'width 0.5s ease' }} />
                              </div>

                              {/* Direction counters */}
                              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.7rem' }}>
                                <span style={{ color: '#06B6D4', fontWeight: 700 }}>
                                  {gate.direction_a_label || 'A→B'}&nbsp;
                                  <span style={{ color: '#fff' }}>{cls.a_to_b_count}</span>
                                </span>
                                <span style={{ color: '#8B5CF6', fontWeight: 700 }}>
                                  {gate.direction_b_label || 'B→A'}&nbsp;
                                  <span style={{ color: '#fff' }}>{cls.b_to_a_count}</span>
                                </span>
                              </div>
                            </div>
                          );
                        })}
                    </div>
                  )}
                  {(!gate.class_breakdown || gate.class_breakdown.length === 0) && total > 0 && (
                    <p style={{ padding: '0 1.25rem 1rem', fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                      Class breakdown not yet available — processing may still be ongoing.
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* ── 6. Congestion Table ───────────────────────────────────────────── */}
      {analytics?.congestion_scores && (
        <div className="glass-card" style={{ padding: '1.5rem' }}>
          <h4 style={{ color: '#fff', marginBottom: '1rem', fontSize: '1.1rem', fontFamily: 'var(--font-heading)' }}>Gate Congestion Index Metrics</h4>
          <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left', fontSize: '0.9rem' }}>
            <thead>
              <tr style={{ borderBottom: '1px solid var(--border-color)', color: 'var(--text-secondary)' }}>
                <th style={{ padding: '0.75rem 1rem' }}>Gate Path ID</th>
                <th style={{ padding: '0.75rem 1rem' }}>Gate Label</th>
                <th style={{ padding: '0.75rem 1rem' }}>Velocity Score (crossings/min)</th>
                <th style={{ padding: '0.75rem 1rem' }}>Traffic State Rating</th>
              </tr>
            </thead>
            <tbody>
              {analytics.congestion_scores.map(score => (
                <tr key={score.path_id} style={{ borderBottom: '1px solid rgba(255,255,255,0.03)', color: '#fff' }}>
                  <td style={{ padding: '0.8rem 1rem', fontFamily: 'monospace', fontSize: '0.8rem', color: 'var(--text-muted)' }}>{score.path_id.substring(0, 8)}…</td>
                  <td style={{ padding: '0.8rem 1rem', fontWeight: 600 }}>{score.label}</td>
                  <td style={{ padding: '0.8rem 1rem' }}>{score.crossings_per_min} / min</td>
                  <td style={{ padding: '0.8rem 1rem' }}>
                    <span style={{
                      padding: '0.25rem 0.6rem', borderRadius: 4, fontSize: '0.75rem', fontWeight: 700, textTransform: 'uppercase',
                      color: score.level === 'red' ? 'var(--color-red)' : score.level === 'amber' ? 'var(--color-amber)' : 'var(--color-green)',
                      background: score.level === 'red' ? 'var(--color-red-glow)' : score.level === 'amber' ? 'var(--color-amber-glow)' : 'var(--color-green-glow)',
                      border: `1px solid ${score.level === 'red' ? 'rgba(239,68,68,0.2)' : score.level === 'amber' ? 'rgba(245,158,11,0.2)' : 'rgba(16,185,129,0.2)'}`
                    }}>
                      {score.level === 'red' ? 'RED: Heavy' : score.level === 'amber' ? 'AMBER: Dense' : 'GREEN: Light'}
                    </span>
                  </td>
                </tr>
              ))}
              {analytics.congestion_scores.length === 0 && (
                <tr>
                  <td colSpan={4} style={{ padding: '2rem', textAlign: 'center', color: 'var(--text-muted)' }}>
                    No congestion data yet. Draw gates and run the analyzer first.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      )}

    </div>
  );
};

export default Dashboard;
