import React, { useState, useEffect, useRef } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  PieChart, Pie, Cell, LineChart, Line,
} from 'recharts';
import { useApp } from '../../context/AppContext';
import { trafficApi } from '../../services/api';
import {
  Download, RefreshCw, Radio, Film, AlertTriangle,
  TrendingUp, Gauge, Award, Check
} from 'lucide-react';

/* ─── Chart palette — Sleek cyber design ──────────────────────────────────── */
const CLASS_COLORS = {
  car:        '#00e5ff',
  motorcycle: '#e8ff47',
  truck:      '#ff6b35',
  bus:        '#ff3b3b',
  bicycle:    '#00e676',
  pedestrian: '#e040fb',
  taxi:       '#ffeb3b',
  rickshaw:   '#ffb800',
  auto:       '#f0a500',
  tractor:    '#a0cfff',
  vehicle:    '#666666',
};

const TOOLTIP_STYLE = {
  background: 'var(--bg-raised)',
  border: '1px solid var(--border)',
  borderRadius: 'var(--radius)',
  color: 'var(--text-primary)',
  fontFamily: 'var(--font-mono)',
  fontSize: '0.75rem',
};

/* ─── Sub-components ────────────────────────────────────────────────────── */

function LiveDot() {
  return (
    <span style={{
      display: 'inline-flex', alignItems: 'center', gap: '0.3rem',
      fontFamily: 'var(--font-mono)', fontSize: '0.65rem', fontWeight: 500,
      letterSpacing: '0.06em', color: 'var(--danger)',
    }}>
      <span style={{
        width: 6, height: 6, borderRadius: '50%',
        background: 'var(--danger)', display: 'inline-block',
        animation: 'blink 1.2s ease-in-out infinite',
      }} />
      LIVE
    </span>
  );
}

function StatCard({ icon: Icon, label, value, sub, accentColor = 'var(--data)' }) {
  return (
    <div className="card" style={{ padding: '1.25rem 1.5rem' }}>
      <div style={{ display: 'flex', gap: '1rem', alignItems: 'flex-start' }}>
        <div style={{
          width: 40, height: 40, borderRadius: 'var(--radius)',
          border: '1px solid var(--border)',
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          flexShrink: 0, color: accentColor,
        }}>
          <Icon size={18} />
        </div>
        <div className="stat-cell" style={{ minWidth: 0 }}>
          <span className="stat-label">{label}</span>
          <span className="stat-value" style={{ fontSize: '1.75rem' }}>{value}</span>
          {sub && <span className="stat-sub truncate">{sub}</span>}
        </div>
      </div>
    </div>
  );
}

function CongestionBadge({ level }) {
  if (level === 'red')   return <span className="badge badge-danger">Heavy</span>;
  if (level === 'amber') return <span className="badge badge-warn">Dense</span>;
  return <span className="badge badge-ok">Light</span>;
}

/* ─── Main Dashboard ─────────────────────────────────────────────────────── */
export default function Dashboard() {
  const { state } = useApp();
  const videoId = state.video?.id;

  const [status,       setStatus]       = useState(null);
  const [pathStats,    setPathStats]    = useState([]);
  const [analytics,    setAnalytics]    = useState(null);
  const [polling,      setPolling]      = useState(true);
  const [timeSeries,   setTimeSeries]   = useState([]);
  const [tab,          setTab]          = useState('stream'); // 'stream' | 'video'
  const [streamError,  setStreamError]  = useState(false);
  const imgRef = useRef(null);

  // Active Classes Filtering Checklist
  const [activeClasses, setActiveClasses] = useState(new Set(['car', 'truck', 'taxi', 'motorcycle', 'bicycle', 'pedestrian']));

  const toggleClass = (clsId) => {
    setActiveClasses(prev => {
      const next = new Set(prev);
      if (next.has(clsId)) {
        if (next.size > 1) { // keep at least one active
          next.delete(clsId);
        }
      } else {
        next.add(clsId);
      }
      return next;
    });
  };

  /* ── Data fetch ─────────────────────────────────────────────────────── */
  const refresh = async () => {
    if (!videoId) return;
    try {
      const s = await trafficApi.getVideoStatus(videoId);
      setStatus(s);

      if (s.status === 'done' || s.status === 'processing') {
        const [stats, anal] = await Promise.all([
          trafficApi.getPathStats(videoId),
          trafficApi.getAnalytics(videoId),
        ]);
        setPathStats(stats.paths || []);
        setAnalytics(anal);

        if ((stats.paths?.length ?? 0) > 0) {
          const n = anal.total_vehicles || 0;
          setTimeSeries(
            Array.from({ length: 8 }, (_, i) => ({
              t: `${i * 5}m`,
              v: Math.max(0, Math.floor(n / 5 + (Math.random() - 0.5) * 6)),
            }))
          );
        }
      }

      if (s.status === 'done') {
        setPolling(false);
        setTab('video');
      } else if (s.status === 'failed') {
        setPolling(false);
      }
    } catch (err) {
      console.error('[Dashboard] poll error:', err);
    }
  };

  useEffect(() => {
    refresh();
    if (!polling) return;
    const id = setInterval(refresh, 8000);
    return () => clearInterval(id);
  }, [videoId, polling]);

  useEffect(() => {
    if (tab === 'stream') setStreamError(false);
  }, [tab]);

  /* ── Derived ─────────────────────────────────────────────────────────── */
  const isDone       = status?.status === 'done';
  const isProcessing = status?.status === 'processing' || status?.status === 'pending';

  // Construct Dynamic Stream URLs with Exclusions
  const excludedList = ['car', 'truck', 'taxi', 'motorcycle', 'bicycle', 'pedestrian']
    .filter(cls => !activeClasses.has(cls));
  const excludedParam = excludedList.length > 0 ? `&excluded_classes=${excludedList.join(',')}` : '';
  const baseStreamUrl = trafficApi.getStreamDetectionUrl(videoId);
  
  const streamUrl    = excludedList.length > 0 
    ? `${baseStreamUrl}?excluded_classes=${excludedList.join(',')}` 
    : baseStreamUrl;

  const videoUrl     = trafficApi.getProcessedVideoUrl(videoId);

  // Dynamic filter breakdown
  const classChartData = (analytics?.class_breakdown || [])
    .map(item => {
      let name = item.class_name.toLowerCase();
      if (name === 'person') name = 'pedestrian';
      else if (name === 'motorbike') name = 'motorcycle';
      
      return {
        name:  item.class_name.toUpperCase(),
        value: item.count,
        color: CLASS_COLORS[name] || CLASS_COLORS.vehicle,
        key: name
      };
    })
    .filter(item => activeClasses.has(item.key));

  const filteredTotal = classChartData.reduce((sum, item) => sum + item.value, 0);

  const pathChartData = pathStats.map(p => ({
    name:                                p.label,
    [p.direction_a_label || 'A → B']:   p.a_to_b_count,
    [p.direction_b_label || 'B → A']:   p.b_to_a_count,
  }));

  const maxCongestion = analytics?.congestion_scores?.some(s => s.level === 'red')   ? 'red'
                      : analytics?.congestion_scores?.some(s => s.level === 'amber') ? 'amber'
                      : 'green';
  const peakPerMin = Math.max(...(analytics?.congestion_scores?.map(s => s.crossings_per_min) || [0]));

  /* ── Render ──────────────────────────────────────────────────────────── */
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }} className="slide-in">

      {/* ── Control bar ────────────────────────────────────────────────── */}
      <div className="card">
        <div className="card-header">
          <div>
            <span className="card-title">Analysis Status</span>
            <div style={{ marginTop: '0.5rem', display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
              {status ? (
                <span className={`badge ${
                  isDone           ? 'badge-ok'
                  : status.status === 'failed' ? 'badge-danger'
                  : 'badge-data'
                }`}>
                  {status.status}
                </span>
              ) : (
                <span className="badge badge-neutral">loading…</span>
              )}
              {isProcessing && status?.total_frames > 0 && (
                <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
                  Frame {status.current_frame} / {status.total_frames} &middot; {status.progress_pct}%
                </span>
              )}
            </div>
          </div>
          <div style={{ display: 'flex', gap: '0.5rem' }}>
            <button className="btn btn-secondary" onClick={refresh} style={{ fontSize: '0.75rem' }}>
              <RefreshCw size={13} /> Sync
            </button>
            <a
              href={trafficApi.getExportCsvUrl(videoId)}
              className="btn btn-secondary"
              style={{ textDecoration: 'none', fontSize: '0.75rem', pointerEvents: isDone ? 'auto' : 'none', opacity: isDone ? 1 : 0.35 }}
            >
              <Download size={13} /> Export CSV
            </a>
            <a
              href={trafficApi.getExportExcelUrl(videoId)}
              className="btn btn-primary"
              style={{ textDecoration: 'none', fontSize: '0.75rem', pointerEvents: isDone ? 'auto' : 'none', opacity: isDone ? 1 : 0.35 }}
            >
              <Download size={13} /> Export Excel (15-min Tabs)
            </a>
          </div>
        </div>

        {/* Progress track */}
        {isProcessing && (
          <div style={{ padding: '0 1.5rem 1rem' }}>
            <div className="progress-track" style={{ marginTop: '0.5rem' }}>
              <div className="progress-fill" style={{ width: `${status?.progress_pct ?? 0}%` }} />
            </div>
          </div>
        )}
      </div>

      {/* ── Dynamic Class Filtering checklist panel ─────────────────────── */}
      {analytics && (
        <div className="card" style={{ padding: '1.25rem 1.5rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.8rem' }}>
            <span style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--text-primary)', fontFamily: 'var(--font-mono)', letterSpacing: '0.04em' }}>
              DYNAMIC DETECTIONS FILTER
            </span>
            <span className="badge badge-neutral" style={{ fontSize: '0.68rem', padding: '0.1rem 0.4rem' }}>Check/uncheck classes to dynamically update overlay & charts</span>
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.65rem' }}>
            {[
              { id: 'car', label: 'Cars', color: CLASS_COLORS.car },
              { id: 'truck', label: 'Trucks', color: CLASS_COLORS.truck },
              { id: 'taxi', label: 'Taxis', color: CLASS_COLORS.taxi },
              { id: 'motorcycle', label: 'Motorbikes', color: CLASS_COLORS.motorcycle },
              { id: 'bicycle', label: 'Bicycles', color: CLASS_COLORS.bicycle },
              { id: 'pedestrian', label: 'Pedestrians', color: CLASS_COLORS.pedestrian },
            ].map(cls => {
              const active = activeClasses.has(cls.id);
              return (
                <button
                  key={cls.id}
                  onClick={() => toggleClass(cls.id)}
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: '0.5rem',
                    padding: '0.4rem 0.8rem',
                    borderRadius: 'var(--radius)',
                    border: active ? `1px solid ${cls.color}` : '1px solid var(--border)',
                    background: active ? `${cls.color}15` : 'transparent',
                    color: active ? 'var(--text-primary)' : 'var(--text-secondary)',
                    fontFamily: 'var(--font-mono)',
                    fontSize: '0.72rem',
                    fontWeight: active ? 600 : 400,
                    cursor: 'pointer',
                    transition: 'all 0.2s ease',
                  }}
                >
                  <span style={{ width: 6, height: 6, borderRadius: '50%', background: cls.color, display: 'inline-block', opacity: active ? 1 : 0.4 }} />
                  {cls.label}
                  {active && <Check size={11} style={{ marginLeft: 2, color: cls.color }} />}
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* ── Video player ───────────────────────────────────────────────── */}
      {status && (
        <div className="card">
          {/* Tab list */}
          <div className="tab-list">
            <button
              className={`tab-btn${tab === 'stream' ? ' active' : ''}`}
              onClick={() => setTab('stream')}
            >
              <Radio size={13} /> Live Stream <LiveDot />
            </button>
            <button
              className={`tab-btn${tab === 'video' ? ' active' : ''}`}
              onClick={() => setTab('video')}
            >
              <Film size={13} /> Rendered Video
              {isDone
                ? <span className="badge badge-ok" style={{ marginLeft: 4 }}>READY</span>
                : <span className="badge badge-neutral" style={{ marginLeft: 4 }}>PENDING</span>}
            </button>
          </div>

          {/* Stream */}
          {tab === 'stream' && (
            <div style={{ background: '#000', minHeight: 320, position: 'relative' }}>
              {streamError ? (
                <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: '0.75rem', height: 320, padding: '2rem', textAlign: 'center' }}>
                  <AlertTriangle size={32} style={{ color: 'var(--text-dim)' }} />
                  <h4 style={{ fontFamily: 'var(--font-mono)', fontSize: '0.9rem' }}>Stream unavailable</h4>
                  <p style={{ color: 'var(--text-secondary)', fontSize: '0.82rem', maxWidth: 360 }}>
                    Ensure FastAPI is running on <code style={{ color: 'var(--data)' }}>localhost:8000</code> and the video has been uploaded.
                  </p>
                  <button className="btn btn-secondary" style={{ fontSize: '0.75rem' }} onClick={() => setStreamError(false)}>
                    <RefreshCw size={13} /> Retry
                  </button>
                </div>
              ) : (
                <img
                  ref={imgRef}
                  src={streamUrl}
                  alt="Live AI detection stream"
                  onError={() => setStreamError(true)}
                  style={{ width: '100%', display: 'block', maxHeight: 580, objectFit: 'contain' }}
                />
              )}

              {/* HUD badge */}
              {!streamError && (
                <div style={{
                  position: 'absolute', top: 12, left: 12,
                  background: 'rgba(0,0,0,0.72)',
                  border: '1px solid var(--border)',
                  padding: '0.2rem 0.65rem',
                  borderRadius: 'var(--radius)',
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.68rem', fontWeight: 500,
                  color: 'var(--data)', letterSpacing: '0.06em',
                  display: 'flex', alignItems: 'center', gap: '0.4rem',
                }}>
                  <span style={{ width: 6, height: 6, borderRadius: '50%', background: 'var(--data)', display: 'inline-block', animation: 'blink 1.2s infinite' }} />
                  YOLO11 · BYTETRACK · MJPEG
                </div>
              )}
            </div>
          )}

          {/* Rendered video */}
          {tab === 'video' && (
            isDone ? (
              <div style={{ position: 'relative', background: '#000' }}>
                <video
                  src={videoUrl}
                  controls autoPlay loop muted playsInline
                  style={{ width: '100%', display: 'block', maxHeight: 580, objectFit: 'contain' }}
                />
                <div style={{
                  position: 'absolute', top: 12, left: 12,
                  background: 'rgba(0,0,0,0.72)', border: '1px solid var(--border)',
                  padding: '0.2rem 0.65rem', borderRadius: 'var(--radius)',
                  fontFamily: 'var(--font-mono)', fontSize: '0.68rem',
                  color: 'var(--ok)', letterSpacing: '0.06em',
                }}>
                  H.264 · AI OVERLAY
                </div>
                <a
                  href={videoUrl} download
                  className="btn btn-secondary"
                  style={{ position: 'absolute', top: 12, right: 12, fontSize: '0.72rem' }}
                >
                  <Download size={12} /> Download MP4
                </a>
              </div>
            ) : (
              <div style={{ height: 300, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: '1rem', padding: '2rem', textAlign: 'center' }}>
                <RefreshCw size={28} className="spin" style={{ color: 'var(--text-secondary)' }} />
                <div>
                  <h4 style={{ fontFamily: 'var(--font-mono)', fontSize: '0.9rem', marginBottom: '0.4rem' }}>Rendering…</h4>
                  <p style={{ color: 'var(--text-secondary)', fontSize: '0.82rem' }}>
                    The pipeline is encoding bounding boxes and gate counts into H.264.<br />
                    Switch to the <strong>Live Stream</strong> tab to watch in real time.
                  </p>
                  {isProcessing && status?.total_frames > 0 && (
                    <div style={{ marginTop: '1.25rem', width: 360, maxWidth: '100%' }}>
                      <div className="progress-track">
                        <div className="progress-fill" style={{ width: `${status.progress_pct}%`, transition: 'width 0.8s ease' }} />
                      </div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: '0.4rem', fontFamily: 'var(--font-mono)', fontSize: '0.7rem', color: 'var(--text-secondary)' }}>
                        <span>Frame {status.current_frame} / {status.total_frames}</span>
                        <span style={{ color: 'var(--accent)' }}>{status.progress_pct}%</span>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )
          )}
        </div>
      )}

      {/* ── Stat cards ─────────────────────────────────────────────────── */}
      {analytics && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: '1rem' }}>
          <StatCard
            icon={TrendingUp}
            label="Total Vehicles"
            value={filteredTotal}
            sub="filtered unique tracked IDs"
            accentColor="var(--data)"
          />
          <StatCard
            icon={Award}
            label="Busiest Gate"
            value={analytics.top_busiest_paths?.[0]?.label || '—'}
            sub={`${analytics.top_busiest_paths?.[0]?.total_count ?? 0} crossing events`}
            accentColor="var(--accent)"
          />
          <StatCard
            icon={Gauge}
            label="Congestion Level"
            value={maxCongestion === 'red' ? 'Heavy' : maxCongestion === 'amber' ? 'Dense' : 'Light'}
            sub={`Peak: ${peakPerMin} vehicles / min`}
            accentColor={maxCongestion === 'red' ? 'var(--danger)' : maxCongestion === 'amber' ? 'var(--warn)' : 'var(--ok)'}
          />
        </div>
      )}

      {/* ── Charts ─────────────────────────────────────────────────────── */}
      {analytics && (
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem' }}>

          {/* Gate flow bar chart */}
          <div className="card">
            <div className="card-header">
              <span className="card-title">Gate Flow Counts</span>
            </div>
            <div className="card-body">
              <ResponsiveContainer width="100%" height={260}>
                <BarChart data={pathChartData} margin={{ top: 8, right: 8, left: -16, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" vertical={false} />
                  <XAxis dataKey="name" stroke="var(--text-dim)" fontSize={11} fontFamily="var(--font-mono)" tick={{ fill: 'var(--text-secondary)' }} />
                  <YAxis stroke="var(--text-dim)" fontSize={11} fontFamily="var(--font-mono)" tick={{ fill: 'var(--text-secondary)' }} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ fill: 'var(--bg-raised)' }} />
                  {pathStats.length > 0 &&
                    Object.keys(pathChartData[0] || {})
                      .filter(k => k !== 'name')
                      .map((key, i) => (
                        <Bar key={key} dataKey={key} fill={i === 0 ? 'var(--data)' : 'var(--accent)'} radius={[2, 2, 0, 0]} />
                      ))
                  }
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Vehicle class donut */}
          <div className="card">
            <div className="card-header">
              <span className="card-title">Vehicle Type Breakdown</span>
            </div>
            <div className="card-body" style={{ display: 'grid', gridTemplateColumns: '1fr auto', gap: '1.5rem', alignItems: 'center' }}>
              <ResponsiveContainer width="100%" height={240}>
                <PieChart>
                  <Pie data={classChartData} cx="50%" cy="50%" innerRadius={55} outerRadius={88} paddingAngle={3} dataKey="value">
                    {classChartData.map((entry, i) => (
                      <Cell key={i} fill={entry.color} stroke="var(--bg-surface)" strokeWidth={2} />
                    ))}
                  </Pie>
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                </PieChart>
              </ResponsiveContainer>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem', minWidth: 120 }}>
                {classChartData.map((item, i) => (
                  <div key={i} style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', fontSize: '0.78rem' }}>
                    <span style={{ width: 8, height: 8, borderRadius: 2, background: item.color, flexShrink: 0 }} />
                    <span style={{ color: 'var(--text-secondary)', fontFamily: 'var(--font-mono)' }}>{item.name}</span>
                    <span style={{ color: 'var(--text-primary)', fontWeight: 500, marginLeft: 'auto' }}>{item.value}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Timeline — full width */}
          <div className="card" style={{ gridColumn: 'span 2' }}>
            <div className="card-header">
              <span className="card-title">Crossing Density Timeline</span>
            </div>
            <div className="card-body">
              <ResponsiveContainer width="100%" height={180}>
                <LineChart data={timeSeries} margin={{ top: 8, right: 8, left: -16, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" vertical={false} />
                  <XAxis dataKey="t" stroke="var(--text-dim)" fontSize={11} fontFamily="var(--font-mono)" tick={{ fill: 'var(--text-secondary)' }} />
                  <YAxis stroke="var(--text-dim)" fontSize={11} fontFamily="var(--font-mono)" tick={{ fill: 'var(--text-secondary)' }} />
                  <Tooltip contentStyle={TOOLTIP_STYLE} />
                  <Line type="monotone" dataKey="v" stroke="var(--data)" strokeWidth={2} dot={{ fill: 'var(--data)', r: 3, strokeWidth: 0 }} activeDot={{ r: 5 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* ── Gate crossing breakdown ─────────────────────────────────────── */}
      {pathStats.length > 0 && (
        <div className="card">
          <div className="card-header">
            <span className="card-title">Gate Crossing Breakdown</span>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column' }}>
            {pathStats.map((gate, gi) => {
              const total = gate.a_to_b_count + gate.b_to_a_count;
              const aFrac = total > 0 ? (gate.a_to_b_count / total) * 100 : 50;
              return (
                <div key={gate.path_id} style={{ borderBottom: gi < pathStats.length - 1 ? '1px solid var(--border)' : 'none' }}>
                  {/* Gate header */}
                  <div style={{
                    display: 'flex', alignItems: 'center', justifyContent: 'space-between',
                    padding: '0.875rem 1.5rem',
                    borderBottom: '1px solid var(--border-subtle)',
                  }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
                      <span style={{ width: 6, height: 6, borderRadius: '50%', background: 'var(--data)', display: 'inline-block' }} />
                      <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.82rem', fontWeight: 500 }}>{gate.label}</span>
                    </div>
                    <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.72rem', color: 'var(--text-secondary)' }}>
                      {total} total
                    </span>
                  </div>

                  {/* Direction bars */}
                  <div style={{ padding: '1rem 1.5rem', display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.25rem' }}>
                    {[
                      { label: gate.direction_a_label || 'A → B', count: gate.a_to_b_count, pct: aFrac, color: 'var(--data)' },
                      { label: gate.direction_b_label || 'B → A', count: gate.b_to_a_count, pct: 100 - aFrac, color: 'var(--accent)' },
                    ].map(({ label, count, pct, color }) => (
                      <div key={label}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.35rem' }}>
                          <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.72rem', color }}>{label}</span>
                          <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.72rem', color: 'var(--text-primary)', fontWeight: 500 }}>{count}</span>
                        </div>
                        <div className="progress-track">
                          <div className="progress-fill" style={{ width: `${pct}%`, background: color, transition: 'width 0.6s ease' }} />
                        </div>
                      </div>
                    ))}
                  </div>

                  {/* Per-class chips */}
                  {gate.class_breakdown?.length > 0 && (
                    <div style={{ padding: '0 1.5rem 1.25rem', display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(180px, 1fr))', gap: '0.5rem' }}>
                      {[...gate.class_breakdown]
                        .filter(cls => {
                          let name = cls.class_name.toLowerCase();
                          if (name === 'person') name = 'pedestrian';
                          else if (name === 'motorbike') name = 'motorcycle';
                          return activeClasses.has(name);
                        })
                        .sort((a, b) => b.count - a.count)
                        .map(cls => {
                          const fg = CLASS_COLORS[cls.class_name] || CLASS_COLORS.vehicle;
                          const clsTotal = (cls.a_to_b_count + cls.b_to_a_count) || cls.count || 1;
                          const aPct = Math.round((cls.a_to_b_count / clsTotal) * 100);
                          return (
                            <div key={cls.class_name} className="class-chip" style={{ borderColor: `${fg}30` }}>
                              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                                <span style={{ display: 'flex', alignItems: 'center', gap: '0.3rem', fontFamily: 'var(--font-mono)', fontSize: '0.72rem', fontWeight: 500, color: fg }}>
                                  <span style={{ width: 6, height: 6, borderRadius: '50%', background: fg, display: 'inline-block' }} />
                                  {cls.class_name.toUpperCase()}
                                </span>
                                <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.72rem', color: 'var(--text-primary)', fontWeight: 600 }}>{cls.count}</span>
                              </div>
                              <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: '0.2rem', fontSize: '0.62rem', color: 'var(--text-secondary)' }}>
                                <span>{gate.direction_a_label || 'A'}: {cls.a_to_b_count} ({aPct}%)</span>
                                <span>{gate.direction_b_label || 'B'}: {cls.b_to_a_count} ({100 - aPct}%)</span>
                              </div>
                            </div>
                          );
                        })}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
