import React, { useState } from 'react';
import { useApp } from '../../context/AppContext';
import { trafficApi } from '../../services/api';
import { Upload, FileVideo, AlertCircle, Loader2, CheckCircle2, Sliders, Radio, Camera } from 'lucide-react';

/* ─── Accepted video formats ─────────────────────────────────────────────── */
const VALID_EXT = ['.mp4', '.avi', '.mov', '.mkv', '.webm'];

function formatBytes(bytes) {
  if (bytes < 1024)       return `${bytes} B`;
  if (bytes < 1024 ** 2)  return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

export default function VideoUpload() {
  const { actions } = useApp();

  const [activeTab,    setActiveTab]    = useState('file'); // 'file' | 'stream'
  const [dragActive,   setDragActive]   = useState(false);
  const [file,         setFile]         = useState(null);
  const [streamUrl,    setStreamUrl]    = useState('');
  const [streamLabel,  setStreamLabel]  = useState('');
  
  // Advanced AI settings state
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [modelSize,    setModelSize]    = useState(640);
  const [confidence,   setConfidence]   = useState(0.45);
  const [frameSkip,    setFrameSkip]    = useState(true);
  const [modelChoice,  setModelChoice]  = useState('yolo11s');
  
  // Advanced SAHI states
  const [useSahi,      setUseSahi]      = useState(false);
  const [sahiSize,     setSahiSize]     = useState(640);
  const [sahiOverlap,  setSahiOverlap]  = useState(0.2);
  const [sahiInterval, setSahiInterval] = useState(2);
  const [sahiClasses,  setSahiClasses]  = useState({
    motorcycle: true,
    bicycle: true,
    pedestrian: true,
  });

  const [loading,      setLoading]      = useState(false);
  const [error,        setError]        = useState('');

  /* Drag handlers */
  const onDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(e.type === 'dragenter' || e.type === 'dragover');
  };

  const onDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    const f = e.dataTransfer.files?.[0];
    if (f) validate(f);
  };

  const onFileInput = (e) => {
    const f = e.target.files?.[0];
    if (f) validate(f);
  };

  const validate = (f) => {
    const ext = f.name.slice(f.name.lastIndexOf('.')).toLowerCase();
    if (!VALID_EXT.includes(ext)) {
      setError(`Unsupported format "${ext}". Accepted: ${VALID_EXT.join(', ')}`);
      setFile(null);
      return;
    }
    setError('');
    setFile(f);
  };

  const handleIngest = async () => {
    setLoading(true);
    setError('');
    try {
      const targetClassesStr = Object.keys(sahiClasses)
        .filter(k => sahiClasses[k])
        .join(',');

      if (activeTab === 'file') {
        if (!file) return;
        // 1. Upload Video
        const res = await trafficApi.uploadVideo(file);
        // 2. Submit initial config to database by triggering process with query overrides
        await trafficApi.processVideo(res.video_id, 2, modelSize, confidence, frameSkip, modelChoice, useSahi, sahiSize, sahiOverlap, targetClassesStr, sahiInterval);
        actions.onVideoUploaded(res.video_id, file.name);
      } else {
        if (!streamUrl.trim() || !streamLabel.trim()) {
          setError('CCTV stream label and RTSP URL are required.');
          setLoading(false);
          return;
        }
        // 1. Register CCTV RTSP Live Feed
        const res = await trafficApi.uploadStream(streamLabel.trim(), streamUrl.trim(), modelSize, confidence, frameSkip, modelChoice, useSahi, sahiSize, sahiOverlap, targetClassesStr, sahiInterval);
        actions.onVideoUploaded(res.video_id, streamLabel.trim());
      }
    } catch (err) {
      setError(err.message || 'Ingestion failed. Ensure the backend is running on port 8000.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ maxWidth: 580, margin: '3rem auto', display: 'flex', flexDirection: 'column', gap: '1.5rem' }} className="slide-in">
      
      {/* Header */}
      <div>
        <h2 style={{ fontFamily: 'var(--font-mono)', fontSize: '1.5rem', fontWeight: 600, marginBottom: '0.4rem', color: 'var(--text-primary)', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
          <Camera size={24} style={{ color: 'var(--data)' }} /> Ingest CCTV Source
        </h2>
        <p style={{ color: 'var(--text-secondary)', fontSize: '0.875rem' }}>
          Select overhead CCTV recorded footage or connect to a live RTSP monitoring feed to begin tracking.
        </p>
      </div>

      {/* Tabs switches */}
      <div style={{ display: 'flex', borderBottom: '1px solid var(--border)', gap: '0.5rem' }}>
        <button
          className={`tab-btn ${activeTab === 'file' ? 'active' : ''}`}
          style={{ paddingBottom: '0.75rem', flex: 1, fontWeight: 600, display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '0.5rem', borderBottom: activeTab === 'file' ? '2px solid var(--data)' : 'none' }}
          onClick={() => { setActiveTab('file'); setError(''); }}
        >
          <FileVideo size={15} /> Video Footage
        </button>
        <button
          className={`tab-btn ${activeTab === 'stream' ? 'active' : ''}`}
          style={{ paddingBottom: '0.75rem', flex: 1, fontWeight: 600, display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '0.5rem', borderBottom: activeTab === 'stream' ? '2px solid var(--data)' : 'none' }}
          onClick={() => { setActiveTab('stream'); setError(''); }}
        >
          <Radio size={15} /> Live CCTV Feed
        </button>
      </div>

      {/* Tab content: File Upload */}
      {activeTab === 'file' ? (
        <div
          className={`drop-zone${dragActive ? ' drag-active' : ''}`}
          onDragEnter={onDrag}
          onDragOver={onDrag}
          onDragLeave={onDrag}
          onDrop={onDrop}
          onClick={() => document.getElementById('vf-input').click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => e.key === 'Enter' && document.getElementById('vf-input').click()}
          aria-label="Video file drop zone"
        >
          <input
            type="file"
            id="vf-input"
            accept="video/*"
            style={{ display: 'none' }}
            onChange={onFileInput}
          />

          {file ? (
            <>
              <CheckCircle2 size={36} className="drop-zone-icon" style={{ color: 'var(--ok)' }} />
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.2rem', alignItems: 'center' }}>
                <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.85rem', color: 'var(--text-primary)', fontWeight: 500 }}>
                  {file.name}
                </span>
                <span style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                  {formatBytes(file.size)} &middot; click to change
                </span>
              </div>
            </>
          ) : (
            <>
              <Upload size={36} className="drop-zone-icon" style={{ color: 'var(--text-dim)' }} />
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.2rem', alignItems: 'center' }}>
                <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.875rem', fontWeight: 500, color: 'var(--text-primary)' }}>
                  Drop video file here
                </span>
                <span style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                  or click to browse ({VALID_EXT.join(', ').toUpperCase()})
                </span>
              </div>
            </>
          )}
        </div>
      ) : (
        /* Tab content: Live CCTV Stream */
        <div className="card" style={{ padding: '1.5rem', display: 'flex', flexDirection: 'column', gap: '1.2rem' }}>
          <div className="field">
            <label className="label" htmlFor="stream-label">CCTV Stream Name</label>
            <input
              id="stream-label"
              className="input"
              type="text"
              placeholder="e.g. Sector-7 Highway North"
              value={streamLabel}
              onChange={(e) => setStreamLabel(e.target.value)}
              disabled={loading}
            />
          </div>
          <div className="field">
            <label className="label" htmlFor="stream-url">RTSP Stream URL</label>
            <input
              id="stream-url"
              className="input"
              type="text"
              placeholder="rtsp://admin:pass@192.168.1.100:554/h264Preview_01_main"
              value={streamUrl}
              onChange={(e) => setStreamUrl(e.target.value)}
              disabled={loading}
              style={{ fontFamily: 'var(--font-mono)', fontSize: '0.78rem' }}
            />
          </div>
        </div>
      )}

      {/* Advanced AI Settings Panel */}
      <div className="card" style={{ overflow: 'hidden' }}>
        <button
          className="btn btn-secondary btn-full"
          style={{ justifyContent: 'space-between', padding: '0.75rem 1.25rem', border: 'none', background: 'var(--bg-raised)', borderRadius: 0 }}
          onClick={() => setShowAdvanced(!showAdvanced)}
        >
          <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontWeight: 600 }}>
            <Sliders size={14} style={{ color: 'var(--data)' }} /> Advanced AI Processing Settings
          </span>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
            {showAdvanced ? 'Collapse' : 'Expand'}
          </span>
        </button>

        {showAdvanced && (
          <div style={{ padding: '1.25rem 1.5rem', display: 'flex', flexDirection: 'column', gap: '1.2rem', borderTop: '1px solid var(--border)' }}>
            {/* Model Architecture Dropdown */}
            <div className="field">
              <label className="label" htmlFor="model-choice-select">YOLO AI Model Choice</label>
              <select
                id="model-choice-select"
                className="input"
                value={modelChoice}
                onChange={(e) => setModelChoice(e.target.value)}
                style={{ background: 'var(--bg-surface)', color: 'var(--text-primary)', marginTop: '0.3rem', width: '100%', cursor: 'pointer' }}
              >
                <option value="yolo11n">YOLO11 Nano (Ultra Fast / Lightweight)</option>
                <option value="yolo11s">YOLO11 Small (Standard Default / Balanced)</option>
                <option value="yolo11m">YOLO11 Medium (High Accuracy / Recommended)</option>
                <option value="yolo11l">YOLO11 Large (Professional Precision / Heavy)</option>
                <option value="yolo11x">YOLO11 X-Large (Max Accuracy / CUDA Optimized)</option>
                <option value="yolov8n">YOLOv8 Nano (Legacy Support)</option>
                <option value="yolov8s">YOLOv8 Small (Legacy Support)</option>
                <option value="yolov8m">YOLOv8 Medium (Legacy Support)</option>
              </select>
            </div>

            {/* SAHI Sliced Inference Toggle */}
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', borderTop: '1px solid var(--border-subtle)', paddingTop: '0.8rem', marginTop: '0.4rem' }}>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.15rem' }}>
                <span style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--text-primary)' }}>Enable Sliced Inference (SAHI)</span>
                <span style={{ fontSize: '0.7rem', color: 'var(--text-secondary)' }}>Highly recommended for high-up cameras with extremely small vehicles</span>
              </div>
              <input
                type="checkbox"
                checked={useSahi}
                onChange={(e) => setUseSahi(e.target.checked)}
                style={{ width: 18, height: 18, accentColor: 'var(--data)', cursor: 'pointer' }}
              />
            </div>

            {/* Collapsible SAHI Options */}
            {useSahi && (
              <div style={{ background: 'rgba(255,255,255,0.02)', border: '1px dashed var(--border)', borderRadius: 'var(--radius)', padding: '1rem', display: 'flex', flexDirection: 'column', gap: '1rem', marginTop: '0.5rem' }}>
                {/* 1. Slice Size Selection */}
                <div className="field">
                  <label className="label" htmlFor="sahi-slice-select">SAHI Slice Resolution</label>
                  <select
                    id="sahi-slice-select"
                    className="input"
                    value={sahiSize}
                    onChange={(e) => setSahiSize(parseInt(e.target.value))}
                    style={{ background: 'var(--bg-surface)', color: 'var(--text-primary)', marginTop: '0.3rem' }}
                  >
                    <option value="512">512×512 (Recommended for 4K / Ultra-distant)</option>
                    <option value="640">640×640 (Balanced / Standard)</option>
                    <option value="1024">1024×1024 (Very Large Views)</option>
                    <option value="1280">1280×1280 (Maximum Resolution Coverage)</option>
                  </select>
                </div>

                {/* 2. Overlap Ratio Slider */}
                <div className="field">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <label className="label">Slice Overlap Ratio</label>
                    <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.78rem', color: 'var(--data)', fontWeight: 600 }}>
                      {Math.round(sahiOverlap * 100)}%
                    </span>
                  </div>
                  <input
                    type="range"
                    min="0.10"
                    max="0.40"
                    step="0.05"
                    value={sahiOverlap}
                    onChange={(e) => setSahiOverlap(parseFloat(e.target.value))}
                    style={{ width: '100%', marginTop: '0.5rem', accentColor: 'var(--data)' }}
                  />
                  <span style={{ fontSize: '0.68rem', color: 'var(--text-secondary)' }}>
                    * Higher overlap = fewer missed objects at tile borders but slightly more NMS processing
                  </span>
                </div>

                {/* 3. SAHI Frame Interval / Skipper */}
                <div className="field">
                  <label className="label" htmlFor="sahi-interval-input">SAHI Frame Skip Interval</label>
                  <input
                    id="sahi-interval-input"
                    type="number"
                    className="input"
                    min="1"
                    max="5"
                    value={sahiInterval}
                    onChange={(e) => setSahiInterval(parseInt(e.target.value) || 1)}
                    style={{ marginTop: '0.3rem' }}
                  />
                  <span style={{ fontSize: '0.68rem', color: 'var(--text-secondary)', display: 'block', marginTop: '0.2rem' }}>
                    Run full SAHI slicing every N frames, and use standard tracking on intermediate frames.
                  </span>
                  {sahiInterval === 1 && (
                    <span style={{ fontSize: '0.72rem', color: 'var(--warn)', fontWeight: 600, display: 'block', marginTop: '0.4rem' }}>
                      ⚠️ Processing every frame with SAHI may be 2-3x slower.
                    </span>
                  )}
                </div>

                {/* 4. Target Classes Checklist */}
                <div>
                  <label className="label" style={{ marginBottom: '0.4rem', display: 'block' }}>Target Tiling Classes</label>
                  <div style={{ display: 'flex', gap: '1rem', flexWrap: 'wrap' }}>
                    {[
                      { id: 'motorcycle', label: 'Motorbikes' },
                      { id: 'bicycle', label: 'Bicycles' },
                      { id: 'pedestrian', label: 'Pedestrians' },
                    ].map(cls => (
                      <label key={cls.id} style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', fontSize: '0.75rem', cursor: 'pointer', fontFamily: 'var(--font-mono)' }}>
                        <input
                          type="checkbox"
                          checked={sahiClasses[cls.id]}
                          onChange={(e) => setSahiClasses(prev => ({ ...prev, [cls.id]: e.target.checked }))}
                          style={{ width: 14, height: 14, accentColor: 'var(--data)' }}
                        />
                        {cls.label}
                      </label>
                    ))}
                  </div>
                </div>
              </div>
            )}

            {/* Dual Model resolution size */}
            <div className="field">
              <label className="label">YOLO Inference Model Size</label>
              <div style={{ display: 'flex', gap: '0.5rem', marginTop: '0.3rem' }}>
                <button
                  className={`btn ${modelSize === 640 ? 'btn-primary' : 'btn-secondary'}`}
                  style={{ flex: 1, fontSize: '0.78rem' }}
                  onClick={() => setModelSize(640)}
                >
                  640×640 (High FPS / Fast)
                </button>
                <button
                  className={`btn ${modelSize === 1280 ? 'btn-primary' : 'btn-secondary'}`}
                  style={{ flex: 1, fontSize: '0.78rem' }}
                  onClick={() => setModelSize(1280)}
                >
                  1280×1280 (High Accuracy / Distant BBoxes)
                </button>
              </div>
            </div>

            {/* Base confidence slider */}
            <div className="field">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <label className="label">Confidence Threshold</label>
                <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.78rem', color: 'var(--data)', fontWeight: 600 }}>
                  {Math.round(confidence * 100)}%
                </span>
              </div>
              <input
                type="range"
                min="0.25"
                max="0.90"
                step="0.05"
                value={confidence}
                onChange={(e) => setConfidence(parseFloat(e.target.value))}
                style={{ width: '100%', marginTop: '0.5rem', accentColor: 'var(--data)' }}
              />
              <span style={{ fontSize: '0.7rem', color: 'var(--text-secondary)' }}>
                Lower values detect occlusion / smaller objects. Higher values eliminate false positives.
              </span>
            </div>

            {/* Frame Skipping Switch */}
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginTop: '0.4rem' }}>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.15rem' }}>
                <span style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--text-primary)' }}>Frame Skip Optimization</span>
                <span style={{ fontSize: '0.7rem', color: 'var(--text-secondary)' }}>Process alternate frames to double inference throughput</span>
              </div>
              <input
                type="checkbox"
                checked={frameSkip}
                onChange={(e) => setFrameSkip(e.target.checked)}
                style={{ width: 18, height: 18, accentColor: 'var(--data)', cursor: 'pointer' }}
              />
            </div>
          </div>
        )}
      </div>

      {/* Ingestion Error Alert */}
      {error && (
        <div className="alert alert-danger" role="alert">
          <AlertCircle size={15} style={{ flexShrink: 0, marginTop: 1 }} />
          <span>{error}</span>
        </div>
      )}

      {/* Trigger Button */}
      <button
        id="upload-btn"
        className="btn btn-primary btn-full"
        style={{ height: 44, fontSize: '0.82rem' }}
        onClick={handleIngest}
        disabled={loading || (activeTab === 'file' ? !file : (!streamUrl.trim() || !streamLabel.trim()))}
      >
        {loading ? (
          <>
            <Loader2 size={16} className="spin" />
            Connecting CCTV feed &amp; preparing zone stage…
          </>
        ) : (
          <>
            <FileVideo size={16} />
            {activeTab === 'file' ? 'Upload & Continue' : 'Connect CCTV Stream'}
          </>
        )}
      </button>

    </div>
  );
}
