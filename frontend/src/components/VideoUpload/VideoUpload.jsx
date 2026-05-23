import React, { useState } from 'react';
import { useApp } from '../../context/AppContext';
import { trafficApi } from '../../services/api';
import { Upload, FileVideo, AlertCircle, Loader2, CheckCircle2 } from 'lucide-react';

/* ─── Accepted video formats ─────────────────────────────────────────────── */
const VALID_EXT = ['.mp4', '.avi', '.mov', '.mkv', '.webm'];

function formatBytes(bytes) {
  if (bytes < 1024)       return `${bytes} B`;
  if (bytes < 1024 ** 2)  return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

/* ─── Component ──────────────────────────────────────────────────────────── */
export default function VideoUpload() {
  const { actions } = useApp();

  const [dragActive, setDragActive] = useState(false);
  const [file,       setFile]       = useState(null);
  const [loading,    setLoading]    = useState(false);
  const [error,      setError]      = useState('');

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

  const upload = async () => {
    if (!file) return;
    setLoading(true);
    setError('');
    try {
      const res = await trafficApi.uploadVideo(file);
      actions.onVideoUploaded(res.video_id, file.name);
    } catch (err) {
      setError(err.message || 'Upload failed. Ensure the backend is running on port 8000.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ maxWidth: 560, margin: '4rem auto', display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>

      {/* Header */}
      <div>
        <h2 style={{ fontFamily: 'var(--font-mono)', fontSize: '1.4rem', fontWeight: 500, marginBottom: '0.4rem' }}>
          Upload CCTV Feed
        </h2>
        <p style={{ color: 'var(--text-secondary)', fontSize: '0.875rem' }}>
          Upload overhead highway footage to begin traffic analysis.
          Accepted formats: MP4, AVI, MOV, MKV, WEBM.
        </p>
      </div>

      {/* Drop zone */}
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
            <Upload size={36} className="drop-zone-icon" />
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.2rem', alignItems: 'center' }}>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: '0.875rem', fontWeight: 500, color: 'var(--text-primary)' }}>
                Drop video file here
              </span>
              <span style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                or click to browse
              </span>
            </div>
          </>
        )}
      </div>

      {/* Error */}
      {error && (
        <div className="alert alert-danger" role="alert">
          <AlertCircle size={15} style={{ flexShrink: 0, marginTop: 1 }} />
          <span>{error}</span>
        </div>
      )}

      {/* Upload button */}
      <button
        id="upload-btn"
        className="btn btn-primary btn-full"
        style={{ height: 44, fontSize: '0.82rem' }}
        onClick={upload}
        disabled={!file || loading}
      >
        {loading ? (
          <>
            <Loader2 size={16} className="spin" />
            Uploading &amp; extracting frame…
          </>
        ) : (
          <>
            <FileVideo size={16} />
            Upload &amp; Continue
          </>
        )}
      </button>

    </div>
  );
}
