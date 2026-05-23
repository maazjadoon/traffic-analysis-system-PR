import React, { useState } from 'react';
import { trafficApi } from '../../services/api';
import { Upload, Video, AlertCircle, Loader2 } from 'lucide-react';

const VideoUpload = ({ onUploadSuccess }) => {
  const [dragActive, setDragActive] = useState(false);
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const droppedFile = e.dataTransfer.files[0];
      validateAndSetFile(droppedFile);
    }
  };

  const handleFileInput = (e) => {
    if (e.target.files && e.target.files[0]) {
      validateAndSetFile(e.target.files[0]);
    }
  };

  const validateAndSetFile = (selectedFile) => {
    const validExtensions = ['.mp4', '.avi', '.mov', '.mkv'];
    const fileExt = selectedFile.name.substring(selectedFile.name.lastIndexOf('.')).toLowerCase();
    
    if (!validExtensions.includes(fileExt)) {
      setErrorMsg('Invalid file format. Please upload standard video formats (MP4, AVI, MOV, MKV).');
      setFile(null);
      return;
    }
    
    setErrorMsg('');
    setFile(selectedFile);
  };

  const uploadVideoFile = async () => {
    if (!file) {
      setErrorMsg('Please select a video file first.');
      return;
    }
    setLoading(true);
    setErrorMsg('');
    
    try {
      const res = await trafficApi.uploadVideo(file);
      if (onUploadSuccess) {
        onUploadSuccess(res.video_id, file.name);
      }
    } catch (err) {
      setErrorMsg(err.message || 'Failed to upload video.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="glass-card" style={{ padding: '2.5rem', display: 'flex', flexDirection: 'column', alignItems: 'center', maxWidth: '600px', margin: '3rem auto' }}>
      <div style={{ background: 'rgba(59, 130, 246, 0.1)', padding: '1.25rem', borderRadius: '50%', marginBottom: '1.5rem' }}>
        <Video size={40} style={{ color: 'var(--primary)' }} />
      </div>

      <h3 style={{ fontSize: '1.5rem', color: '#fff', marginBottom: '0.5rem', fontFamily: 'var(--font-heading)' }}>Upload Highway CCTV Feed</h3>
      <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', textAlign: 'center', marginBottom: '2rem' }}>
        Upload overhead camera footage to analyze traffic counts, trajectories, and lane-crossing metrics.
      </p>

      {/* Drag & Drop Area */}
      <div 
        onDragEnter={handleDrag}
        onDragOver={handleDrag}
        onDragLeave={handleDrag}
        onDrop={handleDrop}
        style={{
          width: '100%',
          border: `2px dashed ${dragActive ? 'var(--primary)' : 'var(--border-color)'}`,
          background: dragActive ? 'rgba(59, 130, 246, 0.05)' : 'rgba(0, 0, 0, 0.15)',
          borderRadius: 'var(--radius-lg)',
          padding: '2.5rem 1.5rem',
          textAlign: 'center',
          cursor: 'pointer',
          transition: 'var(--transition-smooth)',
          marginBottom: '1.5rem'
        }}
        onClick={() => document.getElementById('video-file-picker').click()}
      >
        <input 
          type="file" 
          id="video-file-picker" 
          style={{ display: 'none' }} 
          accept="video/*" 
          onChange={handleFileInput}
        />
        
        <Upload size={32} style={{ color: 'var(--text-secondary)', marginBottom: '0.75rem' }} />
        <p style={{ fontSize: '0.95rem', fontWeight: 600, color: 'var(--text-primary)' }}>
          {file ? file.name : 'Drag & drop your video file here'}
        </p>
        <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
          or click to browse from files (Max 100MB recom.)
        </span>
      </div>

      {errorMsg && (
        <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center', background: 'var(--color-red-glow)', color: 'var(--color-red)', padding: '0.75rem 1.25rem', borderRadius: 'var(--radius-sm)', width: '100%', fontSize: '0.85rem', marginBottom: '1.5rem' }}>
          <AlertCircle size={16} style={{ flexShrink: 0 }} />
          <span>{errorMsg}</span>
        </div>
      )}

      <button 
        className="btn-primary" 
        style={{ width: '100%', justifyContent: 'center', height: '48px' }}
        onClick={uploadVideoFile}
        disabled={!file || loading}
      >
        {loading ? (
          <>
            <Loader2 size={18} className="pulse-glow" style={{ animation: 'spin 1s linear infinite' }} />
            Uploading and Pre-processing Video...
          </>
        ) : (
          'Upload Video Feed'
        )}
      </button>
    </div>
  );
};

export default VideoUpload;
