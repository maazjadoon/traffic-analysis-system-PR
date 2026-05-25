import axios from 'axios';

// Exposes API Base address (Nginx maps /api directly to backend app container)
const API_BASE_URL = window.location.origin.includes('localhost') 
  ? 'http://localhost:8000/api'
  : '/api';

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60000, // 60 seconds
});

// Response interceptors to handle graceful error notifications
api.interceptors.response.use(
  (response) => response.data,
  (error) => {
    console.error('API Error Response:', error.response || error.message);
    const message = error.response?.data?.detail || 'An unexpected server error occurred.';
    return Promise.reject(new Error(message));
  }
);

export const trafficApi = {
  uploadVideo: (file) => {
    const formData = new FormData();
    formData.append('file', file);
    return api.post('/upload-video', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });
  },

  uploadStream: (label, streamUrl, modelSize = 640, confidence = 0.45, frameSkip = true, modelChoice = "yolo11s", useSahi = false, sahiSliceSize = 640, sahiOverlapRatio = 0.2, sahiTargetClasses = "motorcycle,bicycle,pedestrian", sahiFrameInterval = 2) => {
    return api.post('/upload-stream', {
      label,
      stream_url: streamUrl,
      model_size: parseInt(modelSize),
      confidence_threshold: parseFloat(confidence),
      frame_skip: !!frameSkip,
      model_choice: modelChoice,
      use_sahi: !!useSahi,
      sahi_slice_size: parseInt(sahiSliceSize),
      sahi_overlap_ratio: parseFloat(sahiOverlapRatio),
      sahi_target_classes: sahiTargetClasses,
      sahi_frame_interval: parseInt(sahiFrameInterval)
    });
  },

  getFrameUrl: (videoId) => {
    return `${API_BASE_URL}/get-frame/${videoId}`;
  },

  processVideo: (videoId, stride = null, modelSize = null, confidence = null, frameSkip = null, modelChoice = null, useSahi = null, sahiSliceSize = null, sahiOverlapRatio = null, sahiTargetClasses = null, sahiFrameInterval = null) => {
    const paramsList = [];
    if (stride != null) paramsList.push(`stride=${stride}`);
    if (modelSize != null) paramsList.push(`model_size=${modelSize}`);
    if (confidence != null) paramsList.push(`confidence_threshold=${confidence}`);
    if (frameSkip != null) paramsList.push(`frame_skip=${frameSkip}`);
    if (modelChoice != null) paramsList.push(`model_choice=${modelChoice}`);
    if (useSahi != null) paramsList.push(`use_sahi=${useSahi}`);
    if (sahiSliceSize != null) paramsList.push(`sahi_slice_size=${sahiSliceSize}`);
    if (sahiOverlapRatio != null) paramsList.push(`sahi_overlap_ratio=${sahiOverlapRatio}`);
    if (sahiTargetClasses != null) paramsList.push(`sahi_target_classes=${sahiTargetClasses}`);
    if (sahiFrameInterval != null) paramsList.push(`sahi_frame_interval=${sahiFrameInterval}`);
    
    const params = paramsList.length > 0 ? `?${paramsList.join('&')}` : '';
    return api.post(`/process-video/${videoId}${params}`);
  },

  getVideoStatus: (videoId) => {
    return api.get(`/video-status/${videoId}`);
  },

  saveDrawnPaths: (videoId, paths, stageDimensions) => {
    return api.post('/save-drawn-paths', {
      video_id: videoId,
      paths: paths.map(p => ({
        label: p.label,
        // Normalize coordinates to 0.0–1.0 range relative to canvas size.
        // The backend will multiply by the actual video frame dimensions
        // so gate lines align correctly on the rendered/processed video.
        coordinates: p.coordinates.map(pt => ({
          x: stageDimensions ? pt.x / stageDimensions.width : pt.x,
          y: stageDimensions ? pt.y / stageDimensions.height : pt.y,
        })),
        dir_a: p.dir_a,
        dir_b: p.dir_b,
        is_polygon: !!p.is_polygon
      }))
    });
  },

  getTrackingData: (videoId, startFrame = 0, endFrame = 500) => {
    return api.get(`/get-tracking-data/${videoId}`, {
      params: { frame_start: startFrame, frame_end: endFrame }
    });
  },

  getPathStats: (videoId) => {
    return api.get(`/get-path-stats/${videoId}`);
  },

  getAnalytics: (videoId) => {
    return api.get(`/get-analytics/${videoId}`);
  },

  getExportCsvUrl: (videoId) => {
    return `${API_BASE_URL}/export-csv/${videoId}`;
  },

  getExportExcelUrl: (videoId) => {
    return `${API_BASE_URL}/export-excel/${videoId}`;
  },

  getProcessedVideoUrl: (videoId) => {
    return `${API_BASE_URL}/get-processed-video/${videoId}`;
  },

  getStreamDetectionUrl: (videoId) => {
    return `${API_BASE_URL}/stream-detection/${videoId}`;
  },

  /** Fetch all historical videos (newest first) for the History panel. */
  getVideoList: () => {
    return api.get('/videos');
  },

  getHeatmap: (videoId, laneId = null) => {
    const params = laneId ? `?lane_id=${laneId}` : '';
    return api.get(`/v2/heatmap/${videoId}${params}`);
  },
};

export default api;
