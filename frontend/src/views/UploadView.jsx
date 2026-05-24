import React from 'react';
import VideoUpload from '../components/VideoUpload/VideoUpload';

/** Thin view wrapper — VideoUpload reads state/actions from AppContext directly */
export default function UploadView() {
  return <VideoUpload />;
}
