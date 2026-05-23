import React from 'react';
import Dashboard from '../components/Dashboard/Dashboard';

/** Thin view wrapper — Dashboard reads state from AppContext directly */
export default function AnalyzeView() {
  return <Dashboard />;
}
