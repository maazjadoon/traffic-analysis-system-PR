/**
 * AppContext — single source of truth for the entire workflow.
 *
 * State interface:
 *   step       : 'upload' | 'draw' | 'analyze'
 *   video      : { id: string, fileName: string } | null
 *   gates      : { saved: boolean }
 *   analysis   : { triggered: boolean, frameStride: number }
 *
 * All mutations go through context actions — zero prop-drilling.
 */
import React, { createContext, useContext, useReducer, useCallback } from 'react';

// ── State shape ─────────────────────────────────────────────────────────────

const INITIAL_STATE = {
  step:     'upload',   // 'upload' | 'draw' | 'analyze'
  video:    null,       // { id: string, fileName: string }
  gates:    { saved: false },
  analysis: { triggered: false, frameStride: 2 },
};

// ── Reducer ─────────────────────────────────────────────────────────────────

function appReducer(state, action) {
  switch (action.type) {
    case 'VIDEO_UPLOADED':
      return {
        ...state,
        step:  'draw',
        video: { id: action.id, fileName: action.fileName },
        gates: { saved: false },
        analysis: { triggered: false, frameStride: 2 },
      };

    case 'GATES_SAVED':
      return {
        ...state,
        gates: { saved: true },
      };

    case 'SET_FRAME_STRIDE':
      return {
        ...state,
        analysis: { ...state.analysis, frameStride: action.stride },
      };

    case 'ANALYSIS_TRIGGERED':
      return {
        ...state,
        step:     'analyze',
        analysis: { ...state.analysis, triggered: true },
      };

    case 'RESTART':
      return { ...INITIAL_STATE };

    default:
      return state;
  }
}

// ── Context ─────────────────────────────────────────────────────────────────

const AppContext = createContext(null);

export function AppProvider({ children }) {
  const [state, dispatch] = useReducer(appReducer, INITIAL_STATE);

  const actions = {
    onVideoUploaded: useCallback((id, fileName) =>
      dispatch({ type: 'VIDEO_UPLOADED', id, fileName }), []),

    onGatesSaved: useCallback(() =>
      dispatch({ type: 'GATES_SAVED' }), []),

    setFrameStride: useCallback((stride) =>
      dispatch({ type: 'SET_FRAME_STRIDE', stride }), []),

    onAnalysisTriggered: useCallback(() =>
      dispatch({ type: 'ANALYSIS_TRIGGERED' }), []),

    restart: useCallback(() =>
      dispatch({ type: 'RESTART' }), []),
  };

  return (
    <AppContext.Provider value={{ state, actions }}>
      {children}
    </AppContext.Provider>
  );
}

/** Hook — throws if used outside AppProvider */
export function useApp() {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error('useApp must be used within <AppProvider>');
  return ctx;
}

export default AppContext;
