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

    // Go one step back in the wizard.
    // analyze → draw  (keep video + gates so user can re-draw without re-uploading)
    // draw    → upload (full reset — user wants a different file)
    case 'STEP_BACK':
      if (state.step === 'analyze') {
        return { ...state, step: 'draw' };
      }
      if (state.step === 'draw') {
        return { ...INITIAL_STATE };
      }
      return state;

    // Load a completed historical video directly into the analyze view.
    // Gates are considered saved (they were saved when originally analysed).
    case 'LOAD_VIDEO':
      return {
        ...INITIAL_STATE,
        step:     'analyze',
        video:    { id: action.id, fileName: action.fileName },
        gates:    { saved: true },
        analysis: { triggered: true, frameStride: 2 },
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

    /** Go one wizard step back (analyze→draw or draw→upload). */
    stepBack: useCallback(() =>
      dispatch({ type: 'STEP_BACK' }), []),

    /** Load a past completed video straight into the Analyze view. */
    loadVideo: useCallback((id, fileName) =>
      dispatch({ type: 'LOAD_VIDEO', id, fileName }), []),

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
