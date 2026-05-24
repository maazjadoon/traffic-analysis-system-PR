import React, { useState, useEffect, useRef } from 'react';
import { Stage, Layer, Image as KonvaImage, Line, Circle, Text } from 'react-konva';
import { useApp } from '../../context/AppContext';
import { trafficApi } from '../../services/api';
import { Plus, Trash2, Save, ArrowRight, AlertCircle, CheckCircle2, Info, ToggleLeft, ToggleRight, Layers, HelpCircle } from 'lucide-react';

/* ─── PathDrawer ─────────────────────────────────────────────────────────── */
export default function PathDrawer() {
  const { state, actions } = useApp();
  const videoId = state.video?.id;

  const [image,       setImage]       = useState(null);
  const [paths,       setPaths]       = useState([]);
  const [curPts,      setCurPts]      = useState([]);
  const [drawMode,    setDrawMode]    = useState('line'); // 'line' | 'polygon'
  const [activeLabel, setActiveLabel] = useState('');
  const [dirA,        setDirA]        = useState('Eastbound');
  const [dirB,        setDirB]        = useState('Westbound');
  const [isDrawing,   setIsDrawing]   = useState(false);
  const [stageDim,    setStageDim]    = useState({ width: 854, height: 480 });
  const [error,       setError]       = useState('');
  const [saved,       setSaved]       = useState(false);

  const stageRef = useRef(null);

  /* Load first frame */
  useEffect(() => {
    if (!videoId) return;
    const img = new window.Image();
    img.src = trafficApi.getFrameUrl(videoId);
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      const w = img.naturalWidth > 1280 ? 960 : Math.min(img.naturalWidth, 854);
      const h = Math.round((w / img.naturalWidth) * img.naturalHeight);
      setStageDim({ width: w, height: h });
      setImage(img);
    };
  }, [videoId]);

  const handleClick = (e) => {
    if (!isDrawing) return;
    const pt = e.target.getStage().getPointerPosition();
    setCurPts(prev => [...prev, pt]);
  };

  const startPath = () => {
    if (!activeLabel.trim()) {
      setError('Enter a label before drawing.');
      return;
    }
    setError('');
    setIsDrawing(true);
    setCurPts([]);
  };

  const finishPath = () => {
    if (drawMode === 'polygon' && curPts.length < 3) {
      setError('Place at least 3 vertices to define a polygon zone.');
      return;
    }
    if (drawMode === 'line' && curPts.length < 2) {
      setError('Place at least 2 nodes to define a gate line.');
      return;
    }
    
    setPaths(prev => [...prev, {
      id:          Math.random().toString(36).slice(2, 9),
      label:       activeLabel.trim(),
      coordinates: curPts,
      dir_a:       drawMode === 'polygon' ? 'Entry' : (dirA || 'A → B'),
      dir_b:       drawMode === 'polygon' ? 'Exit' : (dirB || 'B → A'),
      is_polygon:  drawMode === 'polygon'
    }]);
    
    setCurPts([]);
    setIsDrawing(false);
    setActiveLabel('');
    setDirA('Eastbound');
    setDirB('Westbound');
    setError('');
  };

  const deletePath = (id) => setPaths(prev => prev.filter(p => p.id !== id));

  const savePaths = async () => {
    if (paths.length === 0) {
      setError('Draw at least one gate or zone before saving.');
      return;
    }
    try {
      setError('');
      await trafficApi.saveDrawnPaths(videoId, paths, stageDim);
      setSaved(true);
      actions.onGatesSaved();
    } catch (err) {
      setError(err.message || 'Failed to save gates.');
    }
  };

  /* Colors — cyan for completed zones/lines, neon green for in-progress */
  const DONE_STROKE   = 'var(--data)';    /* #00e5ff */
  const ACTIVE_STROKE = 'var(--accent)';  /* #e8ff47 */

  return (
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 320px', gap: '1.5rem', alignItems: 'start' }} className="slide-in">

      {/* ── Stage / Canvas card ─────────────────────────────────────────── */}
      <div className="card">
        <div className="card-header" style={{ justifyContent: 'space-between' }}>
          <div>
            <span className="card-title" style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
              <Layers size={16} style={{ color: 'var(--data)' }} /> CCTV Zone &amp; Gate Drawer
            </span>
          </div>
          <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center' }}>
            {isDrawing ? (
              <button className="btn btn-primary" style={{ fontSize: '0.75rem' }} onClick={finishPath}>
                Finish — {curPts.length} node{curPts.length !== 1 ? 's' : ''}
              </button>
            ) : (
              <button className="btn btn-secondary" style={{ fontSize: '0.75rem' }} onClick={startPath} disabled={saved}>
                <Plus size={14} /> Add Source
              </button>
            )}
          </div>
        </div>

        {/* Error / success */}
        {error && (
          <div className="alert alert-danger" style={{ margin: '1rem 1.5rem 0', borderRadius: 'var(--radius)' }}>
            <AlertCircle size={14} style={{ flexShrink: 0 }} />
            <span style={{ fontSize: '0.82rem' }}>{error}</span>
          </div>
        )}
        {saved && (
          <div className="alert alert-ok" style={{ margin: '1rem 1.5rem 0', borderRadius: 'var(--radius)' }}>
            <CheckCircle2 size={14} style={{ flexShrink: 0 }} />
            <span style={{ fontSize: '0.82rem' }}>Spatial mapping successfully saved! You are ready to analyze.</span>
          </div>
        )}

        {/* Konva canvas */}
        <div style={{ padding: '1rem 1.5rem 1.5rem' }}>
          <div style={{
            background: '#000',
            border: '1px solid var(--border)',
            borderRadius: 'var(--radius)',
            overflow: 'hidden',
            display: 'inline-block',
            width: '100%',
          }}>
            <Stage
              width={stageDim.width}
              height={stageDim.height}
              onClick={handleClick}
              ref={stageRef}
              style={{ cursor: isDrawing ? 'crosshair' : 'default', display: 'block' }}
            >
              <Layer>
                {/* Background CCTV frame */}
                {image && (
                  <KonvaImage image={image} width={stageDim.width} height={stageDim.height} />
                )}

                {/* Committed gate lines & transparent polygon zones */}
                {paths.map((p, idx) => {
                  const flat = p.coordinates.flatMap(pt => [pt.x, pt.y]);
                  const mid  = p.coordinates[Math.floor(p.coordinates.length / 2)];
                  return (
                    <React.Fragment key={p.id}>
                      <Line
                        points={flat}
                        stroke={DONE_STROKE}
                        strokeWidth={2.5}
                        closed={p.is_polygon}
                        fill={p.is_polygon ? 'rgba(0, 229, 255, 0.12)' : undefined}
                        lineCap="round"
                        lineJoin="round"
                      />
                      {p.coordinates.map((pt, i) => (
                        <Circle key={i} x={pt.x} y={pt.y} radius={4} fill={DONE_STROKE} stroke="#000" strokeWidth={1} />
                      ))}
                      <Text
                        x={mid.x + 6} y={mid.y - 18}
                        text={`${idx + 1}. ${p.label} (${p.is_polygon ? 'Zone' : 'Gate'})`}
                        fontSize={11} fontStyle="bold" fill="#fff"
                        shadowColor="#000" shadowBlur={4} shadowOpacity={0.8}
                      />
                    </React.Fragment>
                  );
                })}

                {/* In-progress drawing */}
                {isDrawing && curPts.length > 0 && (
                  <>
                    <Line
                      points={curPts.flatMap(pt => [pt.x, pt.y])}
                      stroke={ACTIVE_STROKE}
                      strokeWidth={2}
                      closed={drawMode === 'polygon' && curPts.length >= 3}
                      fill={drawMode === 'polygon' && curPts.length >= 3 ? 'rgba(232, 255, 71, 0.1)' : undefined}
                      lineCap="round"
                      lineJoin="round"
                      dash={[6, 4]}
                    />
                    {curPts.map((pt, i) => (
                      <Circle key={i} x={pt.x} y={pt.y} radius={5} fill={ACTIVE_STROKE} stroke="#000" strokeWidth={1} />
                    ))}
                  </>
                )}
              </Layer>
            </Stage>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', marginTop: '0.75rem', color: 'var(--text-secondary)', fontSize: '0.78rem' }}>
            <Info size={13} />
            <span>
              {drawMode === 'line' 
                ? 'Draw Mode: Line Gate. Click on canvas to add points, then click Finish to commit.'
                : 'Draw Mode: Polygon Zone. Click to add vertices (3+), then click Finish to auto-close the shape.'}
            </span>
          </div>
        </div>
      </div>

      {/* ── Settings sidebar ─────────────────────────────────────────────── */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>

        {/* Gate config form */}
        <div className="card">
          <div className="card-header">
            <span className="card-title">Setup Gate/Zone</span>
          </div>
          <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
            
            {/* Toggle mode switch */}
            <div className="field">
              <label className="label">Mapping Mode</label>
              <div style={{ display: 'flex', gap: '0.4rem', marginTop: '0.3rem' }}>
                <button
                  className={`btn ${drawMode === 'line' ? 'btn-primary' : 'btn-secondary'}`}
                  style={{ flex: 1, fontSize: '0.75rem', padding: '0.4rem' }}
                  onClick={() => setDrawMode('line')}
                  disabled={isDrawing || saved}
                >
                  Line Gate
                </button>
                <button
                  className={`btn ${drawMode === 'polygon' ? 'btn-primary' : 'btn-secondary'}`}
                  style={{ flex: 1, fontSize: '0.75rem', padding: '0.4rem' }}
                  onClick={() => setDrawMode('polygon')}
                  disabled={isDrawing || saved}
                >
                  Polygon Zone
                </button>
              </div>
            </div>

            <div className="field">
              <label className="label" htmlFor="gate-label">Label Name</label>
              <input
                id="gate-label"
                className="input"
                type="text"
                placeholder={drawMode === 'line' ? "e.g. North Gate" : "e.g. North Approach Zone"}
                value={activeLabel}
                onChange={e => setActiveLabel(e.target.value)}
                disabled={isDrawing || saved}
              />
            </div>

            {drawMode === 'line' && (
              <>
                <div className="field">
                  <label className="label" htmlFor="dir-a">Direction A (Entry Side)</label>
                  <input
                    id="dir-a"
                    className="input"
                    type="text"
                    placeholder="e.g. Eastbound"
                    value={dirA}
                    onChange={e => setDirA(e.target.value)}
                    disabled={isDrawing || saved}
                  />
                </div>
                <div className="field">
                  <label className="label" htmlFor="dir-b">Direction B (Exit Side)</label>
                  <input
                    id="dir-b"
                    className="input"
                    type="text"
                    placeholder="e.g. Westbound"
                    value={dirB}
                    onChange={e => setDirB(e.target.value)}
                    disabled={isDrawing || saved}
                  />
                </div>
              </>
            )}

            {drawMode === 'polygon' && (
              <div style={{ padding: '0.65rem 0.8rem', background: 'var(--bg-raised)', border: '1px solid var(--border)', borderRadius: 'var(--radius)', fontSize: '0.75rem', color: 'var(--text-secondary)', display: 'flex', gap: '0.4rem' }}>
                <HelpCircle size={14} style={{ flexShrink: 0, marginTop: 1, color: 'var(--data)' }} />
                <span>Closed polygon zones automatically log entrance and exit movements. Label them <strong>North, South, East, West</strong> for automatic straight/turn direction metrics in reports.</span>
              </div>
            )}
          </div>
        </div>

        {/* Active sources list */}
        <div className="card">
          <div className="card-header">
            <span className="card-title">Configured Shapes ({paths.length})</span>
          </div>
          <div style={{ padding: '0.75rem 1rem', display: 'flex', flexDirection: 'column', gap: '0.5rem', minHeight: 60 }}>
            {paths.length === 0 ? (
              <p style={{ fontSize: '0.8rem', color: 'var(--text-dim)', textAlign: 'center', padding: '1rem 0' }}>
                No gates or zones defined.
              </p>
            ) : (
              paths.map((p, idx) => (
                <div key={p.id} className="gate-pill">
                  <div style={{ minWidth: 0 }}>
                    <div className="gate-pill-label truncate" style={{ fontWeight: 600 }}>
                      {idx + 1}. {p.label} <span style={{ fontSize: '0.68rem', color: 'var(--text-dim)', fontWeight: 400 }}>({p.is_polygon ? 'Zone' : 'Gate'})</span>
                    </div>
                    {p.is_polygon ? (
                      <div className="gate-pill-dirs" style={{ color: 'var(--data)' }}>
                        Closed Polygon Shape
                      </div>
                    ) : (
                      <div className="gate-pill-dirs">
                        <span style={{ color: 'var(--data)' }}>{p.dir_a}</span>
                        <ArrowRight size={10} />
                        <span style={{ color: 'var(--text-secondary)' }}>{p.dir_b}</span>
                      </div>
                    )}
                  </div>
                  {!saved && (
                    <button
                      className="btn btn-icon btn-danger"
                      onClick={() => deletePath(p.id)}
                      title="Remove source"
                      style={{ flexShrink: 0 }}
                    >
                      <Trash2 size={13} />
                    </button>
                  )}
                </div>
              ))
            )}
          </div>

          <div style={{ padding: '0 1rem 1rem' }}>
            <button
              id="save-gates-btn"
              className="btn btn-primary btn-full"
              onClick={savePaths}
              disabled={paths.length === 0 || saved}
              style={{ fontSize: '0.78rem' }}
            >
              <Save size={14} />
              {saved ? 'Configurations Saved' : 'Save Configurations'}
            </button>
          </div>
        </div>

      </div>
    </div>
  );
}
