import React, { useState, useEffect, useRef } from 'react';
import { Stage, Layer, Image as KonvaImage, Line, Circle, Text } from 'react-konva';
import { trafficApi } from '../../services/api';
import { Plus, Trash2, Save, MoveRight, HelpCircle } from 'lucide-react';

const PathDrawer = ({ videoId, onPathsSaved }) => {
  const [imageElement, setImageElement] = useState(null);
  const [paths, setPaths] = useState([]);
  const [currentPoints, setCurrentPoints] = useState([]);
  const [activeLabel, setActiveLabel] = useState('');
  const [dirA, setDirA] = useState('Eastbound');
  const [dirB, setDirB] = useState('Westbound');
  const [isDrawing, setIsDrawing] = useState(false);
  const [stageDimensions, setStageDimensions] = useState({ width: 854, height: 480 });
  const [errorMsg, setErrorMsg] = useState('');
  const [successMsg, setSuccessMsg] = useState('');
  
  const stageRef = useRef(null);

  // Load first frame image
  useEffect(() => {
    if (!videoId) return;
    const img = new window.Image();
    img.src = trafficApi.getFrameUrl(videoId);
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      setImageElement(img);
      // Automatically fit stage dimensions to frame if possible
      const width = img.naturalWidth > 1280 ? 960 : 854;
      const height = (width / img.naturalWidth) * img.naturalHeight;
      setStageDimensions({ width, height });
    };
  }, [videoId]);

  // Handle stage mouse clicks to place points
  const handleStageClick = (e) => {
    if (!isDrawing) return;
    const stage = e.target.getStage();
    const point = stage.getPointerPosition();
    setCurrentPoints([...currentPoints, point]);
  };

  const startNewPath = () => {
    if (!activeLabel.trim()) {
      setErrorMsg('Please specify a Gate label (e.g., Main Highway Gate A) before starting.');
      return;
    }
    setErrorMsg('');
    setIsDrawing(true);
    setCurrentPoints([]);
  };

  const finishCurrentPath = () => {
    if (currentPoints.length < 2) {
      setErrorMsg('A polyline path must contain at least 2 control nodes.');
      return;
    }
    
    const newPath = {
      id: Math.random().toString(36).substr(2, 9),
      label: activeLabel,
      coordinates: currentPoints,
      dir_a: dirA || 'A to B',
      dir_b: dirB || 'B to A'
    };

    setPaths([...paths, newPath]);
    setCurrentPoints([]);
    setIsDrawing(false);
    setActiveLabel('');
    setDirA('Eastbound');
    setDirB('Westbound');
    setErrorMsg('');
  };

  const deletePath = (id) => {
    setPaths(paths.filter(p => p.id !== id));
  };

  const savePaths = async () => {
    if (paths.length === 0) {
      setErrorMsg('Please draw at least one gate path before saving.');
      return;
    }
    try {
      setErrorMsg('');
      setSuccessMsg('Saving...');
      await trafficApi.saveDrawnPaths(videoId, paths, stageDimensions);
      setSuccessMsg('Gate paths saved successfully!');
      setTimeout(() => setSuccessMsg(''), 3000);
      if (onPathsSaved) onPathsSaved();
    } catch (err) {
      setErrorMsg(err.message || 'Failed to save gate paths.');
      setSuccessMsg('');
    }
  };

  return (
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 320px', gap: '2rem', marginTop: '1.5rem' }}>
      
      {/* Interactive Konva Stage Canvas */}
      <div className="glass-card" style={{ padding: '1.25rem', overflow: 'hidden' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' }}>
          <h3 style={{ fontSize: '1.2rem', color: '#fff' }}>Interactive Analysis Zone Drawer</h3>
          <div style={{ display: 'flex', gap: '0.5rem' }}>
            {isDrawing ? (
              <button className="btn-primary" onClick={finishCurrentPath} style={{ padding: '0.4rem 0.9rem', fontSize: '0.85rem' }}>
                Finish Polyline ({currentPoints.length} pts)
              </button>
            ) : (
              <button className="btn-secondary" onClick={startNewPath} style={{ padding: '0.4rem 0.9rem', fontSize: '0.85rem', background: 'rgba(59, 130, 246, 0.15)' }}>
                <Plus size={16} /> Draw Gate Path
              </button>
            )}
          </div>
        </div>

        {errorMsg && <p style={{ color: 'var(--color-red)', background: 'var(--color-red-glow)', padding: '0.5rem 1rem', borderRadius: 'var(--radius-sm)', fontSize: '0.85rem', marginBottom: '1rem' }}>{errorMsg}</p>}
        {successMsg && <p style={{ color: 'var(--color-green)', background: 'var(--color-green-glow)', padding: '0.5rem 1rem', borderRadius: 'var(--radius-sm)', fontSize: '0.85rem', marginBottom: '1rem' }}>{successMsg}</p>}

        <div style={{ background: '#000', borderRadius: 'var(--radius-md)', overflow: 'hidden', border: '1px solid var(--border-color)', display: 'inline-block' }}>
          <Stage
            width={stageDimensions.width}
            height={stageDimensions.height}
            onClick={handleStageClick}
            ref={stageRef}
            style={{ cursor: isDrawing ? 'crosshair' : 'default' }}
          >
            <Layer>
              {/* Background Frame Image */}
              {imageElement && (
                <KonvaImage
                  image={imageElement}
                  width={stageDimensions.width}
                  height={stageDimensions.height}
                />
              )}

              {/* Draw Finished Paths */}
              {paths.map((p, idx) => {
                const flatPoints = p.coordinates.reduce((acc, pt) => [...acc, pt.x, pt.y], []);
                const midIdx = Math.floor(p.coordinates.length / 2);
                const midPt = p.coordinates[midIdx];

                return (
                  <React.Fragment key={p.id}>
                    <Line
                      points={flatPoints}
                      stroke="#8B5CF6"
                      strokeWidth={3}
                      lineCap="round"
                      lineJoin="round"
                    />
                    {/* Render circle nodes */}
                    {p.coordinates.map((pt, pIdx) => (
                      <Circle
                        key={pIdx}
                        x={pt.x}
                        y={pt.y}
                        radius={5}
                        fill="#A78BFA"
                        stroke="#fff"
                        strokeWidth={1}
                      />
                    ))}
                    {/* Direction label indicator */}
                    <Text
                      x={midPt.x - 40}
                      y={midPt.y - 25}
                      text={`${idx + 1}. ${p.label}`}
                      fontSize={13}
                      fontStyle="bold"
                      fill="#fff"
                      align="center"
                    />
                  </React.Fragment>
                );
              })}

              {/* Draw Current Path in Creation */}
              {isDrawing && currentPoints.length > 0 && (
                <>
                  <Line
                    points={currentPoints.reduce((acc, pt) => [...acc, pt.x, pt.y], [])}
                    stroke="#06B6D4"
                    strokeWidth={3}
                    lineCap="round"
                    lineJoin="round"
                  />
                  {currentPoints.map((pt, pIdx) => (
                    <Circle
                      key={pIdx}
                      x={pt.x}
                      y={pt.y}
                      radius={6}
                      fill="#22D3EE"
                      stroke="#fff"
                      strokeWidth={1.5}
                    />
                  ))}
                </>
              )}
            </Layer>
          </Stage>
        </div>
        
        <div style={{ marginTop: '1rem', display: 'flex', alignItems: 'center', gap: '0.5rem', color: 'var(--text-secondary)', fontSize: '0.85rem' }}>
          <HelpCircle size={15} />
          <span>Click sequentially on the canvas to place nodes across the highway road lanes, and press "Finish Polyline" to complete a gate.</span>
        </div>
      </div>

      {/* Control panel & metadata form */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
        <div className="glass-card" style={{ padding: '1.5rem' }}>
          <h4 style={{ fontSize: '1.1rem', color: '#fff', marginBottom: '1rem', fontFamily: 'var(--font-heading)' }}>Gate Configuration</h4>
          
          <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
              <label style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>Gate Label</label>
              <input
                type="text"
                placeholder="e.g., Gate 1 - Left Carriage"
                className="form-input"
                value={activeLabel}
                onChange={(e) => setActiveLabel(e.target.value)}
                disabled={isDrawing}
              />
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
              <label style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>Direction A Label</label>
              <input
                type="text"
                placeholder="e.g., Northbound / Lahore"
                className="form-input"
                value={dirA}
                onChange={(e) => setDirA(e.target.value)}
                disabled={isDrawing}
              />
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
              <label style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>Direction B Label</label>
              <input
                type="text"
                placeholder="e.g., Southbound / Karachi"
                className="form-input"
                value={dirB}
                onChange={(e) => setDirB(e.target.value)}
                disabled={isDrawing}
              />
            </div>
          </div>
        </div>

        {/* Drawn Paths list */}
        <div className="glass-card" style={{ padding: '1.5rem', flex: 1, display: 'flex', flexDirection: 'column' }}>
          <h4 style={{ fontSize: '1.1rem', color: '#fff', marginBottom: '1rem', fontFamily: 'var(--font-heading)' }}>Active Gates ({paths.length})</h4>
          
          <div style={{ overflowY: 'auto', flex: 1, display: 'flex', flexDirection: 'column', gap: '0.75rem', maxHeight: '200px' }}>
            {paths.length === 0 ? (
              <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', textAlign: 'center', marginTop: '2rem' }}>No gates drawn yet.</p>
            ) : (
              paths.map((p, idx) => (
                <div key={p.id} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', background: 'rgba(255, 255, 255, 0.03)', padding: '0.6rem 0.8rem', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)' }}>
                  <div>
                    <p style={{ fontSize: '0.85rem', fontWeight: 600, color: '#fff' }}>{idx + 1}. {p.label}</p>
                    <p style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', display: 'flex', alignItems: 'center', gap: '0.25rem' }}>
                      {p.dir_a} <MoveRight size={10} /> {p.dir_b}
                    </p>
                  </div>
                  <button onClick={() => deletePath(p.id)} style={{ background: 'transparent', border: 'none', color: 'var(--color-red)', cursor: 'pointer', opacity: 0.8 }} title="Delete Gate">
                    <Trash2 size={16} />
                  </button>
                </div>
              ))
            )}
          </div>

          <button className="btn-primary" onClick={savePaths} style={{ width: '100%', justifyContent: 'center', marginTop: '1.5rem' }}>
            <Save size={18} /> Commit Configuration
          </button>
        </div>
      </div>

    </div>
  );
};

export default PathDrawer;
