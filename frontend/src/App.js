import React, { useState, useRef, useCallback } from 'react';
import axios from 'axios';
import './App.css';

// ── constants ────────────────────────────────────────────────────────────────
const EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral'];

const EMOTION_META = {
  angry:    { emoji: '😠', color: '#ef4444', bg: 'rgba(239,68,68,0.12)'   },
  disgust:  { emoji: '🤢', color: '#a855f7', bg: 'rgba(168,85,247,0.12)'  },
  fear:     { emoji: '😨', color: '#f97316', bg: 'rgba(249,115,22,0.12)'  },
  happy:    { emoji: '😊', color: '#22c55e', bg: 'rgba(34,197,94,0.12)'   },
  sad:      { emoji: '😢', color: '#3b82f6', bg: 'rgba(59,130,246,0.12)'  },
  surprise: { emoji: '😲', color: '#eab308', bg: 'rgba(234,179,8,0.12)'   },
  neutral:  { emoji: '😐', color: '#6b7280', bg: 'rgba(107,114,128,0.12)' },
};

// ── small helper components ──────────────────────────────────────────────────
function ConfidenceBar({ emotion, value, highlight }) {
  const meta = EMOTION_META[emotion];
  return (
    <div className="conf-row">
      <span className="conf-emoji">{meta.emoji}</span>
      <span className="conf-label">{emotion}</span>
      <div className="conf-track">
        <div
          className="conf-fill"
          style={{
            width: `${value}%`,
            background: meta.color,
            opacity: highlight ? 1 : 0.45,
            boxShadow: highlight ? `0 0 8px ${meta.color}88` : 'none',
          }}
        />
      </div>
      <span className="conf-pct" style={{ color: highlight ? meta.color : '#6b7280' }}>
        {value.toFixed(1)}%
      </span>
    </div>
  );
}

function FaceCard({ result, index }) {
  const { emotion, confidence, all_probs } = result;
  const meta = EMOTION_META[emotion];
  return (
    <div className="face-card" style={{ borderColor: meta.color + '44', background: meta.bg }}>
      <div className="face-card-header">
        <span className="face-card-emoji">{meta.emoji}</span>
        <div>
          <div className="face-card-emotion" style={{ color: meta.color }}>
            {emotion.charAt(0).toUpperCase() + emotion.slice(1)}
          </div>
          <div className="face-card-sub">Face {index + 1} · {confidence}% confidence</div>
        </div>
      </div>
      <div className="conf-bars">
        {EMOTIONS.map(e => (
          <ConfidenceBar
            key={e}
            emotion={e}
            value={all_probs[e]}
            highlight={e === emotion}
          />
        ))}
      </div>
    </div>
  );
}

// ── main app ─────────────────────────────────────────────────────────────────
export default function App() {
  const [mode, setMode]             = useState('upload');   // 'upload' | 'webcam'
  const [loading, setLoading]       = useState(false);
  const [error, setError]           = useState('');
  const [results, setResults]       = useState(null);
  const [preview, setPreview]       = useState(null);
  const [confThresh, setConfThresh] = useState(0.40);
  const [backendOk, setBackendOk]   = useState(null);   // null=unchecked, true/false

  const fileInputRef  = useRef();
  const videoRef      = useRef();
  const canvasRef     = useRef();
  const streamRef     = useRef(null);

  // ── health check ──────────────────────────────────────────
  const checkHealth = useCallback(async () => {
    try {
      await axios.get(`${process.env.REACT_APP_BACKEND_URL}/health`, { timeout: 3000 });
      setBackendOk(true);
    } catch {
      setBackendOk(false);
    }
  }, []);

  React.useEffect(() => { checkHealth(); }, [checkHealth]);

  // ── upload mode ───────────────────────────────────────────
  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    setResults(null);
    setError('');
    const url = URL.createObjectURL(file);
    setPreview(url);
    sendToBackend(file);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    const file = e.dataTransfer.files[0];
    if (!file || !file.type.startsWith('image/')) return;
    setResults(null); setError('');
    setPreview(URL.createObjectURL(file));
    sendToBackend(file);
  };

  const sendToBackend = async (file) => {
    setLoading(true);
    setError('');
    const formData = new FormData();
    formData.append('image', file);
    try {
     const res = await axios.post(`${process.env.REACT_APP_BACKEND_URL}/predict?conf=${confThresh}`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
        timeout: 30000,
      });
      setResults(res.data);
    } catch (err) {
      const msg = err.response?.data?.error || err.message || 'Unknown error';
      setError(msg);
    } finally {
      setLoading(false);
    }
  };

  // ── webcam mode ───────────────────────────────────────────
  const startWebcam = async () => {
    setError('');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      streamRef.current = stream;
      videoRef.current.srcObject = stream;
    } catch {
      setError('Could not access webcam. Please allow camera permission.');
    }
  };

  const stopWebcam = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(t => t.stop());
      streamRef.current = null;
    }
  };

  const captureSnapshot = () => {
    const video  = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;
    canvas.width  = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    canvas.toBlob(blob => {
      setPreview(URL.createObjectURL(blob));
      setResults(null);
      sendToBackend(blob);
    }, 'image/jpeg', 0.92);
  };

  // switch mode cleanup
  const switchMode = (m) => {
    stopWebcam();
    setMode(m);
    setResults(null);
    setPreview(null);
    setError('');
  };

  React.useEffect(() => () => stopWebcam(), []);

  // ── render ────────────────────────────────────────────────
  return (
    <div className="app">
      {/* ── header ── */}
      <header className="header">
        <div className="header-inner">
          <div className="logo">
            <span className="logo-icon">🎭</span>
            <div>
              <div className="logo-title">Emotion Detector</div>
              <div className="logo-sub">MobileNetV2 · FER2013 + CK+</div>
            </div>
          </div>
          <div className={`badge ${backendOk === true ? 'badge-ok' : backendOk === false ? 'badge-err' : 'badge-wait'}`}>
            {backendOk === true ? '● Backend connected' : backendOk === false ? '● Backend offline' : '● Connecting…'}
          </div>
        </div>
      </header>

      <main className="main">
        {/* ── left panel ── */}
        <section className="panel left-panel">

          {/* mode switcher */}
          <div className="mode-switcher">
            <button className={`mode-btn ${mode === 'upload' ? 'active' : ''}`}
                    onClick={() => switchMode('upload')}>
              📷 Image Upload
            </button>
            <button className={`mode-btn ${mode === 'webcam' ? 'active' : ''}`}
                    onClick={() => switchMode('webcam')}>
              🎥 Webcam
            </button>
          </div>

          {/* confidence slider */}
          <div className="slider-row">
            <label>Detection threshold <strong>{(confThresh * 100).toFixed(0)}%</strong></label>
            <input type="range" min="0.1" max="0.9" step="0.05"
                   value={confThresh}
                   onChange={e => setConfThresh(parseFloat(e.target.value))} />
          </div>

          {/* ── upload mode ── */}
          {mode === 'upload' && (
            <>
              <div
                className={`drop-zone ${loading ? 'loading' : ''}`}
                onClick={() => !loading && fileInputRef.current.click()}
                onDragOver={e => e.preventDefault()}
                onDrop={handleDrop}
              >
                {loading ? (
                  <div className="spinner-wrap">
                    <div className="spinner" />
                    <p>Analysing…</p>
                  </div>
                ) : preview ? (
                  <img src={preview} alt="preview" className="preview-img" />
                ) : (
                  <div className="drop-placeholder">
                    <span className="drop-icon">🖼️</span>
                    <p>Drop an image here or click to browse</p>
                    <p className="drop-hint">JPG / PNG / WEBP</p>
                  </div>
                )}
              </div>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                style={{ display: 'none' }}
                onChange={handleFileChange}
              />
              {preview && !loading && (
                <button className="btn-secondary"
                        onClick={() => { setPreview(null); setResults(null); fileInputRef.current.value = ''; }}>
                  Clear
                </button>
              )}
            </>
          )}

          {/* ── webcam mode ── */}
          {mode === 'webcam' && (
            <>
              <div className="webcam-wrap">
                <video ref={videoRef} autoPlay playsInline className="webcam-video" />
                <canvas ref={canvasRef} style={{ display: 'none' }} />
              </div>
              <div className="webcam-btns">
                {!streamRef.current
                  ? <button className="btn-primary" onClick={startWebcam}>▶ Start Camera</button>
                  : <>
                      <button className="btn-primary" onClick={captureSnapshot} disabled={loading}>
                        {loading ? '…' : '📸 Capture'}
                      </button>
                      <button className="btn-secondary" onClick={stopWebcam}>■ Stop</button>
                    </>
                }
              </div>
              {preview && (
                <div>
                  <p className="snap-label">Last snapshot:</p>
                  <img src={preview} alt="snapshot" className="snap-img" />
                </div>
              )}
            </>
          )}

          {/* error */}
          {error && <div className="error-box">⚠ {error}</div>}
        </section>

        {/* ── right panel ── */}
        <section className="panel right-panel">
          {!results && !loading && (
            <div className="empty-state">
              <span className="empty-icon">😶</span>
              <p>Upload an image or capture a webcam snapshot to detect emotions</p>
            </div>
          )}

          {loading && (
            <div className="empty-state">
              <div className="spinner large" />
              <p>Running inference…</p>
            </div>
          )}

          {results && !loading && (
            <>
              {/* annotated image */}
              {results.annotated_image && (
                <div className="annotated-wrap">
                  <p className="section-label">DETECTED FACES</p>
                  <img
                    src={results.annotated_image}
                    alt="annotated"
                    className="annotated-img"
                  />
                </div>
              )}

              {/* no face message */}
              {results.faces.length === 0 && (
                <div className="no-face-msg">
                  ⚠ No face detected. Try a clearer image or lower the threshold.
                </div>
              )}

              {/* per-face cards */}
              {results.faces.length > 0 && (
                <>
                  <p className="section-label">EMOTION BREAKDOWN</p>
                  {results.faces.map((r, i) => <FaceCard key={i} result={r} index={i} />)}
                </>
              )}
            </>
          )}
        </section>
      </main>

      <footer className="footer">
        MobileNetV2 + Channel Attention · OpenCV DNN face detector · 7 emotion classes
      </footer>
    </div>
  );
}
