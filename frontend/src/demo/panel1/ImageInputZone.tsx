import { useCallback, useRef, useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { useDemoStore } from '../store/useDemoStore';
import { fetchSamples, extractCifarBatch } from '../lib/demoApi';
import type { SampleItem } from '../lib/demoApi';
import CorruptionControls from './CorruptionControls';
import { T, clientColor } from '../theme';

const FALLBACK: SampleItem[] = [
  { id: 'truck_clean',    label: 'truck',      client_affinity: 'B', corruption: null,         description: 'Clean truck' },
  { id: 'cat_clean',      label: 'cat',        client_affinity: 'A', corruption: null,         description: 'Clean cat' },
  { id: 'bird_clean',     label: 'bird',       client_affinity: 'E', corruption: null,         description: 'Bird (OOD)' },
  { id: 'truck_noisy',    label: 'truck',      client_affinity: 'C', corruption: 'noise',      description: 'Noisy truck' },
  { id: 'car_bright',     label: 'automobile', client_affinity: 'D', corruption: 'brightness', description: 'Bright car' },
];

export default function ImageInputZone() {
  const { imagePreviewUrl, selectedSampleId, setImage, setCorruption } = useDemoStore();
  const [isDragging, setIsDragging] = useState(false);
  const [samples, setSamples] = useState<SampleItem[]>(FALLBACK);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    fetchSamples().then(s => { if (s.length > 0) setSamples(s.slice(0, 5)); }).catch(() => {});
  }, []);

  const loadFile = useCallback(async (file: File) => {
    setErrorMsg(null);
    if (file.name.includes('data_batch') || file.name.includes('test_batch')) {
      try {
        const { image_b64 } = await extractCifarBatch(file);
        setImage(image_b64, image_b64, file);
      } catch (e: any) {
        setErrorMsg(e.message);
      }
      return;
    }

    const reader = new FileReader();
    reader.onload = e => {
      const url = e.target?.result as string;
      setImage(url, url, file);
    };
    reader.readAsDataURL(file);
  }, [setImage]);

  const onDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault(); setIsDragging(false);
    const f = e.dataTransfer.files[0];
    if (f) loadFile(f);
  }, [loadFile]);

  const onSelectSample = useCallback((s: SampleItem) => {
    const url = `http://localhost:8000/api/demo/samples/image/${s.label}_clean.png`;
    setImage(url, url);
    setCorruption(s.corruption ? s.corruption as any : 'none', s.corruption ? 0.6 : 0);
  }, [setImage, setCorruption]);

  const affinityColor = (s: SampleItem) => clientColor(s.client_affinity);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>

      {/* ── Drop zone ── */}
      <motion.div
        animate={{ borderColor: isDragging ? T.flex : T.border }}
        onClick={() => fileRef.current?.click()}
        onDragOver={e => { e.preventDefault(); setIsDragging(true); }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={onDrop}
        style={{
          position: 'relative', cursor: 'pointer',
          minHeight: 120, borderRadius: 12,
          border: `2px dashed ${isDragging ? T.flex : T.border}`,
          background: isDragging ? 'rgba(59,158,255,0.07)' : 'rgba(13,21,48,0.6)',
          display: 'flex', flexDirection: 'column',
          alignItems: 'center', justifyContent: 'center', gap: 6,
          transition: 'background 0.2s', overflow: 'hidden'
        }}
      >
        {imagePreviewUrl ? (
          <img
            src={imagePreviewUrl} alt="preview"
            style={{ maxHeight: 110, width: '100%', objectFit: 'contain' }}
          />
        ) : (
          <>
            <span style={{ fontSize: 24, opacity: 0.6 }}>📥</span>
            <p style={{ fontFamily: T.mono, fontSize: T.sz.xs, color: T.textMuted, margin: 0 }}>
              Drop image or CIFAR python batch
            </p>
            <p style={{ fontFamily: T.mono, fontSize: T.sz.xxs, color: T.textFaint, margin: 0 }}>
              Supports .png, .jpg, and cifar-10-batches-py
            </p>
          </>
        )}
        <input
          ref={fileRef} type="file"
          style={{ display: 'none' }}
          onChange={e => { const f = e.target.files?.[0]; if (f) loadFile(f); }}
        />
      </motion.div>

      {errorMsg && (
        <div style={{ fontFamily: T.mono, fontSize: T.sz.xxs, color: '#ef4444' }}>
          ⚠ {errorMsg}
        </div>
      )}

      {/* ── Sample picker ── */}
      <div>
        <div style={{ fontFamily: T.mono, fontSize: T.sz.xxs, color: T.textMuted, marginBottom: 8, letterSpacing: '0.1em' }}>
          DATASET SAMPLES
        </div>
        <div style={{
          display: 'grid', gridTemplateColumns: 'repeat(5, 1fr)', gap: 8,
        }}>
          {samples.map(s => {
            const active = selectedSampleId === s.id;
            const ac = affinityColor(s);
            const imgUrl = `http://localhost:8000/api/demo/samples/image/${s.label}_clean.png`;
            return (
              <motion.button
                key={s.id}
                whileHover={{ scale: 1.05 }}
                whileTap={{ scale: 0.95 }}
                title={`${s.description} · Client ${s.client_affinity}`}
                onClick={() => onSelectSample(s)}
                style={{
                  position: 'relative', aspectRatio: '1',
                  borderRadius: 8, border: `1px solid ${active ? ac : T.border}`,
                  padding: 0, overflow: 'hidden',
                  background: T.bgCard, cursor: 'pointer', outline: 'none',
                  boxShadow: active ? `0 0 8px ${ac}50` : 'none',
                  transition: 'border-color 0.2s, box-shadow 0.2s',
                }}
              >
                <img src={imgUrl} alt={s.label} style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
                <div style={{
                  position: 'absolute', bottom: 0, left: 0, right: 0,
                  background: 'rgba(0,0,0,0.7)',
                  textAlign: 'center', fontSize: 8, fontFamily: T.mono,
                  color: '#fff', letterSpacing: '0.05em', padding: '2px 0'
                }}>
                  {s.label}
                </div>
                {s.corruption && (
                  <span style={{
                    position: 'absolute', top: 2, right: 3,
                    fontSize: 10, color: '#ff8c42', textShadow: '0 0 2px black'
                  }}>⚠</span>
                )}
              </motion.button>
            );
          })}
        </div>
      </div>

      <CorruptionControls />
    </div>
  );
}
