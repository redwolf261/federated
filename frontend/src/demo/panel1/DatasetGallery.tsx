import { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { useDemoStore } from '../store/useDemoStore';
import { fetchClientGallery, fetchRandomSample, imageUrl } from '../lib/demoApi';
import { T, clientColor } from '../theme';

const CLIENT_IDS = ['A', 'B', 'C', 'D', 'E'];
const CLIENT_SHORT: Record<string, string> = {
  A: 'Animals', B: 'Vehicles', C: 'Wildlife', D: 'Transport', E: 'OOD',
};

export default function DatasetGallery() {
  const {
    selectedClientId, gallery, selectedImageId, ecosystem,
    corruptionType, corruptionSeverity,
    setSelectedClient, setGallery, setSelectedImageId,
  } = useDemoStore();

  const [loadingRandom, setLoadingRandom] = useState(false);

  const onSelectClient = async (cid: string) => {
    setSelectedClient(cid);
    const g = await fetchClientGallery(cid, 20).catch(() => []);
    setGallery(g);
  };

  const onRandom = async () => {
    setLoadingRandom(true);
    try {
      const r = await fetchRandomSample(selectedClientId);
      setSelectedImageId(r.image_id);
    } finally {
      setLoadingRandom(false);
    }
  };

  const clientInfo = ecosystem[selectedClientId];
  const cc = clientColor(selectedClientId);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      {/* ── Client tab strip ── */}
      <div style={{ display: 'flex', gap: 4 }}>
        {CLIENT_IDS.map(cid => {
          const active = cid === selectedClientId;
          const c = clientColor(cid);
          return (
            <button
              key={cid}
              onClick={() => onSelectClient(cid)}
              style={{
                flex: 1, padding: '5px 2px', borderRadius: 6, cursor: 'pointer',
                fontFamily: T.mono, fontSize: 9, fontWeight: active ? 700 : 400,
                background: active ? `${c}18` : T.bgCard,
                color: active ? c : T.textMuted,
                border: `1px solid ${active ? c : T.border}`,
                outline: 'none', transition: 'all 0.15s',
              }}
            >
              {cid}<br />
              <span style={{ fontSize: 7, fontWeight: 400 }}>{CLIENT_SHORT[cid]}</span>
            </button>
          );
        })}
      </div>

      {/* ── Client description ── */}
      {clientInfo && (
        <div style={{
          display: 'flex', alignItems: 'center', gap: 8, padding: '5px 10px',
          background: `${cc}0d`, borderRadius: 6, border: `1px solid ${cc}30`,
        }}>
          <span style={{ fontFamily: T.mono, fontSize: 10, color: cc, fontWeight: 700 }}>
            Client {selectedClientId}
          </span>
          <span style={{ fontFamily: T.mono, fontSize: 9, color: T.textMuted }}>
            {clientInfo.description}
          </span>
          <span style={{ marginLeft: 'auto', fontFamily: T.mono, fontSize: 8, color: T.textFaint }}>
            {clientInfo.train_count?.toLocaleString()} train samples
          </span>
        </div>
      )}

      {/* ── Image grid ── */}
      <div>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
          <span style={{ fontFamily: T.mono, fontSize: 9, color: T.textFaint, letterSpacing: '0.1em' }}>
            DATASET GALLERY — {gallery.length} samples
          </span>
          <button
            onClick={onRandom}
            disabled={loadingRandom}
            style={{
              fontFamily: T.mono, fontSize: 9, cursor: 'pointer',
              padding: '3px 8px', borderRadius: 5, outline: 'none',
              background: `${cc}18`, color: cc, border: `1px solid ${cc}40`,
              opacity: loadingRandom ? 0.5 : 1,
            }}
          >
            {loadingRandom ? '…' : '⟳ Random'}
          </button>
        </div>

        {gallery.length === 0 ? (
          <div style={{
            height: 120, borderRadius: 8, border: `1px dashed ${T.border}`,
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            fontFamily: T.mono, fontSize: 10, color: T.textFaint,
          }}>
            Loading gallery…
          </div>
        ) : (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, 1fr)', gap: 5 }}>
            {gallery.map(item => {
              const active = item.image_id === selectedImageId;
              return (
                <motion.div
                  key={item.image_id}
                  whileHover={{ scale: 1.05 }}
                  whileTap={{ scale: 0.95 }}
                  onClick={() => setSelectedImageId(item.image_id)}
                  style={{
                    aspectRatio: '1', borderRadius: 6, overflow: 'hidden',
                    border: `1px solid ${active ? cc : T.border}`,
                    cursor: 'pointer', position: 'relative',
                    boxShadow: active ? `0 0 8px ${cc}50` : 'none',
                    transition: 'border-color 0.15s, box-shadow 0.15s',
                  }}
                >
                  <img
                    src={imageUrl(item.image_id, corruptionType, corruptionSeverity, 64)}
                    alt={item.label}
                    style={{ width: '100%', height: '100%', objectFit: 'cover', imageRendering: 'pixelated' }}
                    loading="lazy"
                  />
                  <div style={{
                    position: 'absolute', bottom: 0, left: 0, right: 0,
                    background: 'rgba(0,0,0,0.75)', fontFamily: T.mono,
                    fontSize: 7, color: '#fff', textAlign: 'center', padding: '2px 0',
                    letterSpacing: '0.04em',
                  }}>
                    {item.label}
                  </div>
                  {active && (
                    <div style={{
                      position: 'absolute', top: 2, right: 2, width: 6, height: 6,
                      borderRadius: '50%', background: cc,
                    }} />
                  )}
                </motion.div>
              );
            })}
          </div>
        )}
      </div>

      {/* ── Selected image preview ── */}
      {selectedImageId !== null && (
        <motion.div
          initial={{ opacity: 0, y: 6 }}
          animate={{ opacity: 1, y: 0 }}
          style={{
            borderRadius: 10, overflow: 'hidden',
            border: `1px solid ${cc}50`, background: T.bgCard,
            display: 'flex', gap: 12, alignItems: 'center', padding: 10,
          }}
        >
          <img
            src={imageUrl(selectedImageId, corruptionType, corruptionSeverity, 128)}
            alt="selected"
            style={{ width: 80, height: 80, borderRadius: 6, objectFit: 'cover', imageRendering: 'pixelated', flexShrink: 0 }}
          />
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            <div style={{ fontFamily: T.mono, fontSize: 10, color: cc, fontWeight: 700 }}>
              Image ID #{selectedImageId}
            </div>
            <div style={{ fontFamily: T.mono, fontSize: 9, color: T.textMuted }}>
              Client {selectedClientId} · {clientInfo?.description ?? ''}
            </div>
            {corruptionType !== 'none' && (
              <div style={{ fontFamily: T.mono, fontSize: 9, color: '#ff8c42' }}>
                ⚠ {corruptionType} · {Math.round(corruptionSeverity * 100)}% severity
              </div>
            )}
          </div>
        </motion.div>
      )}
    </div>
  );
}
