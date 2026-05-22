import { useEffect, useState } from 'react';
import { useDemoStore } from '../store/useDemoStore';
import { fetchAssetsManifest, thumbnailUrl } from '../lib/demoApi';
import { T, clientColor } from '../theme';
import { motion } from 'framer-motion';

const CLIENT_LABELS: Record<string, string> = {
  A: 'Domestic Animals', B: 'Large Vehicles', C: 'Wildlife', D: 'Transport', E: 'OOD / Mixed',
};
const CLIENT_DESC: Record<string, string> = {
  A: 'Cats & Dogs', B: 'Trucks & Ships', C: 'Birds & Frogs', D: 'Automobiles & Planes', E: 'All classes + corrupted',
};

export default function ClientEcosystem() {
  const { activeClient, selectedClientId, setSelectedClient, setGallery, ecosystem } = useDemoStore();
  const [manifest, setManifest] = useState<Record<string, { thumbnails: string[] }>>({});

  useEffect(() => {
    fetchAssetsManifest().then(m => setManifest(m as any)).catch(() => {});
  }, []);

  return (
    <div style={{ borderRadius: 12, padding: 12, background: T.bgCard, border: `1px solid ${T.border}` }}>
      <div style={{ fontFamily: T.mono, fontSize: T.sz.xxs, color: T.textFaint, letterSpacing: '0.12em', marginBottom: 10 }}>
        CLIENT ECOSYSTEM — 5 HETEROGENEOUS NON-IID PARTITIONS
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, 1fr)', gap: 8 }}>
        {['A', 'B', 'C', 'D', 'E'].map(cid => {
          const isActive = activeClient === cid;
          const isSelected = selectedClientId === cid;
          const c = clientColor(cid);
          const thumbs: string[] = manifest[cid]?.thumbnails?.slice(0, 9) ?? [];
          const clientInfo = ecosystem[cid];

          return (
            <motion.div
              key={cid}
              animate={{ borderColor: isActive ? c : (isSelected ? `${c}80` : T.border), boxShadow: isActive ? `0 0 14px ${c}40` : 'none' }}
              transition={{ duration: 0.2 }}
              style={{
                borderRadius: 8, border: `1px solid ${T.border}`,
                background: isActive ? `${c}0d` : 'rgba(13,21,48,0.6)',
                padding: '8px 6px', cursor: 'pointer',
                display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 5,
                position: 'relative',
              }}
            >
              {/* 3×3 image grid */}
              <div style={{
                display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 1,
                width: 54, height: 54, borderRadius: 5, overflow: 'hidden',
                border: `1px solid ${T.border}`, flexShrink: 0,
              }}>
                {thumbs.length > 0
                  ? thumbs.map(t => (
                      <img key={t} src={thumbnailUrl(t)} alt="" style={{ width: '100%', height: '100%', objectFit: 'cover', imageRendering: 'pixelated' }} />
                    ))
                  : <div style={{ gridColumn: 'span 3', background: T.bgBase, display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: 8, color: T.textFaint }}>…</div>
                }
              </div>

              {/* Label */}
              <div style={{ textAlign: 'center' }}>
                <div style={{ fontFamily: T.mono, fontSize: 9, fontWeight: 700, color: c }}>Client {cid}</div>
                <div style={{ fontFamily: T.mono, fontSize: 7, color: T.textMuted, lineHeight: 1.3 }}>{CLIENT_DESC[cid]}</div>
                {clientInfo?.is_ood && (
                  <div style={{ fontFamily: T.mono, fontSize: 7, color: c, fontWeight: 700, letterSpacing: '0.1em' }}>OOD</div>
                )}
                {clientInfo?.train_count && (
                  <div style={{ fontFamily: T.mono, fontSize: 7, color: T.textFaint }}>{clientInfo.train_count.toLocaleString()} samples</div>
                )}
              </div>

              {/* Active pulse */}
              {isActive && (
                <motion.div
                  animate={{ opacity: [1, 0.3, 1], scale: [1, 1.5, 1] }}
                  transition={{ repeat: Infinity, duration: 1.2 }}
                  style={{ position: 'absolute', top: 5, right: 5, width: 6, height: 6, borderRadius: '50%', background: c }}
                />
              )}
            </motion.div>
          );
        })}
      </div>
    </div>
  );
}
