import { motion } from 'framer-motion';
import { useState, useEffect } from 'react';
import { T } from '../theme';
import { fetchGridManifest } from '../lib/demoApi';

interface Profile {
  id: string; label: string; color: string;
  corruption: string | null; unseen: boolean;
}

const CORRUPTION_ICON: Record<string, string> = {
  noise: '≋', blur: '◌', brightness: '☀', compression: '⊞',
};

export default function ClientCard({ profile, isActive, images }: { profile: Profile; isActive: boolean; images: string[] }) {
  const c = profile.color;

  return (
    <motion.div
      animate={{
        borderColor: isActive ? c : T.border,
        boxShadow: isActive ? `0 0 18px ${c}40` : 'none',
      }}
      transition={{ duration: 0.25 }}
      style={{
        display: 'flex', flexDirection: 'column', alignItems: 'center',
        gap: 6, padding: '10px 6px', borderRadius: 10,
        border: `1px solid ${isActive ? c : T.border}`,
        background: isActive ? `${c}0f` : 'rgba(13,21,48,0.7)',
        minHeight: 120, cursor: 'default', position: 'relative'
      }}
    >
      {/* Mini Image Grid */}
      <div style={{
          display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 2,
          width: 56, height: 56, borderRadius: 6, overflow: 'hidden',
          border: `1px solid ${T.border}`
      }}>
          {images.length > 0 ? images.slice(0, 9).map(img => (
              <img key={img} src={`http://localhost:8000/api/demo/grids/image/${img}`} style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
          )) : (
              <div style={{ gridColumn: 'span 3', display: 'flex', alignItems: 'center', justifyContent: 'center', height: '100%', background: T.bgBase, fontSize: 8, color: T.textFaint }}>...</div>
          )}
      </div>

      <div style={{ textAlign: 'center', width: '100%' }}>
        <div style={{ fontFamily: T.mono, fontSize: 10, fontWeight: 700, color: c, letterSpacing: '0.05em' }}>
          Client {profile.id}
        </div>
        <div style={{ fontFamily: T.mono, fontSize: 8, color: T.textMuted, lineHeight: 1.3 }}>
          {profile.label}
        </div>
        {profile.corruption && (
          <div style={{ fontFamily: T.mono, fontSize: 8, color: '#ff8c42', marginTop: 2 }}>
            {CORRUPTION_ICON[profile.corruption] ?? '!'} {profile.corruption}
          </div>
        )}
        {profile.unseen && (
          <div style={{ fontFamily: T.mono, fontSize: 8, fontWeight: 700, color: c, letterSpacing: '0.1em', marginTop: 2 }}>
            OOD
          </div>
        )}
      </div>
      {isActive && (
        <motion.div
          animate={{ opacity: [1, 0.25, 1], scale: [1, 1.4, 1] }}
          transition={{ repeat: Infinity, duration: 1.2 }}
          style={{ position: 'absolute', top: 6, right: 6, width: 6, height: 6, borderRadius: '50%', background: c }}
        />
      )}
    </motion.div>
  );
}
