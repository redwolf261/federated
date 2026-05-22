import { useDemoStore } from './store/useDemoStore';
import { T } from './theme';

export default function StoryBanner() {
  const { storyText, systemReady, mockMode } = useDemoStore();
  return (
    <div style={{
      padding: '7px 18px', flexShrink: 0,
      borderTop: `1px solid ${T.border}`, background: T.bgPanel,
      display: 'flex', alignItems: 'center', gap: 12,
    }}>
      <span style={{ fontSize: 12, flexShrink: 0 }}>📡</span>
      <span style={{ fontFamily: T.mono, fontSize: 9, color: T.textMuted, lineHeight: 1.4, flex: 1 }}>
        {storyText}
      </span>
      {!systemReady && (
        <span style={{ fontFamily: T.mono, fontSize: 9, color: '#fbbf24', flexShrink: 0 }}>
          ◌ Initialising ecosystem…
        </span>
      )}
      {systemReady && mockMode && (
        <span style={{ fontFamily: T.mono, fontSize: 9, color: '#94a3b8', flexShrink: 0 }}>
          Mock inference — add checkpoints to checkpoints/
        </span>
      )}
    </div>
  );
}
