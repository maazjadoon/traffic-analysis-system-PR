/** Suspense fallback — monochrome skeleton that matches the card layout */
import React from 'react';

function SkeletonBlock({ h = 24, w = '100%', mb = 0 }) {
  return (
    <div
      className="skeleton"
      style={{ height: h, width: w, marginBottom: mb, borderRadius: 'var(--radius)' }}
    />
  );
}

export default function SkeletonLoader() {
  return (
    <div className="slide-in" style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      {/* Fake card 1 */}
      <div className="card" style={{ padding: '1.5rem', display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        <SkeletonBlock h={14} w="30%" />
        <SkeletonBlock h={48} />
        <SkeletonBlock h={14} w="50%" />
      </div>
      {/* Fake card 2 */}
      <div className="card" style={{ padding: '1.5rem', display: 'flex', flexDirection: 'column', gap: '1rem' }}>
        <SkeletonBlock h={14} w="25%" />
        <SkeletonBlock h={200} />
      </div>
    </div>
  );
}
