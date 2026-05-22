export type CorruptionType = 'none' | 'blur' | 'noise' | 'brightness' | 'compression';

export async function applyCorruption(
  imageUrl: string,
  type: CorruptionType,
  intensity: number
): Promise<string> {
  if (type === 'none' || intensity === 0) return imageUrl;

  return new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      const canvas = document.createElement('canvas');
      canvas.width = img.width;
      canvas.height = img.height;
      const ctx = canvas.getContext('2d')!;
      ctx.drawImage(img, 0, 0);

      if (type === 'noise') applyNoise(ctx, canvas.width, canvas.height, intensity);
      if (type === 'brightness') applyBrightness(ctx, canvas.width, canvas.height, intensity);
      if (type === 'blur') applyBlur(ctx, img, canvas.width, canvas.height, intensity);
      if (type === 'compression') applyCompression(ctx, img, intensity);

      resolve(
        canvas.toDataURL(
          'image/jpeg',
          type === 'compression' ? 0.1 + 0.5 * (1 - intensity) : 0.9
        )
      );
    };
    img.onerror = () => resolve(imageUrl);
    img.src = imageUrl;
  });
}

function applyNoise(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  intensity: number
): void {
  const imageData = ctx.getImageData(0, 0, w, h);
  const data = imageData.data;
  const amount = intensity * 80;
  for (let i = 0; i < data.length; i += 4) {
    const noise = (Math.random() - 0.5) * amount * 2;
    data[i] = Math.max(0, Math.min(255, data[i] + noise));
    data[i + 1] = Math.max(0, Math.min(255, data[i + 1] + noise));
    data[i + 2] = Math.max(0, Math.min(255, data[i + 2] + noise));
  }
  ctx.putImageData(imageData, 0, 0);
}

function applyBrightness(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  intensity: number
): void {
  const imageData = ctx.getImageData(0, 0, w, h);
  const data = imageData.data;
  const factor =
    intensity > 0.5 ? 1 + (intensity - 0.5) * 2.5 : 1 - (0.5 - intensity) * 1.5;
  for (let i = 0; i < data.length; i += 4) {
    data[i] = Math.max(0, Math.min(255, data[i] * factor));
    data[i + 1] = Math.max(0, Math.min(255, data[i + 1] * factor));
    data[i + 2] = Math.max(0, Math.min(255, data[i + 2] * factor));
  }
  ctx.putImageData(imageData, 0, 0);
}

function applyBlur(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  w: number,
  h: number,
  intensity: number
): void {
  ctx.clearRect(0, 0, w, h);
  ctx.filter = `blur(${Math.round(intensity * 8)}px)`;
  ctx.drawImage(img, 0, 0);
  ctx.filter = 'none';
}

function applyCompression(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  intensity: number
): void {
  const scale = 1 - intensity * 0.7;
  const small = document.createElement('canvas');
  small.width = Math.max(8, Math.round(img.width * scale));
  small.height = Math.max(8, Math.round(img.height * scale));
  const sCtx = small.getContext('2d')!;
  sCtx.drawImage(img, 0, 0, small.width, small.height);
  ctx.clearRect(0, 0, img.width, img.height);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(small, 0, 0, img.width, img.height);
}
