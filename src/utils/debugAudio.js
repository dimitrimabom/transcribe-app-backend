/**
 * Quick diagnostic script — run with:
 *   node src/utils/debugAudio.js <path-to-audio-file>
 */
import { decodeAudioToFloat32 } from "./audio.js";
import path from "path";

const filePath = process.argv[2];
if (!filePath) {
  console.error("Usage: node src/utils/debugAudio.js <audio-file>");
  process.exit(1);
}

console.log("Testing file:", path.resolve(filePath));

try {
  const samples = await decodeAudioToFloat32(path.resolve(filePath));
  console.log("✅ samples length     :", samples.length);
  console.log("✅ duration (s)       :", (samples.length / 16000).toFixed(2));

  // Check if it's all zeros (silent)
  let nonZero = 0;
  let maxVal = 0;
  for (let i = 0; i < samples.length; i++) {
    if (samples[i] !== 0) nonZero++;
    if (Math.abs(samples[i]) > maxVal) maxVal = Math.abs(samples[i]);
  }
  console.log("✅ non-zero samples   :", nonZero, "/", samples.length);
  console.log("✅ max amplitude      :", maxVal.toFixed(6));
  console.log("✅ first 10 samples   :", Array.from(samples.slice(0, 10)).map(v => v.toFixed(4)));

  if (nonZero === 0) {
    console.error("❌ ALL SAMPLES ARE ZERO — ffmpeg produced silence");
  } else if (maxVal < 0.001) {
    console.warn("⚠️  Very low amplitude — audio may be near-silent");
  } else {
    console.log("✅ Audio data looks good — signal present");
  }
} catch (err) {
  console.error("❌ Error:", err.message);
}
