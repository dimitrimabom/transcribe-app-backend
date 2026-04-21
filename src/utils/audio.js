import ffmpeg from "fluent-ffmpeg";
import path from "path";
import os from "os";
import fs from "fs";
import crypto from "crypto";

const TEMP_DIR = path.join(os.tmpdir(), "whisper_uploads");
if (!fs.existsSync(TEMP_DIR)) fs.mkdirSync(TEMP_DIR, { recursive: true });

const MAX_MB = parseInt(process.env.MAX_FILE_SIZE_MB ?? "200", 10);
const ALLOWED_EXTS = new Set([".mp3", ".wav", ".m4a", ".ogg", ".webm", ".flac", ".mp4"]);
const SAMPLE_RATE = 16000;

// ── Validation ────────────────────────────────────────────────────────────────

export function validateAudioFile(originalName, sizeBytes) {
  const ext = path.extname(originalName).toLowerCase();
  if (!ALLOWED_EXTS.has(ext)) {
    throw Object.assign(
      new Error(`Unsupported file type: ${ext}. Allowed: ${[...ALLOWED_EXTS].join(", ")}`),
      { status: 400 }
    );
  }
  if (sizeBytes > MAX_MB * 1024 * 1024) {
    throw Object.assign(
      new Error(`File too large (${(sizeBytes / 1e6).toFixed(1)} MB). Max: ${MAX_MB} MB`),
      { status: 400 }
    );
  }
}

// ── Temp file helpers ─────────────────────────────────────────────────────────

export function tempPath(ext = ".wav") {
  return path.join(TEMP_DIR, `${crypto.randomBytes(16).toString("hex")}${ext}`);
}

export function cleanupFiles(...files) {
  for (const f of files) {
    if (f && fs.existsSync(f)) {
      try { fs.unlinkSync(f); } catch { /* best-effort */ }
    }
  }
}

// ── Core: decode any audio → Float32Array at 16 kHz mono ─────────────────────
//
// Strategy: use ffmpeg to write a raw f32le PCM file to disk, then read it
// back as a Buffer and wrap it in a Float32Array. Avoids any stream/pipe
// complexity that behaves differently on Windows.

/**
 * Decode an audio file to a 16 kHz mono Float32Array.
 * @param {string} inputPath
 * @returns {Promise<Float32Array>}
 */
export function decodeAudioToFloat32(inputPath) {
  const outPath = tempPath(".pcm");

  return new Promise((resolve, reject) => {
    ffmpeg(inputPath)
      .audioFrequency(SAMPLE_RATE)
      .audioChannels(1)
      .audioCodec("pcm_f32le")
      .format("f32le")
      .on("error", (err) => {
        cleanupFiles(outPath);
        reject(new Error(`ffmpeg error: ${err.message}`));
      })
      .on("end", () => {
        try {
          const buf = fs.readFileSync(outPath);
          cleanupFiles(outPath);

          if (buf.byteLength === 0) {
            return reject(new Error("ffmpeg produced 0 bytes — input file may be silent or corrupted"));
          }

          // Copy into a fresh ArrayBuffer so the Float32Array owns its memory
          const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
          const float32 = new Float32Array(ab);

          console.log(`[audio] ${float32.length} samples @ ${SAMPLE_RATE} Hz = ${(float32.length / SAMPLE_RATE).toFixed(2)}s`);
          resolve(float32);
        } catch (err) {
          reject(err);
        }
      })
      .save(outPath);
  });
}

// ── Duration ──────────────────────────────────────────────────────────────────

export function getAudioDuration(filePath) {
  return new Promise((resolve) => {
    ffmpeg.ffprobe(filePath, (err, meta) => {
      if (err) return resolve(0);
      resolve(Math.round((meta?.format?.duration ?? 0) * 100) / 100);
    });
  });
}
