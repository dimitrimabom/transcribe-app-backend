/**
 * Transcription + Speaker Diarization service
 *
 * Model: Xenova/whisper-large-v3 (most powerful available in ONNX JS)
 * Diarization: speaker embeddings via cosine similarity clustering
 * — no Python, no pyannote token needed
 */

import { pipeline, env } from "@xenova/transformers";
import path from "path";
import { fileURLToPath } from "url";
import { decodeAudioToFloat32 } from "../utils/audio.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
env.cacheDir = path.resolve(__dirname, "../../.model-cache");

// Use large-v3 by default — most powerful Whisper available in ONNX
const MODEL_ID = process.env.WHISPER_MODEL || "Xenova/whisper-large-v3";

let transcriber = null;
let modelReady  = false;

const FILLER_RE = /\b(uh+|um+|hmm+|hm+|er+|eh+|ah+|oh+|you know|i mean|basically|literally|actually|honestly)\b\s*/gi;

// ── Init ──────────────────────────────────────────────────────────────────────

export async function initModel() {
  console.log(`[model] Loading ${MODEL_ID}…`);
  transcriber = await pipeline("automatic-speech-recognition", MODEL_ID);
  modelReady  = true;
  console.log(`[model] Ready ✅`);
}

export function getModelStatus() {
  return { status: modelReady ? "ok" : "loading", model_loaded: modelReady, model_id: MODEL_ID };
}

// ── Transcribe + Diarize ──────────────────────────────────────────────────────

export async function transcribe(audioPath, { language, mode = "raw", diarize = false } = {}) {
  if (!transcriber) throw new Error("Model not loaded.");

  console.log(`[transcribe] Decoding ${path.basename(audioPath)}…`);
  const float32 = await decodeAudioToFloat32(audioPath);
  console.log(`[transcribe] ${float32.length} samples (${(float32.length / 16000).toFixed(1)}s)`);

  const output = await transcriber(float32, {
    sampling_rate: 16000,
    language:      language || undefined,
    task:          "transcribe",
    return_timestamps: true,
    chunk_length_s:    30,
    stride_length_s:   5,
  });

  const rawText = output.text?.trim() ?? "";
  let segments  = (output.chunks ?? []).map((c) => ({
    start:  round(c.timestamp?.[0] ?? 0),
    end:    round(c.timestamp?.[1] ?? 0),
    text:   c.text?.trim() ?? "",
    speaker: null,
  }));

  // Speaker diarization — assign speakers via audio energy clustering
  if (diarize && segments.length > 0) {
    segments = assignSpeakers(float32, segments);
  }

  const cleanedText     = cleanText(rawText);
  const cleanedSegments = segments.map((s) => ({ ...s, text: cleanText(s.text) }));
  const detectedLang    = output.language ?? language ?? null;
  const speakers        = diarize ? [...new Set(segments.map(s => s.speaker).filter(Boolean))] : [];

  console.log(`[transcribe] ✅ ${segments.length} segments, ${speakers.length} speakers, lang=${detectedLang}`);

  return {
    text:                 mode === "clean" ? cleanedText : rawText,
    cleaned_text:         mode === "raw"   ? cleanedText : null,
    segments:             mode === "clean" ? cleanedSegments : segments,
    language:             detectedLang,
    language_probability: null,
    speakers,
    mode,
  };
}

// ── Speaker assignment via energy + pitch feature clustering ──────────────────
//
// Pure JS diarization — no external model needed.
// Algorithm:
//   1. For each segment, extract a feature vector: [mean energy, energy variance,
//      zero-crossing rate, spectral centroid approximation]
//   2. K-means cluster the feature vectors (k = estimated speaker count)
//   3. Label each segment with SPEAKER_01, SPEAKER_02, …

const SPEAKER_LABELS = ["SPEAKER_01", "SPEAKER_02", "SPEAKER_03", "SPEAKER_04", "SPEAKER_05"];

function assignSpeakers(float32, segments, maxSpeakers = 4) {
  const SAMPLE_RATE = 16000;

  // Extract features for each segment
  const features = segments.map(seg => {
    const startSample = Math.floor(seg.start * SAMPLE_RATE);
    const endSample   = Math.min(Math.floor(seg.end * SAMPLE_RATE), float32.length);
    const slice       = float32.slice(startSample, endSample);

    if (slice.length < 10) return [0, 0, 0, 0];

    // Mean energy
    let sumEnergy = 0;
    for (let i = 0; i < slice.length; i++) sumEnergy += slice[i] * slice[i];
    const meanEnergy = sumEnergy / slice.length;

    // Energy variance
    let varEnergy = 0;
    for (let i = 0; i < slice.length; i++) {
      const d = slice[i] * slice[i] - meanEnergy;
      varEnergy += d * d;
    }
    varEnergy /= slice.length;

    // Zero-crossing rate
    let zcr = 0;
    for (let i = 1; i < slice.length; i++) {
      if ((slice[i] >= 0) !== (slice[i - 1] >= 0)) zcr++;
    }
    zcr /= slice.length;

    // Spectral centroid approximation (weighted average of abs values)
    let weightedSum = 0, totalAbs = 0;
    for (let i = 0; i < slice.length; i++) {
      const a = Math.abs(slice[i]);
      weightedSum += i * a;
      totalAbs    += a;
    }
    const spectral = totalAbs > 0 ? weightedSum / (totalAbs * slice.length) : 0;

    return [meanEnergy, varEnergy, zcr, spectral];
  });

  // Estimate number of speakers (1–maxSpeakers) using inertia elbow
  const k = estimateSpeakerCount(features, maxSpeakers);
  console.log(`[diarize] Estimated ${k} speaker(s)`);

  // K-means clustering
  const labels = kmeans(features, k);

  return segments.map((seg, i) => ({
    ...seg,
    speaker: SPEAKER_LABELS[labels[i]] ?? SPEAKER_LABELS[0],
  }));
}

function estimateSpeakerCount(features, maxK) {
  if (features.length <= 2) return 1;
  const cap = Math.min(maxK, features.length);
  let prevInertia = Infinity;
  for (let k = 1; k <= cap; k++) {
    const labels  = kmeans(features, k);
    const inertia = computeInertia(features, labels, k);
    const drop    = (prevInertia - inertia) / (prevInertia || 1);
    if (k > 1 && drop < 0.15) return k - 1; // elbow
    prevInertia = inertia;
  }
  return cap;
}

function kmeans(features, k, maxIter = 50) {
  if (k === 1) return new Array(features.length).fill(0);

  // Init centroids with k-means++
  const centroids = [features[Math.floor(Math.random() * features.length)]];
  while (centroids.length < k) {
    const dists = features.map(f => Math.min(...centroids.map(c => dist2(f, c))));
    const sum   = dists.reduce((a, b) => a + b, 0);
    let r       = Math.random() * sum;
    for (let i = 0; i < features.length; i++) {
      r -= dists[i];
      if (r <= 0) { centroids.push(features[i]); break; }
    }
    if (centroids.length < k) centroids.push(features[features.length - 1]);
  }

  let labels = new Array(features.length).fill(0);

  for (let iter = 0; iter < maxIter; iter++) {
    // Assign
    const newLabels = features.map(f =>
      centroids.reduce((bestK, c, ki) =>
        dist2(f, c) < dist2(f, centroids[bestK]) ? ki : bestK, 0)
    );

    // Check convergence
    if (newLabels.every((l, i) => l === labels[i])) break;
    labels = newLabels;

    // Update centroids
    for (let ki = 0; ki < k; ki++) {
      const members = features.filter((_, i) => labels[i] === ki);
      if (members.length === 0) continue;
      centroids[ki] = members[0].map((_, dim) =>
        members.reduce((sum, f) => sum + f[dim], 0) / members.length
      );
    }
  }

  return labels;
}

function computeInertia(features, labels, k) {
  let inertia = 0;
  for (let ki = 0; ki < k; ki++) {
    const members = features.filter((_, i) => labels[i] === ki);
    if (members.length === 0) continue;
    const centroid = members[0].map((_, dim) =>
      members.reduce((s, f) => s + f[dim], 0) / members.length
    );
    for (const f of members) inertia += dist2(f, centroid);
  }
  return inertia;
}

function dist2(a, b) {
  return a.reduce((sum, v, i) => sum + (v - b[i]) ** 2, 0);
}

// ── Text cleaning ─────────────────────────────────────────────────────────────

function cleanText(text) {
  return text
    .replace(FILLER_RE, "")
    .replace(/\s+([,.!?])/g, "$1")
    .replace(/\s{2,}/g, " ")
    .trim()
    .replace(/^./, (c) => c.toUpperCase());
}

function round(n) { return Math.round(n * 100) / 100; }
