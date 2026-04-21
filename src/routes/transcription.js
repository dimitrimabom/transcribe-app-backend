import express from "express";
import multer from "multer";
import path from "path";
import os from "os";
import { transcribe } from "../services/transcriptionService.js";
import { validateAudioFile, getAudioDuration, cleanupFiles } from "../utils/audio.js";

export const transcriptionRouter = express.Router();

const TEMP_DIR = path.join(os.tmpdir(), "whisper_uploads");

const storage = multer.diskStorage({
  destination: TEMP_DIR,
  filename: (_req, file, cb) => {
    const ext = path.extname(file.originalname).toLowerCase() || ".bin";
    cb(null, `upload_${Date.now()}${ext}`);
  },
});

const upload = multer({
  storage,
  limits: { fileSize: parseInt(process.env.MAX_FILE_SIZE_MB ?? "200", 10) * 1024 * 1024 },
});

transcriptionRouter.post("/transcribe", upload.single("file"), async (req, res) => {
  const uploadedPath = req.file?.path ?? null;

  try {
    if (!req.file) return res.status(400).json({ detail: "No audio file provided." });

    validateAudioFile(req.file.originalname, req.file.size);

    const mode    = req.body.mode === "clean" ? "clean" : "raw";
    const diarize = req.body.diarize === "true" || req.body.diarize === true;
    const language = req.body.language || undefined;

    const duration = await getAudioDuration(uploadedPath);
    const result   = await transcribe(uploadedPath, { language, mode, diarize });

    return res.json({ ...result, duration });

  } catch (err) {
    const status = err.status ?? 500;
    console.error(`[POST /transcribe] ${status} —`, err.message);
    return res.status(status).json({ detail: err.message });
  } finally {
    cleanupFiles(uploadedPath);
  }
});

transcriptionRouter.get("/models", (_req, res) => {
  res.json({
    models: [
      { id: "Xenova/whisper-tiny",      description: "~39 MB — fastest" },
      { id: "Xenova/whisper-base",      description: "~74 MB — balanced" },
      { id: "Xenova/whisper-small",     description: "~244 MB — better" },
      { id: "Xenova/whisper-medium",    description: "~769 MB — high accuracy" },
      { id: "Xenova/whisper-large-v3",  description: "~1.5 GB — best ✅ default" },
    ],
  });
});
