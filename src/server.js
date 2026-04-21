import "dotenv/config";
import express from "express";
import cors from "cors";
import { transcriptionRouter } from "./routes/transcription.js";
import { initModel, getModelStatus } from "./services/transcriptionService.js";

const app = express();
const PORT = process.env.PORT || 8000;

// ── Middleware ────────────────────────────────────────────────────────────────
app.use(cors({
  origin: ["http://localhost:3000", "http://127.0.0.1:3000"],
  methods: ["GET", "POST"],
}));
app.use(express.json());

// ── Routes ────────────────────────────────────────────────────────────────────
app.use("/api", transcriptionRouter);

app.get("/health", (_req, res) => {
  res.json(getModelStatus());
});

// ── Boot ──────────────────────────────────────────────────────────────────────
async function start() {
  console.log("⏳  Loading Whisper model (first run downloads weights ~150 MB)…");
  await initModel();
  console.log("✅  Model ready");

  app.listen(PORT, () => {
    // console.log(`🚀  Server running → http://localhost:${PORT}`);
    // console.log(`📖  Health check  → http://localhost:${PORT}/health`);
	console.log(`Server running on port ${PORT}`);
  });
}

start().catch((err) => {
  console.error("Fatal startup error:", err);
  process.exit(1);
});
