# Transcribe (backend)

API de transcription audio avec Whisper, en Node.js, sans Python. Frontend : [transcribe-app](https://github.com/dimitrimabom/transcribe-app).

## Stack
Node.js · Express · @xenova/transformers · FFmpeg

## Lancer le projet
Il faut FFmpeg installé sur la machine. Copier `.env.example` en `.env`, puis :
```bash
npm install
npm run dev
```
Le serveur écoute par défaut sur le port 8000 (`/health` pour vérifier qu'il répond).
