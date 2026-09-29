# 🎙️ Voice X AI — AI Voice Conversion System

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/pytorch-2.8.0-orange.svg)
![React](https://img.shields.io/badge/react-18.0.0-61dafb.svg)
![FastAPI](https://img.shields.io/badge/fastapi-0.115-009688.svg)

**Voice X AI** is a state-of-the-art AI Voice Conversion system built on **Retrieval-based Voice Conversion (RVC v2)**. It allows you to convert any source voice recording or live microphone speech into a target voice while preserving the original words, rhythm, intonation, and emotional tone.

---

## 🌟 Features

- **🎯 Target Voice Fine-Tuning**: Fine-tune custom speaker models on short audio samples (10s – 5min).
- **🗣️ High-Quality Voice Conversion**: Real-time feature retrieval blending content and timbre.
- **⚡ CPU & GPU Optimized**: Flexible epoch selection (20, 50, 100, 300 epochs) for fast CPU fine-tuning.
- **🎙️ Live Microphone Recording**: Record target or source speech directly from the browser via WebSockets.
- **📊 Real-time Progress Tracking**: Live training metrics (Epoch, Generator Loss, Discriminator Loss, ETA).
- **🔍 FAISS Feature Retrieval**: Inverted File (IVF-Flat) index for precise timbre matching without robotic artifacts.
- **🎛️ Pitch Control**: Transpose pitch in semitones for male-to-female or female-to-male voice conversion.
- **💎 Glassmorphic Dark UI**: Modern responsive interface built with React, TypeScript, and Vite.

---

## 🛠️ Technology Stack & Methods

### System Workflow Diagram
```
                     ┌───────────────────────┐
                     │  Source Audio (Speech)│
                     └───────────┬───────────┘
                                 │
             ┌───────────────────┴───────────────────┐
             │                                       │
  ┌──────────▼──────────┐                 ┌──────────▼──────────┐
  │  Content Extractor  │                 │   Pitch Extractor   │
  │  (HuBERT v2 Base)   │                 │       (RMVPE)       │
  └──────────┬──────────┘                 └──────────┬──────────┘
             │ 768-dim features (100 Hz)           │ F0 Contour (100 Hz)
             │                                     │
  ┌──────────▼──────────┐                          │
  │ FAISS Retrieval     │                          │
  │ Feature Blending    │ (index_rate = 0.75)      │
  └──────────┬──────────┘                          │
             │ Blended Timbre-Content              │
             └───────────────────┬─────────────────┘
                                 │
                     ┌───────────▼───────────┐
                     │ RVC v2 NSF Generator  │
                     │   (Decoder Vocoder)   │
                     └───────────┬───────────┘
                                 │
                     ┌───────────▼───────────┐
                     │ Converted Voice Audio │
                     │       (40 kHz)        │
                     └───────────────────────┘
```

### Stack Overview
- **Backend Framework**: Python 3.10+, FastAPI, Uvicorn, AsyncIO, WebSockets.
- **Deep Learning**: PyTorch 2.8, Torchaudio 2.8, Hugging Face Transformers (`facebook/hubert-base-ls960`).
- **Pitch Extraction**: RMVPE (Robust Model for Vocal Pitch Estimation) Deep U-Net + BiGRU.
- **Retrieval Index**: FAISS (Facebook AI Similarity Search) IVF-Flat vector search.
- **Frontend Framework**: React 18, TypeScript 5.5, Vite 5, Lucide Icons, Modern Vanilla CSS.
- **Audio Processing**: SoundFile, Librosa, PyLoudNorm, NoiseReduce, FFmpeg.

---

## 🚀 Quick Start Guide

### Prerequisites
1. **Python 3.10+**: Ensure Python is installed (`python --version`).
2. **Node.js 18+ & npm**: Required for frontend (`node -v`).
3. **FFmpeg**: Required for audio format conversion.

---

### Step 1: Clone the Repository
```bash
git clone https://github.com/KSRAKUL/VoiceX--Voice-Clone-AI-.git
cd VoiceX--Voice-Clone-AI-
```

---

### Step 2: Set Up Backend

1. **Navigate to the backend directory**:
   ```bash
   cd backend
   ```

2. **Create and activate a virtual environment** (optional but recommended):
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Download Pretrained Model Checkpoints**:
   Return to root and run the download script:
   ```bash
   cd ..
   python scripts/download_models.py
   ```
   *This downloads the required pretrained weights into the `checkpoints/` directory:*
   - `hubert_base.pt` (HuBERT Content Extractor)
   - `rmvpe.pt` (RMVPE Pitch Extractor)
   - `f0G40k.pth` & `f0D40k.pth` (RVC v2 40kHz Base Generator & Discriminator)

5. **Start the FastAPI Backend Server**:
   ```bash
   cd backend
   python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
   ```
   - API Docs will be available at: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

### Step 3: Set Up Frontend

1. **Open a new terminal and navigate to the frontend directory**:
   ```bash
   cd frontend
   ```

2. **Install Node dependencies**:
   ```bash
   npm install
   ```

3. **Start the Vite Frontend Development Server**:
   ```bash
   npm run dev
   ```
   - Open your browser at: [http://localhost:5173](http://localhost:5173)

---

## 🎯 How to Use

### 1. Upload or Record a Target Voice
- On the **Target Voice** card, upload an audio clip (WAV, MP3, M4A, FLAC, OGG) of the target speaker, or use the **Record Live** tab to record via microphone.

### 2. Fine-Tune the AI Model
- Select the desired epoch count from the dropdown:
  - **20 Epochs**: Fast CPU training (~1-2 minutes)
  - **50 Epochs**: Recommended CPU balance (~3-5 minutes)
  - **300 Epochs**: Full fine-tuning for maximum quality
- Click **Start Training**. Real-time training progress, G Loss, D Loss, and ETA will display on screen.

### 3. Convert Your Voice
- Upload your source speech audio or record live in the **Your Voice** card.
- Click **Convert Voice**. The system converts your speech into the target voice timbre while retaining your exact words and intonation!
- Listen to or download the output audio file directly from the **Result Player**.

---

## 📡 API Reference Endpoint Summary

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | System status, device info (CUDA/CPU), and checkpoint checks |
| `POST` | `/api/upload-target` | Upload target voice audio file |
| `POST` | `/api/upload-source` | Upload source voice audio file |
| `POST` | `/api/train/{target_id}` | Start RVC fine-tuning training job |
| `GET` | `/api/train/{target_id}/status` | Poll real-time training progress |
| `POST` | `/api/convert` | Run voice conversion pipeline |
| `GET` | `/api/history` | Retrieve past voice conversions |
| `WS` | `/api/ws/record-target` | Live microphone WebSocket recording (Target) |
| `WS` | `/api/ws/record-source` | Live microphone WebSocket recording (Source) |

---

## 📁 Directory Structure

```
Voice X AI/
├── backend/
│   ├── main.py              # FastAPI Server entrypoint & route registration
│   ├── config.py            # Global configuration settings & path definitions
│   ├── requirements.txt     # Python dependencies
│   ├── core/                # Core ML models, loss functions, & pipelines
│   │   ├── rvc_model.py     # RVC v2 Synthesizer & Discriminator network
│   │   ├── rvc_train.py     # Adversarial GAN training pipeline
│   │   ├── rvc_infer.py     # Conversion inference engine
│   │   ├── content_extractor.py # HuBERT feature extraction
│   │   ├── pitch_extractor.py   # RMVPE pitch estimation
│   │   ├── faiss_index.py   # FAISS feature retrieval index
│   │   ├── preprocessing.py # Audio trimming, chunking, & loudness normalization
│   │   └── postprocess.py   # Audio post-processing & noise reduction
│   ├── routers/             # FastAPI REST & WebSocket routers
│   └── models/              # Saved fine-tuned speaker models (.pth, .index)
├── checkpoints/             # Downloaded pretrained weights (HuBERT, RMVPE, RVC)
├── frontend/                # React 18 + TypeScript + Vite application
│   ├── src/
│   │   ├── components/      # UI components (Navbar, VoiceInputs, TrainingStatus, Player)
│   │   ├── lib/api.ts       # Type-safe API client & WebSocket recorder
│   │   └── App.tsx          # Main React application container
├── scripts/                 # Utility scripts for model downloading & setup
└── README.md                # Project documentation
```

---

## 📜 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **RVC Project**: Retrieval-based Voice Conversion framework.
- **VITS**: Conditional Variational Autoencoder with Adversarial Learning.
- **HuBERT**: Hidden-Unit BERT by Meta AI.
- **RMVPE**: Robust Model for Vocal Pitch Estimation.
