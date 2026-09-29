"""
Voice X AI — Live Recording Router (WebSocket)

Handles live microphone recording via WebSocket connections for both
target and source voices.

WS /api/ws/record-target — Stream live mic audio for target voice
WS /api/ws/record-source — Stream live mic audio for source voice

Protocol:
1. Client opens WebSocket connection
2. Client sends binary audio chunks (WebM/Opus from MediaRecorder)
3. Client sends text message "STOP" to finalize recording
4. Server processes, returns JSON with voice ID and metadata
"""

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from typing import Optional
import json

from core.audio_ingest import ingest_recorded_audio, append_recording
from core.preprocessing import preprocess_for_training, preprocess_for_inference


router = APIRouter()


@router.websocket("/ws/record-target")
async def record_target(websocket: WebSocket, existing_id: Optional[str] = None):
    """
    WebSocket endpoint for live target voice recording.
    
    Receives binary audio chunks from the browser's MediaRecorder API.
    Send "STOP" text message to finalize and process the recording.
    
    Query params:
        existing_id: If provided, appends to an existing target voice
                     (for building up training data across sessions)
    
    Returns JSON with target_id and metadata on completion.
    """
    await websocket.accept()
    audio_chunks: list[bytes] = []

    try:
        while True:
            # Receive data — can be binary (audio) or text (control)
            message = await websocket.receive()

            if "text" in message:
                text = message["text"]
                if text.upper() == "STOP":
                    break
                elif text.upper() == "PING":
                    await websocket.send_text("PONG")
                    continue
            elif "bytes" in message:
                audio_chunks.append(message["bytes"])
                # Send acknowledgment with chunk count
                await websocket.send_text(json.dumps({
                    "type": "chunk_received",
                    "chunks": len(audio_chunks),
                }))

        # Process the recorded audio
        if not audio_chunks:
            await websocket.send_text(json.dumps({
                "type": "error",
                "message": "No audio data received",
            }))
            await websocket.close()
            return

        # Ingest the recording
        if existing_id:
            audio_buffer = append_recording(existing_id, audio_chunks, "target")
        else:
            audio_buffer = ingest_recorded_audio(audio_chunks, "target")

        # Preprocess for training
        chunks_dir = audio_buffer.path.parent
        chunk_paths = preprocess_for_training(
            audio_buffer.audio,
            audio_buffer.sample_rate,
            chunks_dir,
        )

        # Send result
        await websocket.send_text(json.dumps({
            "type": "recording_complete",
            "id": audio_buffer.id,
            "duration": round(audio_buffer.duration, 1),
            "sample_rate": audio_buffer.sample_rate,
            "chunks_created": len(chunk_paths),
            "message": f"Target recording saved. Duration: {audio_buffer.duration:.1f}s",
        }))

    except WebSocketDisconnect:
        print(f"[Record] Target recording WebSocket disconnected")
    except Exception as e:
        try:
            await websocket.send_text(json.dumps({
                "type": "error",
                "message": str(e),
            }))
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


@router.websocket("/ws/record-source")
async def record_source(websocket: WebSocket):
    """
    WebSocket endpoint for live source voice recording.
    
    Same protocol as target recording but processes for inference
    instead of training (lighter preprocessing, no chunking).
    
    Returns JSON with source_id and metadata on completion.
    """
    await websocket.accept()
    audio_chunks: list[bytes] = []

    try:
        while True:
            message = await websocket.receive()

            if "text" in message:
                text = message["text"]
                if text.upper() == "STOP":
                    break
                elif text.upper() == "PING":
                    await websocket.send_text("PONG")
                    continue
            elif "bytes" in message:
                audio_chunks.append(message["bytes"])
                await websocket.send_text(json.dumps({
                    "type": "chunk_received",
                    "chunks": len(audio_chunks),
                }))

        if not audio_chunks:
            await websocket.send_text(json.dumps({
                "type": "error",
                "message": "No audio data received",
            }))
            await websocket.close()
            return

        # Ingest the recording
        audio_buffer = ingest_recorded_audio(audio_chunks, "source")

        # Preprocess for inference
        preprocessed = preprocess_for_inference(
            audio_buffer.audio,
            audio_buffer.sample_rate,
        )

        # Save preprocessed version
        import soundfile as sf
        sf.write(
            str(audio_buffer.path),
            preprocessed,
            audio_buffer.sample_rate,
            subtype="FLOAT",
        )

        # Send result
        await websocket.send_text(json.dumps({
            "type": "recording_complete",
            "id": audio_buffer.id,
            "duration": round(audio_buffer.duration, 1),
            "sample_rate": audio_buffer.sample_rate,
            "message": f"Source recording saved. Duration: {audio_buffer.duration:.1f}s",
        }))

    except WebSocketDisconnect:
        print(f"[Record] Source recording WebSocket disconnected")
    except Exception as e:
        try:
            await websocket.send_text(json.dumps({
                "type": "error",
                "message": str(e),
            }))
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass
