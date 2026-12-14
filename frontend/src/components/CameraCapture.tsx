import { useEffect, useRef, useState } from 'react'
import { Button, Card, ErrorNote } from './ui'

/** Webcam preview + "capture" -> a JPEG File for the normal inspect call.
 * Continuous live inspection over WebSocket is Phase 6; this is the one-shot version. */
export function CameraCapture({
  onCapture,
  disabled = false,
  compact = false,
}: {
  onCapture: (file: File) => void
  disabled?: boolean
  compact?: boolean // short card (e.g. under a result)
}) {
  const video = useRef<HTMLVideoElement>(null)
  const [stream, setStream] = useState<MediaStream | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (video.current) video.current.srcObject = stream
    // closing (stream -> null), switching or leaving the page releases the camera
    return () => stream?.getTracks().forEach((t) => t.stop())
  }, [stream])

  const open = async () => {
    setError(null)
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('This browser cannot open a camera here (it needs https or localhost).')
      return
    }
    try {
      setStream(
        await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'environment', width: { ideal: 1280 } },
          audio: false,
        }),
      )
    } catch (e) {
      const name = e instanceof DOMException ? e.name : ''
      setError(
        name === 'NotAllowedError'
          ? 'Camera permission was denied. Allow it in the browser address bar and try again.'
          : name === 'NotFoundError'
            ? 'No camera was found on this device.'
            : `Could not open the camera${e instanceof Error ? `: ${e.message}` : ''}.`,
      )
    }
  }

  const capture = () => {
    const v = video.current
    if (!v || !v.videoWidth) return
    const canvas = document.createElement('canvas')
    canvas.width = v.videoWidth
    canvas.height = v.videoHeight
    canvas.getContext('2d')?.drawImage(v, 0, 0)
    canvas.toBlob(
      (blob) => {
        if (blob) onCapture(new File([blob], `camera-${Date.now()}.jpg`, { type: 'image/jpeg' }))
      },
      'image/jpeg',
      0.92,
    )
  }

  return (
    <Card aria-labelledby="cam-title" className={`flex flex-col ${compact ? 'gap-2 p-4!' : 'gap-3'}`}>
      <h2 id="cam-title" className="m-0 text-base font-semibold">
        Camera
      </h2>
      {stream ? (
        <>
          <video
            ref={video}
            autoPlay
            muted
            playsInline
            aria-label="Camera preview"
            className="w-full rounded-[18px] border-[3px] border-ink bg-ink"
          />
          <div className="flex flex-wrap gap-2">
            <Button onClick={capture} disabled={disabled} className="flex-1">
              Capture
            </Button>
            <Button variant="quiet" onClick={() => setStream(null)}>
              Close camera
            </Button>
          </div>
        </>
      ) : (
        <>
          <p className="m-0 text-[13px] text-muted">
            {compact
              ? 'Capture one frame, same angle and lighting as the references.'
              : 'Point a webcam or phone camera at the product and capture one frame. Keep the same angle and lighting as the reference photos.'}
          </p>
          <Button variant="secondary" size={compact ? 'sm' : 'md'} onClick={open}>
            Use camera
          </Button>
        </>
      )}
      <ErrorNote error={error} />
    </Card>
  )
}
