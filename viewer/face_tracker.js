import { FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest";

let faceLandmarker = null;
let videoEl = null;
let trackingActive = false;

export const faceState = {
  yaw: 0,      // Xoay trái/phải (-1 đến 1)
  pitch: 0,    // Ngẩng/cúi (-1 đến 1)
  roll: 0,     // Nghiêng đầu (-1 đến 1)
  eyeL: 1,     // Mở mắt trái (0 = nhắm, 1 = mở)
  eyeR: 1,     // Mở mắt phải (0 = nhắm, 1 = mở)
  mouthOpen: 0 // Mở miệng (0 đến 1)
};

function lerp(a, b, t) {
  return a + (b - a) * t;
}

export async function initFaceTracker(videoElement) {
  videoEl = videoElement;
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
  );
  faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
      delegate: "GPU"
    },
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true,
    runningMode: "VIDEO",
    numFaces: 1
  });
}

export async function startWebcam() {
  if (!videoEl) return;
  const stream = await navigator.mediaDevices.getUserMedia({ video: true });
  videoEl.srcObject = stream;
  trackingActive = true;
}

export function stopWebcam() {
  trackingActive = false;
  if (videoEl && videoEl.srcObject) {
    videoEl.srcObject.getTracks().forEach((t) => t.stop());
    videoEl.srcObject = null;
  }
}

export function updateFaceTracking(nowMs) {
  if (!trackingActive || !faceLandmarker || !videoEl || videoEl.readyState < 2) {
    return;
  }

  const results = faceLandmarker.detectForVideo(videoEl, nowMs);

  if (results.faceBlendshapes && results.faceBlendshapes.length > 0) {
    const shapes = results.faceBlendshapes[0].categories;
    const getScore = (name) => shapes.find((s) => s.categoryName === name)?.score ?? 0;

    const blinkL = getScore("eyeBlinkLeft");
    const blinkR = getScore("eyeBlinkRight");
    const jawOpen = getScore("jawOpen");

    faceState.eyeL = lerp(faceState.eyeL, 1 - blinkL, 0.35);
    faceState.eyeR = lerp(faceState.eyeR, 1 - blinkR, 0.35);
    faceState.mouthOpen = lerp(faceState.mouthOpen, Math.min(jawOpen * 1.4, 1), 0.35);
  }

  if (results.faceLandmarks && results.faceLandmarks.length > 0) {
    const lm = results.faceLandmarks[0];
    const nose = lm[1];
    const leftEye = lm[33];
    const rightEye = lm[263];

    const eyeMidX = (leftEye.x + rightEye.x) / 2;
    const eyeMidY = (leftEye.y + rightEye.y) / 2;

    const targetYaw = (nose.x - eyeMidX) * -4.0;
    const targetPitch = (nose.y - eyeMidY - 0.08) * 3.5;
    const targetRoll = Math.atan2(rightEye.y - leftEye.y, rightEye.x - leftEye.x) * 1.5;

    faceState.yaw = lerp(faceState.yaw, Math.max(-1, Math.min(1, targetYaw)), 0.25);
    faceState.pitch = lerp(faceState.pitch, Math.max(-1, Math.min(1, targetPitch)), 0.25);
    faceState.roll = lerp(faceState.roll, Math.max(-1, Math.min(1, targetRoll)), 0.25);
  }
}
