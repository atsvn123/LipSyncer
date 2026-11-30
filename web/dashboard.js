const byId = (id) => document.getElementById(id);
const form = byId("create");
const submit = byId("submit");
const voice = byId("voice");
const mode = byId("voice-mode");
const reference = byId("reference");
const face = byId("face");
const faceId = byId("face-id");
const prewarm = byId("prewarm");
const ttsVolume = byId("tts-volume");
const seconds = new Intl.NumberFormat("vi-VN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const stamp = new Intl.DateTimeFormat("vi-VN", { dateStyle: "short", timeStyle: "medium" });
const timingNames = [
  ["upload", "Nhận đầu vào"], ["queue", "Chờ GPU"], ["tts", "Tạo giọng"],
  ["face", "Xử lý khuôn mặt"], ["render", "Render và xuất MP4"], ["total", "Tổng trên máy chủ"],
];

async function getJSON(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === "string" ? error.detail : `Lỗi HTTP ${response.status}`);
  }
  return response.json();
}

function status(message, error = false) {
  byId("status").textContent = message;
  byId("status").classList.toggle("error", error);
}

function showVideo(video) {
  byId("empty").hidden = true;
  byId("result").hidden = false;
  byId("preview").src = video.video_url;
  byId("download").href = video.download_url;
  const cache = video.face_prepared ? "Đã dùng face_id pre-warm" : "Xử lý trong request";
  byId("summary").textContent = `${seconds.format(video.audio_seconds)} giây · ${cache}`;
  const rows = timingNames.flatMap(([key, title]) => {
    if (video.timings_ms[key] === undefined) return [];
    const label = document.createElement("dt");
    const value = document.createElement("dd");
    label.textContent = title;
    value.textContent = `${seconds.format(video.timings_ms[key] / 1000)} giây`;
    return [label, value];
  });
  byId("timings").replaceChildren(...rows);
}

async function loadHistory() {
  try {
    const { videos } = await getJSON("/api/videos");
    byId("history").replaceChildren(...videos.map((video) => {
      const item = document.createElement("li");
      const label = document.createElement("span");
      const speaker = video.voice_clone ? "Giọng clone" : video.voice_id;
      label.textContent = `${stamp.format(new Date(video.created_at))} · ${speaker} · ${seconds.format(video.audio_seconds)} giây`;
      const links = document.createElement("div");
      links.className = "history-links";
      const play = document.createElement("button");
      play.type = "button";
      play.textContent = "Xem";
      play.addEventListener("click", () => {
        showVideo(video);
        byId("result-title").scrollIntoView({ block: "nearest" });
      });
      const download = document.createElement("a");
      download.textContent = "Tải MP4";
      download.href = video.download_url;
      links.append(play, download);
      item.append(label, links);
      return item;
    }));
    byId("history-status").hidden = videos.length > 0;
    byId("history-status").textContent = "Chưa có video.";
  } catch (error) {
    byId("history-status").hidden = false;
    byId("history-status").textContent = `Không tải được lịch sử: ${error.message}`;
  }
}

async function loadVoices() {
  try {
    const { voices, default_voice_id: defaultVoice } = await getJSON("/api/voices");
    voice.replaceChildren(...voices.map(({ label, id }) => new Option(label, id, id === defaultVoice, id === defaultVoice)));
    status("");
  } catch (error) {
    voice.replaceChildren(new Option("Preset mặc định", ""));
    status(`Không tải được danh sách preset: ${error.message}`, true);
  } finally {
    submit.disabled = false;
  }
}

mode.addEventListener("change", () => {
  const cloning = mode.value === "clone";
  byId("clone").hidden = !cloning;
  byId("preset").hidden = cloning;
  reference.disabled = !cloning;
  voice.disabled = cloning;
});

function clearFacePreparation() {
  faceId.value = "";
  face.name = "face";
  face.required = true;
  byId("face-state").textContent = "Chưa chuẩn bị";
  byId("face-state").classList.remove("ready");
  byId("prewarm-status").textContent = "";
}

function markFaceConsumed() {
  faceId.value = "";
  face.name = "face";
  face.required = true;
  byId("face-state").textContent = "Đã dùng · chuẩn bị lại nếu cần";
  byId("face-state").classList.remove("ready");
}

face.addEventListener("change", clearFacePreparation);

ttsVolume.addEventListener("input", () => {
  byId("tts-volume-value").value = `${ttsVolume.value}%`;
});

prewarm.addEventListener("click", async () => {
  if (!face.files.length) {
    byId("prewarm-status").textContent = "Chọn ảnh hoặc video khuôn mặt trước.";
    return;
  }
  prewarm.disabled = true;
  byId("prewarm-status").textContent = "Đang dò mặt và encode trên GPU…";
  try {
    const body = new FormData();
    body.append("face", face.files[0]);
    const prepared = await getJSON("/api/faces/prewarm", { method: "POST", body });
    faceId.value = prepared.face_id;
    face.name = "";
    face.required = false;
    byId("face-state").textContent = `Sẵn sàng · ${prepared.expires_in_seconds}s`;
    byId("face-state").classList.add("ready");
    const timings = prepared.timings_ms;
    byId("prewarm-status").textContent = `Sẵn sàng · upload ${seconds.format(timings.upload / 1000)}s · hàng đợi ${seconds.format(timings.queue / 1000)}s · giải mã ${seconds.format(timings.decode / 1000)}s · dò mặt ${seconds.format(timings.prepare / 1000)}s · tổng ${seconds.format(timings.total / 1000)}s.`;
  } catch (error) {
    clearFacePreparation();
    byId("prewarm-status").textContent = error.message;
  } finally {
    prewarm.disabled = false;
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  submit.disabled = true;
  const started = performance.now();
  status("Đang tạo video…");
  try {
    const body = new FormData(form);
    const video = await getJSON("/api/videos?response=json", { method: "POST", body });
    showVideo(video);
    if (video.face_prepared) markFaceConsumed();
    status(`MP4 đã sẵn sàng sau ${seconds.format((performance.now() - started) / 1000)} giây.`);
    void loadHistory();
  } catch (error) {
    if (faceId.value) clearFacePreparation();
    status(error.message, true);
  } finally {
    submit.disabled = false;
  }
});

void loadVoices();
void loadHistory();
