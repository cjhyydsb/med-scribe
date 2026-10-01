import { useRef, useState } from "react";
import { useNavigate } from "react-router-dom";

import { uploadConsultation } from "../api";

export default function UploadForm() {
  const inputRef = useRef<HTMLInputElement>(null);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const navigate = useNavigate();

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const file = inputRef.current?.files?.[0];
    if (!file) {
      setError("请先选择音频文件");
      return;
    }
    setUploading(true);
    setError(null);
    try {
      const created = await uploadConsultation(file);
      navigate(`/consultations/${created.id}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "上传失败，请重试");
      setUploading(false);
    }
  }

  return (
    <form className="upload-card" onSubmit={handleSubmit}>
      <label className="upload-label" htmlFor="audio-file">
        上传问诊录音（mp3 / m4a / wav）
      </label>
      <div className="upload-row">
        <input id="audio-file" ref={inputRef} type="file" accept=".mp3,.m4a,.wav" />
        <button type="submit" disabled={uploading}>
          {uploading ? "上传中…" : "上传并转写"}
        </button>
      </div>
      {error && <p className="error-text">{error}</p>}
    </form>
  );
}
