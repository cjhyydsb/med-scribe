import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";

import { deleteConsultation, getConsultation } from "../api";
import StatusBadge from "../components/StatusBadge";
import type { ConsultationDetail, TranscriptSegment } from "../types";

function formatMs(ms: number): string {
  const totalSeconds = Math.floor(ms / 1000);
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${minutes}:${String(seconds).padStart(2, "0")}`;
}

function formatTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString("zh-CN", { hour12: false });
}

function SegmentRow({ segment }: { segment: TranscriptSegment }) {
  return (
    <li className="segment">
      <div className="segment-meta">
        <span className={`speaker-tag speaker-${segment.speaker}`}>{segment.speaker}</span>
        <span className="segment-time">
          {formatMs(segment.start_ms)} – {formatMs(segment.end_ms)}
        </span>
      </div>
      <p className="segment-text">{segment.text}</p>
    </li>
  );
}

export default function ConsultationDetailPage() {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const [detail, setDetail] = useState<ConsultationDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);

  const handleDelete = async () => {
    if (!detail) return;
    const confirmed = window.confirm(
      `确定要删除「${detail.audio_file_name}」吗？删除后音频与转写记录将无法恢复。`,
    );
    if (!confirmed) return;
    setDeleting(true);
    try {
      await deleteConsultation(detail.id);
      navigate("/");
    } catch (err) {
      setDeleting(false);
      setError(err instanceof Error ? err.message : "删除问诊失败");
    }
  };

  useEffect(() => {
    if (!id) return;
    let disposed = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    async function poll() {
      try {
        const next = await getConsultation(id!);
        if (disposed) return;
        setDetail(next);
        setError(null);
        if (next.status === "pending" || next.status === "transcribing") {
          timer = setTimeout(() => void poll(), 1000);
        }
      } catch (err) {
        if (disposed) return;
        setError(err instanceof Error ? err.message : "加载问诊详情失败");
        timer = setTimeout(() => void poll(), 2000);
      }
    }

    void poll();
    return () => {
      disposed = true;
      if (timer) clearTimeout(timer);
    };
  }, [id]);

  return (
    <main className="page">
      <p>
        <Link to="/" className="back-link">
          ← 返回问诊列表
        </Link>
      </p>
      {error && <p className="error-text">{error}</p>}
      {!detail && !error && <p className="muted">加载中…</p>}
      {detail && (
        <>
          <header className="detail-header">
            <h1>{detail.audio_file_name}</h1>
            <div className="detail-meta">
              <span>上传时间：{formatTime(detail.created_at)}</span>
              <StatusBadge status={detail.status} />
              <button
                type="button"
                className="link-button danger"
                disabled={deleting}
                onClick={() => void handleDelete()}
              >
                {deleting ? "正在删除…" : "删除问诊"}
              </button>
            </div>
          </header>

          {(detail.status === "pending" || detail.status === "transcribing") && (
            <p className="muted">正在转写，请稍候…页面会自动更新。</p>
          )}
          {detail.status === "failed" && (
            <p className="error-text">{detail.error_message ?? "转写失败，请重新上传录音。"}</p>
          )}

          <section>
            <h2>转写</h2>
            {detail.segments.length === 0 ? (
              detail.status === "transcribed" && <p className="muted">转写结果为空。</p>
            ) : (
              <ol className="segment-list">
                {detail.segments.map((segment, index) => (
                  <SegmentRow key={index} segment={segment} />
                ))}
              </ol>
            )}
          </section>
        </>
      )}
    </main>
  );
}
