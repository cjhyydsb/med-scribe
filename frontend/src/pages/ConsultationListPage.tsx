import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";

import { deleteConsultation, listConsultations } from "../api";
import StatusBadge from "../components/StatusBadge";
import UploadForm from "../components/UploadForm";
import type { ConsultationSummary } from "../types";

function formatTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString("zh-CN", { hour12: false });
}

export default function ConsultationListPage() {
  const [items, setItems] = useState<ConsultationSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      setItems(await listConsultations());
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "加载问诊列表失败");
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const handleDelete = useCallback(
    async (item: ConsultationSummary) => {
      const confirmed = window.confirm(`确定要删除「${item.audio_file_name}」吗？删除后音频与转写记录将无法恢复。`);
      if (!confirmed) return;
      try {
        await deleteConsultation(item.id);
        await refresh();
      } catch (err) {
        setError(err instanceof Error ? err.message : "删除问诊失败");
      }
    },
    [refresh],
  );

  // 有进行中的问诊（转写或初稿生成中）时定时刷新列表
  const ACTIVE_STATUSES = new Set(["pending", "transcribing", "transcribed", "extracting"]);
  const hasActive = items?.some((item) => ACTIVE_STATUSES.has(item.status)) ?? false;
  useEffect(() => {
    if (!hasActive) return;
    const timer = setInterval(() => void refresh(), 2000);
    return () => clearInterval(timer);
  }, [hasActive, refresh]);

  return (
    <main className="page">
      <h1>问诊记录</h1>
      <UploadForm />
      {error && <p className="error-text">{error}</p>}
      <section className="list-section">
        {items === null ? (
          <p className="muted">加载中…</p>
        ) : items.length === 0 ? (
          <p className="muted">暂无问诊记录，请上传一段问诊录音开始使用。</p>
        ) : (
          <table className="consultation-table">
            <thead>
              <tr>
                <th>录音文件</th>
                <th>上传时间</th>
                <th>状态</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {items.map((item) => (
                <tr key={item.id}>
                  <td>{item.audio_file_name}</td>
                  <td>{formatTime(item.created_at)}</td>
                  <td>
                    <StatusBadge status={item.status} />
                  </td>
                  <td>
                    <Link to={`/consultations/${item.id}`}>查看详情</Link>
                    <button
                      type="button"
                      className="link-button danger"
                      onClick={() => void handleDelete(item)}
                    >
                      删除
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </main>
  );
}
