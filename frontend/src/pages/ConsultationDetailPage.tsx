import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";

import {
  deleteConsultation,
  exportPdfUrl,
  finalizeConsultation,
  getConsultation,
  getDiff,
  updateDraftField,
  updatePatient,
} from "../api";
import DiffView from "../components/DiffView";
import DraftForm from "../components/DraftForm";
import PatientInfoForm from "../components/PatientInfoForm";
import StatusBadge from "../components/StatusBadge";
import {
  confirmDeleteConsultation,
  errorMessage,
  formatTime,
  isActiveStatus,
} from "../lib/consultations";
import type { ConsultationDetail, DraftFieldValue, Speaker, TranscriptSegment } from "../types";
import type { DiffResult } from "../types";
import type { DraftFieldKey, PatientInfo } from "../types";

function formatMs(ms: number): string {
  const totalSeconds = Math.floor(ms / 1000);
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  return `${minutes}:${String(seconds).padStart(2, "0")}`;
}

/** 说话人 → 标签 CSS 类名（源：types.ts 的 Speaker union，缺键 = tsc 编译报错）。 */
const SPEAKER_CLASS: Record<Speaker, string> = {
  "医生": "speaker-doctor",
  "患者": "speaker-patient",
  "其他": "speaker-other",
};

function SegmentRow({ segment, highlighted }: { segment: TranscriptSegment; highlighted: boolean }) {
  return (
    <li
      data-segment-id={segment.id}
      className={`segment${highlighted ? " segment-highlight" : ""}`}
    >
      <div className="segment-meta">
        <span className={`speaker-tag ${SPEAKER_CLASS[segment.speaker]}`}>{segment.speaker}</span>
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
  const [finalizing, setFinalizing] = useState(false);
  const [highlightedIds, setHighlightedIds] = useState<number[]>([]);
  const [diff, setDiff] = useState<DiffResult | null>(null);
  const [diffOpen, setDiffOpen] = useState(false);
  const [diffError, setDiffError] = useState<string | null>(null);

  const handleDelete = async () => {
    if (!detail) return;
    if (!confirmDeleteConsultation(detail.audio_file_name)) return;
    setDeleting(true);
    try {
      await deleteConsultation(detail.id);
      navigate("/");
    } catch (err) {
      setDeleting(false);
      setError(errorMessage(err, "删除问诊失败"));
    }
  };

  const handleHighlight = useCallback((ids: number[]) => setHighlightedIds(ids), []);

  const handleSaveField = useCallback(
    async (key: DraftFieldKey, text: string): Promise<DraftFieldValue | null> => {
      const value = await updateDraftField(id!, key, text);
      setDetail((cur) =>
        cur && cur.working_draft
          ? { ...cur, working_draft: { ...cur.working_draft, [key]: value } }
          : cur,
      );
      return value;
    },
    [id],
  );

  const handleSavePatient = useCallback(
    async (patient: PatientInfo): Promise<PatientInfo> => {
      const saved = await updatePatient(id!, patient);
      setDetail((cur) => (cur ? { ...cur, patient: saved } : cur));
      return saved;
    },
    [id],
  );

  const handleFinalize = async () => {
    if (!detail) return;
    const confirmed = window.confirm(
      "确定保存为定稿吗？定稿后表单不可再编辑，初稿快照将留存用于对比。",
    );
    if (!confirmed) return;
    setFinalizing(true);
    setError(null);
    try {
      setDetail(await finalizeConsultation(detail.id));
    } catch (err) {
      setError(errorMessage(err, "保存定稿失败"));
    } finally {
      setFinalizing(false);
    }
  };

  const handleToggleDiff = async () => {
    if (diffOpen) {
      setDiffOpen(false);
      return;
    }
    setDiffError(null);
    try {
      setDiff(await getDiff(id!));
      setDiffOpen(true);
    } catch (err) {
      setDiffError(errorMessage(err, "加载差异失败"));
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
        // 仍在处理中的问诊继续轮询：初稿就绪、已定稿或失败后停止。
        if (isActiveStatus(next.status)) {
          timer = setTimeout(() => void poll(), 1000);
        }
      } catch (err) {
        if (disposed) return;
        setError(errorMessage(err, "加载问诊详情失败"));
        timer = setTimeout(() => void poll(), 2000);
      }
    }

    void poll();
    return () => {
      disposed = true;
      if (timer) clearTimeout(timer);
    };
  }, [id]);

  const editable = detail?.status === "draft_ready" && detail.working_draft !== null;
  const finalized = detail?.status === "finalized" && detail.final !== null;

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
          {(detail.status === "transcribed" || detail.status === "extracting") && (
            <p className="muted">转写完成，正在生成病历初稿…页面会自动更新。</p>
          )}
          {detail.status === "failed" && (
            <p className="error-text">{detail.error_message ?? "处理失败，请重新上传录音。"}</p>
          )}

          <section aria-label="患者信息">
            <h2>患者信息</h2>
            <p className="muted draft-hint">姓名/性别/年龄为手填信息，随病历保存（不参与自动抽取），定稿后锁定。</p>
            <PatientInfoForm
              patient={detail.patient}
              onSave={handleSavePatient}
              disabled={detail.status === "finalized"}
            />
          </section>

          {editable && (
            <section aria-label="病历初稿">
              <h2>病历初稿（可编辑）</h2>
              <p className="muted draft-hint">
                初稿由系统自动生成，可直接修改；对话未提及的字段可手动补充，清空保存即恢复“对话未提及”。
                点击“转写依据”可跳转并高亮对应的转写分段进行核对。
              </p>
              <DraftForm
                mode="edit"
                values={detail.working_draft!}
                highlightedIds={highlightedIds}
                onHighlight={handleHighlight}
                onSaveField={handleSaveField}
              />
              <div className="finalize-row">
                <button
                  type="button"
                  className="finalize-button"
                  disabled={finalizing}
                  onClick={() => void handleFinalize()}
                >
                  {finalizing ? "正在保存定稿…" : "保存定稿"}
                </button>
                <span className="muted">
                  保存后表单锁定为定稿，系统初稿快照原样留存，可随时对比差异。
                </span>
              </div>
            </section>
          )}

          {finalized && (
            <section aria-label="病历定稿">
              <h2>病历（已定稿）</h2>
              <p className="muted draft-hint">
                以下为医生确认的定稿内容；系统初稿快照已留存，点击“转写依据”仍可核对原文。
              </p>
              <DraftForm
                mode="readonly"
                values={detail.final!}
                highlightedIds={highlightedIds}
                onHighlight={handleHighlight}
              />
              <div className="finalized-actions">
                <a className="export-pdf-link" href={exportPdfUrl(detail.id)}>
                  导出 PDF
                </a>
                <button type="button" onClick={() => void handleToggleDiff()}>
                  {diffOpen ? "收起差异" : "查看与初稿的差异"}
                </button>
                {diffError && <span className="error-text">{diffError}</span>}
              </div>
              {diffOpen && diff && <DiffView changes={diff.changes} />}
            </section>
          )}

          <section>
            <h2>转写</h2>
            {detail.segments.length === 0 ? (
              <p className="muted">暂无转写内容。</p>
            ) : (
              <ol className="segment-list">
                {detail.segments.map((segment) => (
                  <SegmentRow
                    key={segment.id}
                    segment={segment}
                    highlighted={highlightedIds.includes(segment.id)}
                  />
                ))}
              </ol>
            )}
          </section>
        </>
      )}
    </main>
  );
}
