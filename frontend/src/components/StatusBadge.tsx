import type { ConsultationStatus } from "../types";

export const STATUS_LABELS: Record<ConsultationStatus, string> = {
  pending: "等待转写",
  transcribing: "转写中",
  transcribed: "转写完成",
  extracting: "生成初稿中",
  draft_ready: "初稿就绪",
  finalized: "已定稿",
  failed: "处理失败",
};

export function isConsultationStatus(value: string): value is ConsultationStatus {
  return value in STATUS_LABELS;
}

export default function StatusBadge({ status }: { status: ConsultationStatus }) {
  return <span className={`status-badge status-${status}`}>{STATUS_LABELS[status]}</span>;
}
