import type { ConsultationStatus } from "../types";

/** 进行中的问诊状态（尚未到达 draft_ready / finalized / failed 终态）。 */
export const ACTIVE_STATUSES: ReadonlySet<ConsultationStatus> = new Set([
  "pending",
  "transcribing",
  "transcribed",
  "extracting",
]);

/** 问诊是否仍在处理中：列表页据此定时刷新，详情页据此继续轮询。 */
export function isActiveStatus(status: ConsultationStatus): boolean {
  return ACTIVE_STATUSES.has(status);
}

/** 上传时间的中文本地化展示；解析失败时原样返回。 */
export function formatTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString("zh-CN", { hour12: false });
}

/** 删除问诊的二次确认（列表页与详情页共用同一文案），返回用户是否确认。 */
export function confirmDeleteConsultation(audioFileName: string): boolean {
  return window.confirm(
    `确定要删除「${audioFileName}」吗？删除后音频与转写记录将无法恢复。`,
  );
}

/** 从异常中提取用户可见的报错文案；非 Error 时使用兜底提示。 */
export function errorMessage(err: unknown, fallback: string): string {
  return err instanceof Error ? err.message : fallback;
}
