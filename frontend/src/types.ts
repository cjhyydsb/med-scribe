export type ConsultationStatus =
  | "pending"
  | "transcribing"
  | "transcribed"
  | "extracting"
  | "draft_ready"
  | "failed";

export interface ConsultationSummary {
  id: string;
  status: ConsultationStatus;
  audio_file_name: string;
  created_at: string;
}

export interface TranscriptSegment {
  id: number;
  speaker: string;
  start_ms: number;
  end_ms: number;
  text: string;
}

/** 初稿字段值：文本 + 支持它的转写分段锚点（对话未提及时整字段为 null）。 */
export interface DraftFieldValue {
  text: string;
  anchor_segment_ids: number[];
}

export type DraftFieldKey =
  | "chief_complaint"
  | "present_illness"
  | "past_history"
  | "allergy_history"
  | "physical_examination"
  | "auxiliary_examination"
  | "diagnosis"
  | "treatment_plan";

/** 病历初稿 8 字段：恒含全部键，与后端契约 backend/app/contracts/draft.schema.json 一致。 */
export type Draft = Record<DraftFieldKey, DraftFieldValue | null>;

/** 字段展示顺序与中文名（表单固定 8 项）。 */
export const DRAFT_FIELDS: { key: DraftFieldKey; label: string }[] = [
  { key: "chief_complaint", label: "主诉" },
  { key: "present_illness", label: "现病史" },
  { key: "past_history", label: "既往史" },
  { key: "allergy_history", label: "过敏史" },
  { key: "physical_examination", label: "查体" },
  { key: "auxiliary_examination", label: "辅助检查" },
  { key: "diagnosis", label: "诊断" },
  { key: "treatment_plan", label: "处理意见" },
];

export interface ConsultationDetail extends ConsultationSummary {
  error_message: string | null;
  segments: TranscriptSegment[];
  draft: Draft | null;
}
