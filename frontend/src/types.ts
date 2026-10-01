export type ConsultationStatus =
  | "pending"
  | "transcribing"
  | "transcribed"
  | "extracting"
  | "draft_ready"
  | "finalized"
  | "failed";

export interface ConsultationSummary {
  id: string;
  status: ConsultationStatus;
  audio_file_name: string;
  created_at: string;
}

/** 说话人词表（源：后端 app/transcription.py 的 SPEAKERS / Speaker Literal，改值须同步）。 */
export type Speaker = "医生" | "患者" | "其他";

export interface TranscriptSegment {
  id: number;
  speaker: Speaker;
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

/**
 * 字段展示顺序与中文名——手写副本，唯一源是后端契约
 * backend/app/contracts/draft.schema.json（ADR-0008）：
 * 每字段 properties[key].title = 中文名，顶层 x-field-order = 展示顺序，
 * x-empty-field-label = 空值文案"对话未提及"（该文案另在前端
 * DraftForm.tsx、DiffView.tsx、ConsultationDetailPage.tsx 硬编码，改文案需同步这些位置）。
 * 改字段必须同步契约；顺序与标签由后端测试钉住
 * （test_extractor_contract.py 的 schema pin + test_template.py 的构建测试）。
 * 前端无测试框架，本注释即契约指针。
 */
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

/** 患者信息：问诊级元数据，手填，不参与抽取；null 表示未填写。 */
export interface PatientInfo {
  name: string | null;
  gender: string | null;
  age: string | null;
}

/** 初稿与定稿的字段级差异（只含真正改动的字段）。 */
export interface FieldDiff {
  field_key: DraftFieldKey;
  draft_text: string | null;
  final_text: string | null;
}

export interface DiffResult {
  changes: FieldDiff[];
}

export interface ConsultationDetail extends ConsultationSummary {
  error_message: string | null;
  segments: TranscriptSegment[];
  patient: PatientInfo;
  /** 初稿快照：系统首次生成的内容，编辑与定稿均不改变（draft_ready/finalized 态可见）。 */
  draft: Draft | null;
  /** 当前工作副本：表单编辑中的内容（draft_ready/finalized 态可见）。 */
  working_draft: Draft | null;
  /** 定稿：医生确认的最终版本（仅 finalized 态可见）。 */
  final: Draft | null;
}
