import type {
  ConsultationDetail,
  ConsultationSummary,
  DiffResult,
  DraftFieldKey,
  DraftFieldValue,
  PatientInfo,
} from "./types";

const BASE = "/api";

async function parseError(resp: Response): Promise<string> {
  try {
    const body = await resp.json();
    if (body && typeof body.detail === "string") return body.detail;
  } catch {
    // 忽略解析失败，走默认提示
  }
  return `请求失败（HTTP ${resp.status}）`;
}

export async function listConsultations(): Promise<ConsultationSummary[]> {
  const resp = await fetch(`${BASE}/consultations`);
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function getConsultation(id: string): Promise<ConsultationDetail> {
  const resp = await fetch(`${BASE}/consultations/${id}`);
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function uploadConsultation(file: File): Promise<ConsultationDetail> {
  const form = new FormData();
  form.append("file", file);
  const resp = await fetch(`${BASE}/consultations`, { method: "POST", body: form });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function deleteConsultation(id: string): Promise<void> {
  const resp = await fetch(`${BASE}/consultations/${id}`, { method: "DELETE" });
  if (!resp.ok) throw new Error(await parseError(resp));
}

/** 编辑当前工作副本的单个病历字段；空文本清空该字段。初稿快照不受影响。 */
export async function updateDraftField(
  id: string,
  fieldKey: DraftFieldKey,
  text: string,
): Promise<DraftFieldValue | null> {
  const resp = await fetch(`${BASE}/consultations/${id}/draft-fields/${fieldKey}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json().then((body: { value: DraftFieldValue | null }) => body.value);
}

/** 手填患者信息（问诊级元数据，随病历保存）。 */
export async function updatePatient(id: string, patient: PatientInfo): Promise<PatientInfo> {
  const resp = await fetch(`${BASE}/consultations/${id}/patient`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patient),
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

/** 保存定稿：当前工作副本冻结为定稿，返回最新问诊详情。 */
export async function finalizeConsultation(id: string): Promise<ConsultationDetail> {
  const resp = await fetch(`${BASE}/consultations/${id}/finalize`, { method: "POST" });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

/** 初稿与定稿的字段级差异（仅定稿后可查）。 */
export async function getDiff(id: string): Promise<DiffResult> {
  const resp = await fetch(`${BASE}/consultations/${id}/diff`);
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

/** 定稿病历 PDF 的导出地址：浏览器打开即可预览/下载（服务端渲染，仅定稿后可访问）。 */
export function exportPdfUrl(id: string): string {
  return `${BASE}/consultations/${id}/export.pdf`;
}
