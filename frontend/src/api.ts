import type { ConsultationDetail, ConsultationSummary } from "./types";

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
